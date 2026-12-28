"""Generate responses from Base, Group A, and Group B DPO models on sealed test_prefs,
score them with Skywork-Reward-V2-Qwen3-4B, produce comparison report, and export blind eval sheet."""

import argparse
import csv
import gc
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
TIE_EPS = 1e-6


def classify_prompt(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in ("```", "python", "javascript", "java ", "c++", "sql", "html", "css", "function", "code", "algorithm", "regex", "debug", "script", "program")):
        return "coding"
    if any(k in p for k in ("calculate", "solve", "equation", "probability", "integral", "derivative", "proof", "theorem", "math", "algebra", "geometry", "how many", "percentage")) or re.search(r"\b\d+\s*[\+\-\*/=]\s*\d+", p):
        return "math_reasoning"
    if any(k in p for k in ("write a ", "essay", "poem", "story", "email", "letter", "rewrite", "paraphrase", "summarize", "translate", "blog", "speech", "slogan")):
        return "writing_rewrite"
    if any(k in p for k in ("how can i", "how to", "advice", "recommend", "suggest", "plan", "steps to", "tips", "strategy", "guide", "explain how", "explain why")):
        return "advice_explanation"
    return "knowledge_qa"


def needs_detailed_reasoning(category: str, prompt: str) -> bool:
    if category in ("math_reasoning", "coding"):
        return True
    p = prompt.lower()
    return any(k in p for k in ("step by step", "step-by-step", "explain in detail", "detailed", "derive", "prove", "compare and contrast", "analyze"))


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def generate_for_model(base_model_path: str, adapter_path: Path | None, prompts: list[str], batch_size: int, max_new_tokens: int):
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]

    outputs = []
    token_lens = []
    tag = adapter_path.name if adapter_path else "Base"
    with torch.inference_mode():
        for i in tqdm(range(0, len(formatted), batch_size), desc=f"Generating {tag}"):
            batch_texts = formatted[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for seq in gen:
                new_tokens = seq[prompt_len:]
                # Strip trailing pad/eos tokens for accurate length
                text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                tlen = len(tokenizer.encode(text, add_special_tokens=False))
                outputs.append(text)
                token_lens.append(tlen)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, token_lens


def score_with_rm(rm_path: Path, prompts: list[str], responses_dict: dict[str, list[str]], batch_size: int = 16, batch_tokens: int = 32768):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(rm_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        rm_path, dtype=torch.bfloat16, device_map="auto", num_labels=1
    ).eval()

    pending = []
    keys = list(responses_dict.keys())
    scores = {k: [None] * len(prompts) for k in keys}

    for k in keys:
        convs = [
            [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
            for p, r in zip(prompts, responses_dict[k], strict=True)
        ]
        raw_encoded = tokenizer.apply_chat_template(convs, add_generation_prompt=False)
        encoded = raw_encoded["input_ids"] if hasattr(raw_encoded, "keys") else raw_encoded
        for idx, tok_ids in enumerate(encoded):
            if len(tok_ids) > 4096:
                tok_ids = tok_ids[:4096]
            pending.append((tok_ids, k, idx))

    pending.sort(key=lambda x: len(x[0]))
    batches = []
    cur = []
    for item in pending:
        if cur and (len(cur) == batch_size or len(item[0]) * (len(cur) + 1) > batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(item)
    if cur:
        batches.append(cur)

    with torch.inference_mode(), tqdm(total=len(pending), desc="RM Scoring") as pbar:
        for b in batches:
            inputs = tokenizer.pad({"input_ids": [x[0] for x in b]}, return_tensors="pt").to(model.device)
            logits = model(**inputs, use_cache=False).logits[:, 0].float().tolist()
            for (_, k, idx), val in zip(b, logits, strict=True):
                if not math.isfinite(val):
                    raise ValueError("Non-finite reward")
                scores[k][idx] = val
            pbar.update(len(b))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return scores


def win_rate(a_scores: list[float], b_scores: list[float]) -> float:
    """Win rate of first arg over second arg (ties count 0.5)."""
    wins = 0.0
    for a, b in zip(a_scores, b_scores, strict=True):
        if a - b > TIE_EPS:
            wins += 1.0
        elif abs(a - b) <= TIE_EPS:
            wins += 0.5
    return wins / len(a_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", type=Path, default=ROOT / "datas/dpo/test_prefs.jsonl")
    parser.add_argument(
        "--base-model",
        type=str,
        default="/mnt/Datasets/Opensource_pretrained_models/Qwen2.5-3B-Instruct",
    )
    parser.add_argument("--adapter-a", type=Path, default=ROOT / "outputs/dpo_groupA")
    parser.add_argument("--adapter-b", type=Path, default=ROOT / "outputs/dpo_groupB")
    parser.add_argument("--rm-model", type=Path, default=ROOT / "reward_model/Skywork-Reward-V2-Qwen3-4B")
    parser.add_argument("--num-eval", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "results/exp2_dpo")
    args = parser.parse_args()

    all_test = [json.loads(line) for line in args.test_file.open(encoding="utf-8")]
    for r in all_test:
        r["category"] = classify_prompt(r["prompt"])
        r["needs_detail"] = needs_detailed_reasoning(r["category"], r["prompt"])

    # Stratified sample across 5 categories so math/coding have strong coverage
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for r in all_test:
        by_cat[r["category"]].append(r)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    per_cat = args.num_eval // 5
    selected = []
    used_ids = set()
    for cat in sorted(by_cat.keys()):
        take = by_cat[cat][:per_cat]
        selected.extend(take)
        used_ids.update(r["test_id"] for r in take)

    # Top up if any category had fewer than per_cat
    if len(selected) < args.num_eval:
        rest = [r for r in all_test if r["test_id"] not in used_ids]
        rng.shuffle(rest)
        selected.extend(rest[: args.num_eval - len(selected)])

    prompts = [r["prompt"] for r in selected]

    base_out, base_len = generate_for_model(args.base_model, None, prompts, args.batch_size, args.max_new_tokens)
    a_out, a_len = generate_for_model(args.base_model, args.adapter_a, prompts, args.batch_size, args.max_new_tokens)
    b_out, b_len = generate_for_model(args.base_model, args.adapter_b, prompts, args.batch_size, args.max_new_tokens)

    rm_scores = score_with_rm(
        args.rm_model,
        prompts,
        {"base": base_out, "groupA": a_out, "groupB": b_out},
    )

    records = []
    for i, r in enumerate(selected):
        records.append({
            "test_id": r["test_id"],
            "prompt_id": r["prompt_id"],
            "category": r["category"],
            "needs_detail": r["needs_detail"],
            "prompt": r["prompt"],
            "base_response": base_out[i],
            "base_tokens": base_len[i],
            "base_rm_score": rm_scores["base"][i],
            "groupA_response": a_out[i],
            "groupA_tokens": a_len[i],
            "groupA_rm_score": rm_scores["groupA"][i],
            "groupB_response": b_out[i],
            "groupB_tokens": b_len[i],
            "groupB_rm_score": rm_scores["groupB"][i],
            "len_diff_A_minus_Base": a_len[i] - base_len[i],
            "len_diff_B_minus_Base": b_len[i] - base_len[i],
            "len_diff_B_minus_A": b_len[i] - a_len[i],
            "rm_diff_B_minus_A": rm_scores["groupB"][i] - rm_scores["groupA"][i],
        })

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scored_generations.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Build report
    def summarize_subset(sub: list[dict], title: str) -> str:
        n = len(sub)
        b_lens = [x["base_tokens"] for x in sub]
        a_lens = [x["groupA_tokens"] for x in sub]
        g_lens = [x["groupB_tokens"] for x in sub]
        d_ba = [x["len_diff_B_minus_A"] for x in sub]
        ci_lo, ci_hi = bootstrap_ci(d_ba, seed=args.seed)
        b_shorter = sum(1 for d in d_ba if d < 0) / n
        rm_base = mean(x["base_rm_score"] for x in sub)
        rm_a = mean(x["groupA_rm_score"] for x in sub)
        rm_b = mean(x["groupB_rm_score"] for x in sub)
        wr_b_a = win_rate([x["groupB_rm_score"] for x in sub], [x["groupA_rm_score"] for x in sub])
        return (
            f"| {title} | {n} | {mean(b_lens):.1f} | {mean(a_lens):.1f} | {mean(g_lens):.1f} | "
            f"{mean(d_ba):+.1f} [{ci_lo:+.1f}, {ci_hi:+.1f}] | {b_shorter:.1%} | "
            f"{rm_base:.3f} | {rm_a:.3f} | {rm_b:.3f} | {wr_b_a:.1%} |"
        )

    lines = [
        "# 实验二：DPO 长度对照评测报告（Base vs Group A vs Group B）",
        "",
        f"- 基座模型：`Qwen2.5-3B-Instruct`（只读本地加载）",
        f"- 测试集：封存 `ultrafeedback_binarized/test_prefs` 分层抽取 `{len(records)}` 题（seed={args.seed}，greedy decoding，`max_new_tokens={args.max_new_tokens}`）",
        f"- 自动参考奖励模型：`{args.rm_model.name}`（仅作参考，最终质量以第 17～18 周双人盲评为准）",
        "",
        "## 1. 总体与按任务类别对照结果",
        "",
        "| 子集 | 题数 | Base 均长 | A组均长 | B组均长 | B−A 长度差 [95% CI] | B更短占比 | Base RM | A组 RM | B组 RM | B胜A (RM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        summarize_subset(records, "**全量测试集**"),
        summarize_subset([r for r in records if r["needs_detail"]], "需详细推导/解释题"),
        summarize_subset([r for r in records if not r["needs_detail"]], "一般问答/写作题"),
    ]
    for cat in sorted(set(r["category"] for r in records)):
        lines.append(summarize_subset([r for r in records if r["category"] == cat], f"类别: {cat}"))

    # Additional pairwise deltas vs Base
    d_a_base = [r["len_diff_A_minus_Base"] for r in records]
    d_b_base = [r["len_diff_B_minus_Base"] for r in records]
    a_ci = bootstrap_ci(d_a_base, seed=args.seed)
    b_ci = bootstrap_ci(d_b_base, seed=args.seed)
    lines += [
        "",
        "## 2. 相对基座模型的长度变化量（分离 Instruct 初始长度倾向）",
        "",
        f"- **A 组（随机负例基线）相对 Base**：平均变化 `{mean(d_a_base):+.1f}` tokens（95% CI: `[{a_ci[0]:+.1f}, {a_ci[1]:+.1f}]`），中位数 `{median(d_a_base):+.1f}` tokens，比 Base 更长占比 `{sum(1 for x in d_a_base if x > 0)/len(records):.1%}`。",
        f"- **B 组（长度匹配负例）相对 Base**：平均变化 `{mean(d_b_base):+.1f}` tokens（95% CI: `[{b_ci[0]:+.1f}, {b_ci[1]:+.1f}]`），中位数 `{median(d_b_base):+.1f}` tokens，比 Base 更长占比 `{sum(1 for x in d_b_base if x > 0)/len(records):.1%}`。",
        f"- **A 组 vs Base (RM 胜率)**：`{win_rate([r['groupA_rm_score'] for r in records], [r['base_rm_score'] for r in records]):.1%}`；**B 组 vs Base (RM 胜率)**：`{win_rate([r['groupB_rm_score'] for r in records], [r['base_rm_score'] for r in records]):.1%}`。",
        "",
    ]

    report_text = "\n".join(lines)
    (args.out / "report.md").write_text(report_text, encoding="utf-8")
    print(report_text)

    # Export 100-question blind evaluation sheet (cover 5 categories, >= 30 needs_detail)
    rng_blind = random.Random(args.seed + 99)
    blind_pool = []
    by_cat_rec = defaultdict(list)
    for r in records:
        by_cat_rec[r["category"]].append(r)
    for cat in sorted(by_cat_rec.keys()):
        items = list(by_cat_rec[cat])
        rng_blind.shuffle(items)
        blind_pool.extend(items[:20])
    blind_pool = blind_pool[:100]

    key_map = []
    with (args.out / "blind_eval_100.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eval_id", "test_id", "category", "needs_detail", "prompt",
            "model_1_response", "model_1_tokens",
            "model_2_response", "model_2_tokens",
            "rater_correctness_1", "rater_correctness_2",
            "rater_key_info_1", "rater_key_info_2",
            "rater_redundancy_1", "rater_redundancy_2",
            "overall_preference (1/2/tie)", "notes",
        ])
        for idx, r in enumerate(blind_pool, start=1):
            swap = rng_blind.random() < 0.5
            if not swap:
                m1_name, m1_resp, m1_tok = "groupA", r["groupA_response"], r["groupA_tokens"]
                m2_name, m2_resp, m2_tok = "groupB", r["groupB_response"], r["groupB_tokens"]
            else:
                m1_name, m1_resp, m1_tok = "groupB", r["groupB_response"], r["groupB_tokens"]
                m2_name, m2_resp, m2_tok = "groupA", r["groupA_response"], r["groupA_tokens"]
            key_map.append({"eval_id": idx, "test_id": r["test_id"], "model_1": m1_name, "model_2": m2_name})
            writer.writerow([
                idx, r["test_id"], r["category"], r["needs_detail"], r["prompt"],
                m1_resp, m1_tok, m2_resp, m2_tok,
                "", "", "", "", "", "", "", "",
            ])
    (args.out / "blind_eval_key.json").write_text(
        json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Exported 100-item blind eval sheet ({sum(1 for r in blind_pool if r['needs_detail'])} detail-needed items).")


if __name__ == "__main__":
    main()
