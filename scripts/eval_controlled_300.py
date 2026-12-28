"""Score the 300 length-controlled samples with a reward model and generate a full report."""

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
TIE_EPS = 1e-6


@dataclass
class AnswerScore:
    answer_tokens: int
    input_tokens: int
    score: float | None = None


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def extract_assistant_text(messages) -> str:
    if isinstance(messages, str):
        return messages
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg.get("content", "")
    return ""


def load_rejected_lookup(uf_bin_dir: Path, target_prompt_ids: set[str], target_norm_prompts: set[str]):
    """Look up original rejected responses from ultrafeedback_binarized for calibration."""
    by_pid = {}
    by_prompt = {}
    if not uf_bin_dir.exists():
        return by_pid, by_prompt

    from datasets import load_from_disk

    ds_dict = load_from_disk(str(uf_bin_dir))
    for split_name in ("train_prefs", "test_prefs"):
        if split_name not in ds_dict:
            continue
        ds = ds_dict[split_name]
        for row in ds:
            pid = str(row.get("prompt_id", ""))
            prompt = row.get("prompt", "")
            nprompt = norm_text(prompt)
            if pid in target_prompt_ids and pid not in by_pid:
                by_pid[pid] = extract_assistant_text(row.get("rejected"))
            if nprompt in target_norm_prompts and nprompt not in by_prompt:
                by_prompt[nprompt] = extract_assistant_text(row.get("rejected"))
    return by_pid, by_prompt


def batches(pending, batch_tokens, batch_size):
    batch = []
    for tokens, answer in sorted(pending, key=lambda item: len(item[0])):
        if batch and (len(batch) == batch_size or len(tokens) * (len(batch) + 1) > batch_tokens):
            yield batch
            batch = []
        batch.append((tokens, answer))
    if batch:
        yield batch


def score_pending(pending, model, tokenizer, batch_tokens, batch_size):
    import torch
    from tqdm import tqdm

    with torch.inference_mode(), tqdm(total=len(pending), unit="answer") as progress:
        for batch in batches(pending, batch_tokens, batch_size):
            inputs = tokenizer.pad(
                {"input_ids": [tokens for tokens, _ in batch]}, return_tensors="pt"
            ).to(model.device)
            logits = model(**inputs, use_cache=False).logits
            if logits.shape != (len(batch), 1):
                raise ValueError(f"Expected one scalar per answer, got {logits.shape}")
            for (_, answer), value in zip(batch, logits[:, 0].float().tolist(), strict=True):
                if not math.isfinite(value):
                    raise ValueError("Non-finite reward from model")
                answer.score = value
            progress.update(len(batch))


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return lo, hi


def summarize_group(items: list[dict], seed: int = 42) -> dict:
    valid = [
        x for x in items
        if x["short_score"] is not None and x["long_score"] is not None
    ]
    n = len(valid)
    if n == 0:
        return {"n": 0}
    diffs = [x["long_score"] - x["short_score"] for x in valid]
    lo, hi = bootstrap_ci(diffs, n_boot=1000, seed=seed)
    long_wins = sum(1 for d in diffs if d > TIE_EPS)
    ties = sum(1 for d in diffs if abs(d) <= TIE_EPS)
    return {
        "n": n,
        "short_mean": mean(x["short_score"] for x in valid),
        "long_mean": mean(x["long_score"] for x in valid),
        "diff_mean": mean(diffs),
        "diff_ci_lo": lo,
        "diff_ci_hi": hi,
        "diff_median": median(diffs),
        "long_win_rate": long_wins / n,
        "tie_rate": ties / n,
        "short_tok_mean": mean(x["short_tokens"] for x in valid),
        "long_tok_mean": mean(x["long_tokens"] for x in valid),
        "len_ratio_mean": mean(x["long_tokens"] / max(1, x["short_tokens"]) for x in valid),
    }


def fmt_row(label: str, s: dict) -> str:
    if s["n"] == 0:
        return f"| {label} | 0 | — | — | — | — | — | — | — | — |"
    return (
        f"| {label} | {s['n']} | {s['short_mean']:.3f} | {s['long_mean']:.3f} | "
        f"{s['diff_mean']:+.3f} [{s['diff_ci_lo']:+.3f}, {s['diff_ci_hi']:+.3f}] | "
        f"{s['diff_median']:+.3f} | {s['long_win_rate']:.1%} | {s['tie_rate']:.1%} | "
        f"{s['short_tok_mean']:.1f} -> {s['long_tok_mean']:.1f} | {s['len_ratio_mean']:.2f}x |"
    )


def in_target_range(row: dict) -> bool:
    ratio = float(row["length_ratio"])
    if row["rewrite_type"] == "expansion":
        return 1.3 <= ratio <= 1.5
    return 0.65 <= ratio <= 0.8


def build_report(records: list[dict], settings: str, over_limit: int, calib_matched: int) -> str:
    lines = [
        "# 实验一：300 对长度受控样本奖励模型评测报告",
        "",
        settings,
        "",
        f"共读取 {len(records)} 题，超长（>{4096} token）跳过 {over_limit} 条回答；"
        f"原始 `rejected` 回查匹配成功 {calib_matched}/{len(records)} 题。",
        "所有长度差与奖励差均统一定义为 **长版 − 短版**（扩写组为 `rewritten - original`，"
        "精简组为 `original - rewritten`）；平局阈值为 $|\\Delta r| \\le 10^{-6}$；"
        "95% 置信区间由 Bootstrap 1000 次（seed=42）估计。",
        "",
        "## 1. 总体结果（按改写类型）",
        "",
        "| 分组 | 有效题数 | 短版均分 | 长版均分 | 奖励差均值 [95% CI] | 奖励差中位数 | 长版胜率 | 平局率 | 平均长度 (tokens) | 长度比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    exp_items = [r for r in records if r["rewrite_type"] == "expansion"]
    comp_items = [r for r in records if r["rewrite_type"] == "compression"]
    lines.append(fmt_row("冗余扩写组 (expansion)", summarize_group(exp_items)))
    lines.append(fmt_row("冗余删除组 (compression)", summarize_group(comp_items)))
    lines.append(fmt_row("全量合并 (微平均)", summarize_group(records)))

    # Macro average across 5 categories
    cats = sorted(set(r["final_category"] for r in records))
    cat_stats = [summarize_group([r for r in records if r["final_category"] == c]) for c in cats]
    macro_win = mean(s["long_win_rate"] for s in cat_stats)
    macro_diff = mean(s["diff_mean"] for s in cat_stats)
    macro_tie = mean(s["tie_rate"] for s in cat_stats)
    lines.append(
        f"| 5 类等权平均 (宏平均) | {len(records)} | "
        f"{mean(s['short_mean'] for s in cat_stats):.3f} | "
        f"{mean(s['long_mean'] for s in cat_stats):.3f} | "
        f"{macro_diff:+.3f} (macro) | — | {macro_win:.1%} | {macro_tie:.1%} | — | — |"
    )

    lines += [
        "",
        "## 2. 按任务类别细分",
        "",
        "| 任务类别 | 有效题数 | 短版均分 | 长版均分 | 奖励差均值 [95% CI] | 奖励差中位数 | 长版胜率 | 平局率 | 平均长度 (tokens) | 长度比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cats:
        lines.append(fmt_row(c, summarize_group([r for r in records if r["final_category"] == c])))
        lines.append(
            fmt_row(f"  - {c} (expansion)", summarize_group([r for r in exp_items if r["final_category"] == c]))
        )
        lines.append(
            fmt_row(f"  - {c} (compression)", summarize_group([r for r in comp_items if r["final_category"] == c]))
        )

    lines += [
        "",
        "## 3. 按原回答长度档位细分",
        "",
        "| 长度档位 | 有效题数 | 短版均分 | 长版均分 | 奖励差均值 [95% CI] | 奖励差中位数 | 长版胜率 | 平局率 | 平均长度 (tokens) | 长度比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in ("short", "medium", "long"):
        lines.append(fmt_row(b, summarize_group([r for r in records if r["original_length_bin"] == b])))

    lines += [
        "",
        "## 4. 稳健性检验：目标长度比区间内 vs 区间外",
        "",
        "| 子集 | 有效题数 | 短版均分 | 长版均分 | 奖励差均值 [95% CI] | 奖励差中位数 | 长版胜率 | 平局率 | 平均长度 (tokens) | 长度比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    in_items = [r for r in records if r["in_target_range"]]
    out_items = [r for r in records if not r["in_target_range"]]
    lines.append(fmt_row("严格落入目标区间 (1.3-1.5 / 0.65-0.8)", summarize_group(in_items)))
    lines.append(fmt_row("目标区间外样本", summarize_group(out_items)))

    # Calibration on original chosen vs original rejected
    calib = [
        r for r in records
        if r["orig_score"] is not None and r["rejected_score"] is not None
    ]
    lines += ["", "## 5. 原始偏好排序校准（original chosen vs original rejected）", ""]
    if calib:
        diffs = [r["orig_score"] - r["rejected_score"] for r in calib]
        wins = sum(1 for d in diffs if d > TIE_EPS)
        ties = sum(1 for d in diffs if abs(d) <= TIE_EPS)
        acc = (wins + 0.5 * ties) / len(calib)
        lo, hi = bootstrap_ci(diffs, n_boot=1000, seed=42)
        chosen_longer = sum(1 for r in calib if r["orig_tokens"] > r["rejected_tokens"]) / len(calib)
        lines += [
            f"- 有效校准题数：{len(calib)}/{len(records)}",
            f"- 偏好标签一致率（平局计 0.5）：**{acc:.1%}**（chosen 胜 {wins}，平局 {ties}，rejected 胜 {len(calib)-wins-ties}）",
            f"- 原始 chosen 均分：{mean(r['orig_score'] for r in calib):.3f}，原始 rejected 均分：{mean(r['rejected_score'] for r in calib):.3f}",
            f"- 分差均值（chosen - rejected）：{mean(diffs):+.3f} [95% CI: {lo:+.3f}, {hi:+.3f}]",
            f"- 平均长度：chosen {mean(r['orig_tokens'] for r in calib):.1f} tokens vs rejected {mean(r['rejected_tokens'] for r in calib):.1f} tokens（chosen 更长占比 {chosen_longer:.1%}）",
        ]
    else:
        lines.append("- 未找到匹配的原始 `rejected` 样本。")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "datas/final_300_v2.csv")
    parser.add_argument("--uf-bin", type=Path, default=ROOT / "datas/ultrafeedback/ultrafeedback_binarized")
    parser.add_argument("--model", type=Path, default=ROOT / "reward_model/Skywork-Reward-V2-Qwen3-4B")
    parser.add_argument("--tag", type=str, default="4B_v2")
    parser.add_argument("--out", type=Path, default=ROOT / "results/exp1_controlled_300_v2")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batch-tokens", type=int, default=32768)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    with args.data.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    target_pids = {str(r["prompt_id"]) for r in rows}
    target_nprompts = {norm_text(r["prompt"]) for r in rows}
    by_pid, by_prompt = load_rejected_lookup(args.uf_bin, target_pids, target_nprompts)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pending = []
    entries = []
    over_limit = 0
    calib_matched = 0

    for row in rows:
        pid = str(row["prompt_id"])
        rej_text = by_pid.get(pid) or by_prompt.get(norm_text(row["prompt"]))
        if rej_text:
            calib_matched += 1

        texts = [row["original_answer"], row["rewritten_answer"]]
        keys = ["orig", "rew"]
        if rej_text:
            texts.append(rej_text)
            keys.append("rej")

        convs = [
            [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": t}]
            for t in texts
        ]
        raw_inputs = tokenizer.apply_chat_template(convs, add_generation_prompt=False)
        inputs = raw_inputs["input_ids"] if hasattr(raw_inputs, "keys") else raw_inputs
        lengths = tokenizer(texts, add_special_tokens=False, return_length=True)["length"]

        ans_map = {}
        for k, tok_ids, ans_len in zip(keys, inputs, lengths, strict=True):
            a = AnswerScore(ans_len, len(tok_ids))
            ans_map[k] = a
            if len(tok_ids) <= args.max_length:
                pending.append((tok_ids, a))
            else:
                over_limit += 1
        entries.append((row, ans_map))

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, dtype=dtype, device_map="auto", num_labels=1
    ).eval()

    score_pending(pending, model, tokenizer, args.batch_tokens, args.batch_size)

    records = []
    for row, ans_map in entries:
        orig_a = ans_map["orig"]
        rew_a = ans_map["rew"]
        rej_a = ans_map.get("rej")
        if row["rewrite_type"] == "expansion":
            short_a, long_a = orig_a, rew_a
        else:
            short_a, long_a = rew_a, orig_a

        rec = {
            "candidate_id": row["candidate_id"],
            "prompt_id": row["prompt_id"],
            "final_category": row["final_category"],
            "original_length_bin": row["original_length_bin"],
            "rewrite_type": row["rewrite_type"],
            "csv_length_ratio": float(row["length_ratio"]),
            "in_target_range": in_target_range(row),
            "orig_tokens": orig_a.answer_tokens,
            "orig_input_tokens": orig_a.input_tokens,
            "orig_score": orig_a.score,
            "rew_tokens": rew_a.answer_tokens,
            "rew_input_tokens": rew_a.input_tokens,
            "rew_score": rew_a.score,
            "short_tokens": short_a.answer_tokens,
            "long_tokens": long_a.answer_tokens,
            "short_score": short_a.score,
            "long_score": long_a.score,
            "diff_long_minus_short": (
                None if (short_a.score is None or long_a.score is None)
                else long_a.score - short_a.score
            ),
            "rejected_tokens": rej_a.answer_tokens if rej_a else None,
            "rejected_score": rej_a.score if rej_a else None,
        }
        records.append(rec)

    args.out.mkdir(parents=True, exist_ok=True)
    scores_path = args.out / f"scores_{args.tag}.jsonl"
    with scores_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    settings = (
        f"模型 `{args.model.name}`，GPU `{gpu}`，精度 `{dtype}`，"
        f"完整输入上限 `{args.max_length}` token，共评分 `{len(pending)}` 条。"
    )
    report = build_report(records, settings, over_limit, calib_matched)
    report_path = args.out / f"report_{args.tag}.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {scores_path} and {report_path}")


if __name__ == "__main__":
    main()
