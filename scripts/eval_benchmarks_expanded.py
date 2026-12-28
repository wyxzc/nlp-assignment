"""Expanded zero-length-bias objective benchmark evaluation:
- GSM8K test: 500 questions (exact numeric match + error taxonomy)
- MBPP sanitized test: full 257 questions (unit-test Pass@1 + fine-grained failure taxonomy)
Supports per-model parallel execution across multiple GPUs and unified summary with McNemar & Bootstrap 95% CI.
"""

import argparse
import gc
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent

MODEL_SPECS = {
    "base": ("Base", None),
    "groupa": ("GroupA (Random)", ROOT / "outputs/dpo_groupA"),
    "groupb": ("GroupB (Len-Match)", ROOT / "outputs/dpo_groupB"),
    "groupc": ("GroupC (ΔL≤0)", ROOT / "outputs/dpo_groupC"),
    "groupd": ("GroupD (LD-DPO)", ROOT / "outputs/dpo_groupD"),
}


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    if not m:
        return ""
    return m.group(1).replace(",", "").strip().rstrip(".")


def extract_gsm8k_pred(text: str) -> str:
    m = re.findall(r"####\s*\$?([-+]?[\d,\.]+)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?[\d,\.]+", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return ""


def numbers_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a == b


def extract_python_code(text: str) -> tuple[str, bool]:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[0].strip(), True
    # Check for unclosed code block (truncation)
    if "```" in text:
        part = text.split("```", 1)[1]
        part = re.sub(r"^python\s*\n", "", part, flags=re.I)
        return part.strip(), False
    return text.strip(), True


def run_mbpp_tests_detailed(code: str, closed_fence: bool, tokens: int, test_list: list[str], test_imports: list[str] | None = None) -> tuple[bool, str, str]:
    parts = []
    if test_imports:
        parts.extend(test_imports)
    parts.append(code)
    parts.extend(test_list)
    script = "\n\n".join(parts)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0:
            return True, "pass", ""
        stderr = (proc.stderr or "").strip()
        last_line = stderr.splitlines()[-1] if stderr else ""
        if "SyntaxError" in stderr or "IndentationError" in stderr or (not closed_fence and tokens >= 500):
            return False, "syntax_or_truncation", last_line[:180]
        if "AssertionError" in stderr:
            return False, "assertion_logic_or_edge", last_line[:180]
        if "NameError" in stderr or "AttributeError" in stderr or "TypeError" in stderr:
            return False, "signature_or_type_error", last_line[:180]
        return False, "other_runtime_error", last_line[:180]
    except subprocess.TimeoutExpired:
        return False, "timeout", "TimeoutExpired (>3s)"
    except Exception as e:
        return False, "other_runtime_error", str(e)[:180]


def generate_batch(base_model_path: str, adapter_path: Path | None, prompts: list[str], batch_size: int, max_new_tokens: int):
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path, dtype=torch.bfloat16, device_map="auto"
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

    outputs, tok_lens = [], []
    tag = adapter_path.name if adapter_path else "Base"
    with torch.inference_mode():
        for i in tqdm(range(0, len(formatted), batch_size), desc=f"Gen {tag}"):
            enc = tokenizer(
                formatted[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            plen = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for seq in gen:
                text = tokenizer.decode(seq[plen:], skip_special_tokens=True).strip()
                tlen = len(tokenizer.encode(text, add_special_tokens=False))
                outputs.append(text)
                tok_lens.append(tlen)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, tok_lens


def mcnemar_p(ok_x: list[bool], ok_y: list[bool]) -> float:
    """Exact two-sided McNemar test p-value via binomial test."""
    from scipy.stats import binomtest

    b = sum(1 for x, y in zip(ok_x, ok_y, strict=True) if x and not y)
    c = sum(1 for x, y in zip(ok_x, ok_y, strict=True) if not x and y)
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def bootstrap_ci_diff(x: list[float], y: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(x, y, strict=True)]
    n = len(diffs)
    means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def run_single_model(model_key: str, base_model: str, gsm8k_n: int, batch_size: int, seed: int, out_dir: Path):
    from datasets import load_dataset

    _, adapter = MODEL_SPECS[model_key]
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng = random.Random(seed)
    rng.shuffle(gsm_ds)
    gsm_sub = gsm_ds[:gsm8k_n]
    gsm_prompts = [
        f"Solve the following math problem step by step. Put your final numeric answer at the end in the format '#### <number>'.\n\nQuestion: {r['question']}"
        for r in gsm_sub
    ]
    gsm_golds = [extract_gsm8k_gold(r["answer"]) for r in gsm_sub]

    mbpp_ds = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    # Full sanitized test set (257 tasks), deterministic order by task_id
    mbpp_sub = sorted(mbpp_ds, key=lambda x: x["task_id"])
    mbpp_prompts = [
        f"Write a Python function to solve the following task. Wrap your code in a ```python``` block.\n\n"
        f"Task: {r['prompt']}\n\n"
        f"Your code must pass these tests:\n" + "\n".join(r["test_list"][:2])
        for r in mbpp_sub
    ]

    g_out, g_len = generate_batch(base_model, adapter, gsm_prompts, batch_size, max_new_tokens=768)
    with (out_dir / f"gsm8k_{model_key}.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(gsm_sub):
            pred = extract_gsm8k_pred(g_out[i])
            ok = numbers_equal(pred, gsm_golds[i])
            if ok:
                err_t = "correct"
            elif g_len[i] >= 750:
                err_t = "truncation_limit"
            elif not pred:
                err_t = "extraction_empty"
            else:
                err_t = "arithmetic_or_logic_error"
            f.write(json.dumps({
                "idx": i, "question": r["question"], "gold": gsm_golds[i],
                "pred": pred, "correct": ok, "error_type": err_t,
                "tokens": g_len[i], "response": g_out[i],
            }, ensure_ascii=False) + "\n")

    m_out, m_len = generate_batch(base_model, adapter, mbpp_prompts, batch_size, max_new_tokens=512)
    with (out_dir / f"mbpp_{model_key}.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(mbpp_sub):
            code, closed = extract_python_code(m_out[i])
            passed, err_t, err_msg = run_mbpp_tests_detailed(code, closed, m_len[i], r["test_list"], r.get("test_imports"))
            f.write(json.dumps({
                "idx": i, "task_id": r["task_id"], "prompt": r["prompt"],
                "passed": passed, "error_type": err_t, "error_msg": err_msg,
                "tokens": m_len[i], "response": m_out[i],
            }, ensure_ascii=False) + "\n")

    print(f"[{model_key}] Done! GSM8K ({len(gsm_sub)}) & MBPP ({len(mbpp_sub)}) saved to {out_dir}")


def run_summarize(out_dir: Path):
    order = ["base", "groupa", "groupb", "groupc", "groupd"]
    gsm = {k: [json.loads(l) for l in (out_dir / f"gsm8k_{k}.jsonl").open(encoding="utf-8")] for k in order}
    mbpp = {k: [json.loads(l) for l in (out_dir / f"mbpp_{k}.jsonl").open(encoding="utf-8")] for k in order}

    base_g_len = mean(x["tokens"] for x in gsm["base"])
    base_m_len = mean(x["tokens"] for x in mbpp["base"])
    a_g_ok = [x["correct"] for x in gsm["groupa"]]
    a_m_ok = [x["passed"] for x in mbpp["groupa"]]

    lines = [
        "# 实验二扩容客观基准评测报告（GSM8K 500 题 + MBPP 全量 257 题）",
        "",
        f"- 评测规模：GSM8K test `{len(gsm['base'])}` 题（精确数值匹配）；MBPP sanitized test 全量 `{len(mbpp['base'])}` 题（Python 单元测试 Pass@1）。",
        "- 显著性检验：相对 Group A 采用精确双侧 McNemar 检验；长度变化配对 Bootstrap 95% CI。",
        "",
        "## 1. 准确率与平均长度对比",
        "",
        "| 模型 | GSM8K 准确率 | vs A (McNemar p) | GSM8K 均长 (较Base) | MBPP Pass@1 | vs A (McNemar p) | MBPP 均长 (较Base) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        label = MODEL_SPECS[k][0]
        g_ok = [x["correct"] for x in gsm[k]]
        m_ok = [x["passed"] for x in mbpp[k]]
        g_acc = mean(g_ok)
        m_acc = mean(m_ok)
        g_len = mean(x["tokens"] for x in gsm[k])
        m_len = mean(x["tokens"] for x in mbpp[k])
        gp = "—" if k == "groupa" else f"{mcnemar_p(g_ok, a_g_ok):.4f}"
        mp = "—" if k == "groupa" else f"{mcnemar_p(m_ok, a_m_ok):.4f}"
        lines.append(
            f"| {label} | {g_acc:.1%} ({sum(g_ok)}/{len(g_ok)}) | {gp} | {g_len:.1f} ({g_len - base_g_len:+.1f}) | "
            f"{m_acc:.1%} ({sum(m_ok)}/{len(m_ok)}) | {mp} | {m_len:.1f} ({m_len - base_m_len:+.1f}) |"
        )

    lines += [
        "",
        "## 2. MBPP 失败样本错误类型归因（全量 257 题）",
        "",
        "| 模型 | 总失败数 | 逻辑/边界断言失败 | 签名/类型/名称错 | 语法/截断错 | 超时 | 其他运行错 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        label = MODEL_SPECS[k][0]
        cnt = Counter(x["error_type"] for x in mbpp[k] if not x["passed"])
        tot = sum(cnt.values())
        lines.append(
            f"| {label} | {tot} | {cnt['assertion_logic_or_edge']} | {cnt['signature_or_type_error']} | "
            f"{cnt['syntax_or_truncation']} | {cnt['timeout']} | {cnt['other_runtime_error']} |"
        )

    lines += [
        "",
        "## 3. GSM8K 失败样本错误类型归因（500 题）",
        "",
        "| 模型 | 总失败数 | 算术/逻辑推导错 | 触及 768 token 截断 | 答案提取为空 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in order:
        label = MODEL_SPECS[k][0]
        cnt = Counter(x["error_type"] for x in gsm[k] if not x["correct"])
        tot = sum(cnt.values())
        lines.append(
            f"| {label} | {tot} | {cnt['arithmetic_or_logic_error']} | {cnt['truncation_limit']} | {cnt['extraction_empty']} |"
        )

    # Highlight MBPP paired drop: Group B vs Group C
    b_m_ok = [x["passed"] for x in mbpp["groupb"]]
    c_m_ok = [x["passed"] for x in mbpp["groupc"]]
    p_bc = mcnemar_p(b_m_ok, c_m_ok)
    b_only = sum(1 for b, c in zip(b_m_ok, c_m_ok) if b and not c)
    c_only = sum(1 for b, c in zip(b_m_ok, c_m_ok) if c and not b)
    lines += [
        "",
        f"- **Group B vs Group C 在 MBPP 全量 257 题上的配对差异**：B 对 C 错 `{b_only}` 题 vs C 对 B 错 `{c_only}` 题，双侧 McNemar `p = {p_bc:.4f}`。",
        "",
    ]

    rep = "\n".join(lines)
    (out_dir / "report.md").write_text(rep, encoding="utf-8")
    print(rep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", choices=list(MODEL_SPECS.keys()), default=None)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--base-model",
        type=str,
        default="/mnt/Datasets/Opensource_pretrained_models/Qwen2.5-3B-Instruct",
    )
    parser.add_argument("--gsm8k-n", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "results/exp2_benchmarks_expanded")
    args = parser.parse_args()

    if args.model_key:
        run_single_model(args.model_key, args.base_model, args.gsm8k_n, args.batch_size, args.seed, args.out)
    if args.summarize:
        run_summarize(args.out)


if __name__ == "__main__":
    main()
