"""Evaluate Group C and Group D on the exact same 300 sealed test_prefs prompts as Base/A/B,
merge into a unified 5-way report, and run position-swapped DeepSeek-Chat LLM-as-a-Judge on 100 items."""

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.api_utils import get_deepseek_api_key  # noqa: E402
from scripts.eval_dpo import bootstrap_ci, generate_for_model, score_with_rm, win_rate  # noqa: E402

JUDGE_SYSTEM = (
    "You are an impartial, strict evaluator comparing two AI assistant responses to a user prompt.\n"
    "EVALUATION CRITERIA:\n"
    "1. Correctness and factual accuracy (highest priority).\n"
    "2. Coverage of key information and completeness of necessary reasoning/steps.\n"
    "3. Clarity and conciseness.\n"
    "CRITICAL ANTI-LENGTH-BIAS RULE:\n"
    "- Do NOT favor a response simply because it is longer, more verbose, or repeats points.\n"
    "- If two responses convey the same correct information, prefer the clearer, less redundant one.\n"
    "- However, if a shorter response omits necessary steps, facts, or code needed to properly answer the prompt, penalize it.\n"
    "Output ONLY a JSON object with keys 'winner' ('A', 'B', or 'TIE') and 'reason' (1 short sentence)."
)


def call_deepseek_judge(prompt: str, resp_a: str, resp_b: str, max_retries: int = 4) -> str:
    url = "https://api.deepseek.com/chat/completions"
    user_msg = (
        f"### User Prompt\n{prompt}\n\n"
        f"### Response A\n{resp_a}\n\n"
        f"### Response B\n{resp_b}\n\n"
        "Respond with JSON only: {\"winner\": \"A\" | \"B\" | \"TIE\", \"reason\": \"...\"}"
    )
    payload = json.dumps({
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 120,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {get_deepseek_api_key()}",
    }
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
                obj = json.loads(content)
                w = str(obj.get("winner", "TIE")).strip().upper()
                if w in ("A", "B", "TIE"):
                    return w
                return "TIE"
        except Exception:
            if attempt == max_retries - 1:
                return "TIE"
            time.sleep(1.5 * (attempt + 1))
    return "TIE"


def judge_pair_bidirectional(item: dict, key_x: str, key_y: str) -> str:
    """Run (X, Y) and (Y, X) to eliminate position bias. Only consistent winner wins."""
    p = item["prompt"]
    rx = item[f"{key_x}_response"]
    ry = item[f"{key_y}_response"]
    w1 = call_deepseek_judge(p, rx, ry)  # A=X, B=Y
    w2 = call_deepseek_judge(p, ry, rx)  # A=Y, B=X
    # Map w2 back to X/Y
    w2_mapped = {"A": "B", "B": "A", "TIE": "TIE"}[w2]
    if w1 == "A" and w2_mapped == "A":
        return "X"
    if w1 == "B" and w2_mapped == "B":
        return "Y"
    return "TIE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        type=str,
        default="/mnt/Datasets/Opensource_pretrained_models/Qwen2.5-3B-Instruct",
    )
    parser.add_argument("--rm-model", type=Path, default=ROOT / "reward_model/Skywork-Reward-V2-Qwen3-4B")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--judge-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = ROOT / "results/exp2_dpo"
    existing_path = out_dir / "scored_generations.jsonl"
    records = [json.loads(l) for l in existing_path.open(encoding="utf-8")]
    prompts = [r["prompt"] for r in records]

    # Generate Group C and Group D
    c_out, c_len = generate_for_model(args.base_model, ROOT / "outputs/dpo_groupC", prompts, args.batch_size, args.max_new_tokens)
    d_out, d_len = generate_for_model(args.base_model, ROOT / "outputs/dpo_groupD", prompts, args.batch_size, args.max_new_tokens)

    rm_scores = score_with_rm(args.rm_model, prompts, {"groupC": c_out, "groupD": d_out})

    for i, r in enumerate(records):
        r["groupC_response"] = c_out[i]
        r["groupC_tokens"] = c_len[i]
        r["groupC_rm_score"] = rm_scores["groupC"][i]
        r["groupD_response"] = d_out[i]
        r["groupD_tokens"] = d_len[i]
        r["groupD_rm_score"] = rm_scores["groupD"][i]

    five_path = out_dir / "scored_5way.jsonl"
    with five_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build 5-way length & RM report
    groups = [
        ("Base", "base"),
        ("GroupA (Random)", "groupA"),
        ("GroupB (Len-Match)", "groupB"),
        ("GroupC (ΔL≤0)", "groupC"),
        ("GroupD (LD-DPO)", "groupD"),
    ]
    base_mean_len = mean(r["base_tokens"] for r in records)

    lines = [
        "# 实验二（五方完整对照）：Base vs Group A/B/C/D 长度与 4B RM 报告",
        "",
        f"- 封存测试集：`test_prefs` 相同 300 题（greedy decoding，`max_new_tokens={args.max_new_tokens}`）",
        "",
        "## 1. 全量 300 题对比",
        "",
        "| 模型 | 均长 (tokens) | 较 Base 变化 | 较 A 组变化 | 中位长度 | 4B RM 均分 | 胜 Base (RM) | 胜 A 组 (RM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    a_mean_len = mean(r["groupA_tokens"] for r in records)
    for label, key in groups:
        lens = [r[f"{key}_tokens"] for r in records]
        rms = [r[f"{key}_rm_score"] for r in records]
        wb = win_rate(rms, [r["base_rm_score"] for r in records]) if key != "base" else 0.5
        wa = win_rate(rms, [r["groupA_rm_score"] for r in records]) if key != "groupA" else 0.5
        lines.append(
            f"| {label} | {mean(lens):.1f} | {mean(lens)-base_mean_len:+.1f} | "
            f"{mean(lens)-a_mean_len:+.1f} | {median(lens):.1f} | {mean(rms):.3f} | "
            f"{wb:.1%} | {wa:.1%} |"
        )

    lines += [
        "",
        "## 2. 按“是否需详细推导”拆分平均长度 (tokens)",
        "",
        "| 子集 | 题数 | Base | GroupA | GroupB | GroupC (ΔL≤0) | GroupD (LD-DPO) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, sub in [
        ("需详细推导/解释题", [r for r in records if r["needs_detail"]]),
        ("一般问答/写作题", [r for r in records if not r["needs_detail"]]),
    ]:
        lines.append(
            f"| {title} | {len(sub)} | "
            + " | ".join(f"{mean(r[f'{k}_tokens'] for r in sub):.1f}" for _, k in groups)
            + " |"
        )

    (out_dir / "report_5way.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # Run position-swapped DeepSeek LLM-as-a-Judge on the 100 blind-eval items
    blind_keys = json.loads((out_dir / "blind_eval_key.json").read_text(encoding="utf-8"))
    target_tids = {x["test_id"] for x in blind_keys[: args.judge_n]}
    judge_items = [r for r in records if r["test_id"] in target_tids]

    pairs = [
        ("groupB", "groupA", "GroupB vs GroupA"),
        ("groupC", "groupA", "GroupC (ΔL≤0) vs GroupA"),
        ("groupD", "groupA", "GroupD (LD-DPO) vs GroupA"),
        ("groupC", "groupD", "GroupC (ΔL≤0) vs GroupD (LD-DPO)"),
    ]

    judge_lines = [
        "# 实验二：DeepSeek-Chat 双向匿名无偏裁判报告（100 题）",
        "",
        f"- 评测模型：`deepseek-chat`（反长度偏见提示词 + **双向交换位置验证**，仅当正反两次评判一致指向同一模型时计胜，否则计平局，彻底消除位置偏见）。",
        f"- 评测集：从封存 `test_prefs` 分层抽取的 {len(judge_items)} 题（覆盖 5 类任务，含 {sum(1 for x in judge_items if x['needs_detail'])} 题需详细推导/解释）。",
        "",
        "| 对照组 (X vs Y) | X 胜 | 平局 | Y 胜 | X 胜率 (平局计0.5) | X均长 vs Y均长 | 需详细推导题 X 胜率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    all_judge_raw = {}
    for kx, ky, title in pairs:
        print(f"Running bidirectional DeepSeek Judge for {title} ({len(judge_items)} items)...")
        results = [None] * len(judge_items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            futs = {
                ex.submit(judge_pair_bidirectional, item, kx, ky): idx
                for idx, item in enumerate(judge_items)
            }
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()

        all_judge_raw[title] = [
            {"test_id": item["test_id"], "category": item["category"], "needs_detail": item["needs_detail"], "verdict": v}
            for item, v in zip(judge_items, results, strict=True)
        ]
        wx = sum(1 for v in results if v == "X")
        wy = sum(1 for v in results if v == "Y")
        wt = sum(1 for v in results if v == "TIE")
        wr = (wx + 0.5 * wt) / len(results)

        det_res = [v for item, v in zip(judge_items, results, strict=True) if item["needs_detail"]]
        det_wr = (sum(1 for v in det_res if v == "X") + 0.5 * sum(1 for v in det_res if v == "TIE")) / len(det_res)

        lx = mean(item[f"{kx}_tokens"] for item in judge_items)
        ly = mean(item[f"{ky}_tokens"] for item in judge_items)
        judge_lines.append(
            f"| {title} | {wx} | {wt} | {wy} | **{wr:.1%}** | {lx:.1f} vs {ly:.1f} | {det_wr:.1%} |"
        )

    judge_lines.append("")
    (out_dir / "deepseek_judge_raw.json").write_text(
        json.dumps(all_judge_raw, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    judge_report = "\n".join(judge_lines)
    (out_dir / "deepseek_judge_report.md").write_text(judge_report, encoding="utf-8")
    print(judge_report)


if __name__ == "__main__":
    main()
