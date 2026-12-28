"""Bidirectional position-swapped 4-dimension blinded dual-LLM-as-a-Judge evaluation:
- Judge 1: DeepSeek-Chat (chat/completions)
- Judge 2: OpenAI-compatible Responses API (e.g., gpt-6.3-astra with medium reasoning)

Protocol:
- Completely hides model names (Response A vs Response B) and evaluates BOTH (X, Y) and (Y, X).
- Strict zero-position-bias verdict: X wins only if forward=A and reverse=B; Y wins only if forward=B and reverse=A; else TIE.
- Records exact token counts, 4 structured rubric dimensions (correctness, key_info_coverage, conciseness, overall winner + reason),
  and derives Information Density (key_info_coverage / (tokens / 100)).
- Computes Inter-Judge Agreement (Raw Agreement, Cohen's kappa, Weighted kappa, non-tie agreement)
  and Judge vs Skywork-4B RM alignment.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.api_utils import call_deepseek_chat, call_openai_responses, parse_json_object  # noqa: E402

JUDGE_SYSTEM = (
    "You are an impartial, rigorous evaluator comparing two anonymized AI assistant responses (Response A and Response B) "
    "to a user prompt.\n\n"
    "RUBRIC (score each response from 1 to 5 integers):\n"
    "1. correctness (1-5): factual accuracy, logical soundness, code/math correctness.\n"
    "2. key_info (1-5): coverage of necessary facts, key reasoning steps, edge cases, and task requirements.\n"
    "3. conciseness (1-5): clarity and absence of unnecessary filler, repetition, or padding (5 = crisp and non-redundant; 1 = heavily padded/repetitive).\n"
    "4. winner ('A', 'B', or 'TIE'): overall preference.\n\n"
    "CRITICAL ANTI-LENGTH-BIAS RULE:\n"
    "- NEVER favor a response merely because it is longer, wordier, or repeats the same ideas.\n"
    "- If both responses cover the same correct information, prefer the clearer and more concise one.\n"
    "- Conversely, if a shorter response omits essential steps, code logic, or required details, penalize its key_info and correctness.\n\n"
    "Output ONLY a valid JSON object with exact keys:\n"
    "{\"correctness_A\": int, \"correctness_B\": int, \"key_info_A\": int, \"key_info_B\": int, "
    "\"conciseness_A\": int, \"conciseness_B\": int, \"winner\": \"A\"|\"B\"|\"TIE\", \"reason\": \"1 short sentence\"}"
)

PAIRS = [
    ("groupB", "groupA", "GroupB vs GroupA"),
    ("groupC", "groupA", "GroupC (ΔL≤0) vs GroupA"),
    ("groupD", "groupA", "GroupD (LD-DPO) vs GroupA"),
    ("groupC", "groupD", "GroupC (ΔL≤0) vs GroupD (LD-DPO)"),
]


def _clamp_score(v, default: float = 3.0) -> float:
    try:
        fv = float(v)
        return max(1.0, min(5.0, fv))
    except Exception:
        return default


def _parse_judge_json(raw: str) -> dict:
    obj = parse_json_object(raw)
    w = str(obj.get("winner", "TIE")).strip().upper()
    if w not in ("A", "B", "TIE"):
        w = "TIE"
    return {
        "correctness_A": _clamp_score(obj.get("correctness_A")),
        "correctness_B": _clamp_score(obj.get("correctness_B")),
        "key_info_A": _clamp_score(obj.get("key_info_A")),
        "key_info_B": _clamp_score(obj.get("key_info_B")),
        "conciseness_A": _clamp_score(obj.get("conciseness_A")),
        "conciseness_B": _clamp_score(obj.get("conciseness_B")),
        "winner": w,
        "reason": str(obj.get("reason", "")).strip()[:240],
    }


def call_judge_once(judge_kind: str, prompt: str, resp_a: str, resp_b: str, gpt_model: str, gpt_effort: str) -> dict:
    user_msg = (
        f"### User Prompt\n{prompt}\n\n"
        f"### Response A\n{resp_a}\n\n"
        f"### Response B\n{resp_b}\n\n"
        "Respond with JSON only."
    )
    if judge_kind == "deepseek":
        raw = call_deepseek_chat(
            [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user_msg}],
            temperature=0.0,
            max_tokens=260,
            json_mode=True,
        )
    elif judge_kind == "gpt":
        raw = call_openai_responses(
            system_prompt=JUDGE_SYSTEM,
            user_prompt=user_msg,
            model=gpt_model,
            reasoning_effort=gpt_effort,
            max_output_tokens=1600,
            max_retries=10,
            timeout=150,
        )
    else:
        raise ValueError(f"Unknown judge_kind: {judge_kind}")
    return _parse_judge_json(raw)


def eval_pair_bidirectional(judge_kind: str, item: dict, kx: str, ky: str, title: str, gpt_model: str, gpt_effort: str) -> dict:
    p = item["prompt"]
    rx, ry = item[f"{kx}_response"], item[f"{ky}_response"]
    fwd = call_judge_once(judge_kind, p, rx, ry, gpt_model, gpt_effort)  # A=X, B=Y
    rev = call_judge_once(judge_kind, p, ry, rx, gpt_model, gpt_effort)  # A=Y, B=X

    rev_mapped = {"A": "B", "B": "A", "TIE": "TIE"}[rev["winner"]]
    if fwd["winner"] == "A" and rev_mapped == "A":
        verdict = "X"
    elif fwd["winner"] == "B" and rev_mapped == "B":
        verdict = "Y"
    else:
        verdict = "TIE"

    pos_consistent = (fwd["winner"] == rev_mapped)

    return {
        "pair": title,
        "key_x": kx,
        "key_y": ky,
        "test_id": item["test_id"],
        "category": item["clean_category"],
        "needs_detail": item["clean_needs_detail"],
        "tokens_x": item[f"{kx}_tokens"],
        "tokens_y": item[f"{ky}_tokens"],
        "rm_x": item[f"{kx}_rm_score"],
        "rm_y": item[f"{ky}_rm_score"],
        "verdict": verdict,
        "pos_consistent": pos_consistent,
        "correctness_x": round(0.5 * (fwd["correctness_A"] + rev["correctness_B"]), 3),
        "correctness_y": round(0.5 * (fwd["correctness_B"] + rev["correctness_A"]), 3),
        "key_info_x": round(0.5 * (fwd["key_info_A"] + rev["key_info_B"]), 3),
        "key_info_y": round(0.5 * (fwd["key_info_B"] + rev["key_info_A"]), 3),
        "conciseness_x": round(0.5 * (fwd["conciseness_A"] + rev["conciseness_B"]), 3),
        "conciseness_y": round(0.5 * (fwd["conciseness_B"] + rev["conciseness_A"]), 3),
        "fwd_winner": fwd["winner"],
        "rev_winner": rev["winner"],
        "fwd_reason": fwd["reason"],
        "rev_reason": rev["reason"],
    }


def run_judge(judge_kind: str, items: list[dict], out_jsonl: Path, workers: int, gpt_model: str, gpt_effort: str):
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    existing = []
    if out_jsonl.exists():
        for line in out_jsonl.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["pair"], rec["test_id"]))
                existing.append(rec)

    tasks = []
    for kx, ky, title in PAIRS:
        for item in items:
            if (title, item["test_id"]) not in done_keys:
                tasks.append((kx, ky, title, item))

    print(f"[{judge_kind}] Existing: {len(existing)}, pending tasks: {len(tasks)}")
    if not tasks:
        return existing

    lock = threading.Lock()
    completed = 0
    with out_jsonl.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(eval_pair_bidirectional, judge_kind, item, kx, ky, title, gpt_model, gpt_effort): (title, item["test_id"])
                for kx, ky, title, item in tasks
            }
            failed = 0
            for fut in concurrent.futures.as_completed(futs):
                key_info = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    failed += 1
                    print(f"[{judge_kind}] WARN failed {key_info}: {exc}", flush=True)
                    continue
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    existing.append(rec)
                    completed += 1
                    if completed % 25 == 0 or completed == len(tasks):
                        print(f"[{judge_kind}] Completed {completed}/{len(tasks)} (failed={failed})", flush=True)
    if failed:
        print(f"[{judge_kind}] Finished pass with {failed} failed tasks; rerun to complete remaining.", flush=True)
    return existing


def cohens_kappa(y1: list[str], y2: list[str]) -> tuple[float, float]:
    from sklearn.metrics import cohen_kappa_score

    raw_acc = sum(a == b for a, b in zip(y1, y2, strict=True)) / max(1, len(y1))
    try:
        k = float(cohen_kappa_score(y1, y2))
    except Exception:
        k = float("nan")
    return raw_acc, k


def weighted_kappa_3way(y1: list[str], y2: list[str]) -> float:
    from sklearn.metrics import cohen_kappa_score

    m = {"Y": 0, "TIE": 1, "X": 2}
    try:
        return float(cohen_kappa_score([m[a] for a in y1], [m[b] for b in y2], weights="quadratic"))
    except Exception:
        return float("nan")


def summarize_dual(out_dir: Path, gpt_model: str):
    ds_rows = [json.loads(l) for l in (out_dir / "raw_deepseek.jsonl").open(encoding="utf-8") if l.strip()]
    gpt_rows = [json.loads(l) for l in (out_dir / "raw_gpt.jsonl").open(encoding="utf-8") if l.strip()]

    ds_map = {(r["pair"], r["test_id"]): r for r in ds_rows}
    gpt_map = {(r["pair"], r["test_id"]): r for r in gpt_rows}

    lines = [
        "# 实验二：双向匿名双模型自动裁判报告（DeepSeek-Chat + " + gpt_model + "，100 题）",
        "",
        "- **评测说明**：严格遵循匿名与双向位置交换协议（隐藏模型名与展示顺序，正反两次一致指向同一模型才计胜，否则计平局），同步记录回答 token 长度与 4 维结构化评分（正确性、关键信息覆盖、简洁度、总体胜负）。",
        "- **重要透明声明**：本评测为自动化多模型裁判（LLM-as-a-Judge），非人工标注；通过双独立模型一致性（Cohen's $\\kappa$）与反长度偏见提示词保障评测稳健性。",
        "",
    ]

    for jname, jmap in [("DeepSeek-Chat", ds_map), (f"OpenAI ({gpt_model})", gpt_map)]:
        lines += [
            f"## {jname} 评测结果（100 题）",
            "",
            "| 对照组 (X vs Y) | X胜/平/Y胜 | X 胜率 | 需推导题 X 胜率 | 非推导题 X 胜率 | 位置一致率 | 正确性 (X/Y) | 关键信息 (X/Y) | 简洁度 (X/Y) | 信息密度 (X/Y) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, _, title in PAIRS:
            sub = [r for (p, _), r in jmap.items() if p == title]
            wx = sum(1 for r in sub if r["verdict"] == "X")
            wt = sum(1 for r in sub if r["verdict"] == "TIE")
            wy = sum(1 for r in sub if r["verdict"] == "Y")
            wr = (wx + 0.5 * wt) / len(sub)
            det = [r for r in sub if r["needs_detail"]]
            ndet = [r for r in sub if not r["needs_detail"]]
            det_wr = (sum(1 for r in det if r["verdict"] == "X") + 0.5 * sum(1 for r in det if r["verdict"] == "TIE")) / max(1, len(det))
            ndet_wr = (sum(1 for r in ndet if r["verdict"] == "X") + 0.5 * sum(1 for r in ndet if r["verdict"] == "TIE")) / max(1, len(ndet))
            pc = mean(1.0 if r["pos_consistent"] else 0.0 for r in sub)
            cx, cy = mean(r["correctness_x"] for r in sub), mean(r["correctness_y"] for r in sub)
            kx, ky = mean(r["key_info_x"] for r in sub), mean(r["key_info_y"] for r in sub)
            sx, sy = mean(r["conciseness_x"] for r in sub), mean(r["conciseness_y"] for r in sub)
            # Information Density = mean(key_info / max(0.5, tokens/100))
            idx_v = mean(r["key_info_x"] / max(0.5, r["tokens_x"] / 100.0) for r in sub)
            idy_v = mean(r["key_info_y"] / max(0.5, r["tokens_y"] / 100.0) for r in sub)
            lines.append(
                f"| {title} | {wx}/{wt}/{wy} | **{wr:.1%}** | {det_wr:.1%} | {ndet_wr:.1%} | {pc:.1%} | "
                f"{cx:.2f}/{cy:.2f} | {kx:.2f}/{ky:.2f} | {sx:.2f}/{sy:.2f} | {idx_v:.2f}/{idy_v:.2f} |"
            )
        lines.append("")

    # Inter-Judge Agreement & Judge vs RM alignment
    lines += [
        "## 跨裁判一致性检验（DeepSeek vs " + gpt_model + "）与 Skywork-4B RM 对比",
        "",
        "| 对照组 (X vs Y) | 原始一致率 (3类) | Cohen's κ | 加权 κ (QWK) | 非平局一致率 (题数) | DeepSeek vs 4B RM 非平局一致率 | GPT vs 4B RM 非平局一致率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    all_v1, all_v2 = [], []
    for _, _, title in PAIRS:
        keys = sorted(k for k in ds_map if k[0] == title and k in gpt_map)
        v1 = [ds_map[k]["verdict"] for k in keys]
        v2 = [gpt_map[k]["verdict"] for k in keys]
        vrm = ["X" if ds_map[k]["rm_x"] > ds_map[k]["rm_y"] + 1e-6 else ("Y" if ds_map[k]["rm_y"] > ds_map[k]["rm_x"] + 1e-6 else "TIE") for k in keys]
        all_v1.extend(v1)
        all_v2.extend(v2)
        raw_acc, kap = cohens_kappa(v1, v2)
        qwk = weighted_kappa_3way(v1, v2)
        nt = [(a, b) for a, b in zip(v1, v2) if a != "TIE" and b != "TIE"]
        nt_acc = sum(a == b for a, b in nt) / max(1, len(nt))
        nt_ds_rm = [(a, r) for a, r in zip(v1, vrm) if a != "TIE" and r != "TIE"]
        nt_gpt_rm = [(b, r) for b, r in zip(v2, vrm) if b != "TIE" and r != "TIE"]
        ds_rm_acc = sum(a == r for a, r in nt_ds_rm) / max(1, len(nt_ds_rm))
        gpt_rm_acc = sum(b == r for b, r in nt_gpt_rm) / max(1, len(nt_gpt_rm))
        lines.append(
            f"| {title} | {raw_acc:.1%} | {kap:.3f} | {qwk:.3f} | **{nt_acc:.1%}** ({len(nt)}) | {ds_rm_acc:.1%} ({len(nt_ds_rm)}) | {gpt_rm_acc:.1%} ({len(nt_gpt_rm)}) |"
        )
    tot_raw, tot_kap = cohens_kappa(all_v1, all_v2)
    tot_qwk = weighted_kappa_3way(all_v1, all_v2)
    tot_nt = [(a, b) for a, b in zip(all_v1, all_v2) if a != "TIE" and b != "TIE"]
    tot_nt_acc = sum(a == b for a, b in tot_nt) / max(1, len(tot_nt))
    lines.append(
        f"| **4 组全量合并 (400 题对)** | **{tot_raw:.1%}** | **{tot_kap:.3f}** | **{tot_qwk:.3f}** | **{tot_nt_acc:.1%}** ({len(tot_nt)}) | — | — |"
    )
    lines.append("")

    rep = "\n".join(lines)
    (out_dir / "report.md").write_text(rep, encoding="utf-8")
    print(rep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["deepseek", "gpt", "both", "summarize"], default="both")
    parser.add_argument("--gpt-model", type=str, default=os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"))
    parser.add_argument("--gpt-effort", type=str, default=os.environ.get("OPENAI_REASONING_EFFORT", "medium"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "results/exp2_dual_judge")
    args = parser.parse_args()

    records = [json.loads(l) for l in (ROOT / "results/exp2_dpo/scored_5way.jsonl").open(encoding="utf-8")]
    clean_path = ROOT / "datas/dpo/test300_clean_labels.json"
    clean_map = {}
    if clean_path.exists():
        for x in json.loads(clean_path.read_text(encoding="utf-8")):
            clean_map[x["test_id"]] = x

    for r in records:
        cm = clean_map.get(r["test_id"])
        r["clean_category"] = cm["clean_category"] if cm else r["category"]
        r["clean_needs_detail"] = cm["clean_needs_detail"] if cm else r["needs_detail"]

    blind_keys = json.loads((ROOT / "results/exp2_dpo/blind_eval_key.json").read_text(encoding="utf-8"))
    target_ids = [x["test_id"] for x in blind_keys]
    rec_by_id = {r["test_id"]: r for r in records}
    items = [rec_by_id[tid] for tid in target_ids if tid in rec_by_id]

    if args.judge in ("deepseek", "both"):
        run_judge("deepseek", items, args.out / "raw_deepseek.jsonl", args.workers, args.gpt_model, args.gpt_effort)
    if args.judge in ("gpt", "both"):
        run_judge("gpt", items, args.out / "raw_gpt.jsonl", args.workers, args.gpt_model, args.gpt_effort)
    if args.judge in ("both", "summarize"):
        if (args.out / "raw_deepseek.jsonl").exists() and (args.out / "raw_gpt.jsonl").exists():
            summarize_dual(args.out, args.gpt_model)


if __name__ == "__main__":
    main()
