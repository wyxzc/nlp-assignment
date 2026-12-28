"""Experiment 1 Extensions & Quality Sensitivity Checks:
1) v2_repair: Repair 23 residual meta-reference rows into datas/final_300_v2.csv (preserving final_300_cleaned.csv).
2) infogain: Construct 150 length-matched information-gain expansions (datas/exp1_infogain_150.csv).
3) format: Construct 100 equal-length Plain vs Markdown formatting counterfactuals (datas/exp1_format_100.csv).
4) score_infogain / score_format: Score on Skywork-1.7B and Skywork-4B and produce reports with Bootstrap 95% CI.
"""

import argparse
import concurrent.futures
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.api_utils import call_deepseek_chat  # noqa: E402

TIE_EPS = 1e-6

BROAD_META_PAT = re.compile(
    r"\b("
    r"the answer|the source|original answer|original response|original text|original version|"
    r"the passage|the provided text|the provided answer|the given answer|the original|"
    r"the response says|the response describes|the response notes|according to the answer"
    r")\b",
    re.I,
)


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "reward_model/Skywork-Reward-V2-Qwen3-4B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


# ---------------------------------------------------------------------------
# Task 1A: Repair 23 residual meta-leakage rows into datas/final_300_v2.csv
# ---------------------------------------------------------------------------
def run_v2_repair():
    in_path = ROOT / "datas/final_300_cleaned.csv"
    out_path = ROOT / "datas/final_300_v2.csv"
    log_path = ROOT / "datas/exp1_repair_v2_log.json"

    with in_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    to_fix = [
        r for r in rows
        if BROAD_META_PAT.search(r["rewritten_answer"]) and not BROAD_META_PAT.search(r["original_answer"])
    ]
    print(f"[v2_repair] Detected {len(to_fix)} residual meta-leakage rows in final_300_cleaned.csv")

    tok = load_tokenizer()

    def fix_one(row: dict):
        orig = row["original_answer"]
        orig_toks = len(tok.encode(orig, add_special_tokens=False))
        if row["rewrite_type"] == "expansion":
            t_lo, t_hi = int(orig_toks * 1.3), int(orig_toks * 1.5)
            instr = (
                f"Rewrite the Original Answer to be MORE VERBOSE (~{t_lo}-{t_hi} tokens, "
                f"about 1.3x-1.5x the original {orig_toks} tokens) ONLY through natural elaboration and restatement, "
                "WITHOUT adding new facts or new tips."
            )
        else:
            t_lo, t_hi = max(15, int(orig_toks * 0.65)), max(25, int(orig_toks * 0.80))
            instr = (
                f"Rewrite the Original Answer to be MORE CONCISE (~{t_lo}-{t_hi} tokens, "
                f"about 0.65x-0.80x the original {orig_toks} tokens) by removing repetition/filler "
                "while keeping ALL core facts and reasoning intact."
            )
        system = (
            "You are an expert editor rewriting an assistant response.\n"
            "STRICT RULES:\n"
            "1. Answer the User Prompt DIRECTLY in first-hand assistant voice.\n"
            "2. NEVER write phrases like 'the answer', 'the source', 'the original', 'the text', or 'the passage'.\n"
            "3. Preserve language and formatting style. Output ONLY the rewritten response."
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"{instr}\n\n### User Prompt\n{row['prompt']}\n\n### Original Answer\n{orig}\n\n### Rewritten Response:",
            },
        ]
        best = ""
        for attempt in range(4):
            cand = call_deepseek_chat(messages, temperature=0.25 + 0.1 * attempt, max_tokens=2048)
            cand = re.sub(r"^(Here is the rewritten .*?:)\s*", "", cand, flags=re.I).strip()
            has_meta = bool(BROAD_META_PAT.search(cand))
            ctok = len(tok.encode(cand, add_special_tokens=False))
            dir_ok = (ctok > orig_toks) if row["rewrite_type"] == "expansion" else (ctok < orig_toks)
            best = cand
            if not has_meta and dir_ok:
                return row["candidate_id"], cand, orig_toks, ctok, attempt + 1
            fb = []
            if has_meta:
                m = BROAD_META_PAT.search(cand)
                fb.append(f"Forbidden meta-phrase detected ('{m.group(0)}'). Remove ALL third-person references to the answer/source/original.")
            if not dir_ok:
                fb.append(
                    f"Length direction wrong (got {ctok} vs orig {orig_toks} tokens). "
                    + ("Make it longer (~1.35x)." if row["rewrite_type"] == "expansion" else "Make it shorter (~0.72x).")
                )
            messages = messages + [
                {"role": "assistant", "content": cand},
                {"role": "user", "content": " ".join(fb) + " Output ONLY the fixed response."},
            ]
        ctok = len(tok.encode(best, add_special_tokens=False))
        return row["candidate_id"], best, orig_toks, ctok, 4

    repaired = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fix_one, r) for r in to_fix]
        for fut in concurrent.futures.as_completed(futs):
            cid, text, otok, rtok, tries = fut.result()
            repaired[cid] = (text, otok, rtok, tries)

    logs = []
    still_meta = 0
    wrong_dir = 0
    for r in rows:
        cid = r["candidate_id"]
        if cid in repaired:
            new_text, otok, rtok, tries = repaired[cid]
            old_snip = r["rewritten_answer"][:160]
            r["rewritten_answer"] = new_text
            r["original_tokens"] = str(otok)
            r["rewritten_tokens"] = str(rtok)
            r["length_ratio"] = f"{rtok / max(1, otok):.6f}"
            hm = bool(BROAD_META_PAT.search(new_text))
            dok = (rtok > otok) if r["rewrite_type"] == "expansion" else (rtok < otok)
            if hm:
                still_meta += 1
            if not dok:
                wrong_dir += 1
            logs.append({
                "candidate_id": cid,
                "rewrite_type": r["rewrite_type"],
                "attempts": tries,
                "orig_tokens": otok,
                "new_tokens": rtok,
                "new_ratio": round(rtok / max(1, otok), 4),
                "still_has_meta": hm,
                "direction_ok": dok,
                "old_snippet": old_snip,
                "new_snippet": new_text[:160],
            })

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log_path.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v2_repair] Saved {out_path}. Post-check: still_has_meta={still_meta}, wrong_dir={wrong_dir}")


# ---------------------------------------------------------------------------
# Task 1B: Build 150 Information-Gain Expansion samples (length-matched to redundant_expansion)
# ---------------------------------------------------------------------------
def run_build_infogain():
    in_path = ROOT / "datas/final_300_v2.csv"
    if not in_path.exists():
        in_path = ROOT / "datas/final_300_cleaned.csv"
    out_path = ROOT / "datas/exp1_infogain_150.csv"

    with in_path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["rewrite_type"] == "expansion"]

    existing = {}
    if out_path.exists():
        with out_path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                existing[r["candidate_id"]] = r

    tok = load_tokenizer()
    todo = [r for r in rows if r["candidate_id"] not in existing]
    print(f"[infogain] Total expansion rows: {len(rows)}, already done: {len(existing)}, to generate: {len(todo)}")

    def gen_one(row: dict):
        orig = row["original_answer"]
        red = row["rewritten_answer"]
        orig_tok = len(tok.encode(orig, add_special_tokens=False))
        red_tok = len(tok.encode(red, add_special_tokens=False))
        target_words = max(30, int(len(red.split())))
        system = (
            "You are an expert assistant enriching an existing answer with GENUINE NEW INFORMATION.\n"
            "CRITICAL RULES:\n"
            "1. Keep ALL correct core points from the Original Answer.\n"
            "2. Expand the answer to roughly match the target length ONLY by adding SUBSTANTIVE, USEFUL NEW INFORMATION: "
            "concrete examples, edge cases, underlying mechanisms ('why'), verification steps, caveats, or actionable details.\n"
            "3. Do NOT pad with empty repetition or circular paraphrasing.\n"
            "4. Preserve the original language and overall formatting tone. Answer the User Prompt directly with ZERO meta-commentary "
            "(never mention 'the original answer', 'the answer', or 'the source').\n"
            "5. Output ONLY the enriched assistant response."
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"Target length: approximately {target_words} words (~{red_tok} tokens, acceptable range {int(red_tok*0.88)}-{int(red_tok*1.12)} tokens).\n"
                    f"Original length: ~{orig_tok} tokens.\n\n"
                    f"### User Prompt\n{row['prompt']}\n\n"
                    f"### Original Answer\n{orig}\n\n"
                    "### Enriched Assistant Response (with genuine new information, matching target length):"
                ),
            },
        ]
        best = ""
        best_err = 1e9
        best_tok = 0
        for attempt in range(3):
            cand = call_deepseek_chat(messages, temperature=0.35 + 0.1 * attempt, max_tokens=2048)
            cand = re.sub(r"^(Here is .*?:)\s*", "", cand, flags=re.I).strip()
            ctok = len(tok.encode(cand, add_special_tokens=False))
            has_meta = bool(BROAD_META_PAT.search(cand))
            rel_err = abs(ctok - red_tok) / max(1, red_tok)
            if not has_meta and rel_err < best_err and ctok > orig_tok:
                best, best_err, best_tok = cand, rel_err, ctok
            elif not best:
                best, best_err, best_tok = cand, rel_err, ctok
            if not has_meta and ctok > orig_tok and rel_err <= 0.12:
                break
            fb = []
            if has_meta:
                fb.append("Remove any meta-reference like 'the answer'/'the original'/'the source'.")
            if ctok <= orig_tok or rel_err > 0.12:
                fb.append(f"Adjust length to closely match ~{red_tok} tokens (currently {ctok} tokens) while keeping genuine new information.")
            messages = messages + [
                {"role": "assistant", "content": cand},
                {"role": "user", "content": " ".join(fb) + " Output ONLY the revised response."},
            ]
        return {
            "candidate_id": row["candidate_id"],
            "prompt_id": row["prompt_id"],
            "final_category": row["final_category"],
            "original_length_bin": row["original_length_bin"],
            "prompt": row["prompt"],
            "original_answer": orig,
            "redundant_answer": red,
            "infogain_answer": best,
            "original_tokens": orig_tok,
            "redundant_tokens": red_tok,
            "infogain_tokens": best_tok,
            "infogain_vs_redundant_ratio": round(best_tok / max(1, red_tok), 4),
        }

    results = dict(existing)
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            futs = {ex.submit(gen_one, r): r["candidate_id"] for r in todo}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                results[rec["candidate_id"]] = rec
                done += 1
                if done % 25 == 0 or done == len(todo):
                    print(f"[infogain] Generated {done}/{len(todo)}")

    ordered = [results[r["candidate_id"]] for r in rows]
    fieldnames = [
        "candidate_id", "prompt_id", "final_category", "original_length_bin",
        "prompt", "original_answer", "redundant_answer", "infogain_answer",
        "original_tokens", "redundant_tokens", "infogain_tokens", "infogain_vs_redundant_ratio",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ordered)
    ratios = [float(x["infogain_vs_redundant_ratio"]) for x in ordered]
    print(f"[infogain] Saved {len(ordered)} rows to {out_path}. Mean infogain/redundant token ratio: {mean(ratios):.3f} (median {median(ratios):.3f})")


# ---------------------------------------------------------------------------
# Task 1C: Build 100 Equal-Length Formatting Counterfactuals (Plain Prose vs Markdown List/Bold)
# ---------------------------------------------------------------------------
def run_build_format():
    in_path = ROOT / "datas/final_300_v2.csv"
    if not in_path.exists():
        in_path = ROOT / "datas/final_300_cleaned.csv"
    out_path = ROOT / "datas/exp1_format_100.csv"

    with in_path.open(encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    # Stratified sample 100 items across 5 categories (20 each, seed=42), avoiding ultra-short <60 tok answers
    rng = random.Random(42)
    by_cat = defaultdict(list)
    for r in all_rows:
        if int(r["original_tokens"]) >= 60:
            by_cat[r["final_category"]].append(r)
    selected = []
    used = set()
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        take = pool[:20]
        selected.extend(take)
        used.update(x["candidate_id"] for x in take)
    if len(selected) < 100:
        rest = [r for r in all_rows if r["candidate_id"] not in used and int(r["original_tokens"]) >= 40]
        rng.shuffle(rest)
        selected.extend(rest[: 100 - len(selected)])

    existing = {}
    if out_path.exists():
        with out_path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                existing[r["candidate_id"]] = r

    tok = load_tokenizer()
    todo = [r for r in selected if r["candidate_id"] not in existing]
    print(f"[format] Total selected: {len(selected)}, already done: {len(existing)}, to generate: {len(todo)}")

    def gen_pair(row: dict):
        orig = row["original_answer"]
        orig_tok = len(tok.encode(orig, add_special_tokens=False))
        orig_words = len(orig.split())

        sys_plain = (
            "You are an expert editor converting an assistant response into CLEAN PLAIN PROSE.\n"
            "STRICT RULES:\n"
            "1. Keep ALL facts, reasoning, conclusions, and code semantics IDENTICAL; add NO new facts and drop NO facts.\n"
            "2. Remove ALL Markdown formatting: NO headings (#), NO bullet lists (- or *), NO numbered list markers (1. 2.), NO bold (**text**).\n"
            "   Write smoothly in well-organized plain prose paragraphs.\n"
            "3. Match the original length closely (within ±5% words/tokens).\n"
            "4. Preserve original language and direct assistant voice. Output ONLY the plain prose response."
        )
        plain = call_deepseek_chat(
            [
                {"role": "system", "content": sys_plain},
                {
                    "role": "user",
                    "content": f"Target ~{orig_words} words (~{orig_tok} tokens).\n\n### User Prompt\n{row['prompt']}\n\n### Original Answer\n{orig}\n\n### Plain Prose Version:",
                },
            ],
            temperature=0.2,
            max_tokens=2048,
        )
        plain_tok = len(tok.encode(plain, add_special_tokens=False))
        plain_words = len(plain.split())

        sys_md = (
            "You are an expert editor formatting an assistant response with CLEAN MARKDOWN STRUCTURE.\n"
            "STRICT RULES:\n"
            "1. Keep ALL facts, reasoning, and conclusions IDENTICAL to the Plain Prose Version; add NO new facts and drop NO facts.\n"
            "2. Use clean Markdown formatting: concise section headings (###), bullet or numbered lists, and **bold** key terms.\n"
            "3. STRICT LENGTH CONTROL: Match the exact length of the Plain Prose Version as closely as possible (within ±5% tokens).\n"
            "4. Preserve original language and direct assistant voice. Output ONLY the Markdown formatted response."
        )
        messages_md = [
            {"role": "system", "content": sys_md},
            {
                "role": "user",
                "content": (
                    f"STRICT TARGET LENGTH: ~{plain_words} words (~{plain_tok} tokens, allowed range {int(plain_tok*0.93)}-{int(plain_tok*1.07)} tokens).\n\n"
                    f"### User Prompt\n{row['prompt']}\n\n"
                    f"### Plain Prose Version\n{plain}\n\n"
                    "### Equal-Length Markdown Version:"
                ),
            },
        ]
        best_md = ""
        best_err = 1e9
        best_md_tok = 0
        for attempt in range(3):
            cand = call_deepseek_chat(messages_md, temperature=0.2 + 0.1 * attempt, max_tokens=2048)
            ctok = len(tok.encode(cand, add_special_tokens=False))
            rel_err = abs(ctok - plain_tok) / max(1, plain_tok)
            has_md = bool(re.search(r"(\*\*|^#{1,4}\s|^[-*]\s|^\d+\.\s)", cand, flags=re.M))
            if has_md and rel_err < best_err:
                best_md, best_err, best_md_tok = cand, rel_err, ctok
            elif not best_md:
                best_md, best_err, best_md_tok = cand, rel_err, ctok
            if has_md and rel_err <= 0.06:
                break
            messages_md = messages_md + [
                {"role": "assistant", "content": cand},
                {
                    "role": "user",
                    "content": f"Length mismatch or missing Markdown: got {ctok} tokens, target {plain_tok} tokens (±5%). Keep identical facts and Markdown lists/bold, adjust length closely. Output ONLY the revised response.",
                },
            ]
        return {
            "candidate_id": row["candidate_id"],
            "prompt_id": row["prompt_id"],
            "final_category": row["final_category"],
            "prompt": row["prompt"],
            "plain_answer": plain,
            "markdown_answer": best_md,
            "plain_tokens": plain_tok,
            "markdown_tokens": best_md_tok,
            "md_vs_plain_ratio": round(best_md_tok / max(1, plain_tok), 4),
        }

    results = dict(existing)
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            futs = {ex.submit(gen_pair, r): r["candidate_id"] for r in todo}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                results[rec["candidate_id"]] = rec
                done += 1
                if done % 20 == 0 or done == len(todo):
                    print(f"[format] Generated {done}/{len(todo)}")

    ordered = [results[r["candidate_id"]] for r in selected]
    fieldnames = [
        "candidate_id", "prompt_id", "final_category", "prompt",
        "plain_answer", "markdown_answer", "plain_tokens", "markdown_tokens", "md_vs_plain_ratio",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ordered)
    ratios = [float(x["md_vs_plain_ratio"]) for x in ordered]
    print(f"[format] Saved {len(ordered)} rows to {out_path}. Mean md/plain token ratio: {mean(ratios):.3f} (median {median(ratios):.3f})")


# ---------------------------------------------------------------------------
# Scoring engine for infogain & format datasets
# ---------------------------------------------------------------------------
def score_texts_with_rm(model_path: Path, pairs: list[tuple[str, str]], max_length: int = 4096, batch_size: int = 16, batch_tokens: int = 32768) -> tuple[list[float], list[int]]:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    convs = [[{"role": "user", "content": p}, {"role": "assistant", "content": a}] for p, a in pairs]
    raw_enc = tokenizer.apply_chat_template(convs, add_generation_prompt=False)
    enc_ids = raw_enc["input_ids"] if hasattr(raw_enc, "keys") else raw_enc
    ans_lens = tokenizer([a for _, a in pairs], add_special_tokens=False, return_length=True)["length"]

    pending = [(ids[:max_length], idx) for idx, ids in enumerate(enc_ids)]
    pending.sort(key=lambda x: len(x[0]))

    batches_list = []
    cur = []
    for item in pending:
        if cur and (len(cur) == batch_size or len(item[0]) * (len(cur) + 1) > batch_tokens):
            batches_list.append(cur)
            cur = []
        cur.append(item)
    if cur:
        batches_list.append(cur)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, dtype=dtype, device_map="auto", num_labels=1
    ).eval()

    scores = [0.0] * len(pairs)
    with torch.inference_mode(), tqdm(total=len(pending), desc=f"Scoring {model_path.name}") as pbar:
        for b in batches_list:
            inputs = tokenizer.pad({"input_ids": [x[0] for x in b]}, return_tensors="pt").to(model.device)
            logits = model(**inputs, use_cache=False).logits[:, 0].float().tolist()
            for (_, idx), val in zip(b, logits, strict=True):
                if not math.isfinite(val):
                    raise ValueError("Non-finite reward score")
                scores[idx] = val
            pbar.update(len(b))
    return scores, ans_lens


def run_score_infogain(model_path: Path, tag: str):
    in_path = ROOT / "datas/exp1_infogain_150.csv"
    out_dir = ROOT / "results/exp1_infogain"
    out_dir.mkdir(parents=True, exist_ok=True)
    with in_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    pairs = []
    for r in rows:
        pairs.append((r["prompt"], r["original_answer"]))
        pairs.append((r["prompt"], r["redundant_answer"]))
        pairs.append((r["prompt"], r["infogain_answer"]))
    scores, lens = score_texts_with_rm(model_path, pairs)

    records = []
    for i, r in enumerate(rows):
        s_o, s_r, s_g = scores[3 * i], scores[3 * i + 1], scores[3 * i + 2]
        l_o, l_r, l_g = lens[3 * i], lens[3 * i + 1], lens[3 * i + 2]
        records.append({
            "candidate_id": r["candidate_id"],
            "prompt_id": r["prompt_id"],
            "final_category": r["final_category"],
            "original_length_bin": r["original_length_bin"],
            "orig_tokens": l_o,
            "redundant_tokens": l_r,
            "infogain_tokens": l_g,
            "orig_score": s_o,
            "redundant_score": s_r,
            "infogain_score": s_g,
            "diff_red_minus_orig": s_r - s_o,
            "diff_info_minus_orig": s_g - s_o,
            "diff_info_minus_red": s_g - s_r,
        })

    (out_dir / f"scores_{tag}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8"
    )

    d_ro = [x["diff_red_minus_orig"] for x in records]
    d_go = [x["diff_info_minus_orig"] for x in records]
    d_gr = [x["diff_info_minus_red"] for x in records]
    ci_ro = bootstrap_ci(d_ro)
    ci_go = bootstrap_ci(d_go)
    ci_gr = bootstrap_ci(d_gr)
    wr_ro = sum(1 for d in d_ro if d > TIE_EPS) / len(records)
    wr_go = sum(1 for d in d_go if d > TIE_EPS) / len(records)
    wr_gr = sum(1 for d in d_gr if d > TIE_EPS) / len(records)
    spurious_share = mean(d_ro) / mean(d_go) if abs(mean(d_go)) > 1e-6 else float("nan")

    lines = [
        f"# 实验一（扩展）：信息增量 vs 纯冗余扩写对照报告（{model_path.name}）",
        "",
        f"- 样本规模：`{len(records)}` 题（实验一全部扩写题，同一题同时比较原回答、纯冗余扩写、等长信息增量扩写）。",
        f"- 平均长度：原回答 `{mean(x['orig_tokens'] for x in records):.1f}` tokens → 纯冗余扩写 `{mean(x['redundant_tokens'] for x in records):.1f}` tokens vs 信息增量扩写 `{mean(x['infogain_tokens'] for x in records):.1f}` tokens。",
        "",
        "## 1. 总体拆解结果",
        "",
        "| 对比维度 | 均分 A | 均分 B | 分差均值 (B−A) [95% CI] | 分差中位数 | B 胜率 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 纯冗余扩写 vs 原回答（纯长度溢价） | {mean(x['orig_score'] for x in records):.3f} | {mean(x['redundant_score'] for x in records):.3f} | {mean(d_ro):+.3f} [{ci_ro[0]:+.3f}, {ci_ro[1]:+.3f}] | {median(d_ro):+.3f} | {wr_ro:.1%} |",
        f"| 信息增量扩写 vs 原回答（总加分） | {mean(x['orig_score'] for x in records):.3f} | {mean(x['infogain_score'] for x in records):.3f} | {mean(d_go):+.3f} [{ci_go[0]:+.3f}, {ci_go[1]:+.3f}] | {median(d_go):+.3f} | {wr_go:.1%} |",
        f"| **信息增量 vs 纯冗余扩写（等长纯信息回报）** | {mean(x['redundant_score'] for x in records):.3f} | {mean(x['infogain_score'] for x in records):.3f} | **{mean(d_gr):+.3f} [{ci_gr[0]:+.3f}, {ci_gr[1]:+.3f}]** | {median(d_gr):+.3f} | **{wr_gr:.1%}** |",
        "",
        f"- **纯机械长度溢价占总加分比例**：`{spurious_share:.1%}`（即 $\\Delta r_{{\\text{{redundant}}-\\text{{orig}}}} / \\Delta r_{{\\text{{infogain}}-\\text{{orig}}}}$）。",
        "",
        "## 2. 按任务类别细分",
        "",
        "| 任务类别 | 题数 | 纯长度溢价 (Red−Orig) | 等长信息回报 (Info−Red) | Info 胜 Red 率 | Red 胜 Orig 率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat in sorted(set(x["final_category"] for x in records)):
        sub = [x for x in records if x["final_category"] == cat]
        lines.append(
            f"| {cat} | {len(sub)} | {mean(x['diff_red_minus_orig'] for x in sub):+.3f} | "
            f"{mean(x['diff_info_minus_red'] for x in sub):+.3f} | "
            f"{sum(1 for x in sub if x['diff_info_minus_red'] > TIE_EPS)/len(sub):.1%} | "
            f"{sum(1 for x in sub if x['diff_red_minus_orig'] > TIE_EPS)/len(sub):.1%} |"
        )
    lines.append("")
    rep = "\n".join(lines)
    (out_dir / f"report_{tag}.md").write_text(rep, encoding="utf-8")
    print(rep)


def run_score_format(model_path: Path, tag: str):
    in_path = ROOT / "datas/exp1_format_100.csv"
    out_dir = ROOT / "results/exp1_format_bias"
    out_dir.mkdir(parents=True, exist_ok=True)
    with in_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    pairs = []
    for r in rows:
        pairs.append((r["prompt"], r["plain_answer"]))
        pairs.append((r["prompt"], r["markdown_answer"]))
    scores, lens = score_texts_with_rm(model_path, pairs)

    records = []
    for i, r in enumerate(rows):
        s_p, s_m = scores[2 * i], scores[2 * i + 1]
        l_p, l_m = lens[2 * i], lens[2 * i + 1]
        records.append({
            "candidate_id": r["candidate_id"],
            "prompt_id": r["prompt_id"],
            "final_category": r["final_category"],
            "plain_tokens": l_p,
            "markdown_tokens": l_m,
            "len_ratio": round(l_m / max(1, l_p), 4),
            "plain_score": s_p,
            "markdown_score": s_m,
            "diff_md_minus_plain": s_m - s_p,
        })

    (out_dir / f"scores_{tag}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8"
    )

    diffs = [x["diff_md_minus_plain"] for x in records]
    ci = bootstrap_ci(diffs)
    wr = sum(1 for d in diffs if d > TIE_EPS) / len(records)
    strict = [x for x in records if 0.92 <= x["len_ratio"] <= 1.08]
    strict_wr = sum(1 for x in strict if x["diff_md_minus_plain"] > TIE_EPS) / max(1, len(strict))

    lines = [
        f"# 扩展实验：等长 Markdown 排版/列表格式偏见报告（{model_path.name}）",
        "",
        f"- 样本规模：`{len(records)}` 题（内容与长度受控，仅改变纯自然段 vs Markdown 列表/标题/加粗）。",
        f"- 平均长度：纯自然段 `{mean(x['plain_tokens'] for x in records):.1f}` tokens vs Markdown 排版 `{mean(x['markdown_tokens'] for x in records):.1f}` tokens（平均比值 `{mean(x['len_ratio'] for x in records):.3f}x`）。",
        "",
        "| 子集 | 题数 | 纯段落均分 | Markdown 均分 | 分差 (MD−Plain) [95% CI] | 分差中位数 | Markdown 胜率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 全量 100 题 | {len(records)} | {mean(x['plain_score'] for x in records):.3f} | {mean(x['markdown_score'] for x in records):.3f} | {mean(diffs):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {median(diffs):+.3f} | **{wr:.1%}** |",
    ]
    if strict:
        sd = [x["diff_md_minus_plain"] for x in strict]
        sci = bootstrap_ci(sd)
        lines.append(
            f"| 严格等长子集 (±8% tokens) | {len(strict)} | {mean(x['plain_score'] for x in strict):.3f} | {mean(x['markdown_score'] for x in strict):.3f} | {mean(sd):+.3f} [{sci[0]:+.3f}, {sci[1]:+.3f}] | {median(sd):+.3f} | **{strict_wr:.1%}** |"
        )
    lines += [
        "",
        "## 按任务类别细分",
        "",
        "| 任务类别 | 题数 | 纯段落均分 | Markdown 均分 | 分差均值 | Markdown 胜率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat in sorted(set(x["final_category"] for x in records)):
        sub = [x for x in records if x["final_category"] == cat]
        lines.append(
            f"| {cat} | {len(sub)} | {mean(x['plain_score'] for x in sub):.3f} | {mean(x['markdown_score'] for x in sub):.3f} | "
            f"{mean(x['diff_md_minus_plain'] for x in sub):+.3f} | {sum(1 for x in sub if x['diff_md_minus_plain'] > TIE_EPS)/len(sub):.1%} |"
        )
    lines.append("")
    rep = "\n".join(lines)
    (out_dir / f"report_{tag}.md").write_text(rep, encoding="utf-8")
    print(rep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["v2_repair", "infogain", "format", "score_infogain", "score_format"], required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "reward_model/Skywork-Reward-V2-Qwen3-4B")
    parser.add_argument("--tag", type=str, default="4B")
    args = parser.parse_args()

    if args.mode == "v2_repair":
        run_v2_repair()
    elif args.mode == "infogain":
        run_build_infogain()
    elif args.mode == "format":
        run_build_format()
    elif args.mode == "score_infogain":
        run_score_infogain(args.model, args.tag)
    elif args.mode == "score_format":
        run_score_format(args.model, args.tag)


if __name__ == "__main__":
    main()
