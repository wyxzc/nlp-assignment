"""Construct leak-free Group A (random negative) and Group B (length-matched negative) DPO datasets."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent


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


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_pairs(pairs: list[dict]) -> dict:
    c_lens = [p["chosen_tokens"] for p in pairs]
    r_lens = [p["rejected_tokens"] for p in pairs]
    deltas = [c - r for c, r in zip(c_lens, r_lens, strict=True)]
    abs_deltas = [abs(d) for d in deltas]
    score_gaps = [p["chosen_score"] - p["rejected_score"] for p in pairs]
    return {
        "n": len(pairs),
        "chosen_len_mean": mean(c_lens),
        "rejected_len_mean": mean(r_lens),
        "delta_mean": mean(deltas),
        "delta_median": median(deltas),
        "abs_delta_mean": mean(abs_deltas),
        "abs_delta_median": median(abs_deltas),
        "chosen_longer_rate": sum(1 for d in deltas if d > 0) / len(deltas),
        "score_gap_mean": mean(score_gaps),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uf-raw", type=Path, default=ROOT / "datas/ultrafeedback/UltraFeedback")
    parser.add_argument("--uf-bin", type=Path, default=ROOT / "datas/ultrafeedback/ultrafeedback_binarized")
    parser.add_argument("--exp1-csv", type=Path, default=ROOT / "datas/final_300_v2.csv")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="/mnt/Datasets/Opensource_pretrained_models/Qwen2.5-3B-Instruct",
    )
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "datas/dpo")
    args = parser.parse_args()

    from datasets import load_from_disk
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # 1. Load sealed test_prefs and exp1 300 prompts for leak exclusion
    ds_bin = load_from_disk(str(args.uf_bin))
    test_prefs_ds = ds_bin["test_prefs"]
    sealed_test_rows = []
    sealed_test_norms = set()
    for idx, row in enumerate(test_prefs_ds):
        prompt = row["prompt"]
        nprompt = norm_text(prompt)
        sealed_test_norms.add(nprompt)
        sealed_test_rows.append({
            "test_id": idx,
            "prompt_id": str(row.get("prompt_id", idx)),
            "prompt": prompt,
            "chosen": extract_assistant_text(row["chosen"]),
            "rejected": extract_assistant_text(row["rejected"]),
        })

    exp1_norms = set()
    with args.exp1_csv.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            exp1_norms.add(norm_text(row["prompt"]))

    # 2. Load raw UltraFeedback and filter
    ds_raw = load_from_disk(str(args.uf_raw))
    raw_split = ds_raw["train"] if "train" in ds_raw else next(iter(ds_raw.values()))

    total_raw = len(raw_split)
    excluded_test = 0
    excluded_exp1 = 0
    excluded_dup = 0
    excluded_no_tie_neg = 0

    seen_norms = set()
    eligible_items = []

    for idx, row in enumerate(raw_split):
        prompt = (row.get("instruction") or "").strip()
        if not prompt:
            continue
        nprompt = norm_text(prompt)
        if nprompt in sealed_test_norms:
            excluded_test += 1
            continue
        if nprompt in exp1_norms:
            excluded_exp1 += 1
            continue
        if nprompt in seen_norms:
            excluded_dup += 1
            continue
        seen_norms.add(nprompt)

        completions = row.get("completions") or []
        valid_c = []
        for c in completions:
            resp = (c.get("response") or "").strip()
            score = c.get("overall_score")
            if not resp or score is None:
                continue
            try:
                fscore = float(score)
            except (TypeError, ValueError):
                continue
            valid_c.append({"response": resp, "score": fscore, "model": c.get("model", "")})

        if len(valid_c) < 3:
            excluded_no_tie_neg += 1
            continue

        # Chosen = highest overall_score (first on tie)
        best_score = max(c["score"] for c in valid_c)
        chosen = next(c for c in valid_c if c["score"] == best_score)

        # Find tied negatives strictly lower than chosen with distinct responses
        neg_by_score = defaultdict(list)
        seen_neg_texts = set()
        for c in valid_c:
            if c["score"] < best_score:
                nt = norm_text(c["response"])
                if nt != norm_text(chosen["response"]) and nt not in seen_neg_texts:
                    seen_neg_texts.add(nt)
                    neg_by_score[c["score"]].append(c)

        tied_groups = [(sc, grp) for sc, grp in neg_by_score.items() if len(grp) >= 2]
        if not tied_groups:
            excluded_no_tie_neg += 1
            continue

        # Prefer group with most tied negatives, then higher score
        tied_groups.sort(key=lambda x: (len(x[1]), x[0]), reverse=True)
        neg_score, neg_pool = tied_groups[0]

        eligible_items.append({
            "raw_idx": idx,
            "source": row.get("source", ""),
            "prompt": prompt,
            "norm_prompt": nprompt,
            "chosen": chosen["response"],
            "chosen_score": chosen["score"],
            "neg_score": neg_score,
            "neg_pool": [c["response"] for c in neg_pool],
        })

    # 3. Deterministic split: 10% val, rest train pool; sample train_size from train pool
    rng = random.Random(args.seed)
    rng.shuffle(eligible_items)
    val_count = int(len(eligible_items) * args.val_ratio)
    val_items = eligible_items[:val_count]
    train_pool = eligible_items[val_count:]
    train_items = train_pool[: args.train_size]

    # Also cap val to 300 for fast DPO evaluation while keeping full manifest
    val_eval_items = val_items[:300]

    # 4. Build Group A (random negative) and Group B (length-matched negative)
    def build_ab(items: list[dict], seed_offset: int):
        rng_a = random.Random(args.seed + seed_offset)
        group_a = []
        group_b = []
        replaced = 0

        # Batch tokenize all texts for speed
        all_texts = []
        for it in items:
            all_texts.append(it["chosen"])
            all_texts.extend(it["neg_pool"])
        lengths = tokenizer(all_texts, add_special_tokens=False, return_length=True)["length"]

        ptr = 0
        for it in items:
            c_len = lengths[ptr]
            ptr += 1
            n_lens = lengths[ptr : ptr + len(it["neg_pool"])]
            ptr += len(it["neg_pool"])

            idx_a = rng_a.randrange(len(it["neg_pool"]))
            idx_b = min(range(len(it["neg_pool"])), key=lambda i: abs(n_lens[i] - c_len))
            if idx_a != idx_b:
                replaced += 1

            base = {
                "raw_idx": it["raw_idx"],
                "source": it["source"],
                "prompt": it["prompt"],
                "chosen": it["chosen"],
                "chosen_score": it["chosen_score"],
                "rejected_score": it["neg_score"],
                "chosen_tokens": c_len,
            }
            group_a.append({**base, "rejected": it["neg_pool"][idx_a], "rejected_tokens": n_lens[idx_a]})
            group_b.append({**base, "rejected": it["neg_pool"][idx_b], "rejected_tokens": n_lens[idx_b]})

        return group_a, group_b, replaced / len(items) if items else 0.0

    train_a, train_b, train_rep_rate = build_ab(train_items, seed_offset=0)
    val_a, val_b, val_rep_rate = build_ab(val_eval_items, seed_offset=1000)

    # 5. Leak assertions
    train_norms = {it["norm_prompt"] for it in train_items}
    val_norms = {it["norm_prompt"] for it in val_items}
    assert train_norms.isdisjoint(val_norms), "Leak between train and val!"
    assert train_norms.isdisjoint(sealed_test_norms), "Leak between train and sealed test!"
    assert train_norms.isdisjoint(exp1_norms), "Leak between train and exp1!"
    assert val_norms.isdisjoint(sealed_test_norms), "Leak between val and sealed test!"

    # 6. Save outputs
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "test_prefs.jsonl", sealed_test_rows)
    write_jsonl(args.out / "train_groupA.jsonl", train_a)
    write_jsonl(args.out / "train_groupB.jsonl", train_b)
    write_jsonl(args.out / "val_groupA.jsonl", val_a)
    write_jsonl(args.out / "val_groupB.jsonl", val_b)

    manifest = {
        "seed": args.seed,
        "total_raw": total_raw,
        "excluded_test_overlap": excluded_test,
        "excluded_exp1_overlap": excluded_exp1,
        "excluded_internal_dup": excluded_dup,
        "excluded_no_tied_neg": excluded_no_tie_neg,
        "eligible_total": len(eligible_items),
        "val_total_reserved": len(val_items),
        "val_eval_size": len(val_eval_items),
        "train_pool_size": len(train_pool),
        "train_selected_size": len(train_items),
        "train_raw_indices": [it["raw_idx"] for it in train_items],
        "val_eval_raw_indices": [it["raw_idx"] for it in val_eval_items],
    }
    (args.out / "splits_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats_a = summarize_pairs(train_a)
    stats_b = summarize_pairs(train_b)
    vstats_a = summarize_pairs(val_a)
    vstats_b = summarize_pairs(val_b)

    report_lines = [
        "# 实验二：DPO 对照数据集构造与防泄漏统计",
        "",
        f"- 原始 UltraFeedback 题数：`{total_raw}`",
        f"- 排除与封存 `test_prefs` (2000 题) 重合：`{excluded_test}`",
        f"- 排除与实验一 300 题重合：`{excluded_exp1}`",
        f"- 排除内部重复题：`{excluded_dup}`",
        f"- 排除缺少 ≥2 个同分负例的题：`{excluded_no_tie_neg}`",
        f"- 最终合格题数：`{len(eligible_items)}`（固定留出 10% = `{len(val_items)}` 题作验证池，从中取 `{len(val_eval_items)}` 题作快速验证；从训练池 `{len(train_pool)}` 题中抽取 `{len(train_items)}` 题，seed={args.seed}）",
        f"- 防泄漏断言：训练集 ∩ 验证集 = ∅，训练集 ∩ 封存测试集 = ∅，训练集 ∩ 实验一 = ∅（全部通过）",
        f"- **训练集负例替换率（A/B 组选中不同负例比例）**：`{train_rep_rate:.1%}`（验证集：`{val_rep_rate:.1%}`）",
        "",
        "## 训练集长度与评分差统计（ΔL = chosen_tokens − rejected_tokens）",
        "",
        "| 分组 | 样本数 | chosen 均长 | rejected 均长 | ΔL 均值 | ΔL 中位数 | |ΔL| 均值 | |ΔL| 中位数 | ΔL > 0 比例 | 平均评分差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| A组 (随机负例基线) | {stats_a['n']} | {stats_a['chosen_len_mean']:.1f} | {stats_a['rejected_len_mean']:.1f} | {stats_a['delta_mean']:+.1f} | {stats_a['delta_median']:+.1f} | {stats_a['abs_delta_mean']:.1f} | {stats_a['abs_delta_median']:.1f} | {stats_a['chosen_longer_rate']:.1%} | {stats_a['score_gap_mean']:.3f} |",
        f"| B组 (长度匹配负例) | {stats_b['n']} | {stats_b['chosen_len_mean']:.1f} | {stats_b['rejected_len_mean']:.1f} | {stats_b['delta_mean']:+.1f} | {stats_b['delta_median']:+.1f} | {stats_b['abs_delta_mean']:.1f} | {stats_b['abs_delta_median']:.1f} | {stats_b['chosen_longer_rate']:.1%} | {stats_b['score_gap_mean']:.3f} |",
        "",
        "## 验证集长度统计",
        "",
        "| 分组 | 样本数 | chosen 均长 | rejected 均长 | ΔL 均值 | |ΔL| 中位数 | ΔL > 0 比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Val A组 | {vstats_a['n']} | {vstats_a['chosen_len_mean']:.1f} | {vstats_a['rejected_len_mean']:.1f} | {vstats_a['delta_mean']:+.1f} | {vstats_a['abs_delta_median']:.1f} | {vstats_a['chosen_longer_rate']:.1%} |",
        f"| Val B组 | {vstats_b['n']} | {vstats_b['chosen_len_mean']:.1f} | {vstats_b['rejected_len_mean']:.1f} | {vstats_b['delta_mean']:+.1f} | {vstats_b['abs_delta_median']:.1f} | {vstats_b['chosen_longer_rate']:.1%} |",
        "",
    ]
    report = "\n".join(report_lines)
    (args.out / "data_stats.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
