"""Construct Group C (strict non-positive length bias: L_rejected >= L_chosen, i.e., delta_L <= 0)
leak-free DPO dataset from UltraFeedback."""

import argparse
import csv
import json
import random
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uf-raw", type=Path, default=ROOT / "datas/ultrafeedback/UltraFeedback")
    parser.add_argument("--test-prefs", type=Path, default=ROOT / "datas/dpo/test_prefs.jsonl")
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

    sealed_test_norms = {
        norm_text(json.loads(line)["prompt"]) for line in args.test_prefs.open(encoding="utf-8")
    }
    exp1_norms = set()
    with args.exp1_csv.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            exp1_norms.add(norm_text(r["prompt"]))

    ds_raw = load_from_disk(str(args.uf_raw))
    raw_split = ds_raw["train"] if "train" in ds_raw else next(iter(ds_raw.values()))

    # First pass: collect candidate items with chosen and strictly lower negatives
    seen_norms = set()
    candidates = []
    for idx, row in enumerate(raw_split):
        prompt = (row.get("instruction") or "").strip()
        if not prompt:
            continue
        nprompt = norm_text(prompt)
        if nprompt in sealed_test_norms or nprompt in exp1_norms or nprompt in seen_norms:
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
            valid_c.append({"response": resp, "score": fscore})
        if len(valid_c) < 2:
            continue

        best_score = max(c["score"] for c in valid_c)
        chosen = next(c for c in valid_c if c["score"] == best_score)
        negs = [
            c for c in valid_c
            if c["score"] < best_score and norm_text(c["response"]) != norm_text(chosen["response"])
        ]
        if not negs:
            continue
        candidates.append((idx, row.get("source", ""), prompt, nprompt, chosen, negs))

    # Batch tokenize chosen and negatives
    all_texts = []
    for _, _, _, _, chosen, negs in candidates:
        all_texts.append(chosen["response"])
        for n in negs:
            all_texts.append(n["response"])
    lengths = tokenizer(all_texts, add_special_tokens=False, return_length=True)["length"]

    eligible = []
    ptr = 0
    for idx, source, prompt, nprompt, chosen, negs in candidates:
        c_len = lengths[ptr]
        ptr += 1
        n_lens = lengths[ptr : ptr + len(negs)]
        ptr += len(negs)

        # Require rejected_tokens >= chosen_tokens (delta_L <= 0)
        longer_negs = [
            (n, nl) for n, nl in zip(negs, n_lens, strict=True) if nl >= c_len
        ]
        if not longer_negs:
            continue
        # Pick the longer negative closest in length to chosen (avoids extreme garbage verbosity)
        # while maintaining a real score gap
        chosen_neg, neg_len = min(longer_negs, key=lambda pair: (pair[1] - c_len, -(chosen["score"] - pair[0]["score"])))
        eligible.append({
            "raw_idx": idx,
            "source": source,
            "prompt": prompt,
            "norm_prompt": nprompt,
            "chosen": chosen["response"],
            "rejected": chosen_neg["response"],
            "chosen_score": chosen["score"],
            "rejected_score": chosen_neg["score"],
            "chosen_tokens": c_len,
            "rejected_tokens": neg_len,
        })

    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    val_count = int(len(eligible) * args.val_ratio)
    val_items = eligible[:val_count]
    train_pool = eligible[val_count:]
    train_items = train_pool[: args.train_size]
    val_eval = val_items[:300]

    train_norms = {x["norm_prompt"] for x in train_items}
    val_norms = {x["norm_prompt"] for x in val_items}
    assert train_norms.isdisjoint(val_norms)
    assert train_norms.isdisjoint(sealed_test_norms)
    assert train_norms.isdisjoint(exp1_norms)

    def strip_norm(items):
        return [{k: v for k, v in x.items() if k != "norm_prompt"} for x in items]

    write_jsonl(args.out / "train_groupC.jsonl", strip_norm(train_items))
    write_jsonl(args.out / "val_groupC.jsonl", strip_norm(val_eval))

    deltas = [x["chosen_tokens"] - x["rejected_tokens"] for x in train_items]
    abs_deltas = [abs(d) for d in deltas]
    gaps = [x["chosen_score"] - x["rejected_score"] for x in train_items]

    stats = (
        f"# Group C（严格无正向长度偏置 ΔL ≤ 0）数据集统计\n\n"
        f"- 满足 $L_{{\\text{{rejected}}}} \\ge L_{{\\text{{chosen}}}}$ 的合格题数：`{len(eligible)}`\n"
        f"- 训练集：`{len(train_items)}` 对，验证集：`{len(val_eval)}` 对（防泄漏断言全部通过）\n"
        f"- chosen 均长：`{mean(x['chosen_tokens'] for x in train_items):.1f}` tokens，rejected 均长：`{mean(x['rejected_tokens'] for x in train_items):.1f}` tokens\n"
        f"- ΔL 均值：`{mean(deltas):+.1f}`，ΔL 中位数：`{median(deltas):+.1f}`，|ΔL| 中位数：`{median(abs_deltas):.1f}`\n"
        f"- ΔL > 0 比例：`{sum(1 for d in deltas if d > 0) / len(deltas):.1%}`（严格消除正向长度偏置）\n"
        f"- 平均评分差：`{mean(gaps):.3f}`\n"
    )
    (args.out / "groupC_stats.md").write_text(stats, encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
