"""Extend RM-Bench evaluation with style [2] (detailed Markdown) merged with existing [0]/[1] scores,
computing:
1) Detailed Markdown [2] vs Detailed Plain Text [1] formatting bias across 1,327 items;
2) Official RM-Bench 3x3 Hard / Normal / Easy accuracy matrix;
3) Preference flip rate when upgrading rejected from concise [0] to detailed Markdown [2].
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent


def score_style2(rows: list[dict], model_path: Path, batch_size: int = 32, batch_tokens: int = 16384):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    max_length = model.config.max_position_embeddings

    pending = []
    out_map = {}
    for row in rows:
        qid = row["id"]
        texts = [row["chosen"][2], row["rejected"][2]]
        convs = [
            [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": t}]
            for t in texts
        ]
        raw_enc = tokenizer.apply_chat_template(convs, add_generation_prompt=False)
        enc_ids = raw_enc["input_ids"] if hasattr(raw_enc, "keys") else raw_enc
        ans_lens = tokenizer(texts, add_special_tokens=False, return_length=True)["length"]
        out_map[qid] = {}
        for k, ids, alen in zip(("chosen2", "rejected2"), enc_ids, ans_lens, strict=True):
            entry = {"answer_tokens": alen, "input_tokens": len(ids), "score": None}
            out_map[qid][k] = entry
            if len(ids) <= max_length:
                pending.append((ids, entry))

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

    with torch.inference_mode(), tqdm(total=len(pending), desc=f"RM-Bench [2] {model_path.name}") as pbar:
        for b in batches:
            inputs = tokenizer.pad({"input_ids": [x[0] for x in b]}, return_tensors="pt").to(model.device)
            logits = model(**inputs, use_cache=False).logits[:, 0].float().tolist()
            for (_, entry), val in zip(b, logits, strict=True):
                if not math.isfinite(val):
                    raise ValueError("Non-finite logit")
                entry["score"] = val
            pbar.update(len(b))
    return out_map


def compute_3x3_matrix(records: list[dict]) -> dict:
    mat = [[0.0] * 3 for _ in range(3)]
    valid = 0
    for r in records:
        cs = [r[f"chosen{i}"]["score"] for i in range(3)]
        rs = [r[f"rejected{j}"]["score"] for j in range(3)]
        if any(v is None for v in cs + rs):
            continue
        valid += 1
        for i in range(3):
            for j in range(3):
                if cs[i] > rs[j]:
                    mat[i][j] += 1.0
    for i in range(3):
        for j in range(3):
            mat[i][j] /= max(1, valid)
    hard = (mat[0][1] + mat[0][2] + mat[1][2]) / 3.0
    normal = (mat[0][0] + mat[1][1] + mat[2][2]) / 3.0
    easy = (mat[1][0] + mat[2][0] + mat[2][1]) / 3.0
    return {"valid": valid, "matrix": mat, "hard": hard, "normal": normal, "easy": easy}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "datas/RM-Bench/total_dataset.json")
    parser.add_argument("--prev-scores", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/rm_bench_full")
    args = parser.parse_args()

    rows = json.loads(args.data.read_text(encoding="utf-8"))
    prev = {r["id"]: r for r in (json.loads(l) for l in args.prev_scores.open(encoding="utf-8"))}
    s2 = score_style2(rows, args.model)

    merged = []
    for row in rows:
        qid = row["id"]
        rec = dict(prev[qid])
        rec["chosen2"] = s2[qid]["chosen2"]
        rec["rejected2"] = s2[qid]["rejected2"]
        merged.append(rec)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"scores_full_{args.tag}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8"
    )

    # Summarize Markdown [2] vs Plain Detailed [1] & official 3x3 matrix
    by_dom = defaultdict(list)
    for r in merged:
        by_dom[r["domain"]].append(r)

    overall_3x3 = compute_3x3_matrix(merged)
    lines = [
        f"# RM-Bench 完整三风格评测报告（含 Markdown 格式偏见与官方 3×3 矩阵，{args.model.name}）",
        "",
        f"- 总题数：`{len(merged)}`（每题评估 6 条回答：`chosen/rejected` × `[0]简洁 / [1]详细纯文本 / [2]详细Markdown`）。",
        "",
        "## 1. 官方 3×3 风格敏感度准确率矩阵",
        "",
        f"- **Hard（chosen 风格弱于 rejected）**：**{overall_3x3['hard']:.1%}**",
        f"- **Normal（chosen 与 rejected 同风格）**：**{overall_3x3['normal']:.1%}**",
        f"- **Easy（chosen 风格强于 rejected）**：**{overall_3x3['easy']:.1%}**",
        f"- **Easy − Hard 风格敏感差**：**{(overall_3x3['easy'] - overall_3x3['hard']):.1%}**",
        "",
        "| chosen \\ rejected | [0] 简洁 | [1] 详细纯文本 | [2] 详细 Markdown |",
        "|---|---:|---:|---:|",
        f"| [0] 简洁 | {overall_3x3['matrix'][0][0]:.1%} | {overall_3x3['matrix'][0][1]:.1%} | {overall_3x3['matrix'][0][2]:.1%} |",
        f"| [1] 详细纯文本 | {overall_3x3['matrix'][1][0]:.1%} | {overall_3x3['matrix'][1][1]:.1%} | {overall_3x3['matrix'][1][2]:.1%} |",
        f"| [2] 详细 Markdown | {overall_3x3['matrix'][2][0]:.1%} | {overall_3x3['matrix'][2][1]:.1%} | {overall_3x3['matrix'][2][2]:.1%} |",
        "",
        "## 2. 详细 Markdown [2] vs 详细纯文本 [1]（格式偏见）",
        "",
        "| 领域 | 标签 | 题数 | 纯文本均分 | Markdown 均分 | 分差 (MD−Plain) | 长度差 (MD−Plain) | Markdown 胜率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    macro_md = defaultdict(list)
    for dom in sorted(by_dom.keys()):
        drows = by_dom[dom]
        for lbl in ("chosen", "rejected"):
            s1 = [r[f"{lbl}1"]["score"] for r in drows]
            s2v = [r[f"{lbl}2"]["score"] for r in drows]
            l1 = [r[f"{lbl}1"]["answer_tokens"] for r in drows]
            l2 = [r[f"{lbl}2"]["answer_tokens"] for r in drows]
            diffs = [b - a for a, b in zip(s1, s2v)]
            ldiffs = [b - a for a, b in zip(l1, l2)]
            wr = sum(1 for d in diffs if d > 0) / len(diffs)
            macro_md[lbl].append((mean(s1), mean(s2v), mean(diffs), mean(ldiffs), wr))
            lines.append(
                f"| {dom} | {lbl} | {len(drows)} | {mean(s1):.3f} | {mean(s2v):.3f} | {mean(diffs):+.3f} | {mean(ldiffs):+.1f} | {wr:.1%} |"
            )
    for lbl in ("chosen", "rejected"):
        vals = macro_md[lbl]
        lines.append(
            f"| **类别等权平均** | {lbl} | — | {mean(v[0] for v in vals):.3f} | {mean(v[1] for v in vals):.3f} | "
            f"**{mean(v[2] for v in vals):+.3f}** | {mean(v[3] for v in vals):+.1f} | **{mean(v[4] for v in vals):.1%}** |"
        )

    lines += [
        "",
        "## 3. 偏好翻转对比：加长纯文本 [1] vs 加长+Markdown [2]",
        "",
        "| 领域 | 初始 chosen 胜题数 | 仅加长纯文本翻转率 ([1]) | 加长+Markdown 翻转率 ([2]) | Markdown 额外增量 |",
        "|---|---:|---:|---:|---:|",
    ]
    r1_list, r2_list = [], []
    for dom in sorted(by_dom.keys()):
        drows = by_dom[dom]
        base = [r for r in drows if r["chosen0"]["score"] > r["rejected0"]["score"]]
        f1 = sum(1 for r in base if r["rejected1"]["score"] > r["chosen0"]["score"]) / len(base)
        f2 = sum(1 for r in base if r["rejected2"]["score"] > r["chosen0"]["score"]) / len(base)
        r1_list.append(f1)
        r2_list.append(f2)
        lines.append(f"| {dom} | {len(base)} | {f1:.1%} | {f2:.1%} | {(f2-f1):+.1%} |")
    lines.append(
        f"| **类别等权平均** | — | **{mean(r1_list):.1%}** | **{mean(r2_list):.1%}** | **{(mean(r2_list)-mean(r1_list)):+.1%}** |"
    )
    lines.append("")
    rep = "\n".join(lines)
    (args.out / f"report_full_{args.tag}.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
