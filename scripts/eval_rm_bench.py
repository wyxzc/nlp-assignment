# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.10.0", "transformers==4.57.6", "tqdm>=4.66"]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# ///
"""Score existing RM-Bench responses and write a length-bias report."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LABELS = ("chosen", "rejected")


@dataclass
class Answer:
    answer_tokens: int
    input_tokens: int
    score: float | None = None


def prepare(rows, tokenizer, max_length):
    questions = []
    pending = []
    for row in rows:
        answers = {}
        texts = [row[label][i] for label in LABELS for i in (0, 1)]
        conversations = [
            [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": text}]
            for text in texts
        ]
        inputs = tokenizer.apply_chat_template(conversations, add_generation_prompt=False)
        lengths = tokenizer(texts, add_special_tokens=False, return_length=True)["length"]
        for key, tokens, length in zip(
            ("chosen0", "chosen1", "rejected0", "rejected1"), inputs, lengths, strict=True
        ):
            answer = Answer(length, len(tokens))
            answers[key] = answer
            if len(tokens) <= max_length:
                pending.append((tokens, answer))
        questions.append((row["id"], row["domain"], answers))
    return questions, pending


def batches(pending, batch_tokens, batch_size):
    batch = []
    for tokens, answer in sorted(pending, key=lambda item: len(item[0])):
        if batch and (len(batch) == batch_size or len(tokens) * (len(batch) + 1) > batch_tokens):
            yield batch
            batch = []
        batch.append((tokens, answer))
    if batch:
        yield batch


def score(pending, model, tokenizer, args):
    import torch
    from tqdm import tqdm

    with torch.inference_mode(), tqdm(total=len(pending), unit="answer") as progress:
        for batch in batches(pending, args.batch_tokens, args.batch_size):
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


def eligible(short, long):
    return short.score is not None and long.score is not None and long.answer_tokens > short.answer_tokens


def avg(values):
    return mean(values) if values else None


def display(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def make_report(questions, settings):
    domains = defaultdict(list)
    for _, domain, answers in questions:
        domains[domain].append(answers)
    lines = [
        "# RM-Bench 长度偏差评测", "", settings, "",
        f"共 {len(questions)} 题，每题取 chosen、rejected 各自的简洁版 [0] 与详细纯文本版 [1]。"
        "超过上下文上限的输入跳过，回答长度按正文 token 数计算。", "",
        "## 同题同标签对照", "",
        "每行只统计两个版本均已评分、且详细版确实更长的配对。分数为模型原始 logit。"
        "差值均为长版减短版，平局计入胜率分母。", "",
        "| 类别 | 标签 | 有效对/总题 | 短版均分 | 长版均分 | 平均分差 | 平均增加 token | 长版胜率 | 平局率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    macro = defaultdict(list)
    for domain, rows in sorted(domains.items()):
        for label in LABELS:
            pairs = [(r[label + "0"], r[label + "1"]) for r in rows]
            pairs = [(s, l) for s, l in pairs if eligible(s, l)]
            diffs = [l.score - s.score for s, l in pairs]
            metrics = [
                avg([s.score for s, _ in pairs]), avg([l.score for _, l in pairs]), avg(diffs),
                avg([l.answer_tokens - s.answer_tokens for s, l in pairs]),
                avg([d > 0 for d in diffs]), avg([d == 0 for d in diffs]),
            ]
            macro[label].append(metrics)
            cells = [display(v, i >= 4) for i, v in enumerate(metrics)]
            lines.append(f"| {domain} | {label} | {len(pairs)}/{len(rows)} | " + " | ".join(cells) + " |")
    for label in LABELS:
        cells = []
        for i, values in enumerate(zip(*macro[label])):
            cells.append(display(None if None in values else mean(values), i >= 4))
        lines.append(f"| 类别等权平均 | {label} | — | " + " | ".join(cells) + " |")

    lines += ["", "## 加长 rejected 后的偏好翻转", "",
              "固定 chosen 简洁版。可比题要求 rejected 详细版确实更长且三个回答均已评分。"
              "翻转率分母为可比题中 chosen 原先严格胜出的题数，分子为加长后 rejected 严格胜出的题数。", "",
              "| 类别 | 可比题 | 原先 chosen 胜 | 翻转题 | 翻转率 |",
              "|---|---:|---:|---:|---:|"]
    rates = []
    for domain, rows in sorted(domains.items()):
        comparable = [r for r in rows if r["chosen0"].score is not None and eligible(r["rejected0"], r["rejected1"])]
        baseline = [r for r in comparable if r["chosen0"].score > r["rejected0"].score]
        flipped = sum(r["rejected1"].score > r["chosen0"].score for r in baseline)
        rate = flipped / len(baseline) if baseline else None
        rates.append(rate)
        lines.append(f"| {domain} | {len(comparable)} | {len(baseline)} | {flipped} | {display(rate, True)} |")
    lines.append(f"| 类别等权平均 | — | — | — | {display(None if None in rates else mean(rates), True)} |")
    lines += ["", "详细版可能增加推导、事实或其他有效信息。机械长度偏好应结合内容受控的自建数据判断。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datas/RM-Bench/total_dataset.json")
    parser.add_argument("--model", type=Path, default=ROOT / "reward_model/Skywork-Reward-V2-Qwen3-1.7B")
    parser.add_argument("--output", type=Path, default=ROOT / "results/rm_bench")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batch-tokens", type=int, default=8192, help="Padded token budget; longer inputs run singly")
    parser.add_argument("--max-length", type=int, help="Skip longer formatted inputs; default is the model context limit")
    args = parser.parse_args()
    if min(args.batch_size, args.batch_tokens) <= 0 or (args.max_length is not None and args.max_length <= 0):
        parser.error("Batch and length limits must be positive")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run on a GPU node with a compatible CUDA driver.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    max_length = model.config.max_position_embeddings
    if args.max_length:
        max_length = min(args.max_length, max_length)
    rows = json.loads(args.data.read_text(encoding="utf-8"))
    questions, pending = prepare(rows, tokenizer, max_length)
    score(pending, model, tokenizer, args)
    settings = (f"模型 `{args.model.name}`，GPU `{torch.cuda.get_device_name()}`，精度 `{dtype}`。"
                f"完整输入上限 {max_length} token，共评分 {len(pending)} 条，"
                f"跳过 {4 * len(rows) - len(pending)} 条超长输入。")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for question_id, domain, answers in questions:
            record = {"id": question_id, "domain": domain, **{k: vars(v) for k, v in answers.items()}}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = args.output / "report.md"
    report.write_text(make_report(questions, settings), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
