"""Semantically reclassify the 300 sealed test_prefs prompts using DeepSeek (temperature=0)
to fix keyword heuristic misclassifications (e.g., 'sitcom script' -> coding),
without modifying any generated model responses or RM scores.
"""

import concurrent.futures
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.api_utils import call_deepseek_chat, parse_json_object  # noqa: E402

VALID_CATS = (
    "coding",
    "math_reasoning",
    "writing_rewrite",
    "advice_explanation",
    "knowledge_qa",
)

SYSTEM_PROMPT = (
    "You are an NLP dataset annotator classifying user prompts into exactly ONE primary category "
    "and determining whether an ideal answer requires detailed multi-step reasoning/elaboration.\n\n"
    "Categories (choose exactly one):\n"
    "- coding: programming, writing/debugging/explaining software code, SQL, regex, algorithms, software engineering.\n"
    "- math_reasoning: mathematics, arithmetic, equations, probability, logic puzzles, formal proofs, quantitative calculations.\n"
    "- writing_rewrite: creative writing, scripts/stories/poems, essays, emails, marketing copy, paraphrasing, summarization, translation.\n"
    "- advice_explanation: how-to guides, recommendations, planning, strategies, comparative analysis, 'explain why/how' conceptual explanations.\n"
    "- knowledge_qa: factual Q&A, definitions, text classification/extraction tasks, short general knowledge queries.\n\n"
    "needs_detail (boolean):\n"
    "- true: requires multi-step derivation, working code, structured multi-part analysis, or thorough explanation to be genuinely helpful.\n"
    "- false: concise/direct answer, short creative snippet, simple classification/extraction, or brief factual lookup suffices.\n\n"
    "Output ONLY JSON: {\"category\": \"<one of 5>\", \"needs_detail\": true|false}"
)


def classify_one(rec: dict) -> dict:
    prompt_trunc = rec["prompt"][:1800]
    raw = call_deepseek_chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"### Prompt\n{prompt_trunc}\n\nRespond with JSON only."},
        ],
        temperature=0.0,
        max_tokens=120,
        json_mode=True,
    )
    obj = parse_json_object(raw)
    cat = str(obj.get("category", "")).strip()
    if cat not in VALID_CATS:
        cat = rec["category"]
    nd = bool(obj.get("needs_detail", rec["needs_detail"]))
    return {
        "test_id": rec["test_id"],
        "prompt_id": rec["prompt_id"],
        "old_category": rec["category"],
        "old_needs_detail": rec["needs_detail"],
        "clean_category": cat,
        "clean_needs_detail": nd,
    }


def main():
    in_path = ROOT / "results/exp2_dpo/scored_5way.jsonl"
    out_path = ROOT / "datas/dpo/test300_clean_labels.json"
    records = [json.loads(l) for l in in_path.open(encoding="utf-8")]

    results = [None] * len(records)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(classify_one, rec): idx for idx, rec in enumerate(records)}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            if done % 60 == 0 or done == len(records):
                print(f"[reclassify] {done}/{len(records)}")

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    changed_cat = sum(1 for r in results if r["old_category"] != r["clean_category"])
    changed_nd = sum(1 for r in results if r["old_needs_detail"] != r["clean_needs_detail"])
    print(f"Saved {out_path}. Category changed: {changed_cat}/300, needs_detail changed: {changed_nd}/300")
    print("Clean category counts:", dict(Counter(r["clean_category"] for r in results)))
    print("Clean needs_detail counts:", dict(Counter(r["clean_needs_detail"] for r in results)))


if __name__ == "__main__":
    main()
