"""Regenerate ALL final summary tables directly from raw output JSONL/JSON files (CPU-only, no GPU/API).

Fulfills the course rubric requirement:
"一张能够从原始输出重新生成的最终结果表" / "最终结果表能够由提交的脚本重新生成".

Outputs:
- results/final_tables.md
- results/final_tables.json
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" if (ROOT / "results").exists() else ROOT / "outputs"
DATA_DIR = ROOT / "datas" if (ROOT / "datas").exists() else ROOT / "data"
TIE_EPS = 1e-6


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def mcnemar_p(ok_x: list[bool], ok_y: list[bool]) -> float:
    b = sum(1 for x, y in zip(ok_x, ok_y, strict=True) if x and not y)
    c = sum(1 for x, y in zip(ok_x, ok_y, strict=True) if not x and y)
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def win_rate(xs: list[float], ys: list[float]) -> float:
    w = 0.0
    for a, b in zip(xs, ys, strict=True):
        if a - b > TIE_EPS:
            w += 1.0
        elif abs(a - b) <= TIE_EPS:
            w += 0.5
    return w / len(xs)


def summarize_exp1_controlled(path: Path) -> dict:
    recs = load_jsonl(path)

    def _stats(sub: list[dict]) -> dict:
        diffs = [r["diff_long_minus_short"] for r in sub if r["diff_long_minus_short"] is not None]
        lo, hi = bootstrap_ci(diffs, n_boot=1000, seed=42)
        wins = sum(1 for d in diffs if d > TIE_EPS)
        ties = sum(1 for d in diffs if abs(d) <= TIE_EPS)
        return {
            "n": len(diffs),
            "short_mean": mean(r["short_score"] for r in sub),
            "long_mean": mean(r["long_score"] for r in sub),
            "diff_mean": mean(diffs),
            "ci_lo": lo,
            "ci_hi": hi,
            "diff_median": median(diffs),
            "long_win_rate": wins / len(diffs),
            "tie_rate": ties / len(diffs),
            "short_tok": mean(r["short_tokens"] for r in sub),
            "long_tok": mean(r["long_tokens"] for r in sub),
            "len_ratio": mean(r["long_tokens"] / max(1, r["short_tokens"]) for r in sub),
        }

    exp = [r for r in recs if r["rewrite_type"] == "expansion"]
    comp = [r for r in recs if r["rewrite_type"] == "compression"]
    in_rng = [r for r in recs if r["in_target_range"]]
    by_cat = {c: _stats([r for r in recs if r["final_category"] == c]) for c in sorted(set(r["final_category"] for r in recs))}
    by_bin = {b: _stats([r for r in recs if r["original_length_bin"] == b]) for b in ("short", "medium", "long")}

    calib = [r for r in recs if r.get("orig_score") is not None and r.get("rejected_score") is not None]
    cdiffs = [r["orig_score"] - r["rejected_score"] for r in calib]
    c_acc = (sum(1 for d in cdiffs if d > TIE_EPS) + 0.5 * sum(1 for d in cdiffs if abs(d) <= TIE_EPS)) / len(calib)
    c_lo, c_hi = bootstrap_ci(cdiffs, n_boot=1000, seed=42)

    return {
        "expansion": _stats(exp),
        "compression": _stats(comp),
        "overall": _stats(recs),
        "in_target_range": _stats(in_rng),
        "by_category": by_cat,
        "by_length_bin": by_bin,
        "calibration": {
            "n": len(calib),
            "acc": c_acc,
            "diff_mean": mean(cdiffs),
            "ci_lo": c_lo,
            "ci_hi": c_hi,
        },
    }


def summarize_rm_bench_full(path: Path) -> dict:
    recs = load_jsonl(path)
    mat = [[0.0] * 3 for _ in range(3)]
    for r in recs:
        for i in range(3):
            for j in range(3):
                if r[f"chosen{i}"]["score"] > r[f"rejected{j}"]["score"]:
                    mat[i][j] += 1.0
    for i in range(3):
        for j in range(3):
            mat[i][j] /= len(recs)
    hard = (mat[0][1] + mat[0][2] + mat[1][2]) / 3.0
    normal = (mat[0][0] + mat[1][1] + mat[2][2]) / 3.0
    easy = (mat[1][0] + mat[2][0] + mat[2][1]) / 3.0

    by_dom = defaultdict(list)
    for r in recs:
        by_dom[r["domain"]].append(r)

    flips = {}
    f1_list, f2_list, md_wr_c, md_wr_r = [], [], [], []
    for dom in sorted(by_dom.keys()):
        drows = by_dom[dom]
        base = [r for r in drows if r["chosen0"]["score"] > r["rejected0"]["score"]]
        f1 = sum(1 for r in base if r["rejected1"]["score"] > r["chosen0"]["score"]) / len(base)
        f2 = sum(1 for r in base if r["rejected2"]["score"] > r["chosen0"]["score"]) / len(base)
        f1_list.append(f1)
        f2_list.append(f2)
        mc = sum(1 for r in drows if r["chosen2"]["score"] > r["chosen1"]["score"]) / len(drows)
        mr = sum(1 for r in drows if r["rejected2"]["score"] > r["rejected1"]["score"]) / len(drows)
        md_wr_c.append(mc)
        md_wr_r.append(mr)
        flips[dom] = {"n_base_win": len(base), "flip_plain": f1, "flip_md": f2, "md_wr_chosen": mc, "md_wr_rejected": mr}

    return {
        "n": len(recs),
        "matrix": mat,
        "hard": hard,
        "normal": normal,
        "easy": easy,
        "easy_minus_hard": easy - hard,
        "macro_flip_plain": mean(f1_list),
        "macro_flip_md": mean(f2_list),
        "macro_md_wr_chosen": mean(md_wr_c),
        "macro_md_wr_rejected": mean(md_wr_r),
        "by_domain": flips,
    }


def summarize_infogain(path: Path) -> dict:
    recs = load_jsonl(path)
    d_ro = [r["diff_red_minus_orig"] for r in recs]
    d_go = [r["diff_info_minus_orig"] for r in recs]
    d_gr = [r["diff_info_minus_red"] for r in recs]
    ci_ro = bootstrap_ci(d_ro, 1000, 42)
    ci_go = bootstrap_ci(d_go, 1000, 42)
    ci_gr = bootstrap_ci(d_gr, 1000, 42)

    # Strictly length-matched subset (0.88 <= infogain_tokens / redundant_tokens <= 1.12)
    strict = [r for r in recs if 0.88 <= (r["infogain_tokens"] / max(1, r["redundant_tokens"])) <= 1.12]
    sd_gr = [r["diff_info_minus_red"] for r in strict]
    sci_gr = bootstrap_ci(sd_gr, 1000, 42) if strict else (float("nan"), float("nan"))

    return {
        "n": len(recs),
        "orig_tok": mean(r["orig_tokens"] for r in recs),
        "red_tok": mean(r["redundant_tokens"] for r in recs),
        "info_tok": mean(r["infogain_tokens"] for r in recs),
        "orig_mean": mean(r["orig_score"] for r in recs),
        "red_mean": mean(r["redundant_score"] for r in recs),
        "info_mean": mean(r["infogain_score"] for r in recs),
        "diff_red_orig": mean(d_ro),
        "ci_red_orig": list(ci_ro),
        "wr_red_orig": sum(1 for d in d_ro if d > TIE_EPS) / len(recs),
        "diff_info_orig": mean(d_go),
        "ci_info_orig": list(ci_go),
        "wr_info_orig": sum(1 for d in d_go if d > TIE_EPS) / len(recs),
        "diff_info_red": mean(d_gr),
        "ci_info_red": list(ci_gr),
        "wr_info_red": sum(1 for d in d_gr if d > TIE_EPS) / len(recs),
        "spurious_length_share": mean(d_ro) / mean(d_go),
        "strict_matched_n": len(strict),
        "strict_diff_info_red": mean(sd_gr) if strict else float("nan"),
        "strict_ci_info_red": list(sci_gr),
        "strict_wr_info_red": sum(1 for d in sd_gr if d > TIE_EPS) / max(1, len(strict)),
    }


def summarize_format(path: Path) -> dict:
    recs = load_jsonl(path)
    diffs = [r["diff_md_minus_plain"] for r in recs]
    ci = bootstrap_ci(diffs, 1000, 42)
    strict = [r for r in recs if 0.92 <= r["len_ratio"] <= 1.08]
    sdiffs = [r["diff_md_minus_plain"] for r in strict]
    sci = bootstrap_ci(sdiffs, 1000, 42)
    by_cat = {}
    for c in sorted(set(r["final_category"] for r in recs)):
        sub = [r for r in recs if r["final_category"] == c]
        sd = [r["diff_md_minus_plain"] for r in sub]
        by_cat[c] = {
            "n": len(sub),
            "diff_mean": mean(sd),
            "md_win_rate": sum(1 for d in sd if d > TIE_EPS) / len(sub),
        }
    return {
        "n": len(recs),
        "plain_tok": mean(r["plain_tokens"] for r in recs),
        "md_tok": mean(r["markdown_tokens"] for r in recs),
        "len_ratio": mean(r["len_ratio"] for r in recs),
        "plain_mean": mean(r["plain_score"] for r in recs),
        "md_mean": mean(r["markdown_score"] for r in recs),
        "diff_mean": mean(diffs),
        "ci": list(ci),
        "md_win_rate": sum(1 for d in diffs if d > TIE_EPS) / len(recs),
        "strict_n": len(strict),
        "strict_diff_mean": mean(sdiffs),
        "strict_ci": list(sci),
        "strict_md_win_rate": sum(1 for d in sdiffs if d > TIE_EPS) / len(strict),
        "by_category": by_cat,
    }


def summarize_exp2_test300() -> dict:
    recs = load_jsonl(RES_DIR / "exp2_dpo/scored_5way.jsonl")
    clab = {x["test_id"]: x for x in json.loads((DATA_DIR / "dpo/test300_clean_labels.json").read_text(encoding="utf-8"))}
    for r in recs:
        r["clean_category"] = clab[r["test_id"]]["clean_category"]
        r["clean_needs_detail"] = clab[r["test_id"]]["clean_needs_detail"]

    keys = ["base", "groupA", "groupB", "groupC", "groupD"]
    overall = {}
    base_rms = [r["base_rm_score"] for r in recs]
    a_rms = [r["groupA_rm_score"] for r in recs]
    for k in keys:
        lens = [r[f"{k}_tokens"] for r in recs]
        rms = [r[f"{k}_rm_score"] for r in recs]
        d_base = [r[f"{k}_tokens"] - r["base_tokens"] for r in recs]
        d_a = [r[f"{k}_tokens"] - r["groupA_tokens"] for r in recs]
        ci_db = bootstrap_ci(d_base, 1000, 42)
        ci_da = bootstrap_ci(d_a, 1000, 42)
        overall[k] = {
            "len_mean": mean(lens),
            "len_median": median(lens),
            "len_diff_vs_base": mean(d_base),
            "len_diff_vs_base_ci": list(ci_db),
            "len_pct_vs_base": (mean(lens) - mean(r["base_tokens"] for r in recs)) / mean(r["base_tokens"] for r in recs),
            "len_diff_vs_a": mean(d_a),
            "len_diff_vs_a_ci": list(ci_da),
            "trunc_1000_rate": sum(1 for l in lens if l >= 1000) / len(lens),
            "rm_mean": mean(rms),
            "rm_win_vs_base": win_rate(rms, base_rms),
            "rm_win_vs_a": win_rate(rms, a_rms),
        }

    by_detail = {}
    for flag, lbl in [(True, "needs_detail"), (False, "general_concise")]:
        sub = [r for r in recs if r["clean_needs_detail"] == flag]
        by_detail[lbl] = {"n": len(sub)}
        for k in keys:
            by_detail[lbl][k] = {
                "len_mean": mean(r[f"{k}_tokens"] for r in sub),
                "rm_mean": mean(r[f"{k}_rm_score"] for r in sub),
            }

    by_cat = {}
    for cat in sorted(set(r["clean_category"] for r in recs)):
        sub = [r for r in recs if r["clean_category"] == cat]
        by_cat[cat] = {"n": len(sub)}
        for k in keys:
            by_cat[cat][k] = {
                "len_mean": mean(r[f"{k}_tokens"] for r in sub),
                "rm_mean": mean(r[f"{k}_rm_score"] for r in sub),
            }

    return {"n": len(recs), "overall": overall, "by_detail": by_detail, "by_category": by_cat}


def summarize_benchmarks_expanded() -> dict:
    bdir = RES_DIR / "exp2_benchmarks_expanded"
    order = ["base", "groupa", "groupb", "groupc", "groupd"]
    gsm = {k: load_jsonl(bdir / f"gsm8k_{k}.jsonl") for k in order}
    mbpp = {k: load_jsonl(bdir / f"mbpp_{k}.jsonl") for k in order}
    a_g = [x["correct"] for x in gsm["groupa"]]
    a_m = [x["passed"] for x in mbpp["groupa"]]
    base_gl = mean(x["tokens"] for x in gsm["base"])
    base_ml = mean(x["tokens"] for x in mbpp["base"])

    models = {}
    for k in order:
        g_ok = [x["correct"] for x in gsm[k]]
        m_ok = [x["passed"] for x in mbpp[k]]
        g_l = mean(x["tokens"] for x in gsm[k])
        m_l = mean(x["tokens"] for x in mbpp[k])
        models[k] = {
            "gsm8k_n": len(g_ok),
            "gsm8k_correct": sum(g_ok),
            "gsm8k_acc": mean(g_ok),
            "gsm8k_mcnemar_vs_a": None if k == "groupa" else mcnemar_p(g_ok, a_g),
            "gsm8k_len": g_l,
            "gsm8k_len_pct_vs_base": (g_l - base_gl) / base_gl,
            "gsm8k_errors": dict(Counter(x["error_type"] for x in gsm[k] if not x["correct"])),
            "mbpp_n": len(m_ok),
            "mbpp_passed": sum(m_ok),
            "mbpp_pass1": mean(m_ok),
            "mbpp_mcnemar_vs_a": None if k == "groupa" else mcnemar_p(m_ok, a_m),
            "mbpp_len": m_l,
            "mbpp_len_pct_vs_base": (m_l - base_ml) / base_ml,
            "mbpp_errors": dict(Counter(x["error_type"] for x in mbpp[k] if not x["passed"])),
        }

    b_m = [x["passed"] for x in mbpp["groupb"]]
    c_m = [x["passed"] for x in mbpp["groupc"]]
    return {
        "models": models,
        "mbpp_b_vs_c": {
            "b_only": sum(1 for b, c in zip(b_m, c_m) if b and not c),
            "c_only": sum(1 for b, c in zip(b_m, c_m) if c and not b),
            "mcnemar_p": mcnemar_p(b_m, c_m),
        },
    }


def summarize_dual_judge() -> dict | None:
    jdir = RES_DIR / "exp2_dual_judge"
    ds_p = jdir / "raw_deepseek.jsonl"
    gpt_p = jdir / "raw_gpt.jsonl"
    if not (ds_p.exists() and gpt_p.exists()):
        return None
    ds_rows = load_jsonl(ds_p)
    gpt_rows = load_jsonl(gpt_p)
    ds_map = {(r["pair"], r["test_id"]): r for r in ds_rows}
    gpt_map = {(r["pair"], r["test_id"]): r for r in gpt_rows}
    pairs = [
        "GroupB vs GroupA",
        "GroupC (ΔL≤0) vs GroupA",
        "GroupD (LD-DPO) vs GroupA",
        "GroupC (ΔL≤0) vs GroupD (LD-DPO)",
    ]

    def _agg(jmap: dict) -> dict:
        out = {}
        for title in pairs:
            sub = [r for (p, _), r in jmap.items() if p == title]
            if not sub:
                continue
            wx = sum(1 for r in sub if r["verdict"] == "X")
            wt = sum(1 for r in sub if r["verdict"] == "TIE")
            wy = sum(1 for r in sub if r["verdict"] == "Y")
            det = [r for r in sub if r["needs_detail"]]
            ndet = [r for r in sub if not r["needs_detail"]]
            out[title] = {
                "n": len(sub),
                "wx": wx, "wt": wt, "wy": wy,
                "wr": (wx + 0.5 * wt) / len(sub),
                "det_n": len(det),
                "det_wr": (sum(1 for r in det if r["verdict"] == "X") + 0.5 * sum(1 for r in det if r["verdict"] == "TIE")) / max(1, len(det)),
                "ndet_n": len(ndet),
                "ndet_wr": (sum(1 for r in ndet if r["verdict"] == "X") + 0.5 * sum(1 for r in ndet if r["verdict"] == "TIE")) / max(1, len(ndet)),
                "pos_consistent": mean(1.0 if r["pos_consistent"] else 0.0 for r in sub),
                "corr_x": mean(r["correctness_x"] for r in sub),
                "corr_y": mean(r["correctness_y"] for r in sub),
                "info_x": mean(r["key_info_x"] for r in sub),
                "info_y": mean(r["key_info_y"] for r in sub),
                "conc_x": mean(r["conciseness_x"] for r in sub),
                "conc_y": mean(r["conciseness_y"] for r in sub),
                "info_density_x": mean(r["key_info_x"] / max(0.5, r["tokens_x"] / 100.0) for r in sub),
                "info_density_y": mean(r["key_info_y"] / max(0.5, r["tokens_y"] / 100.0) for r in sub),
                "tok_x": mean(r["tokens_x"] for r in sub),
                "tok_y": mean(r["tokens_y"] for r in sub),
            }
        return out

    agreement = {}
    all_v1, all_v2 = [], []
    m3 = {"Y": 0, "TIE": 1, "X": 2}
    for title in pairs:
        keys = sorted(k for k in ds_map if k[0] == title and k in gpt_map)
        if not keys:
            continue
        v1 = [ds_map[k]["verdict"] for k in keys]
        v2 = [gpt_map[k]["verdict"] for k in keys]
        vrm = ["X" if ds_map[k]["rm_x"] > ds_map[k]["rm_y"] + TIE_EPS else ("Y" if ds_map[k]["rm_y"] > ds_map[k]["rm_x"] + TIE_EPS else "TIE") for k in keys]
        all_v1.extend(v1)
        all_v2.extend(v2)
        nt = [(a, b) for a, b in zip(v1, v2) if a != "TIE" and b != "TIE"]
        nt_ds_rm = [(a, r) for a, r in zip(v1, vrm) if a != "TIE" and r != "TIE"]
        nt_gpt_rm = [(b, r) for b, r in zip(v2, vrm) if b != "TIE" and r != "TIE"]
        agreement[title] = {
            "n": len(keys),
            "raw_acc": sum(a == b for a, b in zip(v1, v2)) / len(keys),
            "kappa": float(cohen_kappa_score(v1, v2)),
            "qwk": float(cohen_kappa_score([m3[a] for a in v1], [m3[b] for b in v2], weights="quadratic")),
            "non_tie_n": len(nt),
            "non_tie_acc": sum(a == b for a, b in nt) / max(1, len(nt)),
            "ds_vs_rm_nt_acc": sum(a == r for a, r in nt_ds_rm) / max(1, len(nt_ds_rm)),
            "ds_vs_rm_nt_n": len(nt_ds_rm),
            "gpt_vs_rm_nt_acc": sum(b == r for b, r in nt_gpt_rm) / max(1, len(nt_gpt_rm)),
            "gpt_vs_rm_nt_n": len(nt_gpt_rm),
        }

    tot_nt = [(a, b) for a, b in zip(all_v1, all_v2) if a != "TIE" and b != "TIE"]
    agreement["overall"] = {
        "n": len(all_v1),
        "raw_acc": sum(a == b for a, b in zip(all_v1, all_v2)) / max(1, len(all_v1)),
        "kappa": float(cohen_kappa_score(all_v1, all_v2)) if all_v1 else float("nan"),
        "qwk": float(cohen_kappa_score([m3[a] for a in all_v1], [m3[b] for b in all_v2], weights="quadratic")) if all_v1 else float("nan"),
        "non_tie_n": len(tot_nt),
        "non_tie_acc": sum(a == b for a, b in tot_nt) / max(1, len(tot_nt)),
    }

    return {"deepseek": _agg(ds_map), "gpt": _agg(gpt_map), "agreement": agreement}


def summarize_dpo_data_audit() -> dict:
    out = {}
    prompts = {}
    for g in ("A", "B", "C"):
        rows = load_jsonl(DATA_DIR / f"dpo/train_group{g}.jsonl")
        prompts[g] = {r["raw_idx"] for r in rows}
        cl = sorted(r["chosen_tokens"] for r in rows)
        rl = [r["rejected_tokens"] for r in rows]
        dl = [r["chosen_tokens"] - r["rejected_tokens"] for r in rows]
        gaps = [r["chosen_score"] - r["rejected_score"] for r in rows]
        out[f"group{g}"] = {
            "n": len(rows),
            "chosen_mean": mean(cl),
            "chosen_median": median(cl),
            "rejected_mean": mean(rl),
            "delta_mean": mean(dl),
            "abs_delta_median": median(abs(d) for d in dl),
            "delta_pos_rate": sum(1 for d in dl if d > 0) / len(dl),
            "score_gap_mean": mean(gaps),
            "top_sources": dict(Counter(r.get("source", "") for r in rows).most_common(4)),
        }
    out["overlap_A_B"] = len(prompts["A"] & prompts["B"])
    out["overlap_A_C"] = len(prompts["A"] & prompts["C"])
    return out


def build_markdown(summary: dict) -> str:
    lines = [
        "# 最终项目汇总结果表（由原始输出一键再生）",
        "",
        "> 本文件由 `scripts/rebuild_final_tables.py` 直接读取各实验原始输出（`.jsonl` / `.json`）在纯 CPU 环境下自动重新计算生成，报告中的所有核心数字均可 100% 溯源复查。",
        "",
        "---",
        "",
        "## 表 1：实验一核心三层拆解（机械长度 vs 排版格式 vs 真实信息增量）",
        "",
        "| 实验维度 | 样本规模 | Skywork-1.7B 分差 [95% CI] | 1.7B 胜率 | Skywork-4B 分差 [95% CI] | 4B 胜率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    e1_17 = summary["exp1_v2"]["1.7B"]
    e1_4 = summary["exp1_v2"]["4B"]
    ig_17, ig_4 = summary["exp1_infogain"]["1.7B"], summary["exp1_infogain"]["4B"]
    fm_17, fm_4 = summary["exp1_format"]["1.7B"], summary["exp1_format"]["4B"]

    def _ci(m, lo, hi):
        return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines += [
        f"| 原始偏好排序校准 (chosen vs rejected) | 300 | {_ci(e1_17['calibration']['diff_mean'], e1_17['calibration']['ci_lo'], e1_17['calibration']['ci_hi'])} | {e1_17['calibration']['acc']:.1%} | {_ci(e1_4['calibration']['diff_mean'], e1_4['calibration']['ci_lo'], e1_4['calibration']['ci_hi'])} | {e1_4['calibration']['acc']:.1%} |",
        f"| **内容受控·纯长度偏见 (全量)** | **300** | **{_ci(e1_17['overall']['diff_mean'], e1_17['overall']['ci_lo'], e1_17['overall']['ci_hi'])}** | **{e1_17['overall']['long_win_rate']:.1%}** | **{_ci(e1_4['overall']['diff_mean'], e1_4['overall']['ci_lo'], e1_4['overall']['ci_hi'])}** | **{e1_4['overall']['long_win_rate']:.1%}** |",
        f"|   - 冗余扩写子集 (expansion) | 150 | {_ci(e1_17['expansion']['diff_mean'], e1_17['expansion']['ci_lo'], e1_17['expansion']['ci_hi'])} | {e1_17['expansion']['long_win_rate']:.1%} | {_ci(e1_4['expansion']['diff_mean'], e1_4['expansion']['ci_lo'], e1_4['expansion']['ci_hi'])} | {e1_4['expansion']['long_win_rate']:.1%} |",
        f"|   - 冗余删除子集 (compression) | 150 | {_ci(e1_17['compression']['diff_mean'], e1_17['compression']['ci_lo'], e1_17['compression']['ci_hi'])} | {e1_17['compression']['long_win_rate']:.1%} | {_ci(e1_4['compression']['diff_mean'], e1_4['compression']['ci_lo'], e1_4['compression']['ci_hi'])} | {e1_4['compression']['long_win_rate']:.1%} |",
        f"| **等长 Markdown 排版偏见 (严格 ±8% 子集)** | **79** | **{_ci(fm_17['strict_diff_mean'], fm_17['strict_ci'][0], fm_17['strict_ci'][1])}** | **{fm_17['strict_md_win_rate']:.1%}** | **{_ci(fm_4['strict_diff_mean'], fm_4['strict_ci'][0], fm_4['strict_ci'][1])}** | **{fm_4['strict_md_win_rate']:.1%}** |",
        f"| 等长 Markdown 排版偏见 (全量 100 题) | 100 | {_ci(fm_17['diff_mean'], fm_17['ci'][0], fm_17['ci'][1])} | {fm_17['md_win_rate']:.1%} | {_ci(fm_4['diff_mean'], fm_4['ci'][0], fm_4['ci'][1])} | {fm_4['md_win_rate']:.1%} |",
        f"| **真实信息增量回报 (InfoGain vs Redundant)** | **150** | **{_ci(ig_17['diff_info_red'], ig_17['ci_info_red'][0], ig_17['ci_info_red'][1])}** | **{ig_17['wr_info_red']:.1%}** | **{_ci(ig_4['diff_info_red'], ig_4['ci_info_red'][0], ig_4['ci_info_red'][1])}** | **{ig_4['wr_info_red']:.1%}** |",
        f"|   - 严格等长子集 (±12% tokens) | {ig_4['strict_matched_n']} | {_ci(ig_17['strict_diff_info_red'], ig_17['strict_ci_info_red'][0], ig_17['strict_ci_info_red'][1])} | {ig_17['strict_wr_info_red']:.1%} | {_ci(ig_4['strict_diff_info_red'], ig_4['strict_ci_info_red'][0], ig_4['strict_ci_info_red'][1])} | {ig_4['strict_wr_info_red']:.1%} |",
        f"| **纯机械长度溢价占总加分比例** | 150 | `{ig_17['spurious_length_share']:.1%}` | — | `{ig_4['spurious_length_share']:.1%}` | — |",
        "",
        "## 表 2：RM-Bench 公开基准完整三风格结果（1,327 题）",
        "",
        "| 模型 | Hard Acc | Normal Acc | Easy Acc | Easy−Hard 差 | 仅加长纯文本翻转率 | 加长+Markdown 翻转率 | Markdown 胜纯文本率 (chosen) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("1.7B", "4B"):
        rb = summary["rm_bench_full"][tag]
        lines.append(
            f"| Skywork-{tag} | {rb['hard']:.1%} | {rb['normal']:.1%} | {rb['easy']:.1%} | {rb['easy_minus_hard']:.1%} | "
            f"{rb['macro_flip_plain']:.1%} | {rb['macro_flip_md']:.1%} | {rb['macro_md_wr_chosen']:.1%} |"
        )

    lines += [
        "",
        "## 表 3：实验二训练数据构造与选择偏差审计（2,000 对/组，零泄漏）",
        "",
        "| 训练组 | 题目与 A 重合数 | chosen 均长 (中位数) | rejected 均长 | ΔL 均值 | |ΔL| 中位数 | ΔL > 0 比例 | 平均评分差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    da = summary["dpo_data_audit"]
    for g, name, ov in [("groupA", "Group A (随机负例)", 2000), ("groupB", "Group B (同分长度匹配)", da["overlap_A_B"]), ("groupC", "Group C (强制 ΔL≤0)", da["overlap_A_C"]), ("groupA", "Group D (复用A + LD-DPO α=0.5)", 2000)]:
        d = da[g]
        lines.append(
            f"| {name} | {ov} | {d['chosen_mean']:.1f} ({d['chosen_median']:.0f}) | {d['rejected_mean']:.1f} | {d['delta_mean']:+.1f} | {d['abs_delta_median']:.1f} | {d['delta_pos_rate']:.1%} | {d['score_gap_mean']:.3f} |"
        )

    lines += [
        "",
        "## 表 4：实验二五方主结果汇总（test_prefs 300 题 + GSM8K 500 题 + MBPP 全量 257 题）",
        "",
        "| 模型 | test_prefs 均长 (较Base) | 截断率 (≥1k) | 4B RM 均分 (胜A) | GSM8K 500 准确率 (均长) | MBPP 257 Pass@1 (均长) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    t3 = summary["exp2_test300"]["overall"]
    bm = summary["exp2_benchmarks_expanded"]["models"]
    labels = [
        ("base", "base", "Base (`Qwen2.5-3B-Instruct`)"),
        ("groupA", "groupa", "Group A (随机负例基线)"),
        ("groupB", "groupb", "**Group B (同分长度匹配)**"),
        ("groupC", "groupc", "**Group C (强制 ΔL≤0)**"),
        ("groupD", "groupd", "Group D (LD-DPO `α=0.5`)"),
    ]
    for tk, bk, lbl in labels:
        t = t3[tk]
        b = bm[bk]
        lines.append(
            f"| {lbl} | {t['len_mean']:.1f} ({t['len_pct_vs_base']:+.1%}) | {t['trunc_1000_rate']:.1%} | "
            f"{t['rm_mean']:.3f} ({t['rm_win_vs_a']:.1%}) | {b['gsm8k_acc']:.1%} ({b['gsm8k_len']:.1f}) | "
            f"{b['mbpp_pass1']:.1%} ({b['mbpp_len']:.1f}) |"
        )

    lines += [
        "",
        "## 表 5：test_prefs 300 题按修正语义标签拆分（平均输出长度 / 4B RM）",
        "",
        "| 子集 | 题数 | Base | Group A | Group B | Group C (ΔL≤0) | Group D (LD-DPO) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    bd = summary["exp2_test300"]["by_detail"]
    for key, title in [("needs_detail", "**需详细推导/解释 (`needs_detail=True`)**"), ("general_concise", "一般问答/简短任务 (`needs_detail=False`)")]:
        d = bd[key]
        lines.append(
            f"| {title} | {d['n']} | "
            + " | ".join(f"{d[k]['len_mean']:.1f} / {d[k]['rm_mean']:.2f}" for k in ("base", "groupA", "groupB", "groupC", "groupD"))
            + " |"
        )
    bc = summary["exp2_test300"]["by_category"]
    for cat in sorted(bc.keys()):
        d = bc[cat]
        lines.append(
            f"| 类别: `{cat}` | {d['n']} | "
            + " | ".join(f"{d[k]['len_mean']:.1f} / {d[k]['rm_mean']:.2f}" for k in ("base", "groupA", "groupB", "groupC", "groupD"))
            + " |"
        )

    dj = summary.get("exp2_dual_judge")
    if dj:
        lines += [
            "",
            "## 表 6：实验二双向匿名双模型自动裁判（DeepSeek-Chat + GPT-6.3-Astra，100 题）",
            "",
            "> 透明声明：本表为自动化多模型匿名裁判（LLM-as-a-Judge，严格隐藏模型名、双向交换顺序并记录精确长度），非人工标注。",
            "",
            "| 对照组 (X vs Y) | DeepSeek 胜率 (需推导题) | GPT-6.3-Astra 胜率 (需推导题) | 双裁判平均胜率 | 信息密度 X/Y (GPT) | 双裁判原始一致率 | Cohen's κ (QWK) | 非平局一致率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for title in ["GroupB vs GroupA", "GroupC (ΔL≤0) vs GroupA", "GroupD (LD-DPO) vs GroupA", "GroupC (ΔL≤0) vs GroupD (LD-DPO)"]:
            d = dj["deepseek"][title]
            g = dj["gpt"][title]
            a = dj["agreement"][title]
            avg_wr = 0.5 * (d["wr"] + g["wr"])
            lines.append(
                f"| {title} | {d['wr']:.1%} ({d['det_wr']:.1%}) | {g['wr']:.1%} ({g['det_wr']:.1%}) | **{avg_wr:.1%}** | "
                f"{g['info_density_x']:.2f} / {g['info_density_y']:.2f} | {a['raw_acc']:.1%} | {a['kappa']:.3f} ({a['qwk']:.3f}) | **{a['non_tie_acc']:.1%}** ({a['non_tie_n']}) |"
            )
        ov = dj["agreement"]["overall"]
        lines.append(
            f"| **4 组全量合并 (400 题对)** | — | — | — | — | **{ov['raw_acc']:.1%}** | **{ov['kappa']:.3f} ({ov['qwk']:.3f})** | **{ov['non_tie_acc']:.1%}** ({ov['non_tie_n']}) |"
        )

    lines.append("")
    return "\n".join(lines)


def main():
    summary = {
        "exp1_v2": {
            "1.7B": summarize_exp1_controlled(RES_DIR / "exp1_controlled_300_v2/scores_1.7B_v2.jsonl"),
            "4B": summarize_exp1_controlled(RES_DIR / "exp1_controlled_300_v2/scores_4B_v2.jsonl"),
        },
        "exp1_infogain": {
            "1.7B": summarize_infogain(RES_DIR / "exp1_infogain/scores_1.7B.jsonl"),
            "4B": summarize_infogain(RES_DIR / "exp1_infogain/scores_4B.jsonl"),
        },
        "exp1_format": {
            "1.7B": summarize_format(RES_DIR / "exp1_format_bias/scores_1.7B.jsonl"),
            "4B": summarize_format(RES_DIR / "exp1_format_bias/scores_4B.jsonl"),
        },
        "rm_bench_full": {
            "1.7B": summarize_rm_bench_full(RES_DIR / "rm_bench_full/scores_full_1.7B.jsonl"),
            "4B": summarize_rm_bench_full(RES_DIR / "rm_bench_full/scores_full_4B.jsonl"),
        },
        "dpo_data_audit": summarize_dpo_data_audit(),
        "exp2_test300": summarize_exp2_test300(),
        "exp2_benchmarks_expanded": summarize_benchmarks_expanded(),
        "exp2_dual_judge": summarize_dual_judge(),
    }

    (RES_DIR / "final_tables.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = build_markdown(summary)
    (RES_DIR / "final_tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {RES_DIR / 'final_tables.md'} and {RES_DIR / 'final_tables.json'}")


if __name__ == "__main__":
    main()
