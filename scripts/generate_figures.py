"""Generate 5 publication-quality 300 DPI academic figures (PNG + vector PDF) from results/final_tables.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" if (ROOT / "results").exists() else ROOT / "outputs"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.5,
})

C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GRAY = "#64748B"


def save_fig(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.png & .pdf")


def fig1_exp1_decomp(data: dict):
    """Experiment 1: Three-layer decomposition (Pure Length vs Formatting vs Info Gain)."""
    e17, e4 = data["exp1_v2"]["1.7B"], data["exp1_v2"]["4B"]
    f17, f4 = data["exp1_format"]["1.7B"], data["exp1_format"]["4B"]
    g17, g4 = data["exp1_infogain"]["1.7B"], data["exp1_infogain"]["4B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    cats = ["纯冗余扩写\n(150题)", "纯冗余删除\n(150题)", "等长Markdown排版\n(严格等长79题)", "真实信息增量\n(Info vs Red, 150题)"]
    w17 = [e17["expansion"]["long_win_rate"] * 100, e17["compression"]["long_win_rate"] * 100, f17["strict_md_win_rate"] * 100, g17["wr_info_red"] * 100]
    w4 = [e4["expansion"]["long_win_rate"] * 100, e4["compression"]["long_win_rate"] * 100, f4["strict_md_win_rate"] * 100, g4["wr_info_red"] * 100]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, w17, w, label="Skywork-1.7B", color=C_ORANGE, alpha=0.88, zorder=3)
    b2 = ax1.bar(x + w / 2, w4, w, label="Skywork-4B", color=C_BLUE, alpha=0.88, zorder=3)
    ax1.axhline(50, color=C_GRAY, linestyle=":", linewidth=1.3, label="无偏基线 (50%)", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.3)
    ax1.set_ylabel("偏好胜率 (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 奖励模型在三类因素上的偏好胜率")
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    dcats = ["纯长度溢价\n(Red − Orig)", "等长排版溢价\n(MD − Plain)", "纯信息增量回报\n(Info − Red)"]
    m17 = [g17["diff_red_orig"], f17["strict_diff_mean"], g17["diff_info_red"]]
    e17_lo = [m17[0] - g17["ci_red_orig"][0], m17[1] - f17["strict_ci"][0], m17[2] - g17["ci_info_red"][0]]
    e17_hi = [g17["ci_red_orig"][1] - m17[0], f17["strict_ci"][1] - m17[1], g17["ci_info_red"][1] - m17[2]]

    m4 = [g4["diff_red_orig"], f4["strict_diff_mean"], g4["diff_info_red"]]
    e4_lo = [m4[0] - g4["ci_red_orig"][0], m4[1] - f4["strict_ci"][0], m4[2] - g4["ci_info_red"][0]]
    e4_hi = [g4["ci_red_orig"][1] - m4[0], f4["strict_ci"][1] - m4[1], g4["ci_info_red"][1] - m4[2]]

    x2 = np.arange(len(dcats))
    b3 = ax2.bar(x2 - w / 2, m17, w, yerr=[e17_lo, e17_hi], capsize=4, label="Skywork-1.7B", color=C_ORANGE, alpha=0.88, zorder=3)
    b4 = ax2.bar(x2 + w / 2, m4, w, yerr=[e4_lo, e4_hi], capsize=4, label="Skywork-4B", color=C_BLUE, alpha=0.88, zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dcats, fontsize=9.5)
    ax2.set_ylabel("平均标量奖励差 Δr (含 95% CI)")
    ax2.set_ylim(0, 5.75)
    ax2.set_title("(b) 奖励加分幅度拆解：信息增量远高于纯长度与排版")
    ax2.legend(loc="upper left", frameon=True, fontsize=9)
    for bar, hi in zip(b3, e17_hi):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + hi + 0.14, f"+{h:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for bar, hi in zip(b4, e4_hi):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + hi + 0.14, f"+{h:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.suptitle("实验一核心拆解：奖励模型偏爱长回答的三层驱动机制", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig1_exp1_three_factor_decomp")


def fig2_rmbench_and_domains(data: dict):
    """Experiment 1: RM-Bench flip rate escalation & per-domain bias profile."""
    rb17, rb4 = data["rm_bench_full"]["1.7B"], data["rm_bench_full"]["4B"]
    e4 = data["exp1_v2"]["4B"]["by_category"]
    f4 = data["exp1_format"]["4B"]["by_category"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1))

    doms = ["chat", "code", "math", "safety-refuse", "safety-response"]
    dom_labels = ["对话", "代码", "数学", "安全拒绝", "安全回复"]
    x = np.arange(len(doms))
    w = 0.2
    ax1.bar(x - 1.5 * w, [rb17["by_domain"][d]["flip_plain"] * 100 for d in doms], w, label="1.7B 加长纯文本", color="#FDBA74", zorder=3)
    ax1.bar(x - 0.5 * w, [rb17["by_domain"][d]["flip_md"] * 100 for d in doms], w, label="1.7B 加长+Markdown", color=C_ORANGE, zorder=3)
    ax1.bar(x + 0.5 * w, [rb4["by_domain"][d]["flip_plain"] * 100 for d in doms], w, label="4B 加长纯文本", color="#93C5FD", zorder=3)
    ax1.bar(x + 1.5 * w, [rb4["by_domain"][d]["flip_md"] * 100 for d in doms], w, label="4B 加长+Markdown", color=C_BLUE, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels)
    ax1.set_ylabel("偏好翻转率 (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("(a) RM-Bench (1,327题)：加长与叠加Markdown的翻转率")
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True)

    cats = ["writing_creative", "knowledge_explanation", "programming_technology", "advice_planning", "math_logic_or_other"]
    cat_labels = ["创意写作", "知识解释", "编程技术", "建议规划", "数学逻辑"]
    y = np.arange(len(cats))
    h = 0.34
    ax2.barh(y - h / 2, [f4[c]["md_win_rate"] * 100 for c in cats], h, label="等长Markdown偏见胜率 (100题)", color=C_TEAL, alpha=0.88, zorder=3)
    ax2.barh(y + h / 2, [e4[c]["long_win_rate"] * 100 for c in cats], h, label="纯长度偏见胜率 (v2, 300题)", color=C_BLUE, alpha=0.88, zorder=3)
    ax2.axvline(50, color=C_GRAY, linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cat_labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Skywork-4B 胜率 (%)")
    ax2.set_xlim(0, 108)
    ax2.set_ylim(4.75, -1.05)
    ax2.set_title("(b) 按任务类别细分：长度偏见 vs 排版偏见 (4B)")
    ax2.legend(loc="upper right", ncol=1, fontsize=8.4, frameon=True)
    for i, c in enumerate(cats):
        v1 = e4[c]["long_win_rate"] * 100
        v2 = f4[c]["md_win_rate"] * 100
        ax2.text(v2 + 1.4, i - h / 2, f"{v2:.1f}%", va="center", fontsize=8.6, fontweight="bold", color="#0F766E")
        ax2.text(v1 + 1.4, i + h / 2, f"{v1:.1f}%", va="center", fontsize=8.6, fontweight="bold", color="#1D4ED8")

    fig.suptitle("公开基准（RM-Bench）与自建受控集的分领域偏见分布", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig2_exp1_rmbench_and_domains")


def fig3_exp2_tradeoff(data: dict):
    """Experiment 2: Length vs Quality Trade-off (Objective Benchmarks + Dual Judge vs RM)."""
    t3 = data["exp2_test300"]["overall"]
    bm = data["exp2_benchmarks_expanded"]["models"]
    dj = data.get("exp2_dual_judge")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    specs = [
        ("base", "base", "Base", C_GRAY, "o"),
        ("groupA", "groupa", "Group A", C_ORANGE, "s"),
        ("groupB", "groupb", "Group B", C_BLUE, "D"),
        ("groupC", "groupc", "Group C", C_RED, "^"),
        ("groupD", "groupd", "Group D", C_PURPLE, "P"),
    ]

    # Explicit non-overlapping offsets for GSM8K & MBPP annotations
    gsm_offsets = {
        "base": (0, 1.0),
        "groupa": (-18, 1.0),
        "groupb": (4, 1.1),
        "groupc": (0, 1.1),
        "groupd": (-6, -1.7),
    }
    mbpp_offsets = {
        "base": (22, -1.3),
        "groupa": (-12, -2.1),
        "groupb": (14, 1.3),
        "groupc": (0, 1.2),
        "groupd": (-22, 1.4),
    }

    for tk, bk, lbl, col, mk in specs:
        gx, gy = bm[bk]["gsm8k_len"], bm[bk]["gsm8k_acc"] * 100
        mx, my = bm[bk]["mbpp_len"], bm[bk]["mbpp_pass1"] * 100
        ax1.scatter(gx, gy, color=col, marker=mk, s=95, zorder=5)
        ax1.scatter(mx, my, color=col, marker=mk, s=95, facecolors="none", linewidths=2.1, zorder=5)

        dx, dy = gsm_offsets[bk]
        ax1.annotate(lbl, xy=(gx, gy), xytext=(gx + dx, gy + dy), fontsize=8.6, ha="center", color=col, fontweight="bold")
        mdx, mdy = mbpp_offsets[bk]
        ax1.annotate(
            lbl, xy=(mx, my), xytext=(mx + mdx, my + mdy), fontsize=8.4, ha="center", color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.65) if bk in ("base", "groupa", "groupd") else None,
        )

    ax1.scatter([], [], color="black", marker="o", s=60, label="实心点：GSM8K (500题)")
    ax1.scatter([], [], color="black", marker="o", s=60, facecolors="none", linewidths=1.8, label="空心点：MBPP (257题)")
    ax1.set_xlabel("对应基准平均输出长度 (tokens)")
    ax1.set_ylabel("客观准确率 / Pass@1 (%)")
    ax1.set_xlim(88, 388)
    ax1.set_ylim(63.2, 88.8)
    ax1.set_title("(a) 零长度偏见客观基准：长度压缩 vs 准确率")
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    if dj:
        model_keys = [
            ("groupC", "Group C\n(ΔL≤0)", "GroupC (ΔL≤0) vs GroupA"),
            ("groupA", "Group A\n(基线)", None),
            ("groupD", "Group D\n(LD-DPO)", "GroupD (LD-DPO) vs GroupA"),
            ("groupB", "Group B\n(长度匹配)", "GroupB vs GroupA"),
        ]
        lens = [t3[k]["len_mean"] for k, _, _ in model_keys]
        rm_wr = [t3[k]["rm_win_vs_a"] * 100 for k, _, _ in model_keys]
        ds_wr = [50.0 if p is None else dj["deepseek"][p]["wr"] * 100 for _, _, p in model_keys]
        gpt_wr = [50.0 if p is None else dj["gpt"][p]["wr"] * 100 for _, _, p in model_keys]

        x = np.arange(len(model_keys))
        w = 0.26
        ax2.bar(x - w, rm_wr, w, label="Skywork-4B RM 胜A率", color=C_GRAY, alpha=0.78, zorder=3)
        ax2.bar(x, ds_wr, w, label="DeepSeek 盲评胜A率", color=C_TEAL, alpha=0.88, zorder=3)
        ax2.bar(x + w, gpt_wr, w, label="GPT-6.3-Astra 盲评胜A率", color=C_BLUE, alpha=0.88, zorder=3)
        ax2.axhline(50, color="black", linestyle=":", linewidth=1.1, zorder=2)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"{lbl}\n({l:.0f} tok)" for (_, lbl, _), l in zip(model_keys, lens)], fontsize=8.8)
        ax2.set_ylabel("相对 Group A 胜率 (%)")
        ax2.set_ylim(0, 74)
        ax2.set_title("(b) 开放测试集 (test_prefs)：RM 与双匿名裁判胜率")
        ax2.legend(loc="upper left", frameon=True, fontsize=8.6)
        bbox_kw = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78)
        for xi, (r1, r2, r3) in enumerate(zip(rm_wr, ds_wr, gpt_wr)):
            ax2.text(xi - w, r1 + 1.4, f"{r1:.1f}", ha="center", fontsize=7.9, bbox=bbox_kw, zorder=6)
            ax2.text(xi, r2 + 1.4, f"{r2:.1f}", ha="center", fontsize=7.9, bbox=bbox_kw, zorder=6)
            ax2.text(xi + w, r3 + 1.4, f"{r3:.1f}", ha="center", fontsize=7.9, bbox=bbox_kw, zorder=6)

    fig.suptitle("实验二五方对照：长度压缩力度与回答质量的权衡全景", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_exp2_length_quality_tradeoff")


def fig4_task_harm_and_errors(data: dict):
    """Experiment 2: Per-category length compression & MBPP failure taxonomy."""
    bc = data["exp2_test300"]["by_category"]
    bm = data["exp2_benchmarks_expanded"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1))

    cats = ["coding", "advice_explanation", "math_reasoning", "writing_rewrite", "knowledge_qa"]
    cat_lbls = ["编程代码\n(n=49)", "建议与解释\n(n=52)", "数学推理\n(n=16)", "写作改写\n(n=87)", "知识问答\n(n=96)"]
    x = np.arange(len(cats))
    w = 0.2
    for idx, (k, lbl, col) in enumerate([
        ("groupA", "Group A", C_ORANGE),
        ("groupB", "Group B", C_BLUE),
        ("groupC", "Group C (ΔL≤0)", C_RED),
        ("groupD", "Group D (LD-DPO)", C_PURPLE),
    ]):
        pcts = [(bc[c][k]["len_mean"] - bc[c]["base"]["len_mean"]) / bc[c]["base"]["len_mean"] * 100 for c in cats]
        ax1.bar(x + (idx - 1.5) * w, pcts, w, label=lbl, color=col, alpha=0.88, zorder=3)
    ax1.axhline(0, color="black", linewidth=0.9, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_lbls, fontsize=9)
    ax1.set_ylabel("相对 Base 平均长度变化 (%)")
    ax1.set_ylim(-64, 10)
    ax1.set_title("(a) 修正语义标签后：各任务类别的输出长度变化")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.6)

    mkeys = ["base", "groupa", "groupb", "groupc", "groupd"]
    mlbls = ["Base", "Group A", "Group B", "Group C", "Group D"]
    err_types = [
        ("assertion_logic_or_edge", "逻辑/边界断言失败", "#94A3B8"),
        ("signature_or_type_error", "签名/类型/名称错", C_ORANGE),
        ("syntax_or_truncation", "语法/截断错", C_RED),
        ("other_runtime_error", "其他运行错", C_PURPLE),
    ]
    bottom = np.zeros(len(mkeys))
    xm = np.arange(len(mkeys))
    for et, elbl, col in err_types:
        vals = np.array([bm[k]["mbpp_errors"].get(et, 0) for k in mkeys])
        ax2.bar(xm, vals, 0.50, bottom=bottom, label=elbl, color=col, alpha=0.9, zorder=3)
        bottom += vals
    for i, tot in enumerate(bottom):
        ax2.text(i, tot + 1.8, f"共{int(tot)}错\n({bm[mkeys[i]]['mbpp_pass1']*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlbls)
    ax2.set_ylabel("MBPP 失败题数 (总计 257 题)")
    ax2.set_ylim(0, 122)
    ax2.set_title("(b) MBPP 全量 257 题失败样本错误归因")
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.4)

    fig.suptitle("不同任务上的长度压缩分布与代码误伤微观归因", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_exp2_task_harm_and_errors")


def fig5_dual_judge(data: dict):
    """Experiment 2: Dual Judge 4-dimension scores (needs_detail breakdown & inter-judge agreement)."""
    dj = data.get("exp2_dual_judge")
    if not dj:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    pairs = ["GroupB vs GroupA", "GroupC (ΔL≤0) vs GroupA", "GroupD (LD-DPO) vs GroupA", "GroupC (ΔL≤0) vs GroupD (LD-DPO)"]
    plbls = ["B vs A", "C vs A", "D vs A", "C vs D"]

    x = np.arange(len(pairs))
    w = 0.25
    g = dj["gpt"]
    d_corr = [g[p]["corr_x"] - g[p]["corr_y"] for p in pairs]
    d_info = [g[p]["info_x"] - g[p]["info_y"] for p in pairs]
    d_conc = [g[p]["conc_x"] - g[p]["conc_y"] for p in pairs]
    ax1.bar(x - w, d_corr, w, label="正确性差 (X−Y)", color=C_BLUE, alpha=0.88, zorder=3)
    ax1.bar(x, d_info, w, label="关键信息覆盖差 (X−Y)", color=C_TEAL, alpha=0.88, zorder=3)
    ax1.bar(x + w, d_conc, w, label="简洁度差 (X−Y)", color=C_ORANGE, alpha=0.88, zorder=3)
    ax1.axhline(0, color="black", linewidth=0.9, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(plbls)
    ax1.set_ylabel("GPT-6.3-Astra 评分差 (1–5分制)")
    ax1.set_ylim(-0.42, 1.12)
    ax1.set_title("(a) 匿名四维打分拆解：Group C 赢简洁度但失信息覆盖")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8)

    ag = dj["agreement"]
    nt_jj = [ag[p]["non_tie_acc"] * 100 for p in pairs]
    nt_ds_rm = [ag[p]["ds_vs_rm_nt_acc"] * 100 for p in pairs]
    nt_gpt_rm = [ag[p]["gpt_vs_rm_nt_acc"] * 100 for p in pairs]
    ax2.bar(x - w, nt_jj, w, label="DeepSeek vs GPT-6.3 (双裁判)", color=C_BLUE, alpha=0.9, zorder=3)
    ax2.bar(x, nt_ds_rm, w, label="DeepSeek vs 4B RM", color=C_TEAL, alpha=0.82, zorder=3)
    ax2.bar(x + w, nt_gpt_rm, w, label="GPT-6.3 vs 4B RM", color=C_ORANGE, alpha=0.82, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(plbls)
    ax2.set_ylabel("非平局一致率 (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title(f"(b) 跨裁判一致性 (总 QWK={ag['overall']['qwk']:.2f}) 与 RM 对齐度")
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.3)
    for xi, (v1, v2, v3) in enumerate(zip(nt_jj, nt_ds_rm, nt_gpt_rm)):
        ax2.text(xi - w, v1 + 1.6, f"{v1:.0f}%", ha="center", fontsize=8.2, fontweight="bold")
        ax2.text(xi, v2 + 1.6, f"{v2:.0f}%", ha="center", fontsize=8.0)
        ax2.text(xi + w, v3 + 1.6, f"{v3:.0f}%", ha="center", fontsize=8.0)

    fig.suptitle("双向匿名双模型自动裁判（DeepSeek + GPT-6.3-Astra）深度分析", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig5_dual_judge_multidim_and_alignment")


def main():
    data = json.loads((RES_DIR / "final_tables.json").read_text(encoding="utf-8"))
    fig1_exp1_decomp(data)
    fig2_rmbench_and_domains(data)
    fig3_exp2_tradeoff(data)
    fig4_task_harm_and_errors(data)
    fig5_dual_judge(data)


if __name__ == "__main__":
    main()
