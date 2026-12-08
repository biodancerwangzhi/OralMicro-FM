"""补充图 S3（T1：整样本向量跨队列去偏定量 + 零样本跨研究相似患者检索）画图脚本。

输入（由 x_supp_t1_retrieval_debias.py 写出）：
  runs_paper/supp/t1_retrieval_debias.json

布局（双栏 180 mm，2 行 4 格）：
  a 口腔部位无监督 10-NN 纯度（全量 / 跨研究 / 跨 V 区，n=4,000, 551 研究）
  b 技术混淆与批次混合定量（研究混合率 ↑ / V 区混合率 ↑ / 测序深度 PC1 |ρ| ↓）
  c 零样本留一研究（LOSO）相似患者检索（k=10，5 项任务全景）
  d 检索近邻数 k 敏感性曲线（k ∈ {1, 5, 10, 20}：牙周炎、OSCC、宿主年龄）

usage: python3 scripts/paper/s03_retrieval_plot.py
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

ROOT = S.ROOT
IN_JSON = ROOT / "runs_paper/supp/t1_retrieval_debias.json"

METHODS = [
    ("oralfm",      "OralMicro-FM",  S.COL["oralfm"],    "-",  1.6, "o", 3.6, 5),
    ("clr_species", "CLR (species)", S.TAXON["species"], "-",  1.1, "s", 3.1, 4),
    ("clr_genus",   "CLR (genus)",   S.TAXON["genus"],   "-",  1.1, "^", 3.4, 3),
    ("untrained",   "Untrained",     S.COL["randinit"],  "--", 1.0, "v", 3.1, 2),
]


def main():
    S.style()
    with open(IN_JSON) as f:
        D = json.load(f)

    deb = D["debias"]["site"]["methods"]
    ret = D["retrieval"]

    fig = plt.figure(figsize=(S.FIG_W, 5.45))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.08],
        width_ratios=[1.0, 1.05],
        hspace=0.44, wspace=0.28,
        left=0.075, right=0.985, top=0.915, bottom=0.095,
    )

    # Top shared legend
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=lab)
               for _, lab, c, *_ in METHODS]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
        ncol=4, frameon=False, fontsize=S.FS["text"], handlelength=1.4, columnspacing=1.5,
    )

    # ---------------- Panel a: Bio-conservation (site 10-NN purity) ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    metrics_a = [
        ("site_10nn_purity",              "All 10-NN"),
        ("site_10nn_cross_study_purity",  "Cross-study\n10-NN"),
        ("site_10nn_cross_region_purity", "Cross-V-region\n10-NN"),
    ]
    x = np.arange(len(metrics_a), dtype=float)
    w = 0.19
    offs = np.linspace(-1.5 * w, 1.5 * w, len(METHODS))
    for mi, (mk, mlab, col, *_) in enumerate(METHODS):
        vals = [deb[mk][k] for k, _ in metrics_a]
        bars = ax_a.bar(x + offs[mi], vals, width=w * 0.92, color=col,
                        edgecolor="black", linewidth=0.35, zorder=3)
        if mk == "oralfm":
            for b, v in zip(bars, vals):
                ax_a.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                          ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lab for _, lab in metrics_a], fontsize=S.FS["tick"])
    ax_a.set_ylim(0.0, 0.84)
    ax_a.set_ylabel("Site 10-NN purity", fontsize=S.FS["label"])
    ax_a.set_title("Unsupervised site conservation (n = 4,000)", fontsize=S.FS["title"], pad=5)
    ax_a.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    S.tag(ax_a, "a", x=-0.16, y=1.06)

    # ---------------- Panel b: Technical mixing & depth confounding ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    metrics_b = [
        ("study_10nn_mixing",  "Study mix\n(higher ↑)"),
        ("region_10nn_mixing", "V-region mix\n(higher ↑)"),
        ("depth_pc1_abs_rho",  "Depth PC1 |ρ|\n(lower ↓)"),
    ]
    x = np.arange(len(metrics_b), dtype=float)
    for mi, (mk, mlab, col, *_) in enumerate(METHODS):
        vals = [deb[mk][k] for k, _ in metrics_b]
        bars = ax_b.bar(x + offs[mi], vals, width=w * 0.92, color=col,
                        edgecolor="black", linewidth=0.35, zorder=3)
        if mk == "oralfm":
            for b, v in zip(bars, vals):
                ax_b.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lab for _, lab in metrics_b], fontsize=S.FS["tick"])
    ax_b.set_ylim(0.0, 0.96)
    ax_b.set_ylabel("Metric value", fontsize=S.FS["label"])
    ax_b.set_title("Batch mixing & depth confounding (551 studies)", fontsize=S.FS["title"], pad=5)
    ax_b.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_b.set_axisbelow(True)
    S.tag(ax_b, "b", x=-0.14, y=1.06)

    # ---------------- Panel c: Zero-shot LOSO patient retrieval (k=10) ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    tasks_c = [
        ("perio",  "Perio\n(AUROC)", "auroc"),
        ("oscc",   "OSCC\n(AUROC)",  "auroc"),
        ("caries", "Caries\n(AUROC)", "auroc"),
        ("site",   "Site\n(Acc.)",   "vote_acc"),
        ("age",    "Age\n(ρ)",       "spearman"),
    ]
    xc = np.arange(len(tasks_c), dtype=float)
    wc = 0.19
    offc = np.linspace(-1.5 * wc, 1.5 * wc, len(METHODS))
    for mi, (mk, mlab, col, *_) in enumerate(METHODS):
        vals = [ret[tk]["methods"][mk]["k10"][mkey] for tk, _, mkey in tasks_c]
        bars = ax_c.bar(xc + offc[mi], vals, width=wc * 0.90, color=col,
                        edgecolor="black", linewidth=0.35, zorder=3)
        if mk == "oralfm":
            for b, v in zip(bars, vals):
                ax_c.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold")
    ax_c.axhline(0.5, color=S.GREY["mid"], linestyle=":", linewidth=0.7, zorder=1)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lab for _, lab, _ in tasks_c], fontsize=S.FS["tick"])
    ax_c.set_ylim(0.40, 0.88)
    ax_c.set_ylabel("Zero-shot LOSO score (k = 10)", fontsize=S.FS["label"])
    ax_c.set_title("Leave-one-study-out patient retrieval", fontsize=S.FS["title"], pad=5)
    ax_c.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_c.set_axisbelow(True)
    S.tag(ax_c, "c", x=-0.16, y=1.06)

    # ---------------- Panel d: Sensitivity to k (3 sub-panels) ----------------
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 1], wspace=0.44)
    ks = [1, 5, 10, 20]
    xk = np.arange(len(ks), dtype=float)
    sub_tasks = [
        ("perio", "Periodontitis", "AUROC",      "auroc",    (0.56, 0.84)),
        ("oscc",  "OSCC",          "AUROC",      "auroc",    (0.46, 0.71)),
        ("age",   "Host age",      "Spearman ρ", "spearman", (0.36, 0.70)),
    ]
    for si, (tk, title, ylab, mkey, ylim) in enumerate(sub_tasks):
        ax = fig.add_subplot(sub_gs[0, si])
        for mk, mlab, col, ls, lw, marker, ms, z in METHODS:
            ys = [ret[tk]["methods"][mk][f"k{k}"][mkey] for k in ks]
            mec = "black" if mk == "clr_genus" else "white"
            ax.plot(xk, ys, color=col, linestyle=ls, linewidth=lw,
                    marker=marker, markersize=ms, markeredgecolor=mec,
                    markeredgewidth=0.35, zorder=z)
        ax.set_xticks(xk)
        ax.set_xticklabels([str(k) for k in ks], fontsize=S.FS["tick"])
        ax.set_xlabel("k", fontsize=S.FS["tick"], labelpad=2)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=S.FS["text"], fontweight="bold", pad=4)
        if si == 0:
            ax.set_ylabel("AUROC / ρ", fontsize=S.FS["label"])
            S.tag(ax, "d", x=-0.46, y=1.06)
        ax.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

    S.save(fig, "s03_retrieval")


if __name__ == "__main__":
    main()
