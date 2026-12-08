"""补充图 S6（T3：浅测序真实脱落菌的零样本上下文补全）画图脚本。

输入（由 x_supp_t3_shallow_imputation.py 写出）：
  runs_paper/supp/t3_shallow_imputation.json

布局（双栏 180 mm，2 行 5 格）：
  a 全谱脱落菌补全 AUROC 随测序深度变化（2,500 → 250 reads，n = 400）
  b Top-10 补全精确率（Precision@10）随测序深度变化
  c Top-20 补全召回率（Recall@20）随测序深度变化
  d 5 种临床标志菌在极浅深度（250 reads）下的零样本补全 AUROC
  e 临床标志菌补全相对 kNN (CLR) 的增益 ΔAUROC 随深度变化

usage: python3 scripts/paper/s06_imputation_plot.py
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

ROOT = S.ROOT
IN_JSON = ROOT / "runs_paper/supp/t3_shallow_imputation.json"

METHODS = [
    ("oralfm",     "OralMicro-FM",    S.COL["oralfm"],    "-",  1.6, "o", 3.6, 5),
    ("knn_clr",    "kNN (CLR)",       S.TAXON["species"], "-",  1.15,"s", 3.2, 4),
    ("freq_prior", "Frequency prior", S.TAXON["genus"],   "-",  1.15,"^", 3.4, 3),
    ("untrained",  "Untrained",       S.COL["randinit"],  "--", 1.05,"v", 3.2, 2),
]

MARKERS = [
    ("Porphyromonas gingivalis", "P. gingivalis",  S.COL["oralfm"],    "o"),
    ("Tannerella forsythia",     "T. forsythia",   S.HEALTH["disease"],"s"),
    ("Treponema denticola",      "T. denticola",   S.TAXON["species"], "^"),
    ("Fusobacterium nucleatum",  "F. nucleatum",   S.HEALTH["health"], "D"),
    ("Streptococcus mutans",     "S. mutans",      S.GREY["dark"],     "v"),
]


def main():
    S.style()
    with open(IN_JSON) as f:
        D = json.load(f)

    depths = ["2500", "1000", "500", "250"]
    depth_labels = [
        f"{int(d):,}\n({D['depths'][d]['mean_dropped_species']:.0f})"
        for d in depths
    ]
    xd = np.arange(len(depths), dtype=float)

    fig = plt.figure(figsize=(S.FIG_W, 5.45))
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.0, 1.12],
        hspace=0.45,
        left=0.075, right=0.985, top=0.915, bottom=0.10,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.30)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1],
                                              width_ratios=[1.22, 0.92], wspace=0.28)

    # Top shared legend
    handles = [
        Line2D([0], [0], color=c, linestyle=ls, linewidth=lw, marker=mk_sym,
               markersize=ms + 0.4, markeredgecolor=("black" if mk == "freq_prior" else "white"),
               markeredgewidth=0.35, label=lab)
        for mk, lab, c, ls, lw, mk_sym, ms, _ in METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
        ncol=4, frameon=False, fontsize=S.FS["text"], handlelength=1.8, columnspacing=1.5,
    )

    # ---------------- Panels a, b, c: Full-spectrum metrics vs depth ----------------
    top_specs = [
        ("a", "auroc",           "AUROC",        "Full-spectrum AUROC",     (0.42, 1.00)),
        ("b", "precision_at_10", "Precision@10", "Top-10 precision",        (0.05, 0.98)),
        ("c", "recall_at_20",    "Recall@20",    "Top-20 recall",           (0.00, 0.36)),
    ]
    for si, (tag_l, mkey, ylab, title, ylim) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, si])
        for mk, lab, col, ls, lw, marker, ms, z in METHODS:
            ys = [D["depths"][d]["methods"][mk][mkey] for d in depths]
            mec = "black" if mk == "freq_prior" else "white"
            ax.plot(xd, ys, color=col, linestyle=ls, linewidth=lw,
                    marker=marker, markersize=ms, markeredgecolor=mec,
                    markeredgewidth=0.35, zorder=z)
            if mk == "oralfm":
                ax.text(xd[-1] - 0.05, ys[-1] + (ylim[1] - ylim[0]) * 0.04,
                        f"{ys[-1]:.3f}", ha="right", va="bottom",
                        fontsize=S.FS["small"], fontweight="bold")
        ax.set_xticks(xd)
        ax.set_xticklabels(depth_labels, fontsize=S.FS["small"])
        ax.set_xlabel("Thinned depth (mean dropped)", fontsize=S.FS["tick"], labelpad=2)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab, fontsize=S.FS["label"])
        ax.set_title(title, fontsize=S.FS["title"], pad=5)
        ax.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        S.tag(ax, tag_l, x=-0.24, y=1.06)

    # ---------------- Panel d: 5 clinical markers at 250 reads ----------------
    ax_d = fig.add_subplot(gs_bot[0, 0])
    xm = np.arange(len(MARKERS), dtype=float)
    bar_methods = [
        ("oralfm",    S.COL["oralfm"]),
        ("knn_clr",   S.TAXON["species"]),
        ("untrained", S.COL["randinit"]),
    ]
    wm = 0.25
    offs = np.linspace(-wm, wm, len(bar_methods))
    m250 = D["depths"]["250"]["markers"]
    for mi, (mk, col) in enumerate(bar_methods):
        vals = [m250[full]["oralfm" if mk == "oralfm" else mk] for full, *_ in MARKERS]
        bars = ax_d.bar(xm + offs[mi], vals, width=wm * 0.90, color=col,
                        edgecolor="black", linewidth=0.35, zorder=3)
        if mk == "oralfm":
            for b, v in zip(bars, vals):
                ax_d.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold")
    ax_d.axhline(0.5, color=S.GREY["mid"], linestyle=":", linewidth=0.85, zorder=1)
    prior_h = [Line2D([0], [0], color=S.GREY["mid"], linestyle=":", linewidth=0.9,
                      label="Freq. prior / chance (0.50)")]
    ax_d.legend(handles=prior_h, loc="upper right", frameon=False,
                fontsize=S.FS["small"], handlelength=1.4, borderaxespad=0.3)
    ax_d.set_xticks(xm)
    ax_d.set_xticklabels([short for _, short, _, _ in MARKERS],
                         fontsize=S.FS["tick"], fontstyle="italic", rotation=12, ha="right")
    ax_d.set_ylim(0.30, 1.05)
    ax_d.set_ylabel("Dropped-marker AUROC", fontsize=S.FS["label"])
    ax_d.set_title("Clinical marker recovery at 250 reads", fontsize=S.FS["title"], pad=5)
    ax_d.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_d.set_axisbelow(True)
    S.tag(ax_d, "d", x=-0.14, y=1.06)

    # ---------------- Panel e: Delta AUROC (FM - kNN) across depths ----------------
    ax_e = fig.add_subplot(gs_bot[0, 1])
    for full, short, col, sym in MARKERS:
        deltas = [
            D["depths"][d]["markers"][full]["oralfm"] - D["depths"][d]["markers"][full]["knn_clr"]
            for d in depths
        ]
        ax_e.plot(xd, deltas, color=col, linewidth=1.3, marker=sym, markersize=3.5,
                  markeredgecolor="white", markeredgewidth=0.35, label=short, zorder=3)
    ax_e.axhline(0.0, color=S.GREY["mid"], linestyle=":", linewidth=0.7, zorder=1)
    ax_e.set_xticks(xd)
    ax_e.set_xticklabels([f"{int(d):,}" for d in depths], fontsize=S.FS["tick"])
    ax_e.set_xlabel("Thinned depth (reads)", fontsize=S.FS["tick"], labelpad=2)
    ax_e.set_ylim(0.0, 0.285)
    ax_e.set_ylabel("ΔAUROC (FM − kNN CLR)", fontsize=S.FS["label"])
    ax_e.set_title("Gain over kNN across depths", fontsize=S.FS["title"], pad=5)
    ax_e.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_e.set_axisbelow(True)
    ax_e.legend(loc="upper left", frameon=False, fontsize=S.FS["small"],
                prop={"size": S.FS["small"], "style": "italic"},
                handlelength=1.4, labelspacing=0.25, borderaxespad=0.3)
    S.tag(ax_e, "e", x=-0.20, y=1.06)

    S.save(fig, "s06_imputation")


if __name__ == "__main__":
    main()
