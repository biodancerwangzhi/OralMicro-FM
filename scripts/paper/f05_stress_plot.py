"""图 5（16S 部署鲁棒性与跨 V 区泛化压力测试 vs CLR 基线）的画图脚本：只读汇总好的 JSON，不训练、不评测。

输入（由 x_f08_stress_pilot.py 写出）：
  runs_paper/f08/pilot_stress.json

面板布局（3 行 4 格，双栏 180 mm）：
  a 测序深度抽稀（full -> 2,500 -> 1,000 -> 500 -> 250 reads）：4 个核心任务（部位、牙周炎、OSCC、年龄），
    全深度训练集拟合探针、抽稀测试折评估（5 折 fold_grp 跨研究交叉验证）
  b 随机物种/属缺失（0% -> 25% -> 50% -> 75% taxa dropout）：同上 4 任务，完整训练集拟合探针、缺失测试折评估
  c 极端扰动下的性能衰减（Δ = 扰动后 − 完整基线，越接近 0 越稳健）：对比 250 reads 与 75% 缺失
  d 跨 V 区零样本迁移（V3–V4 → V4 与 V4 → V3–V4，严格剔除双区重叠研究）：4 任务 × 5 方法横向点图

usage: python f05_stress_plot.py [--dir 结果目录]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

ROOT = S.ROOT
DEFAULT_DIR = ROOT / "runs_paper/f08"

TASKS = [
    ("site",  "Oral site",     "Macro-AUROC", "macro_auroc"),
    ("perio", "Periodontitis", "AUROC",       "auroc"),
    ("oscc",  "OSCC",          "AUROC",       "auroc"),
    ("age",   "Host age",      "Spearman ρ",  "spearman"),
]

METHODS = [
    ("oralfm",          "OralMicro-FM",  S.COL["oralfm"],    "-",  1.65, "o", 3.8, 6),
    ("rank_hybrid_xgb", "Rank+XGB",      "#D97706",          ":",  1.25, "P", 3.5, 5),
    ("clr_hybrid",      "CLR (hybrid)",  S.GREY["dark"],     "-.", 1.05, "D", 3.0, 4),
    ("clr_species",     "CLR (species)", S.TAXON["species"], "-",  1.05, "s", 3.1, 3),
    ("clr_genus",       "CLR (genus)",   S.TAXON["genus"],   "-",  1.10, "^", 3.5, 2),
    ("untrained",       "Untrained",     S.COL["randinit"],  "--", 1.00, "v", 3.1, 2),
]

DEPTH_KEYS = ["full", "2500", "1000", "500", "250"]
DEPTH_LABS = ["Full", "2.5k", "1k", "500", "250"]
DROP_KEYS = ["0%", "25%", "50%", "75%"]
DROP_LABS = ["0%", "25%", "50%", "75%"]


def _val(rec, mkey):
    return float(rec[mkey])


def draw_curve_row(axs, data_dict, xkeys, xlabs, xlabel_text, row_tag, extreme_label, y_lims):
    """Draw a 4-column degradation curve row (Panel a or Panel b)."""
    xs = np.arange(len(xkeys), dtype=float)
    for col_i, (ax, (tk, tlab, ylab, mkey), ylim) in enumerate(zip(axs, TASKS, y_lims)):
        for mk, mlab, color, ls, lw, marker, ms, z in METHODS:
            ys = [_val(data_dict[xk][tk][mk], mkey) for xk in xkeys]
            mec = "black" if mk == "clr_genus" else "white"
            mew = 0.45 if mk == "clr_genus" else 0.35
            ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker=marker, markersize=ms,
                    markeredgecolor=mec, markeredgewidth=mew, zorder=z, clip_on=False)

        # Highlight gap vs CLR-hybrid and Rank+XGB at most extreme perturbation
        fm_end = _val(data_dict[xkeys[-1]][tk]["oralfm"], mkey)
        hyb_end = _val(data_dict[xkeys[-1]][tk]["clr_hybrid"], mkey)
        rk_end = _val(data_dict[xkeys[-1]][tk]["rank_hybrid_xgb"], mkey)
        ax.text(0.035, 0.05,
                f"At {extreme_label}:\n{fm_end - hyb_end:+.3f} vs CLR-hyb\n{fm_end - rk_end:+.3f} vs Rank+XGB",
                transform=ax.transAxes, fontsize=5.2, ha="left", va="bottom", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=S.GREY["light"], lw=0.5, alpha=0.93),
                zorder=8)

        ax.set_title(tlab, fontsize=S.FS["title"], fontweight="bold", pad=4)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabs, fontsize=S.FS["tick"])
        ax.set_xlabel(xlabel_text, fontsize=S.FS["text"], labelpad=2)
        ax.set_ylabel(ylab, fontsize=S.FS["text"], labelpad=2)
        ax.set_xlim(-0.25, len(xkeys) - 0.75)
        ax.set_ylim(*ylim)
        ax.yaxis.grid(True, color=S.GREY["pale"], lw=0.45, zorder=0)
        ax.set_axisbelow(True)


def draw_panel_c(axs, D):
    """Panel c: Performance drop Δ = stressed - clean under 250 reads (left) and 75% dropout (right)."""
    bar_methods = [
        ("oralfm",          S.COL["oralfm"]),
        ("rank_hybrid_xgb", "#D97706"),
        ("clr_hybrid",      S.GREY["dark"]),
        ("clr_species",     S.TAXON["species"]),
        ("clr_genus",       S.TAXON["genus"]),
    ]
    specs = [
        ("Depth: 250 reads", D["depth_thinning"]["full"], D["depth_thinning"]["250"], (-0.33, 0.015)),
        ("Dropout: 75% taxa", D["taxon_dropout"]["0%"],   D["taxon_dropout"]["75%"],  (-0.48, 0.015)),
    ]
    n_m = len(bar_methods)
    h = 0.145
    offsets = np.linspace(2.0 * h, -2.0 * h, n_m)
    y_base = np.arange(len(TASKS), dtype=float)[::-1]

    for si, (ax, (stitle, base_d, pert_d, xlim)) in enumerate(zip(axs, specs)):
        for ti, (tk, tlab, _, mkey) in enumerate(TASKS):
            yc = y_base[ti]
            for mi, (mk, col) in enumerate(bar_methods):
                delta = _val(pert_d[tk][mk], mkey) - _val(base_d[tk][mk], mkey)
                ec = "black" if mk == "clr_genus" else "none"
                ew = 0.45 if mk == "clr_genus" else 0.0
                ax.barh(yc + offsets[mi], delta, height=h * 0.90, color=col,
                        edgecolor=ec, linewidth=ew, zorder=3)
            # Annotate OralMicro-FM exact drop just to the left of its bar
            fm_delta = _val(pert_d[tk]["oralfm"], mkey) - _val(base_d[tk]["oralfm"], mkey)
            ax.text(fm_delta - 0.008, yc + offsets[0], f"{fm_delta:+.2f}",
                    va="center", ha="right", fontsize=S.FS["small"], fontweight="bold", zorder=6)

        ax.axvline(0.0, color="black", lw=0.65, zorder=4)
        ax.set_yticks(y_base)
        if si == 0:
            ax.set_yticklabels([t[1] for t in TASKS], fontsize=S.FS["tick"])
        else:
            ax.set_yticklabels([])
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(TASKS) - 0.45)
        ax.set_xlabel("Δ vs clean (0 = no drop)", fontsize=S.FS["small"], labelpad=2)
        ax.set_title(stitle, fontsize=S.FS["title"], fontweight="bold", pad=4)
        ax.xaxis.grid(True, color=S.GREY["pale"], lw=0.45, zorder=0)
        ax.set_axisbelow(True)


def draw_panel_d(axs, D):
    """Panel d: Cross-V-region zero-shot transfer (V3-V4 -> V4 and V4 -> V3-V4), non-overlapping studies."""
    dirs = [
        ("V3-V4_to_V4", "V3–V4 → V4"),
        ("V4_to_V3-V4", "V4 → V3–V4"),
    ]
    y_base = np.arange(len(TASKS), dtype=float)[::-1]
    # Vertical jitter so overlapping points stay individually legible
    jit = {
        "oralfm": 0.19, "rank_hybrid_xgb": 0.11, "clr_hybrid": 0.03,
        "clr_species": -0.05, "clr_genus": -0.13, "untrained": -0.21,
    }

    for di, (ax, (dkey, dtitle)) in enumerate(zip(axs, dirs)):
        sub = D["cross_region"][dkey]
        for ti, (tk, tlab, ylab, mkey) in enumerate(TASKS):
            yc = y_base[ti]
            # Subtle horizontal band for every other task
            if ti % 2 == 1:
                ax.axhspan(yc - 0.44, yc + 0.44, color=S.GREY["bg"], zorder=0)
            mvals = {mk: _val(sub[tk]["methods"][mk], mkey) for mk, *_ in METHODS}
            vmin, vmax = min(mvals.values()), max(mvals.values())
            ax.plot([vmin, vmax], [yc, yc], color=S.GREY["light"], lw=0.8, zorder=1)

            for mk, mlab, color, ls, lw, marker, ms, z in METHODS:
                v = mvals[mk]
                mec = "black" if mk == "clr_genus" else "white"
                mew = 0.45 if mk == "clr_genus" else 0.35
                ax.scatter([v], [yc + jit[mk]], color=color, marker=marker,
                           s=(ms + 1.0) ** 2, edgecolor=mec, linewidth=mew, zorder=z + 2)

            # Label OralMicro-FM exact value in open space (right unless near right edge)
            v_fm = mvals["oralfm"]
            ha = "left" if v_fm < 0.815 else "right"
            dx = 0.018 if ha == "left" else -0.018
            ax.text(v_fm + dx, yc + jit["oralfm"], f"{v_fm:.2f}",
                    va="center", ha=ha, fontsize=S.FS["small"], fontweight="bold", zorder=9)

        ax.set_yticks(y_base)
        if di == 0:
            ax.set_yticklabels([f"{t[1]}\n({t[2].replace('Macro-', '')})" for t in TASKS],
                               fontsize=S.FS["small"])
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0.16, 0.94)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_ylim(-0.52, len(TASKS) - 0.48)
        ax.set_xlabel("Zero-shot score (AUROC / ρ)", fontsize=S.FS["small"], labelpad=2)
        ax.set_title(dtitle, fontsize=S.FS["title"], fontweight="bold", pad=4)
        ax.xaxis.grid(True, color=S.GREY["pale"], lw=0.45, zorder=0)
        ax.set_axisbelow(True)


def build_figure(res_dir=DEFAULT_DIR):
    S.style()
    D = json.load(open(Path(res_dir) / "pilot_stress.json"))
    rp_path = Path(res_dir) / "pilot_stress_rank_pa.json"
    if rp_path.exists():
        R = json.load(open(rp_path))
        for sec in ("depth_thinning", "taxon_dropout"):
            for lv, td in R[sec].items():
                for tk, md in td.items():
                    D[sec][lv][tk].update(md)
        for dk, td in R["cross_region"].items():
            for tk, rec in td.items():
                D["cross_region"][dk][tk]["methods"].update(rec["methods"])

    fig = plt.figure(figsize=(S.FIG_W, 7.15))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.05, 1.05, 1.18],
        hspace=0.44, left=0.105, right=0.985, top=0.925, bottom=0.065,
    )

    # Row 1: Panel a (4 depth thinning curves)
    gs_a = outer[0].subgridspec(1, 4, wspace=0.34)
    axs_a = [fig.add_subplot(gs_a[0, i]) for i in range(4)]
    draw_curve_row(
        axs_a, D["depth_thinning"], DEPTH_KEYS, DEPTH_LABS,
        "Reads / sample", "a", "250",
        y_lims=[(0.73, 0.91), (0.65, 0.85), (0.42, 0.78), (0.28, 0.78)],
    )

    # Row 2: Panel b (4 taxon dropout curves)
    gs_b = outer[1].subgridspec(1, 4, wspace=0.34)
    axs_b = [fig.add_subplot(gs_b[0, i]) for i in range(4)]
    draw_curve_row(
        axs_b, D["taxon_dropout"], DROP_KEYS, DROP_LABS,
        "Taxa dropped", "b", "75%",
        y_lims=[(0.64, 0.91), (0.64, 0.85), (0.42, 0.78), (0.22, 0.78)],
    )

    # Row 3: Panel c (left: Δ drop bars, 2 subcols) + Panel d (right: cross-V-region, 2 subcols)
    gs_bot = outer[2].subgridspec(1, 2, width_ratios=[1.00, 1.15], wspace=0.32)
    gs_c = gs_bot[0].subgridspec(1, 2, wspace=0.16)
    axs_c = [fig.add_subplot(gs_c[0, 0]), fig.add_subplot(gs_c[0, 1])]
    draw_panel_c(axs_c, D)

    gs_d = gs_bot[1].subgridspec(1, 2, wspace=0.16)
    axs_d = [fig.add_subplot(gs_d[0, 0]), fig.add_subplot(gs_d[0, 1])]
    draw_panel_d(axs_d, D)

    # Align panel tags a, b, c to the exact same left figure x, and c, d to the same y
    to_fig = fig.transFigure.inverted()
    x_left = 0.020
    for ax_ref, label in ((axs_a[0], "a"), (axs_b[0], "b"), (axs_c[0], "c")):
        y_fig = to_fig.transform(ax_ref.transAxes.transform((0.0, 1.08)))[1]
        fig.text(x_left, y_fig, label, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")
    xd = to_fig.transform(axs_d[0].transAxes.transform((-0.38, 1.08)))[0]
    yd = to_fig.transform(axs_c[0].transAxes.transform((0.0, 1.08)))[1]
    fig.text(xd, yd, "d", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")

    # Shared top legend
    handles = []
    for mk, mlab, color, ls, lw, marker, ms, _ in METHODS:
        mec = "black" if mk == "clr_genus" else "white"
        mew = 0.45 if mk == "clr_genus" else 0.35
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=lw, marker=marker,
                              markersize=ms + 0.4, markeredgecolor=mec, markeredgewidth=mew,
                              label=mlab))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
               ncol=6, frameon=False, fontsize=S.FS["text"], columnspacing=0.85, handlelength=1.7)

    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    a = ap.parse_args()
    fig = build_figure(a.dir)
    S.save(fig, "f05_stress")


if __name__ == "__main__":
    main()
