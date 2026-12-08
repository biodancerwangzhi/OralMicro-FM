"""图 6（跨模态泛化：16S -> 宏基因组 / WGS）的画图脚本：只读汇总好的结果，不训练、不评测。

输入（由 f06_wgs_run.py 写出）：
  runs_paper/f05/f05_wgs_results.json

面板（3 行 5 格，宽 180 mm）：
  a  零样本 WGS 遮盖物种恢复曲线（top-10 准确率，10-85% 可见，全量 5,769 合格 WGS 样本，与图 3c 同口径）
  b  同上，85% 可见时按样本内物种丰度分三档（与图 3d 同口径）
  c  16S 探针 -> WGS 零样本表型迁移（Oral site、Periodontitis、Host sex 三分类任务并排，统一 AUROC，含 WGS 内部按研究分组 CV 参考虚线）
  d  16S -> 宏基因组 KEGG Orthologs (2,215 KO) 预测（严格 heldout-16S 子集，LOSO Spearman rho，含 WGS MetaPhlAn 上限线）
  e  16S -> 宏基因组 Gene Ontology (2,798 GO) 预测（同上）

usage: python f06_wgs_plot.py [--dir 结果目录] [--dpi 300]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

G = json.load(open(HERE / "f06_wgs_grid.json"))
NAME = "OralMicro-FM"

ACC_LINES = [
    ("selected", NAME, S.COL["oralfm"], dict(lw=1.4, marker="o", ms=3.2)),
    ("knn_pos", "k-NN, same rank position", S.GREY["dark"], dict(lw=1.1, marker="^", ms=3.0)),
    ("rank_prior", "guess from rank position", "black", dict(lw=0.9, ls="--", marker="s", ms=2.6)),
    ("untrained", "same network, untrained", S.COL["randinit"], dict(lw=1.1, marker="o", ms=2.8)),
]

TRANSFER_BARS = [
    ("oralfm", NAME, S.COL["oralfm"]),
    ("untrained", "untrained", S.COL["randinit"]),
    ("clr_species", "species CLR", S.TAXON["species"]),
    ("clr_genus", "genus CLR", S.TAXON["genus"]),
]

FUNC_BOXES = [
    ("oralfm", NAME, "#F3C2C2", S.COL["oralfm"]),
    ("clr_genus", "genus CLR", "#D4E8F4", S.TAXON["genus"]),
    ("clr_species", "species CLR", "#B8D0E8", S.TAXON["species"]),
    ("pres_species", "species pres.", "white", "black"),
    ("untrained", "untrained", "#FCE0D2", S.COL["randinit"]),
]


def panel_a(ax, R):
    rec = R["recover"]
    curves = rec["curves"]
    for key, lab, col, kw in ACC_LINES:
        c = sorted(curves[key], key=lambda r: r["visible"])
        x = [100 * r["visible"] for r in c]
        ax.plot(x, [100 * r["top10"] for r in c], color=col, label=lab, clip_on=False, **kw)
    ax.axhline(100 * rec["random_top10"], color="0.55", lw=0.7, ls=":", zorder=0,
               label="chance (10 / n species)")
    ymax = 10 * np.ceil(100 * max(r["top10"] for k in curves for r in curves[k]) * 1.32 / 10)
    ax.set_xlim(5, 91)
    ax.set_xticks([10, 20, 40, 60, 85])
    ax.set_xticklabels(["10", "20", "40", "60", "85\n(training)"])
    ax.set_ylim(0, max(ymax, 35))
    ax.set_xlabel("Species left visible (%)")
    ax.set_ylabel("Hidden WGS species\nrecovered in top 10 (%)")
    ax.set_title(f"Zero-shot WGS recovery (n = {rec['n_wgs_sampled']:,}, {rec['n_studies']} studies)",
                 fontsize=7, loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=2.0, fontsize=5.0)


def panel_b(ax, R):
    rec, h = R["recover"], G["recover"]["tercile_at_hidden"]
    groups = [
        ("selected", NAME, S.COL["oralfm"], None),
        ("knn_pos", "k-NN, same rank position", S.GREY["dark"], None),
        ("rank_prior", "guess from rank position", "black", dict(color="white", edgecolor="black", lw=0.7)),
        ("untrained", "same network, untrained", S.COL["randinit"], None),
    ]
    w, top = 0.2, 0
    for i, (key, lab, col, fill) in enumerate(groups):
        c = next(r for r in rec["curves"][key] if abs(r["hidden"] - h) < 1e-6)
        v = [100 * b["top10"] for b in c["by_tercile"]]
        top = max(top, max(v))
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, v, w * 0.92, label=lab, **(fill if fill else dict(color=col)))
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.9, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["most\nabundant", "middle", "least\nabundant"])
    ax.set_xlabel("Abundance third within a WGS run")
    ax.set_ylim(0, max(72, 10 * np.ceil(top * 1.25 / 10)))
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Hidden WGS species\nrecovered in top 10 (%)")
    ax.set_title(f"{100 * (1 - h):.0f}% of species visible", fontsize=7, loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=5.0, handlelength=1.2, handletextpad=0.3,
              borderaxespad=0.2)


def panel_c(axs, R):
    T = R["transfer"]["tasks"]
    specs = [
        ("site", "Oral site"),
        ("perio", "Periodontitis"),
        ("sex", "Host sex"),
    ]
    xs = np.arange(len(TRANSFER_BARS))
    ylim = (0.40, 1.10)
    yticks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for idx, (ax, (t, title)) in enumerate(zip(axs, specs)):
        td = T[t]
        vals = [td["res"][k]["transfer"]["auroc"] for k, _, _ in TRANSFER_BARS]
        cols = [c for _, _, c in TRANSFER_BARS]
        labs = [l for _, l, _ in TRANSFER_BARS]
        ax.bar(xs, vals, width=0.60, color=cols, edgecolor="black", linewidth=0.45, zorder=3)
        ww = td["res"]["oralfm"]["within_wgs"]["auroc"]
        ax.axhline(ww, color="black", lw=0.85, ls="--", zorder=4)
        ax.axhline(0.5, color="0.65", lw=0.6, ls=":", zorder=1)
        for xi, (k, _, _), vi in zip(xs, TRANSFER_BARS, vals):
            span = ylim[1] - ylim[0]
            pad = span * 0.022
            if abs(vi - ww) < span * 0.045 or (vi < ww and (ww - vi) < span * 0.085):
                y_txt = max(vi, ww) + pad
            else:
                y_txt = vi + pad
            ax.text(xi, y_txt, f"{vi:.3f}", ha="center", va="bottom",
                    fontsize=5.0, fontweight="bold" if k == "oralfm" else "normal")
        ax.set_xticks(xs)
        ax.set_xticklabels(labs, rotation=24, ha="right", fontsize=5.6)
        for tick, (k, _, _) in zip(ax.get_xticklabels(), TRANSFER_BARS):
            if k == "oralfm":
                tick.set_fontweight("bold")
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if idx == 0:
            ax.set_ylabel("AUROC")
        sub = f"16S {td['n_train_16s']:,} $\\rightarrow$ WGS {td['n_test_wgs']:,} ({td['test_studies']} st.)"
        if t == "site":
            ba = td["res"]["oralfm"]["transfer"]["bal_acc"]
            ax.set_title(f"{title} (bal. acc. {ba:.3f})\n{sub}", fontsize=6.4)
        else:
            ax.set_title(f"{title}\n{sub}", fontsize=6.4)
        h_line = [plt.Line2D([], [], color="black", lw=0.85, ls="--", label=f"within-WGS CV ({ww:.3f})")]
        ax.legend(handles=h_line, frameon=False, loc="upper right", fontsize=5.0, handlelength=1.4,
                  handletextpad=0.3, borderaxespad=0.2)


def panel_func(ax, R, target_key, title):
    fd = R["func"]
    td = fd["targets"][target_key]
    feats = td["features"]
    data = [feats[k]["heldout_prev20"]["rhos"] for k, _, _, _ in FUNC_BOXES]
    pos = np.arange(len(FUNC_BOXES))

    bp = ax.boxplot(
        data, positions=pos, widths=0.52, showfliers=False, patch_artist=True,
        medianprops=dict(color="black", lw=1.1),
        whiskerprops=dict(color="black", lw=0.7),
        capprops=dict(color="black", lw=0.7),
    )
    for patch, (_, _, fc, ec) in zip(bp["boxes"], FUNC_BOXES):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(0.9)

    # 中位数统一排在顶部一行（不与箱须或参考虚线重叠，风格同图 3f）
    for i, (k, _, _, _) in enumerate(FUNC_BOXES):
        med = feats[k]["heldout_prev20"]["rho_median"]
        ax.text(i, 0.86, f"{med:.3f}", ha="center", va="bottom",
                fontsize=5.2, fontweight="bold" if k == "oralfm" else "normal")

    # 同一样本 WGS MetaPhlAn 4 物种 CLR 上限参考线（两行置于 untrained 上方空白区，避免与箱须碰撞）
    ceil = feats["wgs_mpa_clr"]["heldout_prev20"]["rho_median"]
    ax.axhline(ceil, color="black", lw=0.9, ls="--", zorder=4)
    ax.text(len(FUNC_BOXES) - 0.50, ceil + 0.025, f"WGS MetaPhlAn\nCLR ({ceil:.3f})",
            ha="right", va="bottom", fontsize=5.0, linespacing=1.1, zorder=6)
    ax.axhline(0.0, color="0.65", lw=0.6, ls=":", zorder=1)

    ax.set_xticks(pos)
    ax.set_xticklabels([lab for _, lab, _, _ in FUNC_BOXES], rotation=20, ha="right", fontsize=5.8)
    for tick, (k, _, _, _) in zip(ax.get_xticklabels(), FUNC_BOXES):
        if k == "oralfm":
            tick.set_fontweight("bold")
    ax.set_xlim(-0.6, len(FUNC_BOXES) - 0.4)
    ax.set_ylim(-0.42, 0.96)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("LOSO Spearman $\\rho$ (heldout 16S, n = 241)")
    ax.set_title(f"{title} (n = {td['n_prev20']:,})", fontsize=7, loc="left", pad=8)


def place_tags(fig, rows):
    LEFT_X, RIGHT_X = 0.022, 0.492
    to_fig = fig.transFigure.inverted()
    for tags in rows:
        if not tags:
            continue
        ys = [to_fig.transform(ax.transAxes.transform((0.5, y)))[1] for ax, _, _, y in tags]
        yrow = max(ys)
        for (ax, s, side, _), _ in zip(tags, ys):
            fx = LEFT_X if side == "L" else RIGHT_X
            fig.text(fx, yrow, s, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    D = Path(a.dir) if a.dir else S.ROOT / G["out"]
    R = json.load(open(D / "f05_wgs_results.json"))

    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 9.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.98, 1.08], hspace=0.60)
    row0 = gs[0].subgridspec(1, 2, wspace=0.40)
    row1 = gs[1].subgridspec(1, 3, wspace=0.38)
    row2 = gs[2].subgridspec(1, 2, wspace=0.36)

    ax_a = fig.add_subplot(row0[0]); panel_a(ax_a, R)
    ax_b = fig.add_subplot(row0[1]); panel_b(ax_b, R)
    axs_c = [fig.add_subplot(row1[i]) for i in range(3)]; panel_c(axs_c, R)
    ax_d = fig.add_subplot(row2[0]); panel_func(ax_d, R, "ko", "16S $\\rightarrow$ HUMAnN KEGG Orthologs")
    ax_e = fig.add_subplot(row2[1]); panel_func(ax_e, R, "go", "16S $\\rightarrow$ HUMAnN Gene Ontology")

    place_tags(fig, [
        [(ax_a, "a", "L", 1.06), (ax_b, "b", "R", 1.06)],
        [(axs_c[0], "c", "L", 1.16)],
        [(ax_d, "d", "L", 1.06), (ax_e, "e", "R", 1.06)],
    ])
    S.save(fig, "f06_wgs", a.dpi)


if __name__ == "__main__":
    main()
