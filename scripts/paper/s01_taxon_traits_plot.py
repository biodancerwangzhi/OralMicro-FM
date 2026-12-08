"""补充图 S1（T5：单菌 512 维上下文向量——生理生态性状跨属解码 + 疾病生态位位移 vs 丰度倍变）画图脚本。

输入（由 x_supp_t5_taxon_traits_keystone.py 写出）：
  runs_paper/supp/t5_taxon_traits_keystone.json

布局（双栏 180 mm，2 行 2 列，4 格）：
  a 跨属 5 折交叉验证（GroupKFold by genus）物种性状线性解码（4 项 eHOMD 官方性状 × 4 种表征）
  b 牙周炎（Periodontitis，n=385 物种）：上下文余弦位移 ΔContext vs 丰度倍变 |log2FC|
  c 口腔鳞癌（OSCC，n=387 物种）：ΔContext vs |log2FC|
  d 龋病（Dental caries，n=245 物种）：ΔContext vs |log2FC|

usage: python3 scripts/paper/s01_taxon_traits_plot.py
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

ROOT = S.ROOT
IN_JSON = ROOT / "runs_paper/supp/t5_taxon_traits_keystone.json"

REPS = [
    ("oralfm_ctx",    "OralMicro-FM (contextual)", S.COL["oralfm"]),
    ("cooc_svd",      "Co-occurrence SVD (64-d)",  S.TAXON["species"]),
    ("oralfm_static", "OralMicro-FM (static tok)", S.TAXON["genus"]),
    ("untrained_ctx", "Untrained (contextual)",    S.COL["randinit"]),
]

TRAITS = [
    ("gram_stain",         "Gram stain\n(n=624, 179 gen.)"),
    ("oral_habitat",       "Oral habitat\n(n=646, 190 gen.)"),
    ("subgingival_niche",  "Subgingival\n(n=406, 104 gen.)"),
    ("cultivation_status", "Cultivation\n(n=641, 196 gen.)"),
]


def short_sp(name: str) -> str:
    parts = name.split()
    if len(parts) >= 2:
        if parts[1] == "sp." and len(parts) >= 3:
            return f"{parts[0][0]}. sp. {parts[2]}"
        return f"{parts[0][0]}. {parts[1]}"
    return name


def plot_keystone_panel(ax, blk, title, tag_letter, annot_specs):
    sp = blk["species"]
    x = np.array([r["abs_log2fc"] for r in sp], dtype=float)
    y = np.array([r["ctx_cos_dist"] for r in sp], dtype=float)
    rho = blk["spearman_absfc_vs_ctx"]
    mean_fm = blk["mean_ctx_cos_dist"]
    mean_un = blk["mean_unt_cos_dist"]

    # Highlight high-ctx, low-|FC| quadrant (|FC| < 1.0, ctx > 90th pct)
    y_q90 = float(np.percentile(y, 90))
    hi_low = (x < 1.0) & (y >= y_q90)
    hi_hi = (x >= 1.0) & (y >= y_q90)
    rest = ~(hi_low | hi_hi)

    ax.scatter(x[rest], y[rest], s=9, color=S.GREY["light"], edgecolor="none", alpha=0.85, zorder=2)
    ax.scatter(x[hi_hi], y[hi_hi], s=14, color=S.TAXON["species"], edgecolor="black",
               linewidth=0.25, alpha=0.9, zorder=3)
    ax.scatter(x[hi_low], y[hi_low], s=18, color=S.COL["oralfm"], edgecolor="black",
               linewidth=0.35, zorder=4)

    # Quadrant reference lines
    ax.axvline(1.0, color=S.GREY["mid"], linestyle=":", linewidth=0.65, zorder=1)
    ax.axhline(y_q90, color=S.GREY["mid"], linestyle=":", linewidth=0.65, zorder=1)
    ax.axhline(mean_un, color=S.COL["randinit"], linestyle="--", linewidth=0.85, zorder=2)

    # Annotations with manual offsets to guarantee zero overlap
    by_name = {r["species"]: r for r in sp}
    for sp_name, dx, dy, ha in annot_specs:
        r = by_name.get(sp_name)
        if r is None:
            continue
        px, py = r["abs_log2fc"], r["ctx_cos_dist"]
        ax.annotate(
            short_sp(sp_name),
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=S.FS["small"],
            fontstyle="italic",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="black", lw=0.45, shrinkA=1, shrinkB=2),
            zorder=6,
        )

    ymax = max(y) * 1.18
    xmax = max(x) * 1.08
    ax.set_xlim(-0.15, xmax)
    ax.set_ylim(-ymax * 0.04, ymax)
    ax.set_xlabel("|log2 fold change| (abundance)", fontsize=S.FS["label"])
    ax.set_ylabel("Contextual shift (1 − cos)", fontsize=S.FS["label"])
    ax.set_title(title, fontsize=S.FS["title"], pad=5)

    # Stats box in upper right
    rho_disp = 0.0 if abs(rho) < 0.005 else rho
    stat_txt = (f"n = {blk['n_species_eval']} species\n"
                f"Spearman ρ = {rho_disp:.2f}\n"
                f"Mean ΔCtx = {mean_fm:.3f}\n"
                f"Untrained = {mean_un:.3f}")
    ax.text(
        0.97, 0.96, stat_txt, transform=ax.transAxes,
        ha="right", va="top", fontsize=S.FS["small"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=S.GREY["mid"], lw=0.5),
        zorder=7,
    )
    ax.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    S.tag(ax, tag_letter, x=-0.15, y=1.06)


def main():
    S.style()
    with open(IN_JSON) as f:
        D = json.load(f)

    pa = D["part_a_traits_genus_cv"]
    pb = D["part_b_keystone_shift"]

    fig = plt.figure(figsize=(S.FIG_W, 5.55))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.02, 1.0],
        width_ratios=[1.05, 1.0],
        hspace=0.44, wspace=0.28,
        left=0.085, right=0.985, top=0.915, bottom=0.09,
    )

    # Top legend for panel a + scatter legend note
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=lab) for _, lab, c in REPS]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=4, frameon=False, fontsize=S.FS["small"], handlelength=1.2, columnspacing=1.1,
    )

    # ---------------- Panel a: Genus-grouped trait decoding ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(TRAITS), dtype=float)
    w = 0.19
    offs = np.linspace(-1.5 * w, 1.5 * w, len(REPS))
    for ri, (rk, rlab, col) in enumerate(REPS):
        vals = [pa[tk]["methods"][rk]["oof_auroc"] for tk, _ in TRAITS]
        errs = [pa[tk]["methods"][rk]["std_fold_auroc"] for tk, _ in TRAITS]
        bars = ax_a.bar(
            x + offs[ri], vals, width=w * 0.92, color=col,
            edgecolor="black", linewidth=0.35, zorder=3,
        )
        ax_a.errorbar(
            x + offs[ri], vals, yerr=errs, fmt="none",
            ecolor="black", elinewidth=0.55, capsize=1.5, capthick=0.55, zorder=4,
        )
        if rk == "oralfm_ctx":
            for b, v, e in zip(bars, vals, errs):
                ax_a.text(
                    b.get_x() + b.get_width() / 2, v + e + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold",
                )
    ax_a.axhline(0.5, color=S.GREY["mid"], linestyle="--", linewidth=0.6, zorder=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lab for _, lab in TRAITS], fontsize=S.FS["small"])
    ax_a.set_ylim(0.45, 1.07)
    ax_a.set_ylabel("Genus-grouped 5-fold AUROC", fontsize=S.FS["label"])
    ax_a.set_title("Single-taxon trait decoding (656 held-out species)", fontsize=S.FS["title"], pad=5)
    ax_a.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.45, zorder=0)
    ax_a.set_axisbelow(True)
    S.tag(ax_a, "a", x=-0.16, y=1.06)

    # ---------------- Panel b: Periodontitis keystone shift ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    plot_keystone_panel(
        ax_b, pb["perio"],
        "Periodontitis: context shift vs abundance FC", "b",
        [
            ("Porphyromonas uenonis", 0.55, 0.015, "left"),
            ("Enterococcus casseliflavus", 0.45, -0.012, "left"),
            ("Bacillus anthracis", 0.55, -0.010, "left"),
        ],
    )

    # ---------------- Panel c: OSCC keystone shift ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    plot_keystone_panel(
        ax_c, pb["oscc"],
        "OSCC: context shift vs abundance FC", "c",
        [
            ("Lawsonella clevelandensis", 0.55, 0.008, "left"),
            ("Haemophilus sp. HMT-036", -0.55, 0.010, "right"),
            ("Prevotella sp. HMT-410", 0.50, 0.020, "left"),
        ],
    )

    # ---------------- Panel d: Caries keystone shift ----------------
    ax_d = fig.add_subplot(gs[1, 1])
    plot_keystone_panel(
        ax_d, pb["caries"],
        "Dental caries: context shift vs abundance FC", "d",
        [
            ("Fusobacterium pseudoperiodonticum", 0.15, 0.010, "left"),
            ("Delftia acidovorans", 0.30, -0.010, "left"),
            ("Campylobacter showae", 0.25, -0.014, "left"),
        ],
    )

    S.save(fig, "s01_taxon_traits")


if __name__ == "__main__":
    main()
