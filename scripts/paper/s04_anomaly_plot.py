"""补充图 S4（T2：零样本异常定植检测与疾病失调 surprisal 筛查）画图脚本。

输入（由 x_supp_t2_anomaly_surprisal.py 写出）：
  runs_paper/supp/t2_anomaly_surprisal.json

布局（双栏 180 mm，2 行 4 格）：
  a Part A 可控异位菌零样本检测（跨口腔部位异位菌 / 随机缺失异位菌：AUROC 与 Top-1 命中率）
  b Part A 掩码负对数似然（NLL）分离度（原生菌 → 异位菌哑铃图，三方法对比）
  c Part B 真实临床样本整样本失调 surprisal（OSCC / 牙周炎 / 龋病：对照 vs 病例均值 NLL）
  d Part B 病例组中最具上下文意外性的前 4 种菌（OSCC / 牙周炎 / 龋病，n ≥ 10）

usage: python3 scripts/paper/s04_anomaly_plot.py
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
IN_JSON = ROOT / "runs_paper/supp/t2_anomaly_surprisal.json"

PART_A_METHODS = [
    ("oralfm",     "OralMicro-FM",    S.COL["oralfm"]),
    ("freq_prior", "Frequency prior", S.TAXON["species"]),
    ("untrained",  "Untrained",       S.COL["randinit"]),
]


def short_sp(name: str) -> str:
    parts = name.split()
    if len(parts) >= 2 and parts[1] != "sp.":
        return f"{parts[0][0]}. {parts[1]}"
    return name


def main():
    S.style()
    with open(IN_JSON) as f:
        D = json.load(f)

    pa = D["part_a_controlled_alien"]
    pb = D["part_b_disease_surprisal"]

    fig = plt.figure(figsize=(S.FIG_W, 5.75))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.95, 1.25],
        width_ratios=[1.0, 1.18],
        hspace=0.42, wspace=0.34,
        left=0.075, right=0.985, top=0.915, bottom=0.085,
    )

    # Top shared legend for Part A methods
    handles_a = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=lab)
                 for _, lab, c in PART_A_METHODS]
    fig.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=False, fontsize=S.FS["text"], handlelength=1.4, columnspacing=1.8,
    )

    # ---------------- Panel a: Controlled alien detection (AUROC & Top-1) ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    groups_a = [
        ("cross_site_alien",    "mean_auroc", "Cross-site\nAUROC"),
        ("cross_site_alien",    "top1_hit",   "Cross-site\nTop-1"),
        ("random_absent_alien", "mean_auroc", "Absent\nAUROC"),
        ("random_absent_alien", "top1_hit",   "Absent\nTop-1"),
    ]
    x = np.arange(len(groups_a), dtype=float)
    w = 0.24
    offs = np.linspace(-w, w, len(PART_A_METHODS))
    for mi, (mk, mlab, col) in enumerate(PART_A_METHODS):
        vals = [pa[scen]["methods"][mk][mkey] for scen, mkey, _ in groups_a]
        bars = ax_a.bar(x + offs[mi], vals, width=w * 0.90, color=col,
                        edgecolor="black", linewidth=0.35, zorder=3)
        if mk == "oralfm":
            for b, v in zip(bars, vals):
                ax_a.text(b.get_x() + b.get_width() / 2, v + 0.022, f"{v:.3f}",
                          ha="center", va="bottom", fontsize=S.FS["small"], fontweight="bold")
    ax_a.axhline(0.5, color=S.GREY["mid"], linestyle=":", linewidth=0.7, zorder=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lab for _, _, lab in groups_a], fontsize=S.FS["tick"])
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Detection score", fontsize=S.FS["label"])
    ax_a.set_title("Controlled alien-species detection (n = 120)", fontsize=S.FS["title"], pad=5)
    ax_a.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    S.tag(ax_a, "a", x=-0.16, y=1.06)

    # ---------------- Panel b: Native -> Alien NLL separation (dumbbell) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    rows_b = [
        ("cross_site_alien",    "oralfm",     "Cross-site | FM",      S.COL["oralfm"]),
        ("cross_site_alien",    "freq_prior", "Cross-site | Prior",   S.TAXON["species"]),
        ("cross_site_alien",    "untrained",  "Cross-site | Untr.",   S.COL["randinit"]),
        ("random_absent_alien", "oralfm",     "Absent | FM",          S.COL["oralfm"]),
        ("random_absent_alien", "freq_prior", "Absent | Prior",       S.TAXON["species"]),
        ("random_absent_alien", "untrained",  "Absent | Untr.",       S.COL["randinit"]),
    ]
    ys = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])
    for y, (scen, mk, lab, col) in zip(ys, rows_b):
        m = pa[scen]["methods"][mk]
        nat = m["mean_native_nll"]
        ali = m["mean_alien_nll"]
        delta = ali - nat
        ax_b.plot([nat, ali], [y, y], color=col, linewidth=1.6, zorder=2)
        ax_b.scatter([nat], [y], s=22, facecolor="white", edgecolor=col, linewidth=1.1, zorder=4)
        ax_b.scatter([ali], [y], s=26, facecolor=col, edgecolor="black", linewidth=0.4, zorder=5)
        tx = max(nat, ali) + 0.32
        sign = "+" if delta >= 0 else ""
        fw = "bold" if mk == "oralfm" else "normal"
        ax_b.text(tx, y, f"{sign}{delta:.2f}", va="center", ha="left",
                  fontsize=S.FS["small"], fontweight=fw)

    ax_b.axhline(2.7, color=S.GREY["light"], linestyle="--", linewidth=0.6, zorder=1)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[2] for r in rows_b], fontsize=S.FS["tick"])
    ax_b.set_xlim(0.0, 14.5)
    ax_b.set_ylim(-0.7, 6.2)
    ax_b.set_xlabel("Mean masked NLL (nats)", fontsize=S.FS["label"])
    ax_b.set_title("Native vs. alien surprisal separation", fontsize=S.FS["title"], pad=5)
    ax_b.xaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_b.set_axisbelow(True)
    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=4.5, label="Native"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="black",
               markeredgecolor="black", markersize=4.5, label="Alien"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=False,
                fontsize=S.FS["small"], handletextpad=0.3, borderaxespad=0.3)
    S.tag(ax_b, "b", x=-0.26, y=1.06)

    # ---------------- Panel c: Part B Disease surprisal (Ctrl vs Case) ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    dis_order = [
        ("oscc",   "OSCC"),
        ("perio",  "Periodontitis"),
        ("caries", "Caries"),
    ]
    xc = np.arange(len(dis_order), dtype=float)
    wc = 0.30
    ctrl_vals = [pb[dk]["methods"]["oralfm"]["ctrl_mean_nll"] for dk, _ in dis_order]
    case_vals = [pb[dk]["methods"]["oralfm"]["case_mean_nll"] for dk, _ in dis_order]
    ax_c.bar(xc - wc / 2, ctrl_vals, width=wc * 0.92, color=S.HEALTH["health"],
             edgecolor="black", linewidth=0.35, label="Control (n = 75)", zorder=3)
    ax_c.bar(xc + wc / 2, case_vals, width=wc * 0.92, color=S.HEALTH["disease"],
             edgecolor="black", linewidth=0.35, label="Case (n = 75)", zorder=3)

    for i, (dk, _) in enumerate(dis_order):
        m = pb[dk]["methods"]["oralfm"]
        top_y = max(m["ctrl_mean_nll"], m["case_mean_nll"])
        p = m["mwu_p"]
        auc = m["auroc_high_nll_is_case"]
        p_txt = f"p = {p:.1e}" if p < 0.01 else f"p = {p:.2f} (NS)"
        fw = "bold" if p < 0.05 else "normal"
        ax_c.text(xc[i], top_y + 0.05, f"{p_txt}\nAUROC {auc:.2f}",
                  ha="center", va="bottom", fontsize=S.FS["small"], fontweight=fw)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lab for _, lab in dis_order], fontsize=S.FS["tick"])
    ax_c.set_ylim(0.0, 2.05)
    ax_c.set_ylabel("Mean sample masked NLL (nats)", fontsize=S.FS["label"])
    ax_c.set_title("Zero-shot disease dysbiosis surprisal", fontsize=S.FS["title"], pad=5)
    ax_c.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper right", frameon=False, fontsize=S.FS["small"], handlelength=1.2)
    S.tag(ax_c, "c", x=-0.16, y=1.05)

    # ---------------- Panel d: Top-4 surprising taxa per disease (cases) ----------------
    ax_d = fig.add_subplot(gs[1, 1])
    y_positions = []
    labels = []
    values = []
    colors = []
    block_centers = []
    block_names = []
    dividers = []

    dis_cols = {
        "oscc":   S.COL["oralfm"],
        "perio":  S.HEALTH["disease"],
        "caries": S.TAXON["species"],
    }
    cur_y = 0.0
    for bi, (dk, dlab) in enumerate(reversed(dis_order)):
        top4 = pb[dk]["top_surprising_in_cases"][:4]
        ys_blk = []
        for item in reversed(top4):
            y_positions.append(cur_y)
            ys_blk.append(cur_y)
            labels.append(short_sp(item["species"]))
            values.append(item["mean_nll"])
            colors.append(dis_cols[dk])
            cur_y += 1.0
        block_centers.append(np.mean(ys_blk))
        block_names.append(dlab)
        if bi < len(dis_order) - 1:
            dividers.append(cur_y - 0.15)
            cur_y += 0.7

    bars_d = ax_d.barh(y_positions, values, height=0.72, color=colors,
                       edgecolor="black", linewidth=0.35, zorder=3)
    for y, v in zip(y_positions, values):
        ax_d.text(v + 0.035, y, f"{v:.2f}", va="center", ha="left", fontsize=S.FS["small"])
    for dy in dividers:
        ax_d.axhline(dy, color=S.GREY["light"], linestyle="--", linewidth=0.6, zorder=1)
    for yc_blk, bname in zip(block_centers, block_names):
        ax_d.text(1.94, yc_blk, bname, va="center", ha="right",
                  fontsize=S.FS["small"], fontweight="bold")

    ax_d.set_yticks(y_positions)
    ax_d.set_yticklabels(labels, fontsize=S.FS["small"], fontstyle="italic")
    ax_d.set_xlim(0.0, 1.98)
    ax_d.set_ylim(-0.65, cur_y - 0.35)
    ax_d.set_xlabel("Mean masked NLL in cases (nats)", fontsize=S.FS["label"])
    ax_d.set_title("Most context-surprising species in cases (n ≥ 10)", fontsize=S.FS["title"], pad=5)
    ax_d.xaxis.grid(True, color=S.GREY["pale"], linewidth=0.5, zorder=0)
    ax_d.set_axisbelow(True)
    S.tag(ax_d, "d", x=-0.26, y=1.05)

    S.save(fig, "s04_anomaly")


if __name__ == "__main__":
    main()
