"""补充图 S5（T4：跨疾病虚拟微生态干预——益生菌引入、致病菌敲除、剂量响应与联合协同）画图脚本。

输入（由 x_supp_t4_virtual_intervention.py 写出）：
  runs_paper/supp/t4_virtual_intervention.json

布局（双栏 180 mm，2 行 2 列，4 格）：
  a 牙周炎（n=240 病例）全景虚拟干预谱（单菌益生菌、三菌联合、致病菌敲除、联合干预、随机对照、致病菌对照；OralMicro-FM vs Untrained）
  b 跨三种口腔疾病（牙周炎、OSCC、龋病）虚拟干预特异性热图（OralMicro-FM 平均 ΔP）
  c 唾液链球菌（S. salivarius）剂量-响应曲线（0% / 1% / 5% / 15%：牙周炎下降 vs OSCC 上升，展示方向与剂量特异性）
  d 牙周炎与龋病“致病菌敲除 + 益生菌引入”协同效应对比（OralMicro-FM vs Untrained）

usage: python3 scripts/paper/s05_intervention_plot.py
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
IN_JSON = ROOT / "runs_paper/supp/t4_virtual_intervention.json"


def sig_stars(p: float) -> str:
    if p < 1e-4:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main():
    S.style()
    with open(IN_JSON) as f:
        D = json.load(f)

    dis_d = D["diseases"]

    fig = plt.figure(figsize=(S.FIG_W, 5.75))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.12, 1.0],
        width_ratios=[1.12, 1.0],
        hspace=0.42, wspace=0.42,
        left=0.18, right=0.915, top=0.92, bottom=0.095,
    )

    # Top shared legend for FM vs Untrained
    handles = [
        Patch(facecolor=S.COL["oralfm"], edgecolor="black", linewidth=0.4, label="OralMicro-FM (frozen)"),
        Patch(facecolor=S.COL["randinit"], edgecolor="black", linewidth=0.4, label="Untrained control"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.995),
        ncol=2, frameon=False, fontsize=S.FS["text"], handlelength=1.4, columnspacing=1.8,
    )

    # ---------------- Panel a: Periodontitis full intervention spectrum ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    items_a = [
        ("combined_ko_plus_probiotic", "KO + 3-sp probiotic"),
        ("add_probiotic_combo",        "3-sp probiotic combo"),
        ("add_S_salivarius",           "+ S. salivarius (5%)"),
        ("ko_consortium",              "KO red consortium"),
        ("add_S_sanguinis",            "+ S. sanguinis (5%)"),
        ("ko_single",                  "KO P. gingivalis"),
        ("add_R_dentocariosa",         "+ R. dentocariosa"),
        ("add_H_parainfl",             "+ H. parainfluenzae"),
        ("add_random_ctrl",            "+ Random species"),
        ("add_pathogen_ctrl",          "+ Pathogen control"),
    ]
    y = np.arange(len(items_a), dtype=float)
    h = 0.36
    fm_i = dis_d["perio"]["methods"]["oralfm"]["interventions"]
    un_i = dis_d["perio"]["methods"]["untrained"]["interventions"]

    fm_vals = [fm_i[k]["all_cases"]["mean_delta_p"] for k, _ in items_a]
    fm_ses = [fm_i[k]["all_cases"]["se_delta_p"] for k, _ in items_a]
    fm_ps = [fm_i[k]["all_cases"]["wilcoxon_p"] for k, _ in items_a]
    un_vals = [un_i[k]["all_cases"]["mean_delta_p"] for k, _ in items_a]
    un_ses = [un_i[k]["all_cases"]["se_delta_p"] for k, _ in items_a]

    ax_a.barh(y - h / 2, fm_vals, height=h * 0.92, xerr=fm_ses,
              color=S.COL["oralfm"], edgecolor="black", linewidth=0.35,
              error_kw=dict(ecolor="black", elinewidth=0.55, capsize=1.3), zorder=3)
    ax_a.barh(y + h / 2, un_vals, height=h * 0.92, xerr=un_ses,
              color=S.COL["randinit"], edgecolor="black", linewidth=0.35,
              error_kw=dict(ecolor="black", elinewidth=0.55, capsize=1.3), zorder=2)

    for yi, v, se, p in zip(y, fm_vals, fm_ses, fm_ps):
        st = sig_stars(p)
        if not st:
            continue
        if v < 0:
            ax_a.text(v - se - 0.003, yi - h / 2, st, ha="right", va="center",
                      fontsize=S.FS["small"], fontweight="bold")
        else:
            ax_a.text(v + se + 0.003, yi - h / 2, st, ha="left", va="center",
                      fontsize=S.FS["small"], fontweight="bold")

    ax_a.axvline(0.0, color="black", linewidth=0.7, zorder=4)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lab for _, lab in items_a], fontsize=S.FS["small"])
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.132, 0.042)
    ax_a.set_xlabel("Mean predicted risk shift (ΔP)", fontsize=S.FS["label"])
    ax_a.set_title("Periodontitis virtual interventions (n = 240 cases)", fontsize=S.FS["title"], pad=5)
    ax_a.xaxis.grid(True, color=S.GREY["pale"], linewidth=0.45, zorder=0)
    ax_a.set_axisbelow(True)
    S.tag(ax_a, "a", x=-0.42, y=1.05)

    # ---------------- Panel b: Cross-disease intervention heatmap (OralMicro-FM) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    rows_b = [
        ("add_S_sanguinis",            "+ S. sanguinis"),
        ("add_S_salivarius",           "+ S. salivarius"),
        ("add_H_parainfl",             "+ H. parainfluenzae"),
        ("add_R_dentocariosa",         "+ R. dentocariosa"),
        ("add_probiotic_combo",        "3-sp probiotic"),
        ("ko_consortium",              "KO pathogen cons."),
        ("combined_ko_plus_probiotic", "KO + 3-sp prob."),
        ("add_pathogen_ctrl",          "+ Pathogen ctrl"),
    ]
    cols_b = [("perio", "Perio"), ("oscc", "OSCC"), ("caries", "Caries")]
    mat = np.zeros((len(rows_b), len(cols_b)), dtype=float)
    pmat = np.ones_like(mat)
    for ri, (rk, _) in enumerate(rows_b):
        for ci, (ck, _) in enumerate(cols_b):
            ac = dis_d[ck]["methods"]["oralfm"]["interventions"][rk]["all_cases"]
            mat[ri, ci] = ac["mean_delta_p"]
            pmat[ri, ci] = ac["wilcoxon_p"]

    im = ax_b.imshow(mat, cmap=S.CMAP_DIV, vmin=-0.18, vmax=0.18, aspect="auto")
    for ri in range(len(rows_b)):
        for ci in range(len(cols_b)):
            v = mat[ri, ci]
            st = sig_stars(pmat[ri, ci])
            ax_b.text(ci, ri, f"{v:+.3f}{st}", ha="center", va="center",
                      fontsize=S.FS["small"], fontweight="bold" if abs(v) >= 0.025 else "normal")
    ax_b.set_xticks(np.arange(len(cols_b)))
    ax_b.set_xticklabels([lab for _, lab in cols_b], fontsize=S.FS["tick"])
    ax_b.set_yticks(np.arange(len(rows_b)))
    ax_b.set_yticklabels([lab for _, lab in rows_b], fontsize=S.FS["small"])
    ax_b.set_title("Disease-specific ΔP (OralMicro-FM)", fontsize=S.FS["title"], pad=5)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=S.FS["small"])
    cbar.set_label("ΔP (blue = risk ↓)", fontsize=S.FS["small"])
    S.tag(ax_b, "b", x=-0.38, y=1.05)

    # ---------------- Panel c: Dose-response of S. salivarius (Perio vs OSCC) ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    doses = [0, 1, 5, 15]
    xd = np.arange(len(doses), dtype=float)
    dkeys = [None, "dose_S_salivarius_1pct", "dose_S_salivarius_5pct", "dose_S_salivarius_15pct"]

    def get_curve(dis_key, m_key):
        ivs = dis_d[dis_key]["methods"][m_key]["interventions"]
        ys = [0.0] + [ivs[k]["all_cases"]["mean_delta_p"] for k in dkeys[1:]]
        ses = [0.0] + [ivs[k]["all_cases"]["se_delta_p"] for k in dkeys[1:]]
        return np.array(ys), np.array(ses)

    # Periodontitis FM & Untrained; OSCC FM & Untrained
    y_pf, e_pf = get_curve("perio", "oralfm")
    y_pu, e_pu = get_curve("perio", "untrained")
    y_of, e_of = get_curve("oscc", "oralfm")
    y_ou, e_ou = get_curve("oscc", "untrained")

    ax_c.errorbar(xd, y_pf, yerr=e_pf, color=S.COL["oralfm"], linestyle="-", marker="o",
                  markersize=4.0, linewidth=1.6, capsize=2.0, label="Perio: OralMicro-FM", zorder=5)
    ax_c.errorbar(xd, y_pu, yerr=e_pu, color=S.COL["randinit"], linestyle="--", marker="o",
                  markersize=3.2, linewidth=1.1, capsize=1.5, label="Perio: Untrained", zorder=3)
    ax_c.errorbar(xd, y_of, yerr=e_of, color=S.TAXON["species"], linestyle="-", marker="s",
                  markersize=3.8, linewidth=1.5, capsize=2.0, label="OSCC: OralMicro-FM", zorder=4)
    ax_c.errorbar(xd, y_ou, yerr=e_ou, color=S.TAXON["genus"], linestyle="--", marker="s",
                  markersize=3.2, linewidth=1.1, capsize=1.5, label="OSCC: Untrained", zorder=2)

    ax_c.axhline(0.0, color="black", linewidth=0.65, linestyle=":", zorder=1)
    ax_c.set_xticks(xd)
    ax_c.set_xticklabels(["0%", "1%", "5%", "15%"], fontsize=S.FS["tick"])
    ax_c.set_xlabel("Inserted S. salivarius relative abundance", fontsize=S.FS["label"])
    ax_c.set_ylabel("Mean risk shift (ΔP)", fontsize=S.FS["label"])
    ax_c.set_ylim(-0.044, 0.072)
    ax_c.set_title("Dose-response & disease directionality", fontsize=S.FS["title"], pad=5)
    ax_c.legend(loc="upper left", frameon=False, fontsize=S.FS["small"], ncol=2, columnspacing=0.9, handlelength=1.4)
    ax_c.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.45, zorder=0)
    ax_c.set_axisbelow(True)
    S.tag(ax_c, "c", x=-0.20, y=1.06)

    # ---------------- Panel d: Synergy breakdown in Periodontitis ----------------
    ax_d = fig.add_subplot(gs[1, 1])
    stages = [
        ("ko_consortium",              "KO red\nconsortium"),
        ("add_probiotic_combo",        "3-sp\nprobiotic"),
        ("combined_ko_plus_probiotic", "Combined\n(KO + prob.)"),
    ]
    xs = np.arange(len(stages), dtype=float)
    w = 0.34
    fm_s = [fm_i[k]["all_cases"]["mean_delta_p"] for k, _ in stages]
    fm_se = [fm_i[k]["all_cases"]["se_delta_p"] for k, _ in stages]
    un_s = [un_i[k]["all_cases"]["mean_delta_p"] for k, _ in stages]
    un_se = [un_i[k]["all_cases"]["se_delta_p"] for k, _ in stages]

    b1 = ax_d.bar(xs - w / 2, fm_s, width=w * 0.92, yerr=fm_se, color=S.COL["oralfm"],
                  edgecolor="black", linewidth=0.35,
                  error_kw=dict(ecolor="black", elinewidth=0.55, capsize=1.5), zorder=3)
    b2 = ax_d.bar(xs + w / 2, un_s, width=w * 0.92, yerr=un_se, color=S.COL["randinit"],
                  edgecolor="black", linewidth=0.35,
                  error_kw=dict(ecolor="black", elinewidth=0.55, capsize=1.5), zorder=2)

    for b, v, se in zip(b1, fm_s, fm_se):
        ax_d.text(b.get_x() + b.get_width() / 2, v - se - 0.004, f"{v:+.3f}",
                  ha="center", va="top", fontsize=S.FS["small"], fontweight="bold")
    for b, v, se in zip(b2, un_s, un_se):
        ax_d.text(b.get_x() + b.get_width() / 2, v - se - 0.004, f"{v:+.3f}",
                  ha="center", va="top", fontsize=S.FS["small"])

    ax_d.axhline(0.0, color="black", linewidth=0.7, zorder=4)
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([lab for _, lab in stages], fontsize=S.FS["small"])
    ax_d.set_ylim(-0.132, 0.015)
    ax_d.set_ylabel("Mean risk shift (ΔP)", fontsize=S.FS["label"])
    ax_d.set_title("Periodontitis KO + probiotic synergy", fontsize=S.FS["title"], pad=5)
    ax_d.yaxis.grid(True, color=S.GREY["pale"], linewidth=0.45, zorder=0)
    ax_d.set_axisbelow(True)
    S.tag(ax_d, "d", x=-0.24, y=1.06)

    S.save(fig, "s05_intervention")


if __name__ == "__main__":
    main()
