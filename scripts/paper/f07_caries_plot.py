"""图 7（临床应用：零样本儿童早期龋齿发病前风险预测与纵向轨迹追踪）画图脚本。
只读汇总好的结果，不训练、不评测。

输入：
  runs_paper/f07/pilot_caries.json
  runs_paper/f07/panel_d_onset.json
  runs_paper/f07/c1_temporal_inference.json

面板（3 行 6 格，宽 180 mm）：
  a  队列 1 前瞻性时序风险推理：仅凭 T1 临床健康牙零样本 OralMicro-FM 风险三分位，预测 T1–T5 累积龋齿发生率（KM 曲线，n = 500 颗健康牙）
  b  队列 1（PRJEB86033）3 个递进任务的零样本 AUROC（含按儿童分簇 bootstrap 95% CI）
  c  队列 1 仅限临床健康牙（status_tooth == "H"）的儿童分组纵向轨迹（H2H < H2C < C2C，T1–T5）
  d  队列 1 单牙发病倒计时对齐轨迹（122 颗 H->C 牙齿 vs ConfidentH 基线，高亮 -1 -> 0 配对跃升）
  e  队列 2（PRJNA803343）独立验证：唾液样本零样本风险纵向轨迹（1 / 2.5 / 4 岁 -> 6.5 岁结局）
  f  队列 2（PRJNA803343）独立验证：龈上菌斑样本零样本风险纵向轨迹（1 / 2.5 / 4 岁 -> 6.5 岁结局）

usage: python3 f07_caries_plot.py [--dir 结果目录] [--dpi 300]
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

G = json.load(open(HERE / "f07_caries_grid.json"))
NAME = "OralMicro-FM"

METHODS = [
    ("oralfm", NAME, S.COL["oralfm"]),
    ("s_mutans", "S. mutans", S.GREY["dark"]),
    ("clr_species", "species CLR", S.TAXON["species"]),
    ("untrained", "untrained", S.COL["randinit"]),
    ("clr_genus", "genus CLR", S.TAXON["genus"]),
]


def panel_a(ax, T):
    st = T["prospective_t1_healthy_teeth"]
    tps = ["T1", "T2", "T3", "T4", "T5"]
    x = np.arange(len(tps))
    c0, c1 = st["tertile_cuts"]

    specs = [
        ("High", f"High T1 risk (≥{c1:.2f}, n={st['groups']['High']['n_teeth']})",
         S.HEALTH["disease"], "s", "-", 1.5),
        ("Mid", f"Mid T1 risk ({c0:.2f}–{c1:.2f}, n={st['groups']['Mid']['n_teeth']})",
         S.GREY["dark"], "^", "--", 1.2),
        ("Low", f"Low T1 risk (<{c0:.2f}, n={st['groups']['Low']['n_teeth']})",
         S.HEALTH["health"], "o", "-", 1.3),
    ]
    for grp, lab, col, mk, ls, lw in specs:
        g = st["groups"][grp]
        y = 100.0 * np.array(g["km_cum_inc_T1_to_T5"])
        ax.step(x, y, where="post", color=col, lw=lw, ls=ls, marker=mk, ms=3.5,
                markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4)
        # End-of-curve KM cumulative incidence label
        ax.text(x[-1] + 0.10, y[-1], f"{y[-1]:.1f}%", ha="left", va="center",
                fontsize=5.2, fontweight="bold" if grp == "High" else "normal")

    hi = st["groups"]["High"]
    lo = st["groups"]["Low"]
    ratio = hi["raw_ever_c_rate"] / lo["raw_ever_c_rate"]
    p_hl = st["high_vs_low_fisher_p"]
    ax.text(
        0.04, 0.66,
        f"Observed onset (High vs Low):\n"
        f"{100*hi['raw_ever_c_rate']:.1f}% vs {100*lo['raw_ever_c_rate']:.1f}% "
        f"({ratio:.1f}×, p = {p_hl:.1e})",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.0, linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.75", lw=0.5),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tps, fontsize=6.0)
    ax.set_xlim(-0.15, 4.78)
    ax.set_ylim(-2, 74)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Follow-up visit (all teeth healthy at T1)")
    ax.set_ylabel("Cumulative caries onset (%)")
    ax.set_title(f"Prospective onset by T1 risk (n = {st['n_teeth']} teeth)",
                 fontsize=7, loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", fontsize=5.0, handlelength=1.4,
              handletextpad=0.35, borderaxespad=0.2)


def panel_b(ax, R1):
    tasks = [
        ("pre_CH_vs_ConfH", "Pre-onset H\nvs ConfH\n(838 vs 971)"),
        ("pre_CH_vs_AllStayH", "Pre-onset H\nvs AllStayH\n(838 vs 1,175)"),
        ("current_C_vs_ConfH", "Current C\nvs ConfH\n(491 vs 971)"),
    ]
    n_t = len(tasks)
    n_m = len(METHODS)
    w = 0.155
    x_base = np.arange(n_t)

    ax.axhline(0.5, color="0.65", lw=0.6, ls=":", zorder=1)
    for mi, (mk, ml, col) in enumerate(METHODS):
        xs = x_base + (mi - (n_m - 1) / 2) * w
        vals, lo, hi = [], [], []
        for tk, _ in tasks:
            d = R1["tasks"][tk]["methods"][mk]
            v = d["zeroshot"]
            c0, c1 = d["zeroshot_ci"]
            vals.append(v)
            lo.append(max(0.0, v - c0))
            hi.append(max(0.0, c1 - v))
        ax.bar(xs, vals, width=w * 0.88, color=col, edgecolor="black", linewidth=0.4,
               label=ml, zorder=3)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", color="black", ecolor="black",
                    elinewidth=0.6, capsize=1.4, capthick=0.55, zorder=4)
        for xi, vi, hi_i in zip(xs, vals, hi):
            if mk == "oralfm":
                ax.text(xi, vi + hi_i + 0.015, f"{vi:.3f}", ha="center", va="bottom",
                        fontsize=5.0, fontweight="bold")

    ax.set_xticks(x_base)
    ax.set_xticklabels([lab for _, lab in tasks], fontsize=5.6)
    ax.set_ylim(0.42, 1.04)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Zero-shot AUROC (95% CI)")
    ax.set_title("Cohort 1 zero-shot discrimination", fontsize=7, loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.0,
              handlelength=1.1, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.2)


def panel_c(ax, D):
    rows = D["healthy_only_hostgroup_tp"]
    tps = ["T1", "T2", "T3", "T4", "T5"]
    x = np.arange(len(tps))

    groups = [
        ("C2C", "C2C (caries-active children)", S.HEALTH["disease"], "s", "-"),
        ("H2C", "H2C (healthy → caries)", S.GREY["dark"], "^", "--"),
        ("H2H", "H2H (caries-free children)", S.HEALTH["health"], "o", "-"),
    ]
    for hg, lab, col, mk, ls in groups:
        sub = {r["tp"]: r for r in rows if r["hostgroup"] == hg}
        y = np.array([sub[t]["oralfm_mean"] for t in tps])
        lo = np.array([sub[t]["oralfm_ci95"][0] for t in tps])
        hi = np.array([sub[t]["oralfm_ci95"][1] for t in tps])
        ax.fill_between(x, lo, hi, color=col, alpha=0.16, linewidth=0, zorder=2)
        ax.plot(x, y, color=col, lw=1.4, ls=ls, marker=mk, ms=3.4,
                markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(tps, fontsize=6.0)
    ax.set_xlabel("Longitudinal visit (Cohort 1)")
    ax.set_ylabel("Zero-shot OralMicro-FM\ncaries risk P(caries)")
    ax.set_ylim(0.32, 0.86)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_title("Child trajectory on clinically healthy teeth only", fontsize=7, loc="left", pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=5.1, handlelength=1.8,
              handletextpad=0.4, borderaxespad=0.25)


def panel_d(ax, D):
    rts = [-4, -3, -2, -1, 0, 1, 2]
    x_conf = -5.4
    x_rt = np.array(rts, dtype=float)

    # Shading for caries-positive visits (t >= 0)
    ax.axvspan(-0.5, 2.55, color=S.GREY["bg"], zorder=0)
    ax.axvline(-0.5, color="black", lw=0.75, ls="--", zorder=2)

    # OralMicro-FM ConfidentH baseline reference line across plot
    fm_base = D["confident_h_baseline"]["oralfm"]["mean"]
    ax.axhline(fm_base, color=S.COL["oralfm"], lw=0.65, ls=":", alpha=0.75, zorder=1)

    series = [
        ("oralfm", NAME, S.COL["oralfm"], "o", 1.5, 3.6, -0.08),
        ("clr_species", "species CLR", S.TAXON["species"], "s", 1.1, 3.0, 0.0),
        ("untrained", "untrained", S.COL["randinit"], "^", 1.1, 3.2, 0.08),
    ]
    for key, lab, col, mk, lw, ms, dx in series:
        # ConfidentH anchor on left
        b = D["confident_h_baseline"][key]
        ax.errorbar(
            x_conf + dx * 1.4, b["mean"],
            yerr=[[b["mean"] - b["ci95_child"][0]], [b["ci95_child"][1] - b["mean"]]],
            fmt=mk, color=col, ecolor=col, markersize=ms, elinewidth=0.75, capsize=1.6,
            markeredgecolor="black", markeredgewidth=0.35, zorder=4,
        )
        by_rt = {r["rel_t"]: r for r in D["onset_aligned"][key]["by_rel_t"]}
        y = np.array([by_rt[rt]["mean"] for rt in rts])
        lo = np.array([by_rt[rt]["mean"] - by_rt[rt]["ci95_child"][0] for rt in rts])
        hi = np.array([by_rt[rt]["ci95_child"][1] - by_rt[rt]["mean"] for rt in rts])
        ax.errorbar(
            x_rt + dx, y, yerr=[lo, hi],
            color=col, ecolor=col, lw=lw, marker=mk, ms=ms, elinewidth=0.7, capsize=1.5,
            markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4 if key == "oralfm" else 3,
        )

    # Annotate paired -1 -> 0 jump for FM vs untrained
    p_fm = D["paired_pre_to_onset"]["oralfm"]["-1_to_0"]
    p_un = D["paired_pre_to_onset"]["untrained"]["-1_to_0"]
    ax.annotate(
        f"Paired −1→0:\nFM {p_fm['mean_delta']:+.3f} (p = {p_fm['wilcoxon_p']:.4f})\n"
        f"Untr. {p_un['mean_delta']:+.3f} (p = {p_un['wilcoxon_p']:.2f})",
        xy=(-0.05, 0.805), xytext=(-5.85, 0.965),
        fontsize=5.0, va="top", ha="left", linespacing=1.20,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.75", lw=0.5),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22",
                        color="black", lw=0.65, connectionstyle="arc3,rad=-0.10"),
    )

    ax.text(-2.5, 0.195, "Healthy (H)", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.text(1.0, 0.195, "Caries (C)", ha="center", va="bottom", fontsize=5.2, fontweight="bold")

    ns = [next(r["n_teeth"] for r in D["onset_aligned"]["oralfm"]["by_rel_t"] if r["rel_t"] == rt)
          for rt in rts]
    xticks = [x_conf] + list(x_rt)
    xlabs = ["ConfH\n(971)"] + [f"{rt:+d}\n({n})" if rt != 0 else f"0\n({n})"
                                for rt, n in zip(rts, ns)]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabs, fontsize=5.2)
    ax.set_xlim(-6.1, 2.55)
    ax.set_ylim(0.18, 0.99)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Visits relative to single-tooth onset (n teeth)")
    ax.set_ylabel("Zero-shot caries risk P(caries)")
    ax.set_title(f"Single-tooth onset alignment ({D['n_trans_teeth']} H→C teeth)",
                 fontsize=7, loc="left", pad=6)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.99, 0.07),
              fontsize=5.0, handlelength=1.4, handletextpad=0.35, borderaxespad=0.15)


def _panel_c2(ax, R2, site, title, ylim, yticks):
    rows = [r for r in R2["traj_group_tp"] if r["site"] == site]
    tp2x = {"T1": 0, "T2": 1, "T3": 2}
    specs = [
        ("CFAT", "CFAT (caries-free to 6.5 y)", S.HEALTH["health"], "o", "-"),
        ("C6.5", "C6.5 (onset by 6.5 y)", S.GREY["dark"], "^", "--"),
        ("C4", "C4 (onset by 4 y)", S.HEALTH["disease"], "s", "-"),
        ("C2.5", "C2.5 (onset by 2.5 y)", "black", "D", "-"),
    ]
    for grp, lab, col, mk, ls in specs:
        sub = sorted([r for r in rows if r["group"] == grp], key=lambda r: tp2x[r["tp"]])
        xs = [tp2x[r["tp"]] for r in sub]
        ys = [r["fm_mean"] for r in sub]
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, marker=mk, ms=3.8,
                markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4)
        # Value label on the last pre-onset visit of each group
        last_x, last_y = xs[-1], ys[-1]
        dy = (ylim[1] - ylim[0]) * 0.032
        if grp == "C2.5":
            ax.text(last_x, last_y + dy * 0.75, f"{last_y:.3f}",
                    ha="center", va="bottom", fontsize=5.0)
        elif grp == "CFAT":
            ax.text(last_x + 0.05, last_y - dy * 0.4, f"{last_y:.3f}",
                    ha="left", va="top", fontsize=5.0)
        else:
            ax.text(last_x + 0.06, last_y + dy * 0.15, f"{last_y:.3f}",
                    ha="left", va="bottom", fontsize=5.0, fontweight="bold")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T1 (1 y)", "T2 (2.5 y)", "T3 (4 y)"], fontsize=6.0)
    ax.set_xlim(-0.22, 2.48)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel("Sampling age before clinical onset (Cohort 2)")
    ax.set_ylabel("Zero-shot OralMicro-FM\ncaries risk P(caries)")
    ax.set_title(title, fontsize=7, loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", fontsize=5.0, handlelength=1.6,
              handletextpad=0.35, borderaxespad=0.2)


def place_tags(fig, rows):
    LEFT_X, RIGHT_X = 0.018, 0.500
    to_fig = fig.transFigure.inverted()
    for tags in rows:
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
    Ddir = Path(a.dir) if a.dir else S.ROOT / G["out"]
    R = json.load(open(Ddir / "pilot_caries.json"))
    D = json.load(open(Ddir / "panel_d_onset.json"))
    T = json.load(open(Ddir / "c1_temporal_inference.json"))

    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.98, 1.08, 0.94],
                          width_ratios=[1.0, 1.08], hspace=0.48, wspace=0.36)

    ax_a = fig.add_subplot(gs[0, 0]); panel_a(ax_a, T)
    ax_b = fig.add_subplot(gs[0, 1]); panel_b(ax_b, R["cohort1"])
    ax_c = fig.add_subplot(gs[1, 0]); panel_c(ax_c, D)
    ax_d = fig.add_subplot(gs[1, 1]); panel_d(ax_d, D)
    ax_e = fig.add_subplot(gs[2, 0])
    _panel_c2(ax_e, R["cohort2"], "saliva",
              "Cohort 2 saliva pre-onset trajectory", (0.14, 0.44), [0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ax_f = fig.add_subplot(gs[2, 1])
    _panel_c2(ax_f, R["cohort2"], "supragingival_plaque",
              "Cohort 2 plaque pre-onset trajectory", (0.07, 0.26), [0.08, 0.12, 0.16, 0.20, 0.24])

    place_tags(fig, [
        [(ax_a, "a", "L", 1.06), (ax_b, "b", "R", 1.06)],
        [(ax_c, "c", "L", 1.06), (ax_d, "d", "R", 1.06)],
        [(ax_e, "e", "L", 1.06), (ax_f, "f", "R", 1.06)],
    ])
    S.save(fig, "f07_caries", a.dpi)


if __name__ == "__main__":
    main()
