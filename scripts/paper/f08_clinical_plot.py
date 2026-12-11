"""图 8（全龋齿临床纵向应用：左侧三阶段模型工作流示意图 + 右侧三阶段数据验证）画图脚本。
只读汇总好的 JSON，不训练、不评测。

输入：
  runs_paper/f07/c1_temporal_inference.json
  runs_paper/f07/panel_d_onset.json
  runs_paper/f07/pilot_stage2_ko.json
  runs_paper/f07/pilot_caries_treatment.json

三阶段布局（3 行 × [左示意图 + 右 2 数据格]，宽 180 mm，100% 龋齿主题）：
  Stage 1 · 未患病筛查（肉眼见洞前）：
    [示意图] 健康牙菌斑 -> OralMicro-FM (冻结风险探针) -> 高/低危分层与提前预警
    a  T1 健康牙零样本风险三分位前瞻性累积发病率折线图（PRJEB86033，n = 500 颗牙）
    b  单牙发病倒计时对齐轨迹（122 颗 H->C 牙齿 vs Always H 基线，基线归零 ΔP）
  Stage 2 · 找生态病因与患者分型（in-silico 敲除扫描）：
    [示意图] 龋齿牙菌斑（删去目标菌/菌群） -> OralMicro-FM (冻结 5-fold 跨研究 OOF 探针) -> 致龋驱动 vs 保护共生 & 患者大类
    c  单菌 in-silico 敲除风险变化 ΔP 扫描（250 例 heldout 牙菌斑龋齿样本，Top 8 致龋驱动 vs Top 4 保护共生）
    d  1,021 例牙菌斑龋齿患者生态亚型 × 功能菌群敲除响应矩阵（含保护共生阴性对照列）
  Stage 3 · 患病治疗后看预后（物理去腐充填 vs 表层化学止龋）：
    [示意图] 去腐充填 / 表层涂 SDF -> OralMicro-FM (冻结探针随访监测) -> 风险下降 vs 维持高位
    e  S-ECC 综合去腐充填治疗前后零样本风险下降（PRJNA904481，n = 33 对，0m -> 1m）
    f  氟化氨银（SDF）表层止龋 vs 完整健康釉质对照（PRJNA699569，n = 14 完整釉质 + 15 对）

usage: python3 f08_clinical_plot.py [--dpi 300]
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

G = json.load(open(HERE / "f08_clinical_grid.json"))
NAME = "OralMicro-FM"


def _fmt_p(p):
    if p < 1e-4:
        return f"p = {p:.1e}"
    if p < 0.01:
        return f"p = {p:.4f}"
    return f"p = {p:.2f}"


# ---------------- Left-column visual schematics ----------------

def _rbox(ax, x, y, w, h, fc="white", ec="black", lw=0.7, r=0.035, z=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))


def _arr(ax, x0, y0, x1, y1, lw=0.8):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_width=2.4,head_length=3.0",
        color="black", linewidth=lw, zorder=5,
    ))


def _init_schematic_ax(ax, stage_num, stage_title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.02, 0.015), 0.96, 0.97,
        boxstyle="round,pad=0.008,rounding_size=0.04",
        facecolor=S.GREY["bg"], edgecolor=S.GREY["light"], linewidth=0.6, zorder=0,
    ))
    ax.text(0.50, 0.925, f"{stage_num} · {stage_title}", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color="black", zorder=4)


def schematic_stage1(ax):
    _init_schematic_ax(ax, "Stage 1", "Screening")

    # 1. Input: healthy tooth plaque 16S abundance bars
    _rbox(ax, 0.08, 0.69, 0.84, 0.17, fc="white", ec=S.HEALTH["health"], lw=0.9)
    ax.text(0.50, 0.822, "Healthy tooth plaque (T1)", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    # Mini abundance spectrum bars
    bar_x = np.linspace(0.20, 0.74, 7)
    bar_h = [0.070, 0.045, 0.062, 0.025, 0.052, 0.032, 0.018]
    for bx, bh in zip(bar_x, bar_h):
        ax.add_patch(plt.Rectangle((bx, 0.708), 0.052, bh, fc=S.HEALTH["health"],
                                   ec="black", lw=0.35, zorder=4))

    _arr(ax, 0.50, 0.682, 0.50, 0.618)

    # 2. OralMicro-FM frozen encoder -> 512-d embedding -> linear risk probe
    _rbox(ax, 0.08, 0.37, 0.84, 0.24, fc="white", ec=S.COL["oralfm"], lw=1.35)
    ax.text(0.50, 0.568, "OralMicro-FM (frozen)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color="black", zorder=4)
    # 512-d embedding heatmap strip
    emb_cols = [S.COL["oralfm"], S.COL["randinit"], S.GREY["pale"],
                S.TAXON["species"], S.COL["randinit"], S.COL["oralfm"],
                S.GREY["mid"], S.TAXON["species"]]
    for i, c in enumerate(emb_cols):
        ax.add_patch(plt.Rectangle((0.17 + i * 0.082, 0.482), 0.072, 0.044,
                                   fc=c, ec="black", lw=0.3, zorder=4))
    ax.text(0.50, 0.440, "512-d emb → linear probe", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    ax.text(0.50, 0.394, "zero-shot P(caries)", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", zorder=4)

    _arr(ax, 0.50, 0.362, 0.50, 0.298)

    # 3. Output: T1 risk tertile stratification -> validate future onset
    _rbox(ax, 0.08, 0.045, 0.84, 0.245, fc="white", ec=S.HEALTH["disease"], lw=0.9)
    ax.text(0.50, 0.255, "Stratify T1 teeth", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", zorder=4)
    tiers = [
        (0.188, 0.54, S.HEALTH["disease"], "High"),
        (0.132, 0.36, S.GREY["dark"], "Mid"),
        (0.076, 0.20, S.HEALTH["health"], "Low"),
    ]
    for ty, tw, col, lab in tiers:
        ax.text(0.14, ty + 0.018, lab, ha="left", va="center", fontsize=5.0, color="black", zorder=4)
        ax.add_patch(plt.Rectangle((0.35, ty), tw, 0.036, fc=col, ec="black", lw=0.35, zorder=4))


def schematic_stage2(ax):
    _init_schematic_ax(ax, "Stage 2", "Etiology")

    # 1. Input: caries plaque with in-silico deleted species/guild token
    _rbox(ax, 0.08, 0.69, 0.84, 0.17, fc="white", ec=S.HEALTH["disease"], lw=0.9)
    ax.text(0.50, 0.822, "Caries plaque (n=1,021)", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    chips = [("sp1", S.GREY["pale"], "black"), ("sp2", S.GREY["pale"], "black"),
             ("×", "white", S.HEALTH["disease"]), ("sp4", S.GREY["pale"], "black")]
    for i, (txt, fc, ec) in enumerate(chips):
        cx = 0.125 + i * 0.195
        is_ko = (txt == "×")
        ax.add_patch(FancyBboxPatch((cx, 0.712), 0.16, 0.068,
                                    boxstyle="round,pad=0.006,rounding_size=0.02",
                                    fc=fc, ec=ec, lw=1.0 if is_ko else 0.45,
                                    ls="--" if is_ko else "-", zorder=4))
        ax.text(cx + 0.08, 0.746, txt, ha="center", va="center",
                fontsize=5.5 if is_ko else 5.0,
                fontweight="bold" if is_ko else "normal",
                color="black", zorder=5)

    _arr(ax, 0.50, 0.682, 0.50, 0.618)

    # 2. OralMicro-FM frozen in-silico knockout
    _rbox(ax, 0.08, 0.37, 0.84, 0.24, fc="white", ec=S.COL["oralfm"], lw=1.35)
    ax.text(0.50, 0.568, "OralMicro-FM (frozen)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color="black", zorder=4)
    ax.text(0.50, 0.495, "In-silico species/guild KO", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    ax.text(0.50, 0.415, "ΔP = P(KO) − P(orig)\n(5-fold study OOF)", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", linespacing=1.15, zorder=4)

    _arr(ax, 0.50, 0.362, 0.50, 0.298)

    # 3. Output: drivers vs protective + patient subtypes
    _rbox(ax, 0.08, 0.045, 0.84, 0.245, fc="white", ec=S.TAXON["species"], lw=0.9)
    ax.text(0.50, 0.255, "Drivers & subtypes", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", zorder=4)
    # Mini diverging bar icon around x=0.50
    ax.plot([0.50, 0.50], [0.125, 0.220], color="black", lw=0.6, zorder=4)
    ax.add_patch(plt.Rectangle((0.20, 0.180), 0.30, 0.030, fc=S.HEALTH["disease"],
                               ec="black", lw=0.35, zorder=4))
    ax.add_patch(plt.Rectangle((0.50, 0.135), 0.24, 0.030, fc=S.HEALTH["health"],
                               ec="black", lw=0.35, zorder=4))
    ax.text(0.18, 0.195, "−", ha="right", va="center", fontsize=5.2, fontweight="bold", zorder=5)
    ax.text(0.76, 0.150, "+", ha="left", va="center", fontsize=5.2, fontweight="bold", zorder=5)
    ax.text(0.50, 0.082, "Driver ↓  |  Prot. ↑", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)


def schematic_stage3(ax):
    _init_schematic_ax(ax, "Stage 3", "Prognosis")

    # 1. Input: paired pre vs post treatment plaque
    _rbox(ax, 0.08, 0.69, 0.84, 0.17, fc="white", ec=S.HEALTH["disease"], lw=0.9)
    ax.text(0.50, 0.822, "Paired pre / post plaque", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    ax.add_patch(FancyBboxPatch((0.14, 0.712), 0.28, 0.068,
                                boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc="white", ec=S.HEALTH["disease"], lw=1.1, zorder=4))
    ax.text(0.28, 0.746, "Pre", ha="center", va="center", fontsize=5.0, color="black",
            fontweight="bold", zorder=5)
    _arr(ax, 0.44, 0.746, 0.56, 0.746, lw=0.75)
    ax.add_patch(FancyBboxPatch((0.58, 0.712), 0.28, 0.068,
                                boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc=S.GREY["pale"], ec=S.GREY["dark"], lw=0.8, zorder=4))
    ax.text(0.72, 0.746, "Post", ha="center", va="center", fontsize=5.0, color="black",
            fontweight="bold", zorder=5)

    _arr(ax, 0.50, 0.682, 0.50, 0.618)

    # 2. Same frozen OralMicro-FM risk probe
    _rbox(ax, 0.08, 0.37, 0.84, 0.24, fc="white", ec=S.COL["oralfm"], lw=1.35)
    ax.text(0.50, 0.568, "OralMicro-FM (frozen)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color="black", zorder=4)
    ax.text(0.50, 0.490, "Same caries probe", ha="center", va="center",
            fontsize=5.0, color="black", zorder=4)
    ax.text(0.50, 0.415, "Track ΔP(caries)\npre → post", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", linespacing=1.15, zorder=4)

    _arr(ax, 0.50, 0.362, 0.50, 0.298)

    # 3. Output: Repair (risk drops) vs SDF (risk persists) mini paired bars
    _rbox(ax, 0.08, 0.045, 0.84, 0.245, fc="white", ec=S.GREY["dark"], lw=0.85)
    ax.text(0.30, 0.255, "Repair ↓", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", zorder=4)
    ax.add_patch(plt.Rectangle((0.18, 0.075), 0.10, 0.135, fc=S.HEALTH["disease"], ec="black", lw=0.4, zorder=4))
    ax.add_patch(plt.Rectangle((0.30, 0.075), 0.10, 0.075, fc=S.GREY["mid"], ec="black", lw=0.4, zorder=4))

    ax.plot([0.50, 0.50], [0.07, 0.26], color=S.GREY["light"], lw=0.6, ls="--", zorder=3)

    ax.text(0.70, 0.255, "SDF ↔", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color="black", zorder=4)
    ax.add_patch(plt.Rectangle((0.59, 0.075), 0.10, 0.135, fc=S.HEALTH["disease"], ec="black", lw=0.4, zorder=4))
    ax.add_patch(plt.Rectangle((0.71, 0.075), 0.10, 0.138, fc=S.GREY["mid"], ec="black", lw=0.4, zorder=4))


# ---------------- Stage 1: Pre-onset screening ----------------

def panel_a(ax, T, CL):
    st = T["prospective_t1_healthy_teeth"]
    tps = ["T1", "T2", "T3", "T4", "T5"]
    x = np.arange(len(tps))
    c0, c1 = st["tertile_cuts"]

    specs = [
        ("High", f"High (≥{c1:.2f}, n={st['groups']['High']['n_teeth']})",
         S.HEALTH["disease"], "s", "-", 1.5),
        ("Mid", f"Mid ({c0:.2f}–{c1:.2f}, n={st['groups']['Mid']['n_teeth']})",
         S.GREY["dark"], "^", "--", 1.2),
        ("Low", f"Low (<{c0:.2f}, n={st['groups']['Low']['n_teeth']})",
         S.HEALTH["health"], "o", "-", 1.3),
    ]
    for grp, lab, col, mk, ls, lw in specs:
        g = st["groups"][grp]
        y = 100.0 * np.array(g["km_cum_inc_T1_to_T5"])
        ax.plot(x, y, color=col, lw=lw, ls=ls, marker=mk, ms=3.5,
                markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4)
        ax.text(x[-1] + 0.10, y[-1], f"{y[-1]:.1f}%", ha="left", va="center",
                fontsize=5.1, fontweight="bold" if grp == "High" else "normal")

    hi = st["groups"]["High"]
    lo = st["groups"]["Low"]
    ratio = hi["raw_ever_c_rate"] / lo["raw_ever_c_rate"]
    p_glmm = CL["stage1a"]["glmm_tertile"]["coefs"]["High_vs_Low"]["p"]
    ax.text(
        0.04, 0.56,
        f"Observed onset (H vs L):\n"
        f"{100*hi['raw_ever_c_rate']:.1f}% vs {100*lo['raw_ever_c_rate']:.1f}% ({ratio:.1f}×)\n"
        f"Child GLMM {_fmt_p(p_glmm)}",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.0, linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=S.GREY["light"], lw=0.5),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tps, fontsize=5.8)
    ax.set_xlim(-0.18, 4.90)
    ax.set_ylim(-2, 76)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Follow-up visit (all teeth healthy at T1)")
    ax.set_ylabel("Observed cumulative caries onset (%)")
    ax.set_title(f"Observed onset by FM T1 risk (n={st['n_teeth']})",
                 fontsize=6.4, loc="left", pad=6)
    leg = ax.legend(title="OralMicro-FM T1 P(caries):", title_fontsize=5.0,
                    frameon=False, loc="upper left", fontsize=5.0, handlelength=1.2,
                    handletextpad=0.30, borderaxespad=0.16)
    leg._legend_box.align = "left"
    leg.get_title().set_fontweight("bold")


def panel_b(ax, D, CL):
    rts = [-2, -1, 0, 1, 2]
    x_conf = -3.25
    x_rt = np.array(rts, dtype=float)

    ax.axvspan(-0.5, 2.55, color=S.GREY["bg"], zorder=0)
    ax.axvline(-0.5, color="black", lw=0.75, ls="--", zorder=2)
    ax.axhline(0.0, color=S.GREY["mid"], lw=0.65, ls=":", zorder=1)

    series = [
        ("oralfm", NAME, S.COL["oralfm"], "o", 1.5, 3.5, -0.07),
        ("clr_species", "species CLR", S.TAXON["species"], "s", 1.1, 2.9, 0.0),
        ("untrained", "untrained", S.COL["randinit"], "^", 1.1, 3.1, 0.07),
    ]
    for key, lab, col, mk, lw, ms, dx in series:
        b = D["confident_h_baseline"][key]
        base = b["mean"]
        ax.errorbar(
            x_conf + dx * 1.4, 0.0,
            yerr=[[base - b["ci95_child"][0]], [b["ci95_child"][1] - base]],
            fmt=mk, color=col, ecolor=col, markersize=ms, elinewidth=0.75, capsize=1.5,
            markeredgecolor="black", markeredgewidth=0.35, zorder=4,
        )
        by_rt = {r["rel_t"]: r for r in D["onset_aligned"][key]["by_rel_t"]}
        y = np.array([by_rt[rt]["mean"] - base for rt in rts])
        lo = np.array([by_rt[rt]["mean"] - by_rt[rt]["ci95_child"][0] for rt in rts])
        hi = np.array([by_rt[rt]["ci95_child"][1] - by_rt[rt]["mean"] for rt in rts])
        ax.errorbar(
            x_rt + dx, y, yerr=[lo, hi],
            color=col, ecolor=col, lw=lw, marker=mk, ms=ms, elinewidth=0.7, capsize=1.4,
            markeredgecolor="black", markeredgewidth=0.35, label=lab, zorder=4 if key == "oralfm" else 3,
        )

    p_fm_ch = CL["stage1b"]["paired_oralfm"]
    p_un_ch = CL["stage1b"]["paired_untrained"]
    fm_y0 = next(r["mean"] for r in D["onset_aligned"]["oralfm"]["by_rel_t"] if r["rel_t"] == 0) - D["confident_h_baseline"]["oralfm"]["mean"]
    ax.annotate(
        f"Paired jump ({p_fm_ch['n_children']} ch):\n"
        f"FM {p_fm_ch['child_mean_delta']:+.3f} ({_fmt_p(p_fm_ch['child_wilcoxon_p'])})\n"
        f"Untr. {p_un_ch['child_mean_delta']:+.3f} (NS)",
        xy=(-0.07, fm_y0 + 0.015), xytext=(-3.72, 0.455),
        fontsize=5.0, va="top", ha="left", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=S.GREY["light"], lw=0.5),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22",
                        color="black", lw=0.65, connectionstyle="arc3,rad=-0.10"),
    )

    ax.text(-1.5, -0.095, "Pre-onset (H)", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    ax.text(1.0, -0.095, "Caries (C)", ha="center", va="bottom", fontsize=5.0, fontweight="bold")

    ns = [next(r["n_teeth"] for r in D["onset_aligned"]["oralfm"]["by_rel_t"] if r["rel_t"] == rt)
          for rt in rts]
    stage_names = ["2 pre", "1 pre", "Onset", "Post +1", "Post +2"]
    xticks = [x_conf] + list(x_rt)
    xlabs = ["Always H\n(971)"] + [f"{nm}\n({n})" for nm, n in zip(stage_names, ns)]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabs, fontsize=5.0)
    ax.set_xlim(-3.90, 2.55)
    ax.set_ylim(-0.11, 0.48)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Clinical stage relative to onset (n teeth)")
    ax.set_ylabel("Risk elevation ΔP(caries) vs Always H")
    ax.set_title(f"Risk elevation across onset ({D['n_trans_teeth']} H→C)",
                 fontsize=6.5, loc="left", pad=6)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.99, 0.08),
              fontsize=5.0, handlelength=1.2, handletextpad=0.30, borderaxespad=0.15)


# ---------------- Stage 2: Ecological etiology & subtyping ----------------

def _short_sp(name):
    parts = name.split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1]}"
    return name


def panel_c(ax, KO):
    # Objective filter: n_present >= 30 (out of 250 heldout plaque caries cases)
    # Show top 8 cariogenic drivers (most negative ΔP) + top 4 protective commensals (most positive ΔP)
    sp = [d for d in KO["partA_species_ko"] if d["n_present"] >= 30]
    sp_sorted = sorted(sp, key=lambda d: d["mean_dp"])
    drivers = sp_sorted[:8]              # most negative first
    prot = sp_sorted[-4:]                # least positive -> most positive (C. durum at bottom)
    items = drivers + prot

    y = np.arange(len(items))[::-1]      # top = S. mutans, bottom = C. durum
    vals = np.array([d["mean_dp"] for d in items])
    sems = np.array([d["sem_dp"] for d in items])
    cols = [S.HEALTH["disease"] if v < 0 else S.HEALTH["health"] for v in vals]
    labs = [_short_sp(d["name"]) for d in items]

    ax.axvline(0.0, color="black", lw=0.75, zorder=2)
    ax.axhline(3.5, color=S.GREY["mid"], lw=0.6, ls="--", zorder=1)

    ax.barh(y, vals, height=0.66, color=cols, edgecolor="black", linewidth=0.4,
            xerr=sems, error_kw=dict(color="black", ecolor="black", elinewidth=0.6, capsize=1.3),
            zorder=3)

    # Highlight S. mutans and C. durum exact values
    ax.text(vals[0] - sems[0] - 0.004, y[0], f"{vals[0]:+.2f}",
            ha="right", va="center", fontsize=5.0, fontweight="bold")
    ax.text(vals[-1] + sems[-1] + 0.004, y[-1], f"{vals[-1]:+.2f}",
            ha="left", va="center", fontsize=5.0, fontweight="bold")

    ax.text(-0.168, 7.6, "Driver\n(KO ↓risk)",
            ha="left", va="center", fontsize=5.0, fontweight="bold", linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=S.HEALTH["disease"], lw=0.6))
    ax.text(0.114, 2.75, "Protective\n(KO ↑risk)",
            ha="right", va="center", fontsize=5.0, fontweight="bold", linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=S.HEALTH["health"], lw=0.6))

    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=5.0, fontstyle="italic")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(-0.175, 0.118)
    ax.set_xticks([-0.15, -0.10, -0.05, 0.00, 0.05, 0.10])
    ax.set_ylim(-0.65, len(items) - 0.35)
    ax.set_xlabel("In-silico KO risk shift ΔP(caries)")
    ax.set_title("Single-species KO scan (n=250 plaque)", fontsize=6.4, loc="left", pad=6)


def panel_d(ax, KO):
    sub_keys = ["Mutans", "Prevotella", "Actino_Lepto", "Aciduric", "Veillonella", "Diffuse_low"]
    sub_names = ["Mutans", "Prevotella", "Actino/Lepto", "Aciduric", "Veillonella", "Diffuse/low"]
    col_keys = ["Mutans", "Prevotella", "Actino_Lepto", "Aciduric", "Veillonella", "Commensal"]
    col_labs = ["Mutans", "Prevot.", "Actino.", "Acidur.", "Veill.", "Comm.\n(ctrl)"]

    subs = KO["partB_subtypes"]
    mat = np.zeros((len(sub_keys), len(col_keys)), dtype=float)
    row_labs = []
    for ri, (sk, sn) in enumerate(zip(sub_keys, sub_names)):
        sd = subs[sk]
        row_labs.append(f"{sn} ({100*sd['frac']:.0f}%)")
        for ci, ck in enumerate(col_keys):
            mat[ri, ci] = sd["ko_response"][ck]

    # Soft diverging colormap using figstyle disease/health hues blended with white so black text is crisp
    c_neg = tuple(0.48 * c + 0.52 * 1.0 for c in to_rgb(S.HEALTH["disease"]))
    c_pos = tuple(0.48 * c + 0.52 * 1.0 for c in to_rgb(S.HEALTH["health"]))
    cmap = LinearSegmentedColormap.from_list("ko_div", [c_neg, (1.0, 1.0, 1.0), c_pos])

    ax.imshow(mat, cmap=cmap, vmin=-0.16, vmax=0.16, aspect="auto", zorder=1)

    # Cell grid & separators
    for xline in np.arange(-0.5, len(col_keys), 1.0):
        ax.axvline(xline, color="white", lw=0.8, zorder=2)
    for yline in np.arange(-0.5, len(sub_keys), 1.0):
        ax.axhline(yline, color="white", lw=0.8, zorder=2)
    ax.axvline(4.5, color="black", lw=0.9, ls="--", zorder=3)
    ax.axhline(4.5, color="black", lw=0.8, ls="--", zorder=3)

    for ri in range(len(sub_keys)):
        for ci in range(len(col_keys)):
            v = mat[ri, ci]
            is_diag = (ri == ci and ri < 5)
            is_strong = is_diag or (ci == 5 and v >= 0.04)
            txt = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
            ax.text(ci, ri, txt, ha="center", va="center",
                    fontsize=5.0, fontweight="bold" if is_strong else "normal",
                    color="black", zorder=4)

    ax.set_xticks(np.arange(len(col_keys)))
    ax.set_xticklabels(col_labs, fontsize=5.0)
    ax.set_yticks(np.arange(len(sub_keys)))
    ax.set_yticklabels(row_labs, fontsize=5.0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_color("black")
    ax.set_xlabel("Knocked-out ecological guild (cell = mean ΔP)")
    ax.set_title(f"Patient subtypes × guild KO (n={KO['n_plaque_cases']:,})",
                 fontsize=6.4, loc="left", pad=6)


# ---------------- Stage 3: Post-treatment prognosis ----------------

def panel_e(ax, TR_C):
    m = TR_C["part2_treatment_risk"]["PRJNA904481"]["methods"]
    methods = [
        ("oralfm", NAME),
        ("clr_species", "species\nCLR"),
        ("clr_genus", "genus\nCLR"),
        ("untrained", "untrained"),
    ]
    x = np.arange(len(methods))
    w = 0.34

    pre_vals = [m[mk]["mean_a"] for mk, _ in methods]
    post_vals = [m[mk]["mean_b"] for mk, _ in methods]
    pre_sems = [m[mk]["sem_a"] for mk, _ in methods]
    post_sems = [m[mk]["sem_b"] for mk, _ in methods]
    p_vals = [m[mk]["wilcoxon_p"] for mk, _ in methods]
    f_down = [m[mk]["frac_decreased"] for mk, _ in methods]
    n_p = m["oralfm"]["n_paired"]

    ax.bar(x - w / 2, pre_vals, width=w * 0.90, color=S.HEALTH["disease"], edgecolor="black",
           linewidth=0.45, yerr=pre_sems, error_kw=dict(color="black", ecolor="black", elinewidth=0.6, capsize=1.4),
           label=f"Pre-repair 0m (n={n_p})", zorder=3)
    ax.bar(x + w / 2, post_vals, width=w * 0.90, color=S.GREY["mid"], edgecolor="black",
           linewidth=0.45, yerr=post_sems, error_kw=dict(color="black", ecolor="black", elinewidth=0.6, capsize=1.4),
           label=f"Post-repair 1m (n={n_p})", zorder=3)

    for i, (va, vb, sa, sb, pm, fd) in enumerate(zip(pre_vals, post_vals, pre_sems, post_sems, p_vals, f_down)):
        y_br = max(va + sa, vb + sb) + 0.028
        ax.plot([x[i] - w / 2, x[i] - w / 2, x[i] + w / 2, x[i] + w / 2],
                [y_br - 0.012, y_br, y_br, y_br - 0.012], color="black", lw=0.55)
        tag = f"{_fmt_p(pm)}\n({100*fd:.0f}%↓)"
        ax.text(x[i], y_br + 0.008, tag, ha="center", va="bottom",
                fontsize=5.0, fontweight="bold" if i == 0 else "normal", linespacing=1.08)

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in methods], fontsize=5.2)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_ylim(0.0, 0.90)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Zero-shot caries risk P(caries)")
    ax.set_title("Caries repair: 0m→1m (PRJNA904481)", fontsize=6.5, loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", fontsize=5.0, handlelength=0.9,
              handletextpad=0.25, borderaxespad=0.18)


def panel_f(ax, TR_C):
    m = TR_C["part2_treatment_risk"]["PRJNA699569"]["methods"]
    methods = [
        ("oralfm", NAME),
        ("clr_species", "species\nCLR"),
        ("clr_genus", "genus\nCLR"),
        ("untrained", "untrained"),
    ]
    groups = [
        ("intact enamel", "Intact enamel (n=14)", S.HEALTH["health"]),
        ("pre-SDF surface biofilm", "Pre-SDF caries (n=15)", S.HEALTH["disease"]),
        ("post-SDF surface biofilm", "Post-SDF caries (n=15)", S.GREY["mid"]),
    ]
    x = np.arange(len(methods))
    w = 0.25

    for gi, (gk, gl, col) in enumerate(groups):
        xs = x + (gi - 1) * w
        means = [m[mk]["by_group"][gk]["mean"] for mk, _ in methods]
        sems = [m[mk]["by_group"][gk]["sd"] / np.sqrt(m[mk]["by_group"][gk]["n"]) for mk, _ in methods]
        ax.bar(xs, means, width=w * 0.90, color=col, edgecolor="black", linewidth=0.45,
               yerr=sems, error_kw=dict(color="black", ecolor="black", elinewidth=0.6, capsize=1.4),
               label=gl, zorder=3)

    fm = m["oralfm"]
    y_br = max(
        fm["by_group"]["intact enamel"]["mean"] + fm["by_group"]["intact enamel"]["sd"] / np.sqrt(14),
        fm["by_group"]["pre-SDF surface biofilm"]["mean"] + fm["by_group"]["pre-SDF surface biofilm"]["sd"] / np.sqrt(15),
    ) + 0.045
    ax.plot([x[0] - w, x[0] - w, x[0], x[0]],
            [y_br - 0.015, y_br, y_br, y_br - 0.015], color="black", lw=0.6)
    ax.text(x[0] - w / 2, y_br + 0.012, _fmt_p(fm["mwu_pre_gt_intact_p"]),
            ha="center", va="bottom", fontsize=5.0, fontweight="bold")

    ax.text(
        0.98, 0.97,
        f"Caries > intact:\n{_fmt_p(fm['mwu_pre_gt_intact_p'])}\n"
        f"Pre→post: NS",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.0, linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=S.GREY["light"], lw=0.5),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in methods], fontsize=5.2)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_xlim(-0.62, 3.55)
    ax.set_ylim(0.0, 1.30)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Zero-shot caries risk P(caries)")
    ax.set_title("Topical SDF vs intact enamel (PRJNA699569)", fontsize=6.5, loc="left", pad=6)
    ax.legend(frameon=False, loc="upper left", fontsize=5.0, handlelength=0.85,
              handletextpad=0.25, borderaxespad=0.15)


def place_tags(fig, rows):
    to_fig = fig.transFigure.inverted()
    for tags in rows:
        ys = [to_fig.transform(ax.transAxes.transform((0.5, y)))[1] for ax, _, y in tags]
        yrow = max(ys)
        for ax, s, _ in tags:
            x0 = to_fig.transform(ax.transAxes.transform((0.0, 1.0)))[0] - 0.042
            fig.text(x0, yrow, s, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    T = json.load(open(S.ROOT / G["inputs"]["temporal_c1"]))
    CL = json.load(open(S.ROOT / G["inputs"]["clustered_c1"]))
    D = json.load(open(S.ROOT / G["inputs"]["onset_d"]))
    KO = json.load(open(S.ROOT / G["inputs"]["stage2_ko"]))
    TR_C = json.load(open(S.ROOT / G["inputs"]["caries_treatment"]))

    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 8.95))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.96, bottom=0.05)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.02, 1.04, 0.96],
                          width_ratios=[0.64, 1.0, 1.06], hspace=0.48, wspace=0.46)

    ax_s1 = fig.add_subplot(gs[0, 0]); schematic_stage1(ax_s1)
    ax_a = fig.add_subplot(gs[0, 1]); panel_a(ax_a, T, CL)
    ax_b = fig.add_subplot(gs[0, 2]); panel_b(ax_b, D, CL)

    ax_s2 = fig.add_subplot(gs[1, 0]); schematic_stage2(ax_s2)
    ax_c = fig.add_subplot(gs[1, 1]); panel_c(ax_c, KO)
    ax_d = fig.add_subplot(gs[1, 2]); panel_d(ax_d, KO)

    ax_s3 = fig.add_subplot(gs[2, 0]); schematic_stage3(ax_s3)
    ax_e = fig.add_subplot(gs[2, 1]); panel_e(ax_e, TR_C)
    ax_f = fig.add_subplot(gs[2, 2]); panel_f(ax_f, TR_C)

    place_tags(fig, [
        [(ax_a, "a", 1.05), (ax_b, "b", 1.05)],
        [(ax_c, "c", 1.05), (ax_d, "d", 1.05)],
        [(ax_e, "e", 1.05), (ax_f, "f", 1.05)],
    ])
    S.save(fig, "f08_clinical", a.dpi)


if __name__ == "__main__":
    main()
