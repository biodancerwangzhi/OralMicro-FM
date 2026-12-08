"""图 1 为什么需要口腔专用模型：a–d 四格组图（2×2）。设计和计算过程见 自用/0_3图片设计.md 图 1 一节。

  a  善恶同属：龋病 case / control 的属组成 + 链球菌种内份额（左右分栏 + 放大框）
  b  V-region 碎片化：16S 基因图 + 同种跨区段 / 异属同区段的 6-mer 余弦相似度密度
  c  种→未注释折叠：上各 V-region 表可分辨种数（竖直堆叠柱），下同一菌在两张表里落空 / 折叠（示意矩阵）
  d  泛生态语料：上 MicrobeAtlas 样本的环境构成，下 泛生态资源对我们口腔评测集的覆盖（11-17 起替换旧的微生境分化）

输入  runs_paper/f01/f01_whyoral_results.json（只读这一个文件；由 LAN 上 f01_whyoral_run.py 按
      f01_whyoral_grid.json 算出，grid 的 md5 不一致时拒绝画图）
输出  work/figures/f01_whyoral.pdf/.png
本脚本不做任何计算。旧的分格脚本在 archive_scripts/（f01_panels_1116）。

usage: python3 scripts/paper/f01_whyoral_plot.py [--dpi 300] [--out f01_whyoral]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt
from matplotlib.patches import Polygon, FancyBboxPatch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

GRID = HERE / "f01_whyoral_grid.json"
RESULTS = ROOT / "runs_paper" / "f01" / "f01_whyoral_results.json"


def load_results():
    R = json.load(open(RESULTS))
    gmd5 = hashlib.md5(GRID.read_bytes()).hexdigest()
    if R.get("grid_md5") != gmd5:
        raise SystemExit(f"{RESULTS} was computed from another grid version; rerun f01_whyoral_run.py on LAN")
    return R


def short_sp(name):
    """'Streptococcus sanguinis' -> 'S. sanguinis'; '_sensu_stricto' 之类的后缀不显示。"""
    g, sp_ = name.split(" ", 1)
    return f"{g[0]}. {sp_.split('_')[0]}"


def pct(v):
    if v == 0:
        return "0%"
    if v < 0.001:
        return "<0.1%"
    return f"{v:.1%}" if v < 0.1 else f"{v:.0%}"


FS = S.FS
TX, GR, HL = S.TAXON, S.GREY, S.HEALTH


def spread(ys, gap):
    """一维排开标签：按原顺序（自下而上）保证相邻间距 >= gap，尽量贴近原位置。"""
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Panel a — 善恶同属：属组成（左）+ 链球菌内选定种的 log2FC（右，放大框）
# ═══════════════════════════════════════════════════════════════════════════
GENUS_COLS = {"Streptococcus": TX["genus"], "Prevotella": GR["mid"], "Fusobacterium": GR["light"],
              "Other": GR["bg"]}


def draw_panel_a(ax, A):
    genera = A["genera"]
    ax.set_axis_off()
    bar_w, x_h, x_d = 0.075, 0.24, 0.385
    bar_floor, bar_scale = 0.14, 0.62

    def draw_stacked(x_cen, vals):
        bottom, rects = bar_floor, []
        for g, v in zip(genera, vals):
            h = v * bar_scale
            ax.add_patch(plt.Rectangle((x_cen - bar_w / 2, bottom), bar_w, h, facecolor=GENUS_COLS[g],
                                       edgecolor="black", lw=0.4, transform=ax.transAxes, clip_on=False))
            rects.append((bottom, bottom + h, g))
            bottom += h
        return rects, bottom

    rects_h, top_h = draw_stacked(x_h, A["genus_control"])
    rects_d, top_d = draw_stacked(x_d, A["genus_case"])
    n = A["n"]
    for xx, lab, k in ((x_h, "Control", "control"), (x_d, "Caries", "case")):
        ax.text(xx, bar_floor - 0.02, lab, ha="center", va="top", fontsize=FS["text"], transform=ax.transAxes)
        ax.text(xx, bar_floor - 0.075, f"n = {n[k]['runs']:,}", ha="center", va="top", fontsize=FS["small"],
                transform=ax.transAxes)
    # 属名放在 control 柱左侧；细条（Prevotella、Fusobacterium）用引线排开
    mids = [(b + t) / 2 for b, t, _ in rects_h]
    ly = spread(mids, 0.055)
    lx = x_h - bar_w / 2 - 0.035
    for (b, t, g), m, y in zip(rects_h, mids, ly):
        ax.text(lx, y, g, ha="right", va="center", fontsize=FS["text"],
                fontstyle="normal" if g == "Other" else "italic", transform=ax.transAxes)
        ax.plot([lx + 0.005, x_h - bar_w / 2], [y, m], color="black", lw=0.4, transform=ax.transAxes,
                clip_on=False)

    def bracket(x0, x1, y, title, sub):
        for xx in (x0, x1):
            ax.plot([xx, xx], [y, y + 0.012], color="black", lw=0.7, transform=ax.transAxes, clip_on=False)
        ax.plot([x0, x1], [y + 0.012, y + 0.012], color="black", lw=0.7, transform=ax.transAxes, clip_on=False)
        ax.text((x0 + x1) / 2, y + 0.05, title, ha="center", va="bottom", fontsize=FS["title"],
                fontweight="bold", transform=ax.transAxes)
        ax.text((x0 + x1) / 2, y + 0.02, sub, ha="center", va="bottom", fontsize=FS["text"],
                transform=ax.transAxes)

    bracket(x_h - bar_w / 2, x_d + bar_w / 2, max(top_h, top_d) + 0.02, "Genus level",
            f"cosine = {A['cosine_genus']:.2f}")

    pl, pr, pb, pt = 0.47, 1.0, 0.06, 0.84
    sb, st_, _ = rects_d[0]
    ax.add_patch(Polygon([(x_d + bar_w / 2, st_), (pl, pt), (pl, pb), (x_d + bar_w / 2, sb)], closed=True,
                         facecolor=TX["genus"], alpha=0.25, edgecolor="none", transform=ax.transAxes,
                         clip_on=False))
    ax.add_patch(plt.Rectangle((pl, pb), pr - pl, pt - pb, facecolor="white", edgecolor="black", lw=0.8,
                               transform=ax.transAxes, clip_on=False))
    bracket(pl + 0.02, pr - 0.02, pt + 0.02, "Species level", "opposite shifts")
    ax.text((pl + pr) / 2, pt - 0.03, r"Within $\it{Streptococcus}$", ha="center", va="top",
            fontsize=FS["text"], transform=ax.transAxes)

    # 框内：属本身（参照）和选定种的 log2FC 横条；数字全部来自结果 json
    zs = A["zoom_genus_stats"]
    rows = [(f"$\\it{{{A['zoom_genus']}}}$\n(genus)", zs, TX["genus"])]
    rows += [(f"$\\it{{{short_sp(x['name'])}}}$", x, HL["health"]) for x in A["health_species"]]
    rows += [(f"$\\it{{{short_sp(x['name'])}}}$", x, HL["disease"]) for x in A["disease_species"]]
    ia = ax.inset_axes([pl + 0.21, pb + 0.17, 0.17, pt - pb - 0.32])
    y = np.arange(len(rows))[::-1]
    vals = [r[1]["log2fc"] for r in rows]
    ia.barh(y, vals, height=0.55, color=[r[2] for r in rows], edgecolor="black", lw=0.4)
    ia.axvline(0, color="black", lw=0.6)
    lo, hi = min(vals + [0]), max(vals + [0])
    span = hi - lo
    ia.set_xlim(lo - 0.08 * span, hi + 0.02 * span)
    ia.set_ylim(-0.6, len(rows) - 0.4)
    for yy, (_lab, st, _c) in zip(y, rows):
        tx = max(st["log2fc"], 0) + 0.05 * span   # 负值的注释放在 0 线右侧，不压种名
        ia.text(tx, yy + 0.04, f"{st['log2fc']:+.2f}", ha="left", va="bottom", fontsize=FS["text"],
                fontweight="bold", clip_on=False)
        ia.text(tx, yy - 0.02, f"{st['n_same_direction']}/{st['n_studies']} studies", ha="left", va="top",
                fontsize=FS["small"], clip_on=False)
    ia.set_yticks(y)
    ia.set_yticklabels([r[0] for r in rows], fontsize=FS["tick"], linespacing=1.0)
    ia.set_xlabel(r"log$_2$ FC (caries / control)", fontsize=FS["text"], labelpad=1.5)
    ia.tick_params(axis="x", labelsize=FS["tick"], length=2, pad=1)
    ia.tick_params(axis="y", length=0, pad=2)
    for s_ in ("top", "right", "left"):
        ia.spines[s_].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════
#  Panel b — V-region 碎片化：16S 基因图 + 6-mer 余弦相似度密度
# ═══════════════════════════════════════════════════════════════════════════
COL_SAME = TX["species"]   # 同一个种的两段
COL_CROSS = GR["mid"]      # 不同属的同一段（对照）


def draw_gene_map(ax, B):
    L = B["gene_len"]
    (a12, b12), (a4, b4) = B["v12"], B["v4"]
    ax.set_xlim(-300, L)
    ax.set_ylim(-0.9, 1.9)
    ax.barh(0, L, height=0.35, left=0, color=GR["bg"], edgecolor="black", lw=0.5)
    ax.text(-25, 0, f"16S rRNA\n{L:,} bp", ha="right", va="center", fontsize=FS["text"], linespacing=1.1)
    for name, s0, s1 in B["vregions"]:
        ax.barh(0, s1 - s0, height=0.35, left=s0, color=GR["light"], edgecolor="black", lw=0.4)
        ax.text((s0 + s1) / 2, -0.28, name, ha="center", va="top", fontsize=FS["small"])
    for (s0, s1), lab in (((a12, b12), "V1–V2"), ((a4, b4), "V4")):
        ax.barh(0.65, s1 - s0, height=0.3, left=s0, color=TX["species"], alpha=0.35, edgecolor="black", lw=0.5)
        ax.text((s0 + s1) / 2, 0.65, lab, ha="center", va="center", fontsize=FS["text"], fontweight="bold")
        for xp in (s0, s1):
            ax.text(xp, 0.86, f"{xp}", ha="center", va="bottom", fontsize=FS["small"])
            ax.plot([xp, xp], [-0.18, 0.5], ls=(0, (2, 1.5)), lw=0.6, color="black", zorder=0)
    ax.annotate("", xy=(b12 + 8, 1.45), xytext=(a4 - 8, 1.45), arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
    ax.text((b12 + a4) / 2, 1.58, f"no overlap ({a4 - b12} bp)", ha="center", va="bottom", fontsize=FS["text"])
    ax.set_axis_off()


def p_label(p):
    """P 在 float 下溢为 0 时写成 < 1e-300。"""
    if p <= 0:
        return r"$P < 10^{-300}$"
    e = math.floor(math.log10(p))
    return rf"$P < 10^{{{e + 1}}}$" if e < -3 else f"$P = {p:.3f}$"


def draw_density(ax, B):
    from scipy.stats import gaussian_kde
    same_sp, diff_genus = np.array(B["same"]), np.array(B["cross"])
    xs = np.linspace(0, 0.65, 500)
    for v, c in ((same_sp, COL_SAME), (diff_genus, COL_CROSS)):
        yv = gaussian_kde(v, bw_method=0.25)(xs)
        ax.fill_between(xs, yv, alpha=0.30, color=c, lw=0)
        ax.plot(xs, yv, color=c, lw=1.2)
    m1, m2 = B["mean_same"], B["mean_cross"]
    ax.plot([m1, m1], [0, 12.5], ls="--", color=COL_SAME, lw=1.2)
    ax.plot([m2, m2], [0, 12.5], ls="--", color=COL_CROSS, lw=1.2)
    ax.text(0.14, 19.5, "Same species, V1–V2 vs V4", ha="left", va="bottom", fontsize=FS["text"], fontweight="bold")
    ax.text(0.14, 17.3, f"mean {m1:.3f}, n = {len(same_sp):,} species", ha="left", va="bottom", fontsize=FS["text"])
    ax.text(0.37, 8.6, "Different genera, both V4", ha="left", va="bottom", fontsize=FS["text"], fontweight="bold")
    ax.text(0.37, 6.4, f"mean {m2:.3f}, n = {len(diff_genus):,} pairs", ha="left", va="bottom", fontsize=FS["text"])
    ax.annotate("", xy=(m2 - 0.003, 12.0), xytext=(m1 + 0.003, 12.0),
                arrowprops=dict(arrowstyle="<->", color="black", lw=0.9))
    ax.text((m1 + m2) / 2, 12.7, f"{B['ratio']:.1f}× ({p_label(B['mwu_p'])})",
            ha="center", va="bottom", fontsize=FS["text"], fontweight="bold")
    ax.set_xlabel("6-mer cosine similarity")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 0.65)
    ax.set_ylim(0, 23)


# ═══════════════════════════════════════════════════════════════════════════
#  Panel c — 种→未注释折叠：各 V-region 表能分辨的种（上）+ 示意矩阵（下）
# ═══════════════════════════════════════════════════════════════════════════
COL_RES = TX["species"]   # 分辨到种
COL_FOL = TX["genus"]     # 折叠到属


def draw_c_left(ax, C):
    regions = [r.replace("-", "–") for r in C["regions"]]
    res, fol, TOTAL = C["resolved"], C["collapsed"], C["total"]
    x = np.arange(len(regions))
    ax.bar(x, res, width=0.6, color=COL_RES, edgecolor="black", lw=0.4, label="Resolved to species")
    ax.bar(x, fol, width=0.6, bottom=res, color=COL_FOL, edgecolor="black", lw=0.4, label="Folded to genus")
    for i in range(len(regions)):
        ax.text(x[i], TOTAL + 15, f"{res[i] / TOTAL:.0%}", ha="center", va="bottom", fontsize=FS["text"])
    ax.set_xticks(x)
    ax.set_xticklabels(regions)
    ax.set_xlim(-0.6, len(regions) - 0.4)
    ax.set_ylim(0, TOTAL * 1.15)
    ax.set_yticks([0, 400, 800])
    ax.set_ylabel(f"eHOMD species\n(n = {TOTAL})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, handlelength=1.0,
              handleheight=0.8, borderaxespad=0, columnspacing=1.5)


def draw_c_right(ax, right):
    # 示意矩阵，数值写在 grid 里（right.schematic = true），不是数据
    vals = np.array(right["values"], dtype=float)
    nrow, ncol = vals.shape
    cw, ch, pad, rpad = 1.0, 1.0, 0.07, 0.02   # rpad = 圆角框向外多出的一圈
    ax.set_xlim(pad - rpad, ncol * cw - pad + rpad)   # 格子外沿和上半柱图坐标轴左右对齐，行名像刻度标签一样伸到轴左侧
    ax.set_ylim(-1.35, nrow * ch + 1.6)
    ax.set_axis_off()
    heads = [f"$\\it{{{short_sp(c)}}}$" if "unresolved" not in c else f"$\\it{{{c.split()[0]}}}$\n(unresolved)"
             for c in right["cols"]]
    for j, h in enumerate(heads):
        ax.text(j * cw + cw / 2, nrow * ch + 0.12, h, ha="left", va="bottom", rotation=45,
                rotation_mode="anchor", fontsize=FS["text"], linespacing=1.0)
    for i, lab in enumerate(right["rows"]):
        cy = (nrow - 1 - i) * ch + ch / 2
        ax.text(-0.1, cy, lab.replace(" (", "\n(").replace("-", "–"), ha="right", va="center",
                fontsize=FS["text"], linespacing=1.1)
    for i in range(nrow):
        for j in range(ncol):
            cx, cy, v = j * cw, (nrow - 1 - i) * ch, vals[i, j]
            folded = "unresolved" in right["cols"][j] and v > 0
            if folded:
                fc = COL_FOL
            elif v > 0:
                fc = (*to_rgb(COL_RES), 0.12 + 0.30 * v / vals.max())
            else:
                fc = "white"
            false0 = v == 0 and "unresolved" not in right["cols"][j]
            ax.add_patch(FancyBboxPatch((cx + pad, cy + pad), cw - 2 * pad, ch - 2 * pad, boxstyle=f"round,pad={rpad}",
                                        fc=fc, ec="black", lw=1.2 if (false0 or folded) else 0.4, clip_on=False))
            ax.text(cx + cw / 2, cy + ch / 2, f"{v:.0f}%", ha="center", va="center", fontsize=FS["text"],
                    fontweight="bold" if (false0 or folded) else "normal")
            if false0:
                ax.text(cx + cw / 2, cy - 0.05, "false\nzero", ha="center", va="top", fontsize=FS["text"],
                        fontstyle="italic")
                ax.annotate("", xy=(cx + cw + pad + 0.02, cy + ch / 2), xytext=(cx + cw - pad - 0.02, cy + ch / 2),
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, shrinkA=0, shrinkB=0))
            if folded and i == nrow - 1:
                ax.text(cx + cw / 2, cy - 0.05, "folded", ha="center", va="top", fontsize=FS["text"],
                        fontstyle="italic")
    ax.text(pad, -0.85, "✗ CLR / RF: two unrelated features\n✓ OralMicro-FM: both are input and share a genus embedding",
            ha="left", va="top", fontsize=FS["text"], linespacing=1.4, clip_on=False)


# ═══════════════════════════════════════════════════════════════════════════
#  Panel d — 泛生态语料：MicrobeAtlas 样本的环境构成（上）+ 对我们口腔评测集的覆盖（下）
# ═══════════════════════════════════════════════════════════════════════════
COL_ORAL = GR["dark"]     # 口腔：突出
COL_ENV = GR["light"]     # 其他环境
COL_MISS = GR["pale"]     # 没覆盖到的部分


def draw_d_env(ax, D):
    env = [x for x in D["env"] if x["n"] > 0]
    tail = [x for x in env if x["name"] in ("Other", "Unannotated")]
    env = sorted([x for x in env if x not in tail], key=lambda x: -x["n"]) + sorted(tail, key=lambda x: x["name"] != "Other")
    N = D["n_samples"]
    y = np.arange(len(env))[::-1]
    oral = [x["name"] == "Human oral" for x in env]
    ax.barh(y, [x["n"] for x in env], height=0.62, color=[COL_ORAL if o else COL_ENV for o in oral],
            edgecolor="black", lw=0.4)
    top = max(x["n"] for x in env)
    for yy, x, o in zip(y, env, oral):
        ax.text(x["n"] + top * 0.02, yy, f"{x['n'] / N:.1%}", ha="left", va="center", fontsize=FS["text"],
                fontweight="bold" if o else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([x["name"] for x in env])
    for lab, o in zip(ax.get_yticklabels(), oral):
        if o:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(-0.6, len(env) - 0.4)
    ax.set_xlim(0, top * 1.25)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k" if v else "0"))
    ax.set_xlabel(f"MicrobeAtlas samples (n = {N:,})")


def draw_d_cov(ax, D):
    nb = D["n_bench"]
    v = D["vocab"]
    rows = [("Runs in MicrobeAtlas", D["in_microbeatlas"] / nb, f"{D['in_microbeatlas']:,} runs"),
            ("Runs in MGnify (oral)", D["in_mgnify"] / nb, f"{D['in_mgnify']:,} runs")]
    same = v["MGM"]["genera_in"] == v["Waypoint"]["genera_in"] and abs(v["MGM"]["reads_frac"] - v["Waypoint"]["reads_frac"]) < 1e-9
    for name in (["MGM"] if same else ["MGM", "Waypoint"]):
        lab = "MGM / Waypoint" if same else name
        rows.append((f"Reads in {lab}\ngenus vocabulary", v[name]["reads_frac"],
                     f"{v[name]['genera_in']}/{v[name]['genera_total']} genera"))
    y = np.arange(len(rows))[::-1]
    f = [r[1] for r in rows]
    ax.barh(y, [1] * len(rows), height=0.55, color=COL_MISS, edgecolor="black", lw=0.4)
    ax.barh(y, f, height=0.55, color=COL_ORAL, edgecolor="black", lw=0.4)
    for yy, (_, fr, note) in zip(y, rows):
        ax.text(1.03, yy, f"{fr:.1%}", ha="left", va="bottom", fontsize=FS["text"], fontweight="bold")
        ax.text(1.03, yy - 0.04, note, ha="left", va="top", fontsize=FS["small"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], linespacing=1.0)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(f"Share of our oral benchmark ({nb:,} runs)")


# ═══════════════════════════════════════════════════════════════════════════
#  Compose
# ═══════════════════════════════════════════════════════════════════════════
def panel_letter(fig, ss, s, dx=-0.035, dy=0.012):
    b = ss.get_position(fig)
    fig.text(b.x0 + dx, b.y1 + dy, s, fontweight="bold", fontsize=FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="f01_whyoral")
    a = ap.parse_args()

    S.style()
    R = load_results()

    fig = plt.figure(figsize=(S.FIG_W, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2], width_ratios=[1.0, 1.0], hspace=0.30, wspace=0.16,
                          left=0.035, right=0.985, top=0.96, bottom=0.10)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a(ax_a, R["a"])

    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[0.30, 0.70], hspace=0.12)
    draw_gene_map(fig.add_subplot(gs_b[0]), R["b"])
    gs_bb = gs_b[1].subgridspec(1, 2, width_ratios=[0.11, 0.89], wspace=0)
    draw_density(fig.add_subplot(gs_bb[1]), R["b"])

    gs_c = gs[1, 0].subgridspec(2, 1, height_ratios=[0.38, 0.62], hspace=0.62)
    gs_ct = gs_c[0].subgridspec(1, 3, width_ratios=[0.16, 0.68, 0.16], wspace=0)
    draw_c_left(fig.add_subplot(gs_ct[1]), R["c"])
    gs_cb = gs_c[1].subgridspec(1, 3, width_ratios=[0.16, 0.68, 0.16], wspace=0)
    draw_c_right(fig.add_subplot(gs_cb[1]), R["c"]["right"])

    gs_d = gs[1, 1].subgridspec(2, 1, height_ratios=[0.62, 0.38], hspace=0.42)
    gs_dt = gs_d[0].subgridspec(1, 3, width_ratios=[0.29, 0.52, 0.19], wspace=0)
    draw_d_env(fig.add_subplot(gs_dt[1]), R["d"])
    gs_db = gs_d[1].subgridspec(1, 3, width_ratios=[0.29, 0.52, 0.19], wspace=0)
    draw_d_cov(fig.add_subplot(gs_db[1]), R["d"])

    for ss, s in ((gs[0, 0], "a"), (gs[0, 1], "b"), (gs[1, 0], "c"), (gs[1, 1], "d")):
        panel_letter(fig, ss, s)
    S.save(fig, a.out, a.dpi)


if __name__ == "__main__":
    main()
