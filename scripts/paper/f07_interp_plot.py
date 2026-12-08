"""图 7 的画图脚本：只读 f07_interp_run.py 算好的结果，不跑模型。

输入（<out>/ 下）：f06_interp_results.json（全部数字）、f06_interp_arrays.npz（每个菌的升幅、矩阵、向量偏移）
7 格（a–g）覆盖模型的三类输出（全部基于零微调冻结模型 runs_paper/gs_spf/s2/d512_l12_h8）：
  第一行（输出① 遮盖预测概率 — 单菌插入）：
    a 示意：健康菌斑样本里加入一个菌，比较加入前后模型对被遮位置的预测
    b 上：加入 3 个红色复合体菌和 1 个健康菌（反向对照）后各菌的升幅；下：已知致病菌排在其余菌前面的 AUROC
  第二行（输出① 遮盖预测概率 — 两两矩阵与伙伴敲除）：
    c 32×32 Socransky 复合体两两影响矩阵（双中心化 + 组内层次聚类排序）
    d 伙伴敲除箱线图（语料留出样本 2,410 组：删伙伴 vs 删对照，OralMicro-FM vs 未训练网络）
    e 红色复合体 3 个菌 6 个方向的伙伴敲除点图（均值 + 95% CI）
  第三行（输出② 单菌 512 维上下文向量 + 输出③ 样本级 512 维向量偏移）：
    f 9 个常见口腔菌的单菌 512 维上下文向量预测牙周炎的 5 折跨研究 AUROC（OralMicro-FM vs 未训练 vs 单菌相对丰度 5 折 CV）
    g 健康菌斑样本插入单菌后，样本 512 维向量变化沿严格留一研究牙周炎方向的余弦投影（OralMicro-FM vs 未训练）

usage: python f07_interp_plot.py [--dir 结果目录]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

GRID = HERE / "f07_interp_grid.json"
G = json.load(open(GRID))
NAME = "OralMicro-FM"
METHODS = [
    ("oralfm", NAME, S.COL["oralfm"], "o"),
    ("cooc_corpus", "co-occurrence", S.GREY["dark"], "D"),
    ("untrained", "untrained", S.COL["randinit"], "o"),
]
ROLE_COL = {"pathogen": S.HEALTH["disease"], "health": S.HEALTH["health"]}
D_COL = {"oralfm": S.COL["oralfm"], "untrained": S.COL["randinit"]}
D_SETS = [
    ("oralfm", 1, "partner", True), ("oralfm", 2, "control", False),
    ("untrained", 1, "partner", True), ("untrained", 2, "control", False),
]
MINUS = "−"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def short(name):
    g, sp = name.split(" ", 1)
    return f"{g[0]}. {sp.split('_')[0]}"


def num(v, f="{:.2f}"):
    return f.format(v).replace("-", MINUS)


def panel_a(ax):
    """示意：健康菌斑样本插入一个菌前后，冻结模型在被遮位置的预测变化。"""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w, h, st = 0.27, 0.048, 0.059

    def sample(y, seed):
        ys = []
        for i in range(5):
            yy = y - i * st
            if seed and i == 2:
                ax.add_patch(Rectangle((0, yy), w, h, fc=S.HEALTH["disease"], ec="none"))
            else:
                m = i in (1, 3)
                ax.add_patch(Rectangle((0, yy), w, h, fc="white" if m else S.GREY["light"], ec=S.GREY["mid"], lw=0.5))
                if m:
                    ax.text(w / 2, yy + h / 2, "mask", ha="center", va="center", fontsize=S.FS["small"])
            ys.append(yy)
        return (ys[0] + h + ys[-1]) / 2

    ax.text(0, 0.99, "healthy plaque\nsample", ha="left", va="top", fontsize=S.FS["text"], linespacing=1.1)
    y1 = sample(0.81, False)
    ax.text(0, 0.46, "same sample\n+ one species", ha="left", va="top", fontsize=S.FS["text"], linespacing=1.1)
    y2 = sample(0.28, True)
    ym = (y1 + y2) / 2
    ax.add_patch(FancyBboxPatch((0.43, ym - 0.105), 0.20, 0.21, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc=S.COL["oralfm"], ec="none", alpha=0.18))
    ax.text(0.53, ym, "frozen\nmodel", ha="center", va="center", fontsize=S.FS["text"], linespacing=1.1)
    arrow = dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=0, shrinkB=0, mutation_scale=6)
    ax.annotate("", xy=(0.47, ym + 0.12), xytext=(0.30, y1 - 0.05), arrowprops=arrow)
    ax.annotate("", xy=(0.47, ym - 0.12), xytext=(0.30, y2 + 0.05), arrowprops=arrow)
    ax.annotate("", xy=(0.73, ym), xytext=(0.65, ym), arrowprops=arrow)
    x0 = 0.85
    ax.text(x0, ym + 0.31, "prediction at\nmasked places:\nwith " + MINUS + " without", ha="center", va="bottom",
            fontsize=S.FS["text"], linespacing=1.1)
    for i, (v, c) in enumerate([(0.12, S.HEALTH["disease"]), (0.08, S.HEALTH["disease"]), (0.03, S.GREY["light"]),
                                (-0.02, S.GREY["light"]), (-0.07, S.HEALTH["health"])]):
        ax.add_patch(Rectangle((x0, ym + 0.21 - i * 0.075), v, 0.05, fc=c, ec="none"))
    ax.plot([x0, x0], [ym - 0.12, ym + 0.29], color="black", lw=0.6)
    ax.text(x0 + 0.02, ym - 0.14, "rise", ha="left", va="top", fontsize=S.FS["small"])
    ax.text(x0 - 0.02, ym - 0.14, "fall", ha="right", va="top", fontsize=S.FS["small"])


def panel_b_strip(ax, R, A):
    rng = np.random.default_rng(0)
    role, ok = A["role"], A["ok"]
    keys = list(G["seeds"])
    for x, k in enumerate(keys):
        d = A[f"b__{k}__oralfm"]
        m = ok & (A["taxon"] != G["seeds"][k])
        for j, (r, col, s, al) in enumerate((("", S.GREY["light"], 2.2, 0.55), ("health", ROLE_COL["health"], 10, 0.95),
                                             ("pathogen", ROLE_COL["pathogen"], 10, 0.9))):
            mm = m & ((role == r) if r else ~np.isin(role, ["health", "pathogen"]))
            x0 = x + (j - 1) * 0.26
            ax.scatter(x0 + rng.uniform(-0.09, 0.09, mm.sum()), d[mm], s=s, c=col, lw=0, alpha=al, zorder=2 + j,
                       rasterized=not r)
            ax.plot([x0 - 0.11, x0 + 0.11], [np.median(d[mm])] * 2, color="black", lw=1.0, zorder=6)
    ax.axhline(0, color="black", lw=0.5, zorder=1)
    ax.axvline(len(keys) - 1.5, color="black", lw=0.4, ls=":")
    ax.set_xticks(range(len(keys)))
    ax.tick_params(axis="x", labelbottom=False)
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylabel("Rise in predicted prob.\n(log ratio, with / without)")
    ax.text(len(keys) - 1, 0.98, "health species\n(contrast)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=S.FS["small"], linespacing=1.1)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.4, color=ROLE_COL["pathogen"], label="known pathogens"),
         plt.Line2D([], [], ls="", marker="o", ms=3.4, color=ROLE_COL["health"], label="known health species"),
         plt.Line2D([], [], ls="", marker="o", ms=2.4, color=S.GREY["light"], label="other species"),
         plt.Line2D([], [], ls="-", lw=1.0, color="black", label="median")]
    ax.legend(handles=h, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.01), fontsize=5.8,
              handletextpad=0.15, columnspacing=0.9, handlelength=1.0, borderaxespad=0.15)


def panel_b_auc(ax, R):
    keys = list(G["seeds"])
    for x, k in enumerate(keys):
        v = [R["b"][k]["auc_pathogen_vs_rest"][m[0]] for m in METHODS]
        ax.plot([x, x], [min(v), max(v)], color=S.GREY["light"], lw=0.7, zorder=1)
        for (mk, _, col, marker), y in zip(METHODS, v):
            ax.scatter(x, y, s=24 if mk == "oralfm" else 15, c=col, marker=marker, lw=0, zorder=3 if mk == "oralfm" else 2)
    ax.axhline(0.5, color="black", lw=0.5, ls="--")
    ax.axvline(len(keys) - 1.5, color="black", lw=0.4, ls=":")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([short(G["seeds"][k]) for k in keys], fontstyle="italic")
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylim(0.32, 0.88); ax.set_yticks([0.4, 0.6, 0.8])
    ax.set_ylabel("Pathogens\nranked first\n(AUROC)")
    ax.set_xlabel("Species added to healthy plaque samples")
    h = [plt.Line2D([], [], ls="", marker=m[3], ms=3.6, color=m[2], label=m[1]) for m in METHODS]
    ax.legend(handles=h, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=S.FS["small"],
              handletextpad=0.1, columnspacing=0.7, borderaxespad=0.15)


def panel_c_heat(ax, cax, R, A):
    """Option 1: Socransky 6 complex groups + double-centered + within-group hierarchical sort."""
    grp, names = A["c_group"], A["c_names"]
    M_raw = A["c__oralfm"]
    M = (M_raw + M_raw.T) / 2.0
    base_idx = [i for g in G["c"]["heatmap_groups"] for i in np.where(grp == g)[0] if np.isfinite(M[i]).any()]
    X = M[np.ix_(base_idx, base_idx)].copy()
    np.fill_diagonal(X, np.nan)
    rm = np.nanmean(X, axis=1, keepdims=True)
    cm = np.nanmean(X, axis=0, keepdims=True)
    gm = float(np.nanmean(X))
    Y = X - rm - cm + gm
    np.fill_diagonal(Y, np.nan)

    # Within-group hierarchical sort (average linkage, correlation distance)
    g_sub = grp[base_idx]
    order = []
    for gname in G["c"]["heatmap_groups"]:
        gi = np.where(g_sub == gname)[0]
        if len(gi) >= 3:
            sub = np.nan_to_num(Y[gi], nan=0.0)
            try:
                Z_link = linkage(sub, method="average", metric="correlation")
                gi = gi[leaves_list(Z_link)]
            except Exception:
                Z_link = linkage(sub, method="average", metric="euclidean")
                gi = gi[leaves_list(Z_link)]
        order.extend(gi.tolist())
    order = np.array(order, dtype=int)
    idx = [base_idx[i] for i in order]
    Ys = Y[np.ix_(order, order)]

    v = float(np.nanquantile(np.abs(Ys), 0.98))
    cmap = plt.get_cmap(S.CMAP_DIV).copy(); cmap.set_bad(S.GREY["pale"])
    im = ax.imshow(np.ma.masked_invalid(Ys), cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([short(names[i]) for i in idx], fontstyle="italic", fontsize=S.FS["small"])
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)

    g_ord = grp[idx]
    start = 0
    for gname in G["c"]["heatmap_groups"]:
        n = int((g_ord == gname).sum())
        if not n:
            continue
        if start:
            ax.axhline(start - 0.5, color="black", lw=0.55)
            ax.axvline(start - 0.5, color="black", lw=0.55)
        ax.text(start + n / 2 - 0.5, -0.9, gname, ha="center", va="bottom", fontsize=S.FS["text"],
                rotation=0 if n >= 3 else 90)
        start += n

    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2, width=0.4, labelsize=S.FS["small"])
    cb.set_ticks([-v, 0, v]); cb.set_ticklabels(["below avg", "0", "above avg"])
    auc_fm = R["c"]["oralfm"]["same_complex_vs_diff"]
    auc_un = R["c"]["untrained"]["same_complex_vs_diff"]
    cb.set_label(f"Double-centered pairwise effect (same-complex AUROC {auc_fm:.2f} vs untrained {auc_un:.2f})",
                 fontsize=S.FS["small"])


def panel_d_box(ax, R, A):
    g = R["d"]["heldout"]["general"]
    for x, (mk, c, _, fill) in enumerate(D_SETS):
        lp = A[f"d__heldout__{mk}"]
        v = lp[:, 0] - lp[:, c]
        col = D_COL[mk]
        ax.boxplot([v], positions=[x], widths=0.58, whis=(5, 95), showfliers=False, patch_artist=True,
                   boxprops=dict(fc=col if fill else "white", ec=col, lw=0.9), medianprops=dict(color="black", lw=1.0),
                   whiskerprops=dict(color=col, lw=0.8), capprops=dict(color=col, lw=0.8))
    ax.axhline(0, color="black", lw=0.5, zorder=0)
    ax.axvline(1.5, color="black", lw=0.4, ls=":")
    ax.set_xticks(range(4)); ax.set_xticklabels(["partner", "control"] * 2)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("Fall in log prob. of masked\nspecies (full " + MINUS + " removed)")
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 * 1.38)
    for x, mk, lab in ((0.5, "oralfm", NAME), (2.5, "untrained", "untrained")):
        r = g["genus_visible"][mk]
        ax.text(x, 0.98, f"{lab}\npartner > control: {100 * r['share_partner_gt_control']:.0f}%",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=S.FS["small"], linespacing=1.15)
    ax.set_xlabel(f"Species removed ({g['n_cases']:,} held-out cases)")


def panel_e_red(ax, R):
    red = R["d"]["heldout"]["red"]
    keys = [k for k in red if "genus_visible" in red[k]]
    off = {("oralfm", True): -0.22, ("oralfm", False): 0.0, ("untrained", True): 0.22}
    for y, k in enumerate(keys):
        for mk, part in (("oralfm", True), ("oralfm", False), ("untrained", True)):
            r = red[k]["genus_visible"][mk]
            m, ci = (r["mean_fall_partner"], r["ci_partner"]) if part else (r["mean_fall_control"], r["ci_control"])
            yy, col = y + off[(mk, part)], D_COL[mk]
            ax.plot(ci, [yy, yy], color=col, lw=0.9, zorder=2)
            ax.scatter(m, yy, s=20 if mk == "oralfm" else 14, marker="o", fc=col if part else "white", ec=col, lw=0.9, zorder=3)
        r = red[k]["genus_visible"]["oralfm"]
        ax.text(1.02, y, f"{100 * r['share_partner_gt_control']:.0f}% ({r['n']})", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=S.FS["small"])
    ax.text(1.02, -0.65, "partner >\nctrl (n)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=S.FS["small"], linespacing=1.05)
    ax.axvline(0, color="black", lw=0.5, ls="--")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{short(red[k]['removed'])} → {short(red[k]['masked'])}" for k in keys],
                       fontstyle="italic", fontsize=S.FS["small"])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(len(keys) + 1.05, -0.55)
    ax.set_xlabel("Mean fall in log probability (95% CI)")
    ax.text(0.0, 1.02, "Red complex: removed → masked", transform=ax.transAxes, ha="left", va="bottom", fontsize=S.FS["text"])
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=D_COL["oralfm"], mfc=D_COL["oralfm"], mec=D_COL["oralfm"],
                    label=f"{NAME}, partner"),
         plt.Line2D([], [], ls="", marker="o", ms=3.5, color=D_COL["oralfm"], mfc="white", mec=D_COL["oralfm"],
                    label=f"{NAME}, control"),
         plt.Line2D([], [], ls="", marker="o", ms=3.2, color=D_COL["untrained"], mfc=D_COL["untrained"], mec=D_COL["untrained"],
                    label="untrained, partner")]
    ax.legend(handles=h, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=S.FS["small"],
              handletextpad=0.1, borderaxespad=0.15, labelspacing=0.2)


def panel_f_ctx(ax, R):
    """Output 2: Single-taxon 512-d contextual embedding periodontitis AUROC (5-fold study-grouped CV)."""
    rows = R["f"]["species"]
    # Sort by OralMicro-FM contextual AUROC descending
    rows = sorted(rows, key=lambda r: r["oralfm"], reverse=True)
    y_pos = np.arange(len(rows))
    f_methods = [
        ("oralfm", f"{NAME} (512-d token)", S.COL["oralfm"], "o"),
        ("untrained", "untrained (512-d token)", S.COL["randinit"], "o"),
        ("abund_cv", "species abundance (1D CV)", S.GREY["dark"], "D"),
    ]
    for y, r in enumerate(rows):
        vals = [r[mk] for mk, _, _, _ in f_methods]
        ax.plot([min(vals), max(vals)], [y, y], color=S.GREY["light"], lw=0.8, zorder=1)
        for mk, _, col, marker in f_methods:
            ax.scatter(r[mk], y, s=26 if mk == "oralfm" else 16, c=col, marker=marker, lw=0,
                       zorder=3 if mk == "oralfm" else 2)
    ax.axvline(0.5, color="black", lw=0.5, ls="--", zorder=0)
    samp_auc = R["f"]["sample_level_cv"]["oralfm"]["auroc"]
    ax.axvline(samp_auc, color=S.COL["oralfm"], lw=0.55, ls=":", alpha=0.8, zorder=0)
    ax.text(samp_auc, -0.65, f"sample-level {samp_auc:.2f}", ha="center", va="bottom", fontsize=S.FS["small"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{short(r['species'])} ({r['n_healthy'] + r['n_perio']})" for r in rows],
                       fontstyle="italic", fontsize=S.FS["small"])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(len(rows) + 1.35, -0.85)
    ax.set_xlim(0.45, 0.94)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Periodontitis AUROC from one species' 512-d contextual vector\n(5-fold study-grouped CV)")
    h = [plt.Line2D([], [], ls="", marker=mk_m, ms=3.6, color=col, label=lab) for _, lab, col, mk_m in f_methods]
    ax.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=S.FS["small"],
              handletextpad=0.15, borderaxespad=0.15, labelspacing=0.2)


def panel_g_shift(ax, R, A):
    """Output 3: Sample-level 512-d embedding shift cos(Z_after - Z_before, u_perio) (strictly LOSO)."""
    rng = np.random.default_rng(0)
    keys = G["g"]["seeds"]
    for x, k in enumerate(keys):
        for j, (mk, col) in enumerate((("oralfm", S.COL["oralfm"]), ("untrained", S.COL["randinit"]))):
            vals = A[f"g__{k}__{mk}"]
            r = R["g"][k][mk]
            x0 = x + (-0.17 if mk == "oralfm" else 0.17)
            # Light strip of individual healthy plaque samples
            ax.scatter(x0 + rng.uniform(-0.075, 0.075, len(vals)), vals, s=1.8, c=col, lw=0, alpha=0.28,
                       rasterized=True, zorder=2)
            # Mean + 95% bootstrap CI
            ax.plot([x0, x0], r["ci_mean_cos"], color="black", lw=1.2, zorder=4)
            ax.scatter(x0, r["mean_cos"], s=24 if mk == "oralfm" else 18, c=col, ec="black", lw=0.6, zorder=5)
        r_fm = R["g"][k]["oralfm"]
        pct = 100.0 * r_fm["share_positive"]
        ax.text(x, 0.98, f"{pct:.0f}% > 0", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=S.FS["small"])
    ax.axhline(0, color="black", lw=0.5, ls="--", zorder=1)
    ax.axvline(len(keys) - 1.5, color="black", lw=0.4, ls=":")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([short(G["seeds"][k]) for k in keys], fontstyle="italic")
    ax.set_xlim(-0.55, len(keys) - 0.45)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(min(y0, -0.35), max(y1 * 1.18, 0.42))
    ax.text(len(keys) - 1, 0.03, "health\n(contrast)", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=S.FS["small"], linespacing=1.05)
    ax.set_ylabel("Sample 512-d shift toward\nperiodontitis (LOSO cosine)")
    ax.set_xlabel("Species added to healthy plaque samples")
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.8, color=S.COL["oralfm"], mec="black", mew=0.6, label=NAME),
         plt.Line2D([], [], ls="", marker="o", ms=3.4, color=S.COL["randinit"], mec="black", mew=0.6, label="untrained")]
    ax.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=S.FS["small"],
              handletextpad=0.15, borderaxespad=0.2, labelspacing=0.2)


def tag_row(fig, tags):
    to_fig = fig.transFigure.inverted()
    pts = [(to_fig.transform(ax.transAxes.transform((x, y))), s) for ax, s, x, y in tags]
    top = max(p[1] for p, _ in pts)
    for (fx, _), s in pts:
        fig.text(fx, top, s, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="结果目录（默认 <项目根>/<grid 的 out>）")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    D = Path(a.dir) if a.dir else S.ROOT / G["out"]
    R = json.load(open(D / "f06_interp_results.json"))
    A = np.load(D / "f06_interp_arrays.npz")
    if R["grid_md5"] != md5(GRID):
        sys.exit("results were made with a different f06_interp_grid.json; rerun f06_interp_run.py")
    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 9.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.62, 1.0], hspace=0.26, left=0.02, right=0.925, top=0.965, bottom=0.045)

    # Row 1: a (schematic) + b (insertion strip & AUROC)
    row1 = gs[0].subgridspec(1, 3, width_ratios=[1.45, 0.42, 3.05], wspace=0)
    ax_a = fig.add_subplot(row1[0]); panel_a(ax_a)
    b_sub = row1[2].subgridspec(2, 1, height_ratios=[1.85, 1.0], hspace=0.12)
    ax_b = fig.add_subplot(b_sub[0]); panel_b_strip(ax_b, R, A)
    ax_b2 = fig.add_subplot(b_sub[1]); panel_b_auc(ax_b2, R)
    fig.align_ylabels([ax_b, ax_b2])

    # Row 2: c (double-centered Socransky heatmap) + d (partner knockout boxplot) + e (red complex 6-dir)
    row2 = gs[1].subgridspec(1, 3, width_ratios=[0.62, 2.55, 2.28], wspace=0.12)
    c_sub = row2[1].subgridspec(2, 1, height_ratios=[18, 1], hspace=0.08)
    ax_c = fig.add_subplot(c_sub[0])
    cax = fig.add_subplot(c_sub[1])
    panel_c_heat(ax_c, cax, R, A)

    de_sub = row2[2].subgridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[0.42, 1.0], hspace=0.45, wspace=0.0)
    ax_d = fig.add_subplot(de_sub[0, 1]); panel_d_box(ax_d, R, A)
    ax_e = fig.add_subplot(de_sub[1, 1]); panel_e_red(ax_e, R)

    # Row 3: f (Output 2: single-taxon 512-d contextual embedding) + g (Output 3: sample-level 512-d shift)
    row3 = gs[2].subgridspec(1, 4, width_ratios=[0.52, 2.35, 0.52, 1.95], wspace=0.0)
    ax_f = fig.add_subplot(row3[1]); panel_f_ctx(ax_f, R)
    ax_g = fig.add_subplot(row3[3]); panel_g_shift(ax_g, R, A)

    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    tag_row(fig, [(ax_a, "a", 0.0, 1.05), (ax_b, "b", -0.16, 1.13)])
    # Align c and f tags cleanly inside left canvas edge
    cy = max(to_fig.transform(ax_c.transAxes.transform((0, 1.05)))[1],
             to_fig.transform(ax_d.transAxes.transform((0, 1.08)))[1])
    fig.text(0.015, cy, "c", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")
    dx = to_fig.transform(ax_d.transAxes.transform((-0.26, 1.08)))[0]
    fig.text(dx, cy, "d", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")
    ey = to_fig.transform(ax_e.transAxes.transform((0.0, 1.05)))[1]
    fig.text(dx, ey, "e", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")
    fy = max(to_fig.transform(ax_f.transAxes.transform((0, 1.05)))[1],
             to_fig.transform(ax_g.transAxes.transform((0, 1.05)))[1])
    fig.text(0.015, fy, "f", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")
    gx = to_fig.transform(ax_g.transAxes.transform((-0.26, 1.05)))[0]
    fig.text(gx, fy, "g", fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")

    S.save(fig, "f07_interp", a.dpi)


if __name__ == "__main__":
    main()
