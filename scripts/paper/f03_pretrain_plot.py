"""图 3（预训练学到了什么）的画图脚本：只读汇总好的结果，不训练、不评测。

输入（由 f03_pretrain_run.py 写出，在 <out>/ 下）：
  f03_pretrain_results.json   全部数字
  f03_pretrain_tsne.npz       e 格的 t-SNE 坐标
  <网格搜索的 out>/s05_gridsearch_results.json   a 格读的网格搜索汇总结果
面板：
  a 结构网格（网格 A）每一格的第一阶段验证损失：一张格子图，只框损失最小的一格（= 论文模型）；
    学习率/遮盖比例是搜索前固定的设计值，敏感性网格 B 不进这张图（见表 S5）
  b 仿 MGM 图 2b：重建组成与原始组成的均值池化嵌入余弦（箱线图，只画 OralMicro-FM），
    横轴可见比例 10%~100%（步长 10）；12-05 负责人从 f 移到 b，只保留模型、改箱线图
  c 遮掉一部分菌再猜回来：每个被遮位置真种落在前 10 名的比例（top-10 准确率），横轴是留下可见的菌的比例
    （12-05 负责人改：原来的 Bray-Curtis 相似度换成更好懂的 top-10 准确率；Bray-Curtis 的结果仍保留在补充材料）
  d 同上，在训练时的遮盖比例下，按菌在样本里的丰度分三档
  e 样本嵌入的 t-SNE，按口腔部位着色；旁边是种级 CLR；下面写 10 近邻同部位比例、ARI、NMI
  f 从冻结嵌入线性读出，分左右两半，横轴相同：
    左 属：30 个常见属的丰度，每个点是一个属的 R²
    右 种：同属两种的 log 读数比值，每个点是一对种的 R²；菱形是 30 个常见种丰度 R² 的中位数

usage: python f03_pretrain_plot.py [--standin] [--panel a] [--dir 结果目录]
  --standin  读 <out>_standin/ 的试跑结果，图存成 f03_pretrain_standin，并在图上标明不是正式结果
"""
import argparse, json, sys
from pathlib import Path
import matplotlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

G = json.load(open(HERE / "f03_pretrain_grid.json"))
NAME = "OralMicro-FM"
ACC_LINES = [  # c 格：结果里的名字、图例、颜色、线型
    ("selected", NAME, S.COL["oralfm"], dict(lw=1.4, marker="o", ms=3.2)),
    ("knn_pos", "k-NN, same rank position", S.GREY["dark"], dict(lw=1.1, marker="^", ms=3.0)),
    ("rank_prior", "guess from rank position", "black", dict(lw=0.9, ls="--", marker="s", ms=2.6)),
    ("untrained", "same network, untrained", S.COL["randinit"], dict(lw=1.1, marker="o", ms=2.8)),
]
ABUND = [  # 结果里的名字、标签、颜色、是否实心；None = 两组之间空一格
    ("untrained", "untrained", S.COL["randinit"], True),
    ("presence", "presence only", "black", False),
    ("selected", NAME, S.COL["oralfm"], True),
    None,
    ("susagi_small", "Susagi-S", S.COL["other"], True),
    ("susagi_large", "Susagi-L", S.COL["other"], True),
    None,
    ("mgm2_small", "MGM2-S", S.COL["other"], True),
    ("mgm2_medium", "MGM2-M", S.COL["other"], True),
    ("mgm2_large", "MGM2-L", S.COL["other"], True),
    ("mgm2_xl", "MGM2-XL", S.COL["other"], True),
    None,
    ("mgm", "MGM", S.COL["other"], True),
    None,
    ("waypoint_6m", "Waypoint-6M", S.COL["other"], True),
    ("waypoint_45m", "Waypoint-45M", S.COL["other"], True),
    ("waypoint_170m", "Waypoint-170M", S.COL["other"], True),
]


def panel_a(ax, GS):
    # 结构网格（网格 A）每一格的第一阶段验证损失；只框损失最小的一格 = 论文模型。
    # 学习率/遮盖比例是搜索前固定的设计值（5e-4 / 0.15），网格 B 的敏感性扫描不进这张图（见表 S5）。
    key = G["scores"]["metric"]
    rows = GS["rows"]
    ga = GS["grid"]["grid_a"]
    A = {(r["d"], r["layers"], r["heads"]): r for r in rows if r["grid"] == "A"}
    lh = [(l, h) for l in ga["layers"] for h in ga["heads"]]
    M = [[A[(d, l, h)] for d in ga["d"]] for l, h in lh]
    v = [r[key] for r in rows if r["grid"] == "A"]
    best = min(((r[key], i, j) for i, row in enumerate(M) for j, r in enumerate(row)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("loss", ["#E9A3A8", "white"])   # 浅色，黑字看得清
    ax.imshow([[r[key] for r in row] for row in M], cmap=cmap, vmin=min(v), vmax=max(v), aspect="auto")
    for i, row in enumerate(M):
        for j, r in enumerate(row):
            ax.text(j, i, f"{r[key]:.2f}", ha="center", va="center", fontsize=5.2)
    _, bi, bj = best
    ax.add_patch(plt.Rectangle((bj - 0.46, bi - 0.44), 0.92, 0.88, fill=False, fc="none", ec="black", lw=1.6, zorder=4))
    ax.set_xticks(range(len(ga["d"]))); ax.set_xticklabels([str(d) for d in ga["d"]], fontsize=5.8)
    ax.set_yticks(range(len(lh))); ax.set_yticklabels([f"{l}L · {h}H" for l, h in lh], fontsize=5.8)
    ax.tick_params(length=0)
    ax.set_xlabel("Width")
    ax.set_title("Architecture", fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.0, 1.2, f"Validation loss at step {GS['grid']['stage1']['stop_step']:,}",
            transform=ax.transAxes, fontsize=7, ha="left", va="bottom")
    h = [plt.Line2D([], [], ls="", color="black", marker="s", ms=5, mfc="none", mec="black", mew=1.6, label="lowest loss = paper model")]
    ax.legend(handles=h, frameon=False, loc="upper right", bbox_to_anchor=(1.0, -0.20), fontsize=5.8,
              handletextpad=0.2)


def panel_b(ax, R):
    # 仿 MGM 图 2b：重建组成 vs 原始组成的均值池化嵌入余弦（箱线图 OralMicro-FM + 未训练对照均值虚线）
    # 12-06 改：去掉 100%（代码里至少遮 1 个种，不是真正 100%），只画 10–90%，并加未训练对照虚线回应高可见饱和问题
    e = R.get("embed_cos")
    if not e:
        ax.axis("off")
        return
    c = sorted([r for r in e["levels"] if r["visible"] <= 90], key=lambda r: r["visible"])
    x = [r["visible"] for r in c]
    data = [r["selected"]["values"] for r in c]
    ax.boxplot(data, positions=x, widths=6.2, manage_ticks=False, showfliers=False, patch_artist=True,
               medianprops=dict(color="black", lw=1.0),
               boxprops=dict(facecolor="#F3C2C2", edgecolor=S.COL["oralfm"], lw=0.9),
               whiskerprops=dict(color=S.COL["oralfm"], lw=0.9),
               capprops=dict(color=S.COL["oralfm"], lw=0.9))
    ax.plot(x, [r["selected"]["mean"] for r in c], color=S.COL["oralfm"], lw=1.2, marker="o", ms=2.4,
            zorder=5, label=NAME)
    if all("untrained" in r for r in c):
        ax.plot(x, [r["untrained"]["mean"] for r in c], color=S.COL["randinit"], lw=1.2, ls="--",
                marker="o", ms=2.4, zorder=4, label="same network, untrained")
    ax.set_xlim(3, 97)
    ax.set_xticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Species left visible (%)")
    ax.set_ylabel("Cosine similarity of composition\nembeddings (reconstructed vs original)")
    ax.legend(frameon=False, loc="lower right", fontsize=5.0, handlelength=2.0, borderaxespad=0.3)


def panel_c(ax, R):
    # 每个被遮位置，真种落在模型前 10 名的比例（12-05 负责人改：Bray-Curtis 换成 top-10 准确率，更好懂）
    rec = R["recover"]["curves"]
    for key, lab, col, kw in ACC_LINES:
        c = sorted(rec[key], key=lambda r: r["visible"])
        x = [100 * r["visible"] for r in c]
        ax.plot(x, [100 * r["top10"] for r in c], color=col, label=lab, clip_on=False, **kw)
    ax.axhline(100 * R["recover"]["random_top10"], color="0.55", lw=0.7, ls=":", zorder=0,
               label="chance (10 / n species)")
    ax.set_xlim(5, 90)
    ax.set_xticks([10, 20, 40, 60, 85])
    ax.set_xticklabels(["10", "20", "40", "60", "85\n(training)"])
    ax.set_ylim(0, 10 * np.ceil(100 * max(r["top10"] for k in rec for r in rec[k]) * 1.25 / 10))
    ax.set_xlabel("Species left visible (%)")
    ax.set_ylabel("Hidden species recovered\nin top 10 (%)")
    ax.legend(frameon=False, loc="upper left", handlelength=2.2, fontsize=5.0)


def panel_d(ax, R):
    # 四组：模型、按位置 kNN、按排名位置猜、未训练（和 c 格同一套对照）
    rec, h = R["recover"], G["recover"]["tercile_at_hidden"]
    groups = [  # 结果里曲线名、图例、颜色；空心 = 按排名位置猜（和 c 格一致）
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
            ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["most\nabundant", "middle", "least\nabundant"])
    ax.set_xlabel("Abundance third\nwithin a run")
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Hidden species recovered in top 10 (%)")
    ax.set_title(f"{100 * (1 - h):.0f}% of species visible", fontsize=7, loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=5.0, handlelength=1.2, handletextpad=0.3,
              borderaxespad=0.2)


def panel_e(axs, R, T):
    st = R["site"]
    order = np.random.default_rng(0).permutation(len(T["site"]))    # 打乱画点顺序，免得某个部位盖住其他部位
    for ax, key, title in ((axs[0], "fm", f"{NAME} embedding"), (axs[1], "clr", "species CLR")):
        xy, site = T[key][order], T["site"][order]
        for s, (lab, col) in S.SITE.items():
            m = site == s
            ax.scatter(xy[m, 0], xy[m, 1], s=1.2, c=col, lw=0, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7)
        r = st[key]
        ax.text(0.5, -0.03, f"10-NN same site {r['purity']:.2f}\n(chance {st['purity_chance']:.2f})\n"
                f"ARI {r['ari']:.2f} · NMI {r['nmi']:.2f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.5, linespacing=1.4)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=l) for l, c in S.SITE.values()]
    axs[1].legend(handles=h, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.05, 0.5),
                  handletextpad=0.1, fontsize=6.5)


def strip(ax, F, field, extra=None):
    """每种特征一列点（每个点一个目标的 R²），黑横线是中位数，上面写中位数；extra = 另一个量的中位数，画空心菱形。"""
    rng = np.random.default_rng(1)
    xs, x = [], 0.0
    for a in ABUND:                                     # 每组之间多空半格
        if a is None:
            x += 0.5
            continue
        xs.append((x, a)); x += 1
    for i, (key, lab, col, filled) in xs:
        v = np.asarray(F[key][field])
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=4, lw=0.5, c=col if filled else "white",
                   edgecolors=col, zorder=3)
        med = float(np.median(v))
        ax.plot([i - 0.3, i + 0.3], [med, med], color="black", lw=1.1, zorder=4)
        ax.text(i, 1.01, f"{med:.2f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
        if extra:
            ax.scatter(i, float(np.median(F[key][extra])), marker="D", s=9, lw=0.8, c="white",
                       edgecolors="black", zorder=5)
    ax.axvline(xs[2][0] + 0.75, color="black", lw=0.4, ls=":")      # 右边是其他模型，只作参考
    ax.set_xticks([i for i, _ in xs])
    ax.set_xticklabels([a[1] for _, a in xs], rotation=90, ha="center")
    for tick, (_, a) in zip(ax.get_xticklabels(), xs):
        if a[0] == "selected":
            tick.set_fontweight("bold")
    ax.set_xlim(-0.6, xs[-1][0] + 0.6)
    ax.set_ylim(0, 1.0)


def panel_f(ax, R):
    A = R["abund"]
    strip(ax, A["features"], "per_genus")
    ax.set_ylabel(f"R$^2$ per genus ({len(A['genera'])} most common)")
    ax.set_title("Genus abundance", fontsize=7, pad=22)


def panel_f_species(ax, R):
    A = R["species"]
    strip(ax, A["features"], "pair_per", extra="species_per")
    ax.set_ylabel(f"R$^2$ per same-genus species pair ({len(A['pairs'])} pairs)")
    ax.set_title("Ratio of two species in one genus", fontsize=7, pad=22)
    h = [plt.Line2D([], [], ls="", color="black", marker="D", ms=3, mfc="white", mec="black", mew=0.8,
                    label=f"median R$^2$, {len(A['species'])} most common species")]
    ax.legend(handles=h, frameon=False, loc="upper right", fontsize=5.8, handletextpad=0.2, borderaxespad=0.3)


def place_tags(fig, rows):
    """面板字母对齐：横坐标按列固定（左列 LEFT_X、右列 RIGHT_X，都在面板左侧留白里），
    纵坐标按行统一（取这一行里最高的那个字母位置），所以 a/b、c/d 各自成一条水平线。
    tags 里每项 (ax, 字母, 列 L/R, 该面板自己的 y 位置[axes 分数])。"""
    LEFT_X, RIGHT_X = 0.028, 0.505
    to_fig = fig.transFigure.inverted()
    for tags in rows:
        if not tags:
            continue
        ys = [to_fig.transform(ax.transAxes.transform((0.5, y)))[1] for ax, _, _, y in tags]
        yrow = max(ys)
        for (ax, s, side, y), _ in zip(tags, ys):
            fx = LEFT_X if side == "L" else RIGHT_X
            fig.text(fx, yrow, s, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--dir", default="", help="结果目录（默认 <项目根>/<grid 的 out>，试跑时加 _standin）")
    ap.add_argument("--panel", default="all")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    D = Path(a.dir) if a.dir else S.ROOT / (G["out"] + ("_standin" if a.standin else ""))
    R = json.load(open(D / "f03_pretrain_results.json"))
    T = np.load(D / "f03_pretrain_tsne.npz")
    if R["stand_in"] != a.standin:
        sys.exit(f"results stand_in = {R['stand_in']}; " + ("drop" if a.standin else "add") + " --standin")
    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 11.1))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.0, 1.15, 0.95], hspace=0.65)
    row0 = gs[0].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.42)
    row1 = gs[1].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.4)
    row2 = gs[2].subgridspec(1, 3, width_ratios=[1, 1, 0.7], wspace=0.15)
    row3 = gs[3].subgridspec(1, 2, wspace=0.2)
    want = (lambda p: a.panel in ("all", p))
    tags_r0, tags_r1, tags_r2, tags_r3 = [], [], [], []
    if want("a"):
        GS = json.load(open(S.ROOT / json.load(open(S.ROOT / G["scores"]["gridsearch"]))["out"]
                            / "s05_gridsearch_results.json"))
        ax = fig.add_subplot(row0[0]); panel_a(ax, GS); tags_r0.append((ax, "a", "L", 1.18))
    if want("b"):
        ax = fig.add_subplot(row0[1]); panel_b(ax, R); tags_r0.append((ax, "b", "R", 1.05))
    if want("c"):
        ax = fig.add_subplot(row1[0]); panel_c(ax, R); tags_r1.append((ax, "c", "L", 1.05))
    if want("d"):
        ax = fig.add_subplot(row1[1]); panel_d(ax, R); tags_r1.append((ax, "d", "R", 1.05))
    if want("e"):
        axs = [fig.add_subplot(row2[0]), fig.add_subplot(row2[1])]
        panel_e(axs, R, T); tags_r2.append((axs[0], "e", "L", 1.05))
    if want("f"):                                       # f 左右两半：属、同属的种
        ax = fig.add_subplot(row3[0]); panel_f(ax, R); tags_r3.append((ax, "f", "L", 1.12))
        panel_f_species(fig.add_subplot(row3[1]), R)
    place_tags(fig, [tags_r0, tags_r1, tags_r2, tags_r3])
    if R["stand_in"]:
        fig.text(0.5, 0.995, f"STAND-IN MODEL ({R['model']['name']}) — pipeline test, not a paper result",
                 ha="center", va="top", fontsize=7, fontweight="bold")
    S.save(fig, "f03_pretrain" + ("_standin" if R["stand_in"] else ""), a.dpi)


if __name__ == "__main__":
    main()