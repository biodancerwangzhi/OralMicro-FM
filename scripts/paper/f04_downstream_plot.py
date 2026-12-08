"""图 4（下游任务评测）的画图脚本：只读汇总好的结果，不训练、不评测。

输入（由 f04_downstream_run.py 写出，在 <out>/ 下）：
  f04_downstream_results.json   全部数字（含 scores、within_study、lc、roc）
  f04_downstream_roc.npz        e 格牙周炎与 OSCC 的折外 ROC 曲线
面板（2026-12-06 定稿布局，3 行 5 格）：
  a 分组全景：9 个任务按 4 类拆分（口腔疾病 3 个 AUROC / 全身疾病 3 个 AUROC / 口腔部位平衡准确率 /
    宿主表型：性别 AUROC 与年龄 Spearman），各子列单一指标不混平均；竖虚线为种级 / 属级 CLR
  b 研究内 AUROC：6 个疾病任务按口腔疾病与全身疾病分组，展示各独立研究内部病例 vs 对照的平均 AUROC，
    剥离跨研究批次混淆
  c 预训练增益：训练后 − 未训练的配对差值，按同样 4 类排列（大点 grp，小圈 grp1–4）
  d 学习曲线：探针只用 1%–100% 训练标注时的 7 个二分类任务平均 AUROC（6 病 + 性别）
  e 代表性口腔疾病展开：牙周炎（39 研究）与 OSCC（16 研究）的折外 ROC 曲线

usage: python f04_downstream_plot.py [--panel a] [--dir 结果目录]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

GRID = HERE / "f04_downstream_grid.json"
G = json.load(open(GRID))
NAME = "OralMicro-FM"
TASKS = G["tasks"]
TASK_LAB = {"perio": "periodontitis", "caries": "caries", "oscc": "OSCC",
            "ibd": "IBD", "covid": "COVID-19", "hiv": "HIV",
            "site": "oral site", "sex": "sex", "age": "age"}
ROWS = [  # a 格的行：结果里的名字、标签、颜色；None = 两组之间空半格
    ("oralfm", NAME, S.COL["oralfm"]),
    ("untrained", "same network, untrained", S.COL["randinit"]),
    None,
    ("waypoint_170m", "Waypoint-170M", S.COL["other"]),
    ("waypoint_45m", "Waypoint-45M", S.COL["other"]),
    ("waypoint_6m", "Waypoint-6M", S.COL["other"]),
    None,
    ("mgm", "MGM", S.COL["other"]),
    None,
    ("mgm2_xl", "MGM2-XL", S.COL["other"]),
    ("mgm2_large", "MGM2-L", S.COL["other"]),
    ("mgm2_medium", "MGM2-M", S.COL["other"]),
    ("mgm2_small", "MGM2-S", S.COL["other"]),
    None,
    ("susagi_large", "Susagi-L", S.COL["other"]),
    ("susagi_small", "Susagi-S", S.COL["other"]),
]
FAM_MK = {"waypoint_170m": "s", "mgm": "D", "mgm2_xl": "^", "susagi_large": "v"}
LAB_OF = {r[0]: r[1] for r in ROWS if r}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def panel_a(axs, R):
    """分组全景：5 个单一指标子列（口腔疾病 3 / 全身疾病 3 / 口腔部位 / 宿主:性别 / 宿主:年龄）共用左侧模型纵轴。"""
    sc = R["scores"]
    sp = G["split"]
    ys, y = [], 0.0
    for r in ROWS:
        if r is None:
            y += 0.55
            continue
        ys.append((y, r))
        y += 1.0
    ymax = ys[-1][0] + 0.75

    # 五个子列的配置：(标题, 任务列表, 任务点形, x轴标签, xlim, xticks)
    specs = [
        ("Oral diseases", ["perio", "caries", "oscc"], {"perio": "o", "caries": "s", "oscc": "^"},
         "AUROC", (0.40, 0.86), [0.5, 0.6, 0.7, 0.8]),
        ("Systemic diseases", ["ibd", "covid", "hiv"], {"ibd": "v", "covid": "D", "hiv": "P"},
         "AUROC", (0.48, 0.80), [0.5, 0.6, 0.7, 0.8]),
        ("Oral site", ["site"], {"site": "o"},
         "Bal. acc.", (0.38, 0.65), [0.4, 0.5, 0.6]),
        ("Host: sex", ["sex"], {"sex": "o"},
         "AUROC", (0.48, 0.62), [0.5, 0.55, 0.6]),
        ("Host: age", ["age"], {"age": "o"},
         "Spearman", (0.32, 0.78), [0.4, 0.55, 0.7]),
    ]

    for idx, (ax, (title, ts, mks, xlab, xlim, xticks)) in enumerate(zip(axs, specs)):
        multi = len(ts) > 1
        # 种级 / 属级 CLR 竖参考虚线（单指标均值）
        for key, col in (("clr_species", S.TAXON["species"]), ("clr_genus", S.TAXON["genus"])):
            m = float(np.mean([sc[key][sp][t] for t in ts]))
            ax.axvline(m, color=col, lw=0.95, ls="--", zorder=1)
        for yi, (key, lab, col) in ys:
            vals = [sc[key][sp][t] for t in ts]
            for t, x in zip(ts, vals):
                low = x < xlim[0]
                ax.scatter(max(x, xlim[0]), yi, marker=mks[t], s=13 if not multi else 11,
                           c="white" if low else col, edgecolors=col, lw=0.55,
                           alpha=1.0 if low else 0.85, zorder=3, clip_on=False)
                if low:
                    ax.text(xlim[0] + 0.02, yi - 0.35, f"{x:.2f}", ha="left", va="center", fontsize=S.FS["small"])
            if multi:
                m = float(np.mean(vals))
                ax.plot([m, m], [yi - 0.36, yi + 0.36], color="black" if key != "oralfm" else col,
                        lw=1.7, zorder=4, solid_capstyle="butt")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(ymax, -0.85)
        ax.set_xlabel(xlab)
        ax.set_title(title, fontsize=S.FS["title"], pad=24 if multi else 8)
        ax.set_yticks([yi for yi, _ in ys])
        ax.tick_params(axis="y", length=0)
        if idx == 0:
            ax.set_yticklabels([r[1] for _, r in ys])
            ax.get_yticklabels()[0].set_fontweight("bold")
        else:
            ax.set_yticklabels([])
            ax.spines["left"].set_visible(False)

        # 多任务子列上方放 2×2 紧凑图例，避免左右两列图例相碰
        if multi:
            h = [plt.Line2D([], [], ls="", marker=mks[t], ms=3.2, color="black", mfc="white", mec="black",
                            mew=0.6, label=TASK_LAB[t]) for t in ts]
            h.append(plt.Line2D([], [], ls="", marker="|", ms=6, color="black", mew=1.6, label="mean"))
            ax.legend(handles=h, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      fontsize=5.0, handletextpad=0.15, columnspacing=0.6, labelspacing=0.2, borderaxespad=0.1)

    # 共享的 CLR 虚线图例，放在右侧三列上方
    h_clr = [
        plt.Line2D([], [], color=S.TAXON["species"], lw=1.0, ls="--", label="species CLR"),
        plt.Line2D([], [], color=S.TAXON["genus"], lw=1.0, ls="--", label="genus CLR"),
    ]
    axs[3].legend(handles=h_clr, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.55, 1.11),
                  fontsize=5.4, handlelength=1.6, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)


def panel_b(ax, R):
    """研究内 AUROC（6 病，按口腔疾病 / 全身疾病分组 + 各自组均值），剥离跨研究批次混淆。"""
    ws = R["within_study"]
    oral_t = G["task_groups"]["oral_disease"]
    sys_t = G["task_groups"]["systemic_disease"]
    # 行定义：(行标签, 任务列表, 是否均值行)
    row_defs = (
        [(TASK_LAB[t], [t], False) for t in oral_t]
        + [("oral mean", oral_t, True)]
        + [None]
        + [(TASK_LAB[t], [t], False) for t in sys_t]
        + [("systemic mean", sys_t, True)]
    )
    ys, y, sep_y = [], 0.0, None
    for rd in row_defs:
        if rd is None:
            sep_y = y - 0.15
            y += 0.65
            continue
        ys.append((y, rd))
        y += 1.0

    # 画各对照模型、种级 CLR、未训练、OralMicro-FM
    series = [
        ("waypoint_170m", "Waypoint-170M", S.COL["other"], "s", 14, True, 2),
        ("mgm", "MGM", S.COL["other"], "D", 13, True, 2),
        ("mgm2_xl", "MGM2-XL", S.COL["other"], "^", 14, True, 2),
        ("susagi_large", "Susagi-L", S.COL["other"], "v", 14, True, 2),
        ("untrained", "untrained", S.COL["randinit"], "o", 15, True, 3),
        ("clr_species", "species CLR", S.TAXON["species"], "D", 16, False, 4),
        ("oralfm", NAME, S.COL["oralfm"], "o", 24, True, 5),
    ]
    for yi, (lab, ts, is_mean) in ys:
        if is_mean:
            ax.axhspan(yi - 0.38, yi + 0.38, color=S.GREY["bg"], zorder=0)
        for key, slab, col, mk, sz, filled, zo in series:
            v = float(np.mean([ws[key][t]["mean"] for t in ts]))
            ax.scatter(v, yi, marker=mk, s=sz, c=col if filled else "white",
                       edgecolors=col, lw=0.8 if not filled else 0.4, zorder=zo)
        v_fm = float(np.mean([ws["oralfm"][t]["mean"] for t in ts]))
        ax.text(0.915, yi, f"{v_fm:.3f}", ha="right", va="center", fontsize=S.FS["text"],
                fontweight="bold" if is_mean else "normal")

    if sep_y is not None:
        ax.axhline(sep_y, color="black", lw=0.45, ls=":")
    ax.set_yticks([yi for yi, _ in ys])
    ax.set_yticklabels([rd[0] for _, rd in ys])
    for tick, (_, (_, _, is_mean)) in zip(ax.get_yticklabels(), ys):
        if is_mean:
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(ys[-1][0] + 0.65, -0.65)
    ax.set_xlim(0.50, 0.925)
    ax.set_xticks([0.55, 0.65, 0.75, 0.85])
    ax.set_xlabel("Within-study AUROC\n(mean across held-out studies)")

    h = [plt.Line2D([], [], ls="", marker=mk, ms=3.8 if key == "oralfm" else 3.2,
                    color=col, mfc=col if filled else "white", mec=col, mew=0.8, label=slab)
         for key, slab, col, mk, _, filled, _ in reversed(series)]
    ax.legend(handles=h, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.05, 1.01),
              fontsize=5.0, handletextpad=0.15, columnspacing=0.55, borderaxespad=0.1)


def panel_c(ax, R):
    """预训练带来的提升（trained − untrained），按同样 4 类排列。"""
    sc, col = R["scores"], S.COL["oralfm"]
    groups = [
        G["task_groups"]["oral_disease"],
        G["task_groups"]["systemic_disease"],
        G["task_groups"]["oral_site"],
        G["task_groups"]["host"],
    ]
    ordered = [t for g in groups for t in g]

    def diff(split):
        return np.array([sc["oralfm"][split][t] - sc["untrained"][split][t] for t in ordered])

    d = diff(G["split"])
    ys, rows, seps = [], [], []
    y = 0.0
    for gi, g in enumerate(groups):
        if gi > 0:
            seps.append(y - 0.35)
            y += 0.3
        for t in g:
            ys.append(y)
            rows.append(TASK_LAB[t])
            y += 1.0
    seps.append(y - 0.25)
    y += 0.45
    ys.append(y)
    rows.append("mean of 9")
    ys = np.array(ys)

    off = np.linspace(-0.26, 0.26, len(G["splits_c"]))
    for k, s in enumerate(G["splits_c"]):
        dk = diff(s)
        ax.scatter(np.append(dk, dk.mean()), ys + off[k], s=7, c="white", edgecolors=col, lw=0.6, zorder=3)
    ax.scatter(np.append(d, d.mean()), ys, s=24, c=col, lw=0, zorder=4)
    for yi, v in zip(ys, np.append(d, d.mean())):
        ax.text(0.215, yi, f"{v:+.3f}".replace("-", "−"), ha="right", va="center", fontsize=S.FS["text"],
                fontweight="bold" if yi == ys[-1] else "normal")
    ax.axvline(0, color="black", lw=0.6)
    for sy in seps:
        ax.axhline(sy, color="black", lw=0.35, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels(rows)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(ys[-1] + 0.65, -0.65)
    ax.set_xlim(-0.03, 0.22)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_xlabel("Score gain from pretraining\n(trained − untrained)")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4.4, color=col, label="main grouping"),
         plt.Line2D([], [], ls="", marker="o", ms=2.8, color=col, mfc="white", mec=col, mew=0.6,
                    label="4 other groupings")]
    ax.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=2,
              fontsize=5.2, handletextpad=0.15, columnspacing=0.7, borderaxespad=0.1)


def panel_d(ax, R):
    """学习曲线：仅 7 个二分类 AUROC 任务（6 病 + 性别），口径单一。"""
    fr = G["lc"]["fracs"]
    ts = G["lc"]["tasks"]
    x = [100 * f for f in fr]

    def curve(key):
        return [float(np.mean([np.mean(R["lc"][key][str(f)][t]) for t in ts])) for f in fr]

    for key in G["lc"]["show"]:
        ax.plot(x, curve(key), color=S.COL["other"], lw=0.9, marker=FAM_MK[key], ms=3.0,
                label=LAB_OF[key], zorder=2)
    for key, l, col in (("clr_species", "species CLR", S.TAXON["species"]),
                        ("clr_genus", "genus CLR", S.TAXON["genus"])):
        ax.plot(x, curve(key), color=col, lw=1.0, ls="--", label=l, zorder=2)
    ax.plot(x, curve("untrained"), color=S.COL["randinit"], lw=1.1, marker="o", ms=2.8,
            label="untrained", zorder=3)
    ax.plot(x, curve("oralfm"), color=S.COL["oralfm"], lw=1.4, marker="o", ms=3.2,
            label=NAME, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.set_ylim(0.51, 0.705)
    ax.set_xlabel("Training labels used (%)")
    ax.set_ylabel("Mean AUROC (7 binary tasks)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2,
              fontsize=5.2, handlelength=1.6, handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1)


def panel_e(axs, R, ROC):
    """代表性口腔疾病展开：牙周炎与 OSCC 的折外 ROC 曲线。"""
    curves = [
        ("oralfm", NAME, S.COL["oralfm"], dict(lw=1.4, ls="-", zorder=5)),
        ("clr_species", "species CLR", S.TAXON["species"], dict(lw=1.1, ls="--", zorder=4)),
        ("waypoint_170m", "Waypoint-170M", S.COL["other"], dict(lw=1.0, ls="-", zorder=3)),
        ("untrained", "untrained", S.COL["randinit"], dict(lw=1.0, ls="-", zorder=2)),
    ]
    titles = {
        "perio": f"Periodontitis ({R['tasks']['perio']['studies']} studies)",
        "oscc": f"OSCC ({R['tasks']['oscc']['studies']} studies)",
    }
    for idx, (ax, t) in enumerate(zip(axs, G["roc"]["tasks"])):
        ax.plot([0, 1], [0, 1], color="black", lw=0.6, ls=":", zorder=1)
        for key, lab, col, kw in curves:
            fpr = ROC[f"{t}__{key}__fpr"]
            tpr = ROC[f"{t}__{key}__tpr"]
            auc = R["roc"][t][key]["auroc"]
            ax.plot(fpr, tpr, color=col, label=f"{lab} ({auc:.3f})", **kw)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"] if idx == 0 else [])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(titles[t], fontsize=S.FS["title"])
        ax.set_xlabel("False positive rate")
        if idx == 0:
            ax.set_ylabel("True positive rate")
        ax.legend(frameon=False, loc="lower right", fontsize=5.0, handlelength=1.4,
                  handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)


def place_tags(fig, rows):
    """面板字母按列对齐、同行同高（和图 3 同一套规则）。"""
    LEFT_X, RIGHT_X = 0.015, 0.555
    to_fig = fig.transFigure.inverted()
    for tags in rows:
        if not tags:
            continue
        ys = [to_fig.transform(ax.transAxes.transform((0.5, y)))[1] for ax, _, _, y in tags]
        yrow = max(ys)
        for (_, s, side, _), _ in zip(tags, ys):
            fx = LEFT_X if side == "L" else RIGHT_X
            fig.text(fx, yrow, s, fontweight="bold", fontsize=S.FS["tag"], va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="结果目录（默认 <项目根>/<grid 的 out>）")
    ap.add_argument("--panel", default="all")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    D = Path(a.dir) if a.dir else S.ROOT / G["out"]
    R = json.load(open(D / "f04_downstream_results.json"))
    ROC = np.load(D / "f04_downstream_roc.npz")
    if R["grid_md5"] != md5(GRID):
        sys.exit("results were made with a different f04_downstream_grid.json; rerun f04_downstream_run.py")
    S.style()
    fig = plt.figure(figsize=(S.FIG_W, 9.2))
    fig.subplots_adjust(left=0.20, right=0.985, top=0.94, bottom=0.055)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 1.08, 0.95], hspace=0.66)
    row0 = gs[0].subgridspec(1, 5, width_ratios=[1.5, 1.5, 0.85, 0.85, 0.95], wspace=0.14)
    row1 = gs[1].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.45)
    row2 = gs[2].subgridspec(1, 2, width_ratios=[0.95, 1.45], wspace=0.34)
    want = (lambda p: a.panel in ("all", p))
    tags_r0, tags_r1, tags_r2 = [], [], []
    if want("a"):
        axs = [fig.add_subplot(row0[i]) for i in range(5)]
        panel_a(axs, R)
        tags_r0.append((axs[0], "a", "L", 1.18))
    if want("b"):
        ax = fig.add_subplot(row1[0])
        panel_b(ax, R)
        tags_r1.append((ax, "b", "L", 1.18))
    if want("c"):
        ax = fig.add_subplot(row1[1])
        panel_c(ax, R)
        tags_r1.append((ax, "c", "R", 1.10))
    if want("d"):
        ax = fig.add_subplot(row2[0])
        panel_d(ax, R)
        tags_r2.append((ax, "d", "L", 1.24))
    if want("e"):
        sub = row2[1].subgridspec(1, 2, wspace=0.16)
        axs = [fig.add_subplot(sub[0]), fig.add_subplot(sub[1])]
        panel_e(axs, R, ROC)
        tags_r2.append((axs[0], "e", "R", 1.10))
    place_tags(fig, [tags_r0, tags_r1, tags_r2])
    S.save(fig, "f04_downstream", a.dpi)


if __name__ == "__main__":
    main()
