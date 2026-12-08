"""补充图 S14 的画图脚本：只读 s14_tokenspace_results.json，不算任何数字。

a 格：每个分类层级上，一个菌的 10 个最近 token 里和它同组的比例。
  三组柱子：选定的模型、同结构未训练、随机挑邻居的期望。
b 格（读 s14_cooc_results.json）：种的向量两两的相似度能不能认出留出样本里强共现的菌对（ROC 曲线）。
  线：模型的输出层权重、模型的输入嵌入、未训练网络、"是不是同属"、直接用训练样本算的共现（参照）。

usage: python s14_tokenspace_plot.py [--standin] [--dir 结果目录]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt

G = json.load(open(HERE / "s14_tokenspace_grid.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--dir", default="")
    a = ap.parse_args()
    D = Path(a.dir) if a.dir else S.ROOT / (G["out"] + ("_standin" if a.standin else ""))
    R = json.load(open(D / "s14_tokenspace_results.json"))
    if R["stand_in"] != a.standin:
        sys.exit(f"results stand_in = {R['stand_in']}; " + ("drop" if a.standin else "add") + " --standin")
    Rb = json.load(open(D / G["cooc"]["out_file"]))
    S.style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.FIG_W, 2.6), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.3))
    lv, w = R["levels"], 0.27
    bars = [("selected", "OralMicro-FM", dict(color=S.COL["oralfm"])),
            ("untrained", "same network, untrained", dict(color=S.COL["randinit"])),
            ("chance", "random neighbour", dict(color="white", edgecolor="black", lw=0.7))]
    for i, (key, lab, kw) in enumerate(bars):
        v = [100 * R[key][l] for l in lv]
        x = np.arange(len(lv)) + (i - 1) * w
        ax.bar(x, v, w * 0.92, label=lab, **kw)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(lv)))
    ax.set_xticklabels([f"{l}\n(n = {R['n_groups'][l]})" for l in lv])
    ax.set_ylabel(f"{R['k']} nearest tokens in the same group (%)")
    ax.set_title(f"{R['n_species_tokens']} species tokens", fontsize=7, loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6)
    # ---- b
    lines = [("selected__output", "OralMicro-FM, output weights", dict(color=S.COL["oralfm"], lw=1.4)),
             ("selected__input", "OralMicro-FM, input embedding", dict(color=S.COL["oralfm"], lw=1.0, ls=(0, (3, 1.5)))),
             ("untrained__output", "same network, untrained", dict(color=S.COL["randinit"], lw=1.0)),
             ("same_genus", "same genus (yes / no)", dict(color=S.GREY["mid"], lw=1.0, ls=(0, (1, 1.2)))),
             ("cooc_train", "co-occurrence in training\nsamples (no model)", dict(color=S.GREY["dark"], lw=1.0))]
    x = np.linspace(0, 1, len(Rb["roc"]["cooc_train"]))
    bx.plot([0, 1], [0, 1], color="black", lw=0.4, ls="--")
    for key, lab, kw in lines:
        bx.plot(x, Rb["roc"][key], label=f"{lab}  {Rb['rows'][key]['auroc']:.2f}", **kw)
    bx.set_xlim(0, 1); bx.set_ylim(0, 1.01); bx.set_aspect("equal")
    bx.set_xticks([0, 0.5, 1]); bx.set_yticks([0, 0.5, 1])
    bx.set_xlabel("False positive rate"); bx.set_ylabel("True positive rate")
    bx.set_title(f"{Rb['n_pos']:,} strongly co-occurring pairs of {Rb['n_pairs']:,}\n({Rb['n_species']} species, held-out samples)",
                 fontsize=7, loc="left")
    bx.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6, title="Vector similarity (AUROC)",
              title_fontsize=6, alignment="left", handlelength=1.8, labelspacing=0.5)
    fig.subplots_adjust(bottom=0.2, left=0.07, right=0.72, top=0.86)   # 两行的刻度标签留在画布内
    for a_, t in ((ax, "a"), (bx, "b")):
        S.tag(a_, t)
    if R["stand_in"]:
        fig.text(0.5, 1.02, f"STAND-IN MODEL ({R['model']['name']}) — pipeline test, not a paper result",
                 ha="center", va="bottom", fontsize=6, fontweight="bold")
    S.save(fig, "s14_tokenspace" + ("_standin" if R["stand_in"] else ""))


if __name__ == "__main__":
    main()
