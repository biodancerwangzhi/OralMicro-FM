"""论文图的统一样式（scripts/paper/*_plot.py 共用，位于 scripts/paper/lib）：字号、线宽、颜色、保存。

规则：图里的文字一律黑色，层级用字重和字号区分。
输出到 work/figures/<名字>.pdf（投稿用）和 .png（预览用）。
这个文件只管外观，不产生任何数字。
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Unable to import Axes3D")
    import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work/figures"

# OralMicro-FM 在所有图里用同一个红色；未训练对照用浅橙；其他模型用灰色
COL = {"oralfm": "#B2182B", "randinit": "#F4A582", "other": "#9E9E9E"}
SITE = {  # 口腔部位：标签、颜色（低饱和色盲友好配色，与全篇 RdBu+Teal 语调统一）
    "saliva": ("saliva", "#2166AC"), "tongue": ("tongue dorsum", "#DFB048"),
    "buccal_mucosa": ("buccal mucosa", "#986EAC"),
    "supragingival_plaque": ("supragingival plaque", "#2A9D8F"),
    "subgingival_plaque": ("subgingival plaque", "#C85A32"),
}
# 按概念固定的颜色（2026-12-07 统一为 ColorBrewer RdBu + Teal/Ochre 低饱和顶刊色系）。
# 一个颜色只表示一个概念；灰阶用于不需要强调的东西（其余属、非重点 V 区、对照分布），不算占用色相。
TAXON = {"genus": "#67A9CF", "species": "#2166AC"}          # 属级（浅钢蓝）/ 种级（深钢蓝）
HEALTH = {"health": "#2A9D8F", "disease": "#C87523"}        # 健康/保护（青绿）/ 疾病/驱动（琥珀赭，与模型正红区隔）
GREY = {"dark": "#555555", "mid": "#8C8C8C", "light": "#BDBDBD", "pale": "#E6E6E6", "bg": "#F4F4F4"}
CMAP_DIV = "RdBu_r"   # 相关系数等发散量，全文只用这一个

# 字号档（pt，按成图 180 mm 宽时的实际大小）。下限 5，常用 6。
FS = {"tag": 9, "title": 7, "label": 6.5, "text": 6, "tick": 6, "small": 5}

RC = {
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 6, "axes.titlesize": 7,
    "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
}
FIG_W = 7.09      # 双栏宽 180 mm
FIG_W1 = 3.46     # 单栏宽 88 mm


def style():
    plt.rcParams.update(RC)
    warnings.filterwarnings("ignore", message=r".*[Aa]xes3[Dd].*", category=UserWarning)


def save(fig, name, dpi=300):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf / .png")


def tag(ax, s, x=-0.14, y=1.05):
    # 面板字母：粗体，放在坐标轴左上角外侧
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")
