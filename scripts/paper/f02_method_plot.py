"""图 2 方法示意：a 语料，b 一个 run 变成 token 序列（最终输入：种 token 在前，属级 token 在后），c 模型与预训练目标，d 两条路线的对比。设计见 自用/0_3图片设计.md 图 2。

输入  runs_paper/f02/f02_method_results.json（只读这一个文件；由 LAN 上 f02_method_run.py 按
      f02_method_grid.json 算出，grid 的 md5 不一致时拒绝画图）
输出  work/figures/f02_method.pdf/.png
本脚本不做任何计算。示意图的坐标都以 mm 为单位（每个面板一个坐标轴，1 个单位 = 1 mm）。

usage: python3 scripts/paper/f02_method_plot.py [--dpi 300] [--out f02_method]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "lib"))
import figstyle as S  # noqa: E402
plt = S.plt
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

GRID = HERE / "f02_method_grid.json"
RESULTS = ROOT / "runs_paper" / "f02" / "f02_method_results.json"

FS = S.FS
TX, GR = S.TAXON, S.GREY
COL_FM = S.COL["oralfm"]
FIG_W_MM, FIG_H_MM = 180.0, 182.0


def load_results():
    R = json.load(open(RESULTS))
    if R.get("grid_md5") != hashlib.md5(GRID.read_bytes()).hexdigest():
        raise SystemExit(f"{RESULTS} was computed from another grid version; rerun f02_method_run.py on LAN")
    return R


def tint(c, a):
    return (*to_rgb(c), a)


def short_sp(name):
    g, s = name.split(" ", 1)
    return f"{g[0]}. {s.split('_')[0]}"


def it(s):
    """mathtext 斜体，空格保留。"""
    return "$\\it{" + s.replace(" ", "\\ ") + "}$"


# ── 画框、箭头的小工具（mm 坐标）─────────────────────────────────────────────
def box(ax, x, y, w, h, txt=None, fc="white", ec="black", lw=0.5, ls="-", fs=None, weight="normal",
        style="normal", r=0.6, ha="center", ls_text=1.15):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, ls=ls, clip_on=False))
    if txt is not None:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, txt, ha=ha, va="center", fontsize=fs or FS["small"], fontweight=weight,
                fontstyle=style, linespacing=ls_text)


def arrow(ax, x0, y0, x1, y1, lw=0.6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=lw, mutation_scale=5, shrinkA=0, shrinkB=0))


def text(ax, x, y, s, fs=None, ha="left", va="center", **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs or FS["text"], **kw)


def panel_axes(fig, x, y, w, h):
    ax = fig.add_axes([x / FIG_W_MM, y / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return ax


def letter(fig, x, y, s):
    fig.text(x / FIG_W_MM, y / FIG_H_MM, s, fontweight="bold", fontsize=FS["tag"], ha="left", va="bottom")


# ═══════════════════════════════════════════════════════════════════════════
#  a 语料
# ═══════════════════════════════════════════════════════════════════════════
def draw_a(ax, A, H):
    sp = A["split"]
    text(ax, 0, H - 1.5, "OralMicro-Corpus", fs=FS["title"], weight="bold")
    x0, maxw, top = 25.0, 24.0, A["ena_done"]
    rows = [("ENA oral 16S runs", A["ena_done"], GR["light"], f"{A['ena_done']:,}", 0),
            ("eHOMD tables", A["tables"], GR["light"], f"{A['tables']:,}", 0),
            ("QC passed", A["qc_pass"], GR["light"], f"{A['qc_pass']:,}", 0),
            ("Pretraining", sp["train"]["runs"], GR["dark"],
             f"{sp['train']['runs']:,} · {sp['train']['studies']:,} studies", 1),
            ("Validation", sp["val"]["runs"], GR["light"], f"{sp['val']['runs']:,} · {sp['val']['studies']} studies", 1),
            ("Held-out", sp["heldout"]["runs"], GR["mid"],
             f"{sp['heldout']['runs']:,} · {sp['heldout']['studies']} studies", 1),
            ("OralMicro-Bench", A["bench"], GR["mid"], f"{A['bench']:,} · {A['bench_studies']} studies", 2)]
    y, dy, bh = H - 8.5, 5.4, 3.0
    for i, (lab, n, c, note, lvl) in enumerate(rows):
        w = maxw * n / top
        ax.add_patch(Rectangle((x0, y), w, bh, fc=c, ec="black", lw=0.4))
        text(ax, x0 - 1.0, y + bh / 2, lab, ha="right",
             weight="bold" if lab == "OralMicro-Bench" else "normal")
        text(ax, x0 + w + 1.0, y + bh / 2, note)
        if i == 2:  # 拆分的说明，放在 QC 和三份之间
            y -= 1.6
            text(ax, x0, y - 0.4, "split by subject:", fs=FS["small"], va="top")
            y -= 2.6
        y -= dy
    text(ax, 0, 6.0, f"Reference: {A['reference'].replace('16S rRNA RefSeq ', '')}", fs=FS["small"])
    text(ax, 0, 2.6, "External tests: " + ", ".join(A["external"]), fs=FS["small"])


# ═══════════════════════════════════════════════════════════════════════════
#  b 一个 run 变成 token 序列
# ═══════════════════════════════════════════════════════════════════════════
def draw_b(ax, B, W, H):
    E = B["example"]
    text(ax, 0, H - 1.5, "One run becomes a token sequence", fs=FS["title"], weight="bold")
    plat = {"ILLUMINA": "Illumina"}.get(E["platform"], E["platform"])
    text(ax, 0, H - 5.6, f"{E['run']} · {E['region'].replace('-', '–')} · {plat} · {E['depth']:,} reads",
         fs=FS["text"])

    # 前缀：特殊 token + 技术 token
    pre = ["[CLS]", "[16S]", f"[REG:{E['region']}]", f"[PLT:{E['platform']}]", f"[MODE:{E['mode']}]",
           f"[DEPTH:{E['depth_tok']}]"]
    x, y, h = 0.0, H - 13.5, 4.2
    for t in pre:
        w = 1.06 * len(t) + 2.2
        box(ax, x, y, w, h, t, fc=GR["pale"])
        x += w + 1.0
    text(ax, x + 0.5, y + h / 2, "prefix", fs=FS["small"], style="italic")

    # taxon token（sp-first）：先是种 token，再是属级 token，各按读数排；上方写排位，下方是它的属（共用的属向量）
    y, gap = H - 24.0, 1.4
    x = 0.0
    n_sp_rest = E["n_species"] - sum(t["kind"] == "species" for t in E["tokens"])
    n_gn_rest = E["n_unresolved"] - sum(t["kind"] == "genus" for t in E["tokens"])
    for j, s in enumerate(E["tokens"]):
        if s["kind"] == "genus" and j and E["tokens"][j - 1]["kind"] == "species":   # 两组之间：没画出来的种
            box(ax, x, y, 15.0, h, f"… {n_sp_rest} more", fc=tint(TX["species"], 0.08))
            x += 15.0 + gap
        bw = 19.0 if s["kind"] == "species" else 22.5          # 属级 token 名字长一些
        text(ax, x + bw / 2, y + h + 1.3, f"rank {s['rank']}", fs=FS["small"], ha="center")
        if s["kind"] == "species":
            box(ax, x, y, bw, h, it(short_sp(s["name"])), fc=tint(TX["species"], 0.22))
        else:
            box(ax, x, y, bw, h, f"{it(s['name'])} (unres.)", fc=tint(TX["genus"], 0.75))
        box(ax, x + 1.5, y - 3.9, bw - 3.0, 3.0, it(s["genus"]), fc=tint(TX["genus"], 0.75), r=0.4)
        x += bw + gap
    box(ax, x, y, W - 0.5 - x, h, f"… {n_gn_rest} more", fc=tint(TX["genus"], 0.25))

    # 只分到属的读数：作为属级 token 进输入
    y2 = y - 13.8
    box(ax, 0, y2 + 3.2, W - 0.5, 4.2, None, fc=tint(TX["genus"], 0.12), lw=0.5)
    text(ax, 1.2, y2 + 5.3, f"this run: {E['n_species']} species + {E['n_unresolved']} genus-level tokens; "
         f"{E['species_share']:.1%} of reads on species, {E['unresolved_share']:.1%} on genus-level tokens",
         fs=FS["small"])

    # 预训练 run 的中位数
    y3 = y2 - 0.8
    text(ax, 0, y3, f"Median over {B['stats_runs']:,} pretraining runs: {B['n_taxa_median']:.0f} taxon tokens "
         f"({B['n_species_median']:.0f} species), {B['species_share_median']:.0%} of reads on species",
         fs=FS["small"])

    # 词表构成
    V, tot = B["vocab"], B["vocab_total"]
    yv, L = 3.4, 66.0
    x = 0.0
    segs = [(V["species"], tint(TX["species"], 0.22), None), (V["genus"], tint(TX["genus"], 0.75), None),
            (V["tech"], GR["pale"], None), (V["special"], "white", None)]
    for n, c, _ in segs:
        w = L * n / tot
        ax.add_patch(Rectangle((x, yv), w, 3.0, fc=c, ec="black", lw=0.4))
        x += w
    xs = L * V["species"] / tot
    text(ax, xs / 2, yv + 1.5, f"{V['species']} species", fs=FS["small"], ha="center")
    text(ax, xs + L * V["genus"] / tot / 2, yv + 1.5, f"{V['genus']} genus-level", fs=FS["small"], ha="center")
    text(ax, L + 1.0, yv + 1.5, f"+ {V['tech']} technical, {V['special']} special = {tot:,} tokens", fs=FS["small"])
    text(ax, 0, yv - 1.9, f"All are input; the {B['n_genus_vec']} genus-level tokens also supply the genus vector "
         "shared by their species",
         fs=FS["small"], va="center")
    text(ax, 0, yv + 5.0, "Vocabulary", fs=FS["text"], weight="bold")


# ═══════════════════════════════════════════════════════════════════════════
#  c 模型与预训练目标
# ═══════════════════════════════════════════════════════════════════════════
def mini_bars(ax, x, y, hs, cols, w=1.6, gap=0.7, ec="black"):
    for i, (hh, c) in enumerate(zip(hs, cols)):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, hh, fc=c, ec=ec, lw=0.35))


def draw_c(ax, C, W, H):
    a = C["args"]
    text(ax, 0, H - 1.5, "OralMicro-FM: model and pretraining objectives", fs=FS["title"], weight="bold")

    # 输入嵌入：三项相加
    x0, w0 = 0.0, 25.0
    text(ax, x0, H - 7.5, "Input embedding", fs=FS["text"], weight="bold")
    parts = [("taxon token", tint(TX["species"], 0.22)), ("its genus (shared)", tint(TX["genus"], 0.75)),
             ("rank in the sequence", GR["pale"])]
    ys = [H - 15.0, H - 22.0, H - 29.0]
    for (lab, c), yy in zip(parts, ys):
        box(ax, x0, yy, w0, 4.4, lab, fc=c, fs=FS["text"])
    for yy in ys[1:]:
        text(ax, x0 + w0 / 2, yy + 5.5, "+", fs=FS["text"], ha="center", weight="bold")
    text(ax, x0, ys[-1] - 4.0, "prefix tokens: token only", fs=FS["small"])

    # 编码器：叠几层表示 12 个 block
    ex, ew, ey, eh = 30.0, 34.0, 9.0, 31.0
    for k in (2, 1):
        box(ax, ex + 1.2 * k, ey + 1.2 * k, ew, eh, None, fc="white", lw=0.4)
    box(ax, ex, ey, ew, eh, None, fc="white", ec=COL_FM, lw=1.2)
    cx = ex + ew / 2
    text(ax, cx, ey + eh - 5.0, "Transformer encoder", ha="center", weight="bold")
    text(ax, cx, ey + eh - 9.5, f"{a['layers']} blocks, pre-LN", ha="center")
    text(ax, cx, ey + eh - 13.0, f"d {a['d']} · {a['heads']} heads", ha="center")
    text(ax, cx, ey + eh - 16.5, f"FFN {a['ff']} · dropout {a['drop']}", ha="center")
    text(ax, cx, ey + eh - 20.6, "attention to genus-level", ha="center", fs=FS["small"])
    text(ax, cx, ey + eh - 23.3, f"tokens × {a['g_attn']:g}", ha="center", fs=FS["small"])
    text(ax, cx, ey + 3.4, f"{C['params_M']:.2f} M parameters", ha="center", weight="bold")
    arrow(ax, x0 + w0 + 0.5, ys[1] + 2.2, ex - 0.3, ys[1] + 2.2)

    # 两个头
    hx, hw = 70.0, 42.0
    my, mh = H - 25.2, 18.2
    py, ph = 4.5, 18.5
    arrow(ax, ex + ew + 2.4, my + mh / 2 - 2, hx - 0.3, my + mh / 2 - 2)
    arrow(ax, ex + ew + 2.4, py + ph / 2 + 2, hx - 0.3, py + ph / 2 + 2)
    box(ax, hx, my, hw, mh, None, fc="white")
    text(ax, hx + 1.5, my + mh - 2.6, "Masked species prediction", weight="bold")
    text(ax, hx + 1.5, my + mh - 6.3, f"mask {a['mask_p']:.0%} of species positions,", fs=FS["small"])
    text(ax, hx + 1.5, my + mh - 9.0, "rare species more often (∝ 1/√frequency)", fs=FS["small"])
    text(ax, hx + 1.5, my + mh - 11.7, "80% [MASK] · 10% random · 10% kept", fs=FS["small"])
    text(ax, hx + 1.5, my + mh - 14.4, "genus-level tokens are never masked", fs=FS["small"])
    text(ax, hx + 1.5, my + mh - 17.1, r"cross-entropy $\rightarrow$ $L_{mask}$", fs=FS["small"])

    box(ax, hx, py, hw, ph, None, fc="white")
    text(ax, hx + 1.5, py + ph - 2.6, "Contrastive (InfoNCE)", weight="bold")
    p = C["proj"]
    text(ax, hx + 1.5, py + ph - 6.3, "mean over taxon positions", fs=FS["small"])
    text(ax, hx + 1.5, py + ph - 9.0, "= the sample embedding used downstream", fs=FS["small"])
    text(ax, hx + 1.5, py + ph - 11.7, f"MLP {p[0]} → {p[1]} → {p[2]}, τ {a['con_tau']}", fs=FS["small"])
    text(ax, hx + 1.5, py + ph - 14.4, f"{a['con_n']} pairs per batch from {a['con_study']} studies",
         fs=FS["small"])
    text(ax, hx + 1.5, py + ph - 17.1, r"$\rightarrow$ $L_{InfoNCE}$", fs=FS["small"])

    text(ax, hx, 1.0, f"$L = L_{{mask}} + {a['con_w']} \\cdot L_{{InfoNCE}}$", fs=FS["text"], weight="bold")

    # 正样本的四种视图
    vx = 117.0
    text(ax, vx, H - 7.5, "Positive pair: two views of one run", fs=FS["text"], weight="bold")
    iy = [H - 15.0, H - 22.5, H - 30.0, H - 37.5]
    lines = [f"partner run (replicate or re-upload), p {a['con_partner']}",
             f"thinning: keep {a['con_thin']:.0%}–100% of reads",
             f"genus bias: × lognormal(0, {a['con_bias']:g}) per genus",
             f"technical tokens dropped, p {a['con_tech_drop']}"]
    tx = vx + 14.0
    # 1 partner：两个 run 方块
    box(ax, vx, iy[0], 5.0, 4.0, "run", fs=FS["small"], fc=GR["pale"])
    text(ax, vx + 6.0, iy[0] + 2.0, "≈", ha="center")
    box(ax, vx + 7.0, iy[0], 5.0, 4.0, "run′", fs=FS["small"], fc=GR["pale"])
    # 2 thinning：灰色是原来的，深色是保留的
    full = [4.0, 3.2, 2.4, 1.6, 0.9]
    mini_bars(ax, vx, iy[1], full, ["white"] * 5)
    mini_bars(ax, vx, iy[1], [h * 0.55 for h in full], [GR["dark"]] * 5)
    # 3 genus bias：同属的种一起放大或缩小
    mini_bars(ax, vx, iy[2], [4.0, 3.6, 1.0, 0.8, 1.6], [tint(TX["genus"], 0.75)] * 2 + [GR["light"]] * 3)
    # 4 tech drop
    for k in range(4):
        box(ax, vx + k * 3.1, iy[3] + 0.6, 2.6, 2.8, None, fc=GR["pale"], r=0.3)
    for k in (1, 3):
        text(ax, vx + k * 3.1 + 1.3, iy[3] + 2.0, "×", ha="center", weight="bold")
    for yy, s in zip(iy, lines):
        text(ax, tx, yy + 2.0, s, fs=FS["small"])
    kinds = C["pair_kinds"]
    text(ax, tx, iy[0] - 1.0, f"{C['pairs']:,} pairs: {kinds.get('rep', 0):,} replicates, "
         f"{kinds.get('dup', 0):,} re-uploads", fs=FS["small"])
    text(ax, vx, iy[3] - 4.0, "Negatives: the other pairs in the batch,", fs=FS["small"])
    text(ax, vx, iy[3] - 6.7, f"drawn from the same {a['con_study']} studies", fs=FS["small"])

    # 训练设置
    text(ax, 0, 4.5, f"Trained on {C['train_runs']:,} runs ({C['train_studies']:,} studies),", fs=FS["small"])
    text(ax, 0, 1.8, f"batch {a['batch']} · lr {a['lr']:g} · {C['steps']:,} steps", fs=FS["small"])


# ═══════════════════════════════════════════════════════════════════════════
#  d 两条路线的对比 + 任务表
# ═══════════════════════════════════════════════════════════════════════════
TASK_NAME = {"perio": "Periodontitis", "caries": "Caries", "oscc": "OSCC", "ibd": "IBD", "covid": "COVID-19",
             "hiv": "HIV", "site": "Oral site", "sex": "Sex", "age": "Age"}


def draw_d(ax, D, n_bench, W, H):
    text(ax, 0, H - 1.5, "OralMicro-Bench: the same probe for two routes", fs=FS["title"], weight="bold")
    lx, bw, gap, bh = 15.0, 18.0, 3.5, 7.0
    xs = [lx + k * (bw + gap) for k in range(3)]
    for x, hd in zip(xs, ("Reference", "Input", "Model")):
        text(ax, x + bw / 2, H - 7.5, hd, ha="center", weight="bold", fs=FS["small"])
    gy, oy = H - 18.5, H - 31.0
    general = [("General reference", "SILVA, MAPref"), ("Genus table,", "97% / 99% OTUs"),
               ("MGM, Waypoint,", "MGM2, Susagi")]
    oral = [("eHOMD", "V16.03"), ("Species tokens,", "then genus-level"), ("OralMicro-FM", "")]
    text(ax, 0, gy + bh / 2, "General\nroute", weight="bold", linespacing=1.1)
    text(ax, 0, oy + bh / 2, "Oral\nroute", weight="bold", linespacing=1.1)
    for k, (x, (t1, t2)) in enumerate(zip(xs, general)):
        box(ax, x, gy, bw, bh, f"{t1}\n{t2}", fc=GR["pale"])
        if k:
            arrow(ax, x - gap + 0.3, gy + bh / 2, x - 0.3, gy + bh / 2)
    for k, (x, (t1, t2)) in enumerate(zip(xs, oral)):
        fc = tint(TX["species"], 0.22) if k == 1 else "white"
        ec, lw = (COL_FM, 1.2) if k == 2 else ("black", 0.5)
        box(ax, x, oy, bw, bh, f"{t1}\n{t2}" if t2 else t1, fc=fc, ec=ec, lw=lw,
            weight="bold" if k == 2 else "normal")
        if k:
            arrow(ax, x - gap + 0.3, oy + bh / 2, x - 0.3, oy + bh / 2)

    # 汇到同一个评测框
    mx, mw = xs[-1] + bw + 4.0, 24.0
    my, mh = oy - 1.0, gy + bh + 1.0 - (oy - 1.0)
    box(ax, mx, my, mw, mh, None, fc="white", lw=0.8)
    for yy, s, wt in ((my + mh - 3.0, f"Same {n_bench:,} runs,", "bold"), (my + mh - 6.6, "labels and folds", "bold"),
                      (my + mh - 11.5, "frozen sample", "normal"), (my + mh - 14.6, "embedding", "normal"),
                      (my + mh - 17.7, "+ linear probe", "normal")):
        text(ax, mx + mw / 2, yy, s, ha="center", weight=wt, fs=FS["small"] if wt == "normal" else FS["text"])
    arrow(ax, xs[-1] + bw + 0.3, gy + bh / 2, mx - 0.3, gy + bh / 2)
    arrow(ax, xs[-1] + bw + 0.3, oy + bh / 2, mx - 0.3, oy + bh / 2)

    lab = {s: d for s, d in D["splits"]}
    text(ax, 0, 9.0, f"grp: {lab['grp']} · grp1–4: {lab['grp1-4']}", fs=FS["small"])
    text(ax, 0, 5.8, f"rand: {lab['rand']} · LOSO: {lab['loso']}", fs=FS["small"])
    text(ax, 0, 2.6, "Scores are shown in the evaluation figures, not here.", fs=FS["small"])

    # 任务 × 拆分
    t0 = mx + mw + 4.0
    cols = {"task": t0, "runs": t0 + 22.0, "studies": t0 + 31.0, "type": t0 + 33.0}
    sc = [t0 + 45.5, t0 + 52.0, t0 + 59.0, t0 + 65.0]
    hy = H - 7.5
    text(ax, cols["task"], hy, "Task", weight="bold", fs=FS["small"])
    text(ax, cols["runs"], hy, "Runs", ha="right", weight="bold", fs=FS["small"])
    text(ax, cols["studies"], hy, "Studies", ha="right", weight="bold", fs=FS["small"])
    text(ax, cols["type"], hy, "Type", weight="bold", fs=FS["small"])
    for x, s in zip(sc, ("grp", "grp1–4", "rand", "LOSO")):
        text(ax, x, hy, s, ha="center", weight="bold", fs=FS["small"])
    ax.plot([t0, sc[-1] + 3.0], [hy - 1.8, hy - 1.8], color="black", lw=0.5)
    ry = hy - 4.4
    for T in D["tasks"]:
        typ = {"binary": "binary", "regression": "continuous"}.get(T["kind"], f"{T['n_classes']} classes")
        text(ax, cols["task"], ry, TASK_NAME.get(T["task"], T["task"]), fs=FS["small"])
        text(ax, cols["runs"], ry, f"{T['n']:,}", ha="right", fs=FS["small"])
        text(ax, cols["studies"], ry, f"{T['studies']}", ha="right", fs=FS["small"])
        text(ax, cols["type"], ry, typ, fs=FS["small"])
        for x, on in zip(sc, (True, True, True, T["loso"])):
            ax.add_patch(Rectangle((x - 1.4, ry - 1.2), 2.8, 2.4, fc=GR["dark"] if on else "white",
                                   ec="black", lw=0.35))
        ry -= 3.75
    text(ax, t0, 2.6, "External tests: MGnify, WGS test set", fs=FS["small"])


# ═══════════════════════════════════════════════════════════════════════════
#  Compose
# ═══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="f02_method")
    o = ap.parse_args()
    S.style()
    R = load_results()
    if R.get("draft"):   # c 还是 species 版的选定格，只用于排版，不写正式文件
        o.out += "_draft"
        print("draft results: panel c is the species-mode selected cell; writing", o.out)
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))

    ha, yb = 55.0, 124.0
    draw_a(panel_axes(fig, 4, yb, 66, ha), R["a"], ha)
    draw_b(panel_axes(fig, 76, yb, 104, ha), R["b"], 104, ha)
    hc, yc = 52.0, 64.0
    draw_c(panel_axes(fig, 4, yc, 176, hc), R["c"], 176, hc)
    hd, yd = 52.0, 2.0
    draw_d(panel_axes(fig, 4, yd, 176, hd), R["d"], R["a"]["bench"], 176, hd)
    for x, y, s in ((0, yb + ha - 3.0, "a"), (72, yb + ha - 3.0, "b"), (0, yc + hc - 3.0, "c"), (0, yd + hd - 3.0, "d")):
        letter(fig, x, y, s)
    S.save(fig, o.out, o.dpi)


if __name__ == "__main__":
    main()
