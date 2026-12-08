"""论文图的样式体检：按成图后的真实大小列出偏小的字、互相重叠的字、超出画布的字，以及图里用到的全部颜色。

原理：替换 figstyle.save，拿到画图脚本最后的 Figure 对象，不写正式输出。
  - 有效字号 = 名义字号 × min(1, 版面宽 / 紧裁剪后的图宽)。savefig 用 bbox="tight"，
    图比 FIG_W 宽时排版会整体缩小，字也跟着变小。
  - 面板归属：按最外层 gridspec 的格子（行优先依次记 a, b, c …），文字中心落在哪格就算哪格；
    格子之间的空白按中线分给两边。图没有 gridspec 时记 "?"。
  - 颜色：patch / line / collection 的填充色和边框色，以及文字颜色；白、黑、透明不计。colormap 单独列。

usage: python3 scripts/paper/lib/figaudit.py f01_whyoral_plot [--width 7.09] [--min 6] [--out tsv前缀]
"""
import argparse
import importlib
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import figstyle as S  # noqa: E402
import matplotlib  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.text import Text  # noqa: E402

plt = S.plt
_CAPTURED = []


def _capture(fig, name, dpi=300):
    _CAPTURED.append(fig)


def run_plot(module):
    S.save = _capture
    m = importlib.import_module(module)
    sys.argv = [module]
    m.main()
    return _CAPTURED[-1]


def panel_cells(fig):
    """最外层 gridspec 的格子边界（像素），行优先，返回 [(letter, x0, x1, y0, y1)]。"""
    gs = None
    for ax in fig.axes:
        ss = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
        if ss is not None:
            gs = ss.get_topmost_subplotspec().get_gridspec()
            break
    if gs is None:
        return []
    bot, top, left, right = gs.get_grid_positions(fig)
    nr, nc = gs.get_geometry()
    W, H = fig.bbox.width, fig.bbox.height
    xs = [0] + [(right[j] + left[j + 1]) / 2 for j in range(nc - 1)] + [1]
    ys = [1] + [(bot[i] + top[i + 1]) / 2 for i in range(nr - 1)] + [0]
    cells, k = [], 0
    for i in range(nr):
        for j in range(nc):
            cells.append((chr(97 + k), xs[j] * W, xs[j + 1] * W, ys[i + 1] * H, ys[i] * H))
            k += 1
    return cells


def which_panel(cells, x, y):
    if cells:  # 伸出画布的文字归到最近的格子
        x = min(max(x, 0), cells[-1][2] - 1e-6)
        y = min(max(y, 0), cells[0][4] - 1e-6)
    for s, x0, x1, y0, y1 in cells:
        if x0 <= x < x1 and y0 <= y < y1:
            return s
    return "?"


def _hexes(c):
    out = []
    try:
        arr = matplotlib.colors.to_rgba_array(c)
    except (ValueError, TypeError):
        return out
    for rgba in arr:
        if rgba[3] == 0:
            continue
        h = to_hex(rgba[:3])
        if h not in ("#ffffff", "#000000"):
            out.append(h if rgba[3] >= 0.99 else f"{h}@{rgba[3]:.2f}")
    return out


def _rot_overlap(t1, t2, r):
    """两段同角度旋转文字是否重叠：把中心差投影到文字方向和法向上，和未旋转的宽高比较。"""
    import math
    th = math.radians(t1.get_rotation())
    u, v = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))
    sz = []
    for t in (t1, t2):
        rot = t.get_rotation()
        t.set_rotation(0)
        e = t.get_window_extent(r)
        t.set_rotation(rot)
        sz.append((e.width, e.height))
    c1 = t1.get_window_extent(r); c2 = t2.get_window_extent(r)
    dx, dy = (c2.x0 + c2.x1 - c1.x0 - c1.x1) / 2, (c2.y0 + c2.y1 - c1.y0 - c1.y1) / 2
    along, perp = abs(dx * u[0] + dy * u[1]), abs(dx * v[0] + dy * v[1])
    return along < (sz[0][0] + sz[1][0]) / 2 - 1 and perp < 0.85 * (sz[0][1] + sz[1][1]) / 2


def audit(fig, width, fmin):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)
    scale = min(1.0, width / tb.width)
    W, H = fig.bbox.width, fig.bbox.height
    tags = panel_cells(fig)
    # 刻度标签只算真正画出来的（落在坐标范围外的刻度 matplotlib 不画，但 Text 对象还在）
    all_tick, drawn_tick = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick.update((id(tk.label1), id(tk.label2)))
            if not (ax.axison and axis.get_visible()):
                continue
            for tk in axis._update_ticks():
                drawn_tick.update((id(tk.label1), id(tk.label2)))
    texts = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or (id(t) in all_tick and id(t) not in drawn_tick):
            continue
        b = t.get_window_extent(r)
        if b.width == 0:
            continue
        texts.append(dict(t=t, s=s.replace("\n", " / "), b=b, eff=t.get_fontsize() * scale,
                          nom=t.get_fontsize(), panel=which_panel(tags, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)))
    small = sorted([x for x in texts if x["eff"] < fmin - 0.05], key=lambda x: (x["panel"], x["eff"]))
    over = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            ti, tj = texts[i]["t"], texts[j]["t"]
            if ti.get_rotation() != 0 and ti.get_rotation() == tj.get_rotation():
                # 同角度斜排的字（如刻度）：在旋转后的坐标系里比，横平竖直的外框会误报
                if _rot_overlap(ti, tj, r):
                    over.append((texts[i], texts[j]))
                continue
            a, c = texts[i]["b"], texts[j]["b"]
            ix = min(a.x1, c.x1) - max(a.x0, c.x0)
            iy = min(a.y1, c.y1) - max(a.y0, c.y0)
            if ix > 1 and iy > 1 and ix * iy > 0.15 * min(a.width * a.height, c.width * c.height):
                over.append((texts[i], texts[j]))
    outside = [x for x in texts if x["b"].x0 < 0 or x["b"].x1 > W or x["b"].y0 < 0 or x["b"].y1 > H]
    cols = defaultdict(lambda: defaultdict(int))
    cmaps = set()
    for a in fig.findobj():
        if not a.get_visible():
            continue
        if isinstance(a, Text):
            if a.get_text().strip():
                for h in _hexes(a.get_color()):
                    cols[h]["text"] += 1
            continue
        b = getattr(a, "get_window_extent", None)
        try:
            bb = a.get_window_extent(r) if b else None
            p = which_panel(tags, (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2) if bb is not None and bb.width > 0 else "?"
        except Exception:
            p = "?"
        if isinstance(a, matplotlib.image.AxesImage):
            cmaps.add((p, a.get_cmap().name))
            continue
        if isinstance(a, matplotlib.collections.QuadMesh) or (
                isinstance(a, matplotlib.collections.Collection) and len(a.get_facecolor()) > 20):
            cmaps.add((p, a.get_cmap().name if a.get_array() is not None else "many-colors"))
            continue
        for getter in ("get_facecolor", "get_edgecolor", "get_color"):
            g = getattr(a, getter, None)
            if g is None or isinstance(a, (matplotlib.figure.Figure, matplotlib.axes.Axes)):
                continue
            try:
                for h in _hexes(g()):
                    cols[h][p] += 1
            except Exception:
                pass
    return dict(scale=scale, tight_w=tb.width, tight_h=tb.height, texts=texts, small=small, over=over,
                outside=outside, cols=cols, cmaps=cmaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("--width", type=float, default=S.FIG_W, help="版面宽（英寸），默认双栏 180 mm")
    ap.add_argument("--min", type=float, default=6.0, help="有效字号下限（pt）")
    ap.add_argument("--out", help="把三张表写成 <out>_{small,overlap,colors}.tsv")
    a = ap.parse_args()
    R = audit(run_plot(a.module), a.width, a.min)
    print(f"紧裁剪后 {R['tight_w']:.2f} × {R['tight_h']:.2f} in；放到 {a.width} in 宽时缩放 {R['scale']:.3f}")
    print(f"文字 {len(R['texts'])} 段；有效字号 < {a.min} pt：{len(R['small'])} 段")
    by = defaultdict(list)
    for x in R["texts"]:
        by[x["panel"]].append(x["eff"])
    for p_, v in sorted(by.items()):
        n5 = sum(e < 5 for e in v); n6 = sum(e < a.min for e in v)
        print(f"  {p_}: {len(v)} 段，最小 {min(v):.1f} pt，<5 pt {n5} 段，<{a.min} pt {n6} 段")
    rows_s = [(x["panel"], f"{x['eff']:.1f}", f"{x['nom']:.1f}", x["s"][:70]) for x in R["small"]]
    rows_o = [(p["panel"], q["panel"], p["s"][:40], q["s"][:40]) for p, q in R["over"]]
    rows_c = [(h, ",".join(f"{k}:{v}" for k, v in sorted(d.items()))) for h, d in sorted(R["cols"].items())]
    for title, rows in (("small (panel, eff pt, nominal pt, text)", rows_s),
                        ("overlap (panel, panel, text1, text2)", rows_o),
                        ("outside canvas", [(x["panel"], x["s"][:60]) for x in R["outside"]]),
                        ("colors (hex, where:count)", rows_c),
                        ("colormaps", sorted(R["cmaps"]))):
        print(f"\n== {title}: {len(rows)}")
        for row in rows:
            print("\t".join(map(str, row)))
    if a.out:
        for k, rows in (("small", rows_s), ("overlap", rows_o), ("colors", rows_c)):
            Path(f"{a.out}_{k}.tsv").write_text("\n".join("\t".join(map(str, r)) for r in rows) + "\n")


if __name__ == "__main__":
    main()
