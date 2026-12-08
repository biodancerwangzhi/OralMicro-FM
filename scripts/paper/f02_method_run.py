"""图 2 方法示意 a–d 里出现的全部数字。只读 f02_method_grid.json 定的口径，写一个结果 json，画图脚本只读它。

usage (LAN, env fm-bench):
  python scripts/paper/f02_method_run.py           # 写 runs_paper/f02/f02_method_results.json
  python scripts/paper/f02_method_run.py --draft   # hybrid 网格搜索选出模型之前：c 先读 species 版选定格，只用于排版，
                                                   # 结果标 draft，画图脚本只写 f02_method_draft.*
11-22 起模型读最终输入（hybrid + sp-first + mask-sp）的网格搜索选中格 runs_paper/gs_spf/selected.json。
然后把结果 json 拷到本机同一路径，跑 python3 scripts/paper/f02_method_plot.py。
"""
import hashlib, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _d in ("lib", "bench", "../model"):
    sys.path.insert(0, str(HERE / _d))
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402
from benchlib import DISEASE  # noqa: E402

GRID = HERE / "f02_method_grid.json"
G = json.load(open(GRID))
OUT = ROOT / G["out"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def names(p):
    return [l.rstrip("\n") for l in open(p) if l.strip()]


def load_corpus(d):
    v = pd.read_csv(d / "vocab.tsv", sep="\t", keep_default_na=False)
    r = pd.read_csv(d / "runs.tsv", sep="\t", keep_default_na=False)
    z = np.load(d / "tokens.npz")
    return v, r, z["offsets"], z["tok"], z["cnt"]


# ── a ────────────────────────────────────────────────────────────────────────
def panel_a(g):
    C = ROOT / g["corpus"]
    b = json.load(open(C / "build.json"))
    r = pd.read_csv(C / "runs.tsv", sep="\t", keep_default_na=False, usecols=["run", "study", "split", "qc"])
    q = r[r.qc == 1]
    split = {s: dict(runs=int((q.split == s).sum()), studies=int(q.study[q.split == s].nunique()))
             for s in ("train", "val", "heldout")}
    bench = set(names(ROOT / g["bench_runs"]))
    ho = set(q.run[q.split == "heldout"])
    if not bench <= ho:
        raise SystemExit(f"{len(bench - ho)} benchmark runs are not held-out qc runs")
    return dict(ena_done=g["ena_done"], tables=int(b["n_runs"]), qc_pass=int(len(q)),
                studies_tables=int(r.study.nunique()), studies_qc=int(q.study.nunique()),
                split=split, bench=len(bench), bench_studies=int(q.study[q.run.isin(bench)].nunique()),
                external=g["external"], reference=g["reference"], build_qc_pass=int(b["qc_pass"]))


# ── b ────────────────────────────────────────────────────────────────────────
def panel_b(g, max_len):
    C = ROOT / g["corpus"]
    v, r, off, tok, cnt = load_corpus(C)
    is_sp = (v.kind == "species").to_numpy()
    is_tax = is_sp | (v.kind == "genus").to_numpy()
    seg = np.repeat(np.arange(len(off) - 1), np.diff(off))
    sp_reads = np.bincount(seg, weights=cnt * is_sp[tok], minlength=len(off) - 1)
    tx_reads = np.bincount(seg, weights=cnt * is_tax[tok], minlength=len(off) - 1)
    n_sp = np.bincount(seg, weights=is_sp[tok], minlength=len(off) - 1).astype(int)
    n_tx = np.bincount(seg, weights=is_tax[tok], minlength=len(off) - 1).astype(int)   # hybrid：种 + 属级 token
    share = sp_reads / np.maximum(tx_reads, 1)

    m = ((r.split == "train") & (r.qc == 1)).to_numpy()
    rows = r.row.to_numpy()[m]
    med_share, med_n = float(np.median(share[rows])), float(np.median(n_tx[rows]))
    room = max_len - g["prefix_len"]

    f = g["example_filter"]
    e = r[np.logical_and.reduce([(r[k] == val).to_numpy() for k, val in f.items()])]
    er = e.row.to_numpy()
    score = np.abs(n_tx[er] / med_n - 1) + np.abs(share[er] - med_share)
    ex = e.iloc[int(np.lexsort((er, score))[0])]
    i = int(ex.row)
    t, c = tok[off[i]:off[i + 1]], cnt[off[i]:off[i + 1]]
    o = np.lexsort((t, -c, ~is_sp[t]))            # 和 Encoder.encode 的 sp_first 一致：种在前，再属级，各按读数
    t, c = t[o], c[o]
    tot = c.sum()
    name, kind, gid = v.name.to_numpy(), v.kind.to_numpy(), v.genus_id.to_numpy()

    def item(k):
        return dict(name=name[t[k]].replace(" (unresolved)", ""), kind=kind[t[k]],
                    genus=name[gid[t[k]]].replace(" (unresolved)", ""), reads=int(c[k]), share=float(c[k] / tot))
    tx_idx = [k for k in range(len(t)) if kind[t[k]] in ("species", "genus")]     # 排好的 taxon token，位置 = rank
    sp_idx = [k for k in tx_idx if kind[t[k]] == "species"]
    un_idx = [k for k in tx_idx if kind[t[k]] == "genus"]
    rank = {k: j + 1 for j, k in enumerate(tx_idx)}
    show = sp_idx[:g["n_show"]["species"]] + un_idx[:g["n_show"]["genus"]]
    depth = DEPTH_NAMES[int(np.searchsorted(DEPTH_EDGES, ex.depth, side="right"))]

    # hybrid 下的属向量：种指向它的属 token，属级 token 指向自己，所以就是全部属级 token
    n_genus_vec = int(len(set(gid[is_tax])))
    return dict(stats_runs=int(m.sum()), species_share_median=med_share,
                species_share_q=[float(x) for x in np.quantile(share[rows], [0.25, 0.75])],
                n_taxa_median=med_n, n_taxa_max=int(n_tx[rows].max()),
                n_species_median=float(np.median(n_sp[rows])), n_genus_tok_median=float(np.median((n_tx - n_sp)[rows])),
                truncated_frac=float((n_tx[rows] > room).mean()), truncated_n=int((n_tx[rows] > room).sum()),
                room=room,
                example=dict(run=ex.run, study=ex.study, region=ex.region, platform=ex.platform, mode=ex["mode"],
                             depth=int(ex.depth), depth_tok=depth, n_taxa=int(n_tx[i]), n_species=int(n_sp[i]),
                             n_unresolved=len(un_idx), species_share=float(share[i]),
                             tokens=[dict(rank=rank[k], **item(k)) for k in show],
                             unresolved_share=float(c[un_idx].sum() / tot)),
                vocab={k: int((v.kind == k).sum()) for k in ("species", "genus", "tech", "special")},
                vocab_total=int(len(v)), n_genus_vec=n_genus_vec)


# ── c ────────────────────────────────────────────────────────────────────────
def panel_c(g, draft):
    sel = json.load(open(ROOT / g["draft_selected" if draft else "selected"]))
    run = Path(sel["run"])
    run = run if run.is_absolute() else ROOT / run
    a = json.load(open(run / "args.json"))
    done = json.load(open(run / "done.json"))
    log = open(run / "train.log").read()
    m1 = re.search(r"([\d.]+)M params, vocab (\d+), train ([\d,]+) runs \((\d+) studies\), val ([\d,]+)", log)
    m2 = re.search(r"contrastive: ([\d,]+) pairs, ([\d,]+) train runs with a partner", log)
    m3 = re.search(r"([\d,]+) steps \((\d+)/epoch\), warmup (\d+)", log)
    if not (m1 and m2 and m3):
        raise SystemExit("train.log format not recognised")
    pk = pd.read_csv(Path(a["pairs"]), sep="\t").kind.value_counts().to_dict()
    keys = ["d", "layers", "heads", "ff", "drop", "max_len", "tax", "enc", "no_hier", "obj", "mask_p",
            "mask_weight", "con_w", "con_n", "con_tau", "con_partner", "con_thin", "con_tech_drop", "con_bias",
            "con_study", "con_fold", "sp_first", "mask_sp", "g_attn", "tech_drop", "alpha", "batch", "lr", "wd", "warmup", "stop_step", "seed"]
    return dict(name=sel["name"], run=str(run.relative_to(ROOT)), args={k: a[k] for k in keys},
                params_M=float(m1.group(1)), vocab=int(m1.group(2)), train_runs=int(m1.group(3).replace(",", "")),
                train_studies=int(m1.group(4)), val_runs=int(m1.group(5).replace(",", "")),
                pairs=int(m2.group(1).replace(",", "")), runs_with_partner=int(m2.group(2).replace(",", "")),
                pair_kinds={k: int(x) for k, x in pk.items()},
                sched_steps=int(m3.group(1).replace(",", "")), steps_per_epoch=int(m3.group(2)),
                warmup_steps=int(m3.group(3)), steps=int(done["step"]), minutes=float(done["minutes"]),
                proj=[a["d"], a["d"], 128], objective_text=g["objective_text"])


# ── d ────────────────────────────────────────────────────────────────────────
def panel_d(g):
    s = pd.read_csv(ROOT / g["summary"], sep="\t")
    s = s[s.included.astype(str) == "True"]
    tasks = []
    for _, x in s.iterrows():
        kind = "regression" if x.task == "age" else ("binary" if (x.task in DISEASE or x.task == "sex") else "multi-class")
        ncls = len(str(x.classes).split(";")) if kind == "multi-class" else None
        tasks.append(dict(task=x.task, n=int(x.n), studies=int(x.studies), kind=kind, n_classes=ncls,
                          disease=x.task in DISEASE, loso=x.task in DISEASE))
    return dict(tasks=tasks, general_route=g["general_route"], oral_route=g["oral_route"], shared=g["shared"],
                splits=g["splits"])


if __name__ == "__main__":
    t0 = time.time()
    draft = "--draft" in sys.argv
    R = dict(figure=G["figure"], grid_md5=md5(GRID), written=time.strftime("%Y-%m-%d %H:%M"), draft=draft)
    R["c"] = panel_c(G["c"], draft)
    if not draft:
        bad = {k: R["c"]["args"][k] for k, v in G["c"]["require"].items() if R["c"]["args"][k] != v}
        if bad:
            raise SystemExit(f"selected model has {bad}, the figure describes {G['c']['require']}")
    R["a"] = panel_a(G["a"])
    R["b"] = panel_b(G["b"], R["c"]["args"]["max_len"])
    R["d"] = panel_d(G["d"])
    C = G["a"]["corpus"]
    R["inputs"] = {f: md5(ROOT / f) for f in [f"{C}/build.json", f"{C}/runs.tsv", f"{C}/vocab.tsv", f"{C}/tokens.npz",
                                              G["a"]["bench_runs"], G["d"]["summary"],
                                              G["c"]["draft_selected" if draft else "selected"]]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT, "w"), indent=1)
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")
