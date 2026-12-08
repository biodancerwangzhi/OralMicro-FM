"""11-18：把 hiv 新增的 run 追加到 data/preprocess/bench/feat 的末尾（原有行、列都不动，嵌入文件的行号不变）。
r1k：rarefy.py 是按行顺序共用一个随机数流，重跑会改变原有种级行，所以新行单独用种子 20261118 抽。"""
import os, numpy as np, pandas as pd, scipy.sparse as sp
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402
B = os.path.expanduser("~/OralMicro-FM/bench"); BD = bench_data(B); F = f"{BD}/feat"; T = "/home/biodancer/OralMicro-FM/data/preprocess/tables_16s"
old = [l.strip() for l in open(f"{F}/runs.txt") if l.strip()]
new = [l.strip() for l in open("/tmp/new63.txt") if l.strip()]
assert not set(new) & set(old)
nid = {r: i for i, r in enumerate(new)}
rng = np.random.default_rng(20261118)
for kind, extra in (("genus", None), ("species", "hmt")):
    names = [l.rstrip("\n") for l in open(f"{F}/{kind}_names.txt") if l.strip()]
    fidx = {f: i for i, f in enumerate(names)}
    parts = []
    for ch in pd.read_csv(f"{T}/{kind}_counts.tsv.gz", sep="\t", usecols=["run", kind, "count"], dtype=str,
                          chunksize=5_000_000, keep_default_na=False):
        parts.append(ch[ch.run.isin(nid)])
    df = pd.concat(parts); df["count"] = df["count"].astype(np.int64)
    df = df.groupby(["run", kind], as_index=False)["count"].sum()
    miss = df[~df[kind].isin(fidx)]
    print(kind, "runs found", df.run.nunique(), "/", len(new), "| reads on taxa not in names",
          int(miss["count"].sum()), "of", int(df["count"].sum()), sorted(miss[kind].unique())[:10])
    df = df[df[kind].isin(fidx)]
    add = sp.csr_matrix((df["count"].values, (df.run.map(nid).values, df[kind].map(fidx).values)),
                        shape=(len(new), len(names)))
    m = sp.load_npz(f"{F}/{kind}_counts.npz").tocsr()
    assert m.shape == (len(old), len(names))
    sp.save_npz(f"{F}/{kind}_counts.npz", sp.vstack([m, add]).tocsr())
    rows, cols, vals = [], [], []
    for i in range(add.shape[0]):
        s, e = add.indptr[i], add.indptr[i + 1]
        c = add.data[s:e].astype(np.int64); d = rng.multivariate_hypergeometric(c, min(1000, int(c.sum())))
        k = d > 0; rows.append(np.full(k.sum(), i)); cols.append(add.indices[s:e][k]); vals.append(d[k])
    ra = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=add.shape)
    r = sp.load_npz(f"{F}/{kind}_counts_r1k.npz").tocsr(); assert r.shape[0] == len(old)
    sp.save_npz(f"{F}/{kind}_counts_r1k.npz", sp.vstack([r, ra]).tocsr())
    print(kind, "new shape", m.shape[0] + add.shape[0], "empty new runs", int((add.sum(1) == 0).sum()))
open(f"{F}/runs.txt", "w").write("\n".join(old + new) + "\n")
print("runs.txt", len(old + new))
