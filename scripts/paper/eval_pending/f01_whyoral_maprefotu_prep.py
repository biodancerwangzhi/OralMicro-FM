"""把评测样本的去噪序列（zOTU）归到 MicrobeAtlas 参考库（MAPref 3.0）的 OTU（图 1，MGM2 / Susagi 的论文原本输入）。env fm-mgm2。

MGM2 论文在 MicrobeAtlas 的 99% OTU 上训练，Susagi 用 97% OTU。这里用已有的 vsearch 比对结果
（全部 zOTU 对 MAPref 全长参考序列，相似度 >=97%，只留并列最高的命中；近似 MicrobeAtlas 自己的 MAPseq）：
  99% OTU：zOTU 的最高命中相似度 >=99% 才归入，取第一条最高命中所在的 99% OTU；
  97% OTU：最高命中相似度 >=97% 就归入，取第一条最高命中所在的 97% OTU。
没有命中的读段不进表（MicrobeAtlas 的 OTU 表也不含比对不上的读段）。

usage: python f01_whyoral_maprefotu_prep.py        写 otu97.biom、otu99.biom（OTU × 样本的读段数）、otu97_presence.tsv.gz（Susagi 用）；统计打印到屏幕
"""
import collections, numpy as np, pandas as pd, scipy.sparse as sp, biom

W = "/mnt/data/oralfm/mapref_otu"                     # 工作目录
SRC = "/mnt/data/oralfm/native_silva"                 # bench_zotu_counts.tsv.gz
MAP = "/mnt/data/oralfm/microbeatlas"                 # map/full_hits.tsv、mapref-3.0/

ref = {}                                              # 参考序列 → (97% OTU, 99% OTU)
for l in open(f"{MAP}/mapref-3.0/mapref-3.0.fna.otutax"):
    if l[0] == "#": continue
    s, o = l.rstrip("\n").split("\t")[:2]
    lv = dict(x.split("_")[0:1] + [x] for x in o.split(";"))
    ref[s] = (lv.get("97"), lv.get("99"))
print("reference sequences", len(ref), "with 97% OTU", sum(v[0] is not None for v in ref.values()), "with 99% OTU", sum(v[1] is not None for v in ref.values()), flush=True)

best, hits = {}, collections.defaultdict(list)        # zOTU → 最高相似度；zOTU → 并列最高的命中（按文件里的顺序）
for l in open(f"{MAP}/map/full_hits.tsv"):
    q, t, i = l.split("\t")[:3]; i = float(i)
    if i > best.get(q, 0): best[q] = i; hits[q] = [t]
    elif i == best[q]: hits[q].append(t)

d = pd.read_csv(f"{SRC}/bench_zotu_counts.tsv.gz", sep="\t", usecols=["run", "zotu", "count"])
tot = d.groupby("run")["count"].sum(); runs = sorted(tot.index)
zs = d.zotu.unique()
for lvl, k, cut in (("97", 0, 97.0), ("99", 1, 99.0)):
    m, amb = {}, 0
    for z in zs:
        if best.get(z, 0) < cut: continue
        o = [ref[t][k] for t in hits[z] if ref.get(t, (None, None))[k]]
        if not o: continue
        m[z] = o[0]; amb += len(set(o)) > 1
    e = d.assign(otu=d.zotu.map(m)).dropna(subset=["otu"])
    g = e.groupby(["run", "otu"], as_index=False)["count"].sum()
    kept = (g.groupby("run")["count"].sum() / tot).reindex(runs).fillna(0)
    n = g.groupby("run").size().reindex(runs).fillna(0)
    print(f"{lvl}% OTU: zOTUs assigned {len(m)} of {len(zs)} (tied best hits in different OTUs: {amb}); OTUs {g.otu.nunique()}; "
          f"reads kept per run mean {kept.mean():.4f} median {kept.median():.4f} p10 {kept.quantile(.1):.4f} min {kept.min():.4f}, pooled {g['count'].sum() / tot.sum():.4f}; "
          f"OTUs per run median {n.median():.0f} max {n.max():.0f}; runs with 0 OTUs {(n == 0).sum()}, runs with >768 OTUs {(n > 768).sum()}", flush=True)
    otus = sorted(g.otu.unique())
    oi = pd.Series(np.arange(len(otus)), otus); ri = pd.Series(np.arange(len(runs)), runs)
    M = sp.csr_matrix((g["count"].values.astype(np.float64), (oi[g.otu].values, ri[g.run].values)), (len(otus), len(runs)))
    with biom.util.biom_open(f"{W}/otu{lvl}.biom", "w") as f:
        biom.Table(M, otus, runs).to_hdf5(f, "f01_whyoral_maprefotu_prep.py")
    if lvl == "97":
        g[["run", "otu"]].to_csv(f"{W}/otu97_presence.tsv.gz", sep="\t", index=False)
