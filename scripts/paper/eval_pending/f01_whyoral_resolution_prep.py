"""分辨率判定实验的特征（图 1）：同一批评测样本，不带任何模型，属 / 种 / 97% OTU / 99% OTU / zOTU 各做 CLR。env fm-mgm2。

CLR 和 probe.py 里 clr 特征的算法完全一样：log(读段数 + 0.5) 减去该样本在全部特征上的平均值，
再去掉出现样本比例低于阈值的特征。这里用稀疏矩阵算（zOTU 有 133 万个，不能展开），
并用属、种两张表核对和 probe.py 的结果一致。结果存成 bench/emb/res_<分辨率>_<阈值>.npy，用 probe.py 的 emb 特征去跑。
  p001：出现在 >=0.1% 的样本里（probe.py 现有规则；属、种已有 clr-*-base 结果，这里只写 97%、99% OTU）
  p01 ：出现在 >=1% 的样本里（五个分辨率都写；zOTU 在 0.1% 规则下特征太多，跑不动）
没有任何 OTU 的样本，CLR 自然是全零向量。

usage: python f01_whyoral_resolution_prep.py
"""
import os, sys, numpy as np, pandas as pd, scipy.sparse as sp, biom
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
from benchlib import load_runs, load_counts, FEAT, EMB

SRC = "/mnt/data/oralfm/native_silva"                 # bench_zotu_counts.tsv.gz
OTU = "/mnt/data/oralfm/mapref_otu"                   # otu97.biom、otu99.biom（f01_whyoral_maprefotu_prep.py 的输出）
runs = load_runs(); ri = pd.Series(np.arange(len(runs)), runs)


def table(level):
    """样本 × 特征 的读段数（稀疏），样本顺序和 bench 的 runs.txt 一致。"""
    if level in ("genus", "species"):
        z = np.load(f"{FEAT}/{level}_counts.npz")
        return sp.csr_matrix((z["data"].astype(np.float64), z["indices"], z["indptr"]), tuple(z["shape"]))
    if level in ("otu97", "otu99"):
        t = biom.load_table(f"{OTU}/{level}.biom")
        ids = list(t.ids("sample")); assert set(ids) == set(runs)
        return t.matrix_data.T.tocsr()[[ids.index(r) for r in runs] if ids != runs else slice(None)]
    d = pd.read_csv(f"{SRC}/bench_zotu_counts.tsv.gz", sep="\t", usecols=["run", "zotu", "count"])
    assert set(d.run.unique()) == set(runs)
    zc, zn = pd.factorize(d.zotu)
    return sp.csr_matrix((d["count"].values.astype(np.float64), (ri[d.run].values, zc)), (len(runs), len(zn)))


def clr(C, minprev):
    C = C.tocsr(); C.eliminate_zeros(); n, D = C.shape
    L = C.copy(); L.data = np.log(L.data + 0.5)
    mean = (np.asarray(L.sum(1)).ravel() + (D - np.diff(C.indptr)) * np.log(0.5)) / D     # 没出现的特征都是 log(0.5)
    keep = np.where(np.asarray((C > 0).sum(0)).ravel() / n >= minprev)[0]
    X = np.full((n, len(keep)), np.log(0.5)); Lk = L[:, keep].tocoo(); X[Lk.row, Lk.col] = Lk.data
    return X - mean[:, None]


for level in ("genus", "species", "otu97", "otu99", "zotu"):
    C = table(level)
    if level in ("genus", "species"):                 # 核对：和 probe.py 的 clr 特征逐个数相同
        D = load_counts(level); Ld = np.log(D + 0.5); Xd = (Ld - Ld.mean(1, keepdims=True))[:, (D > 0).mean(0) >= 0.001]
        X = clr(C, 0.001); assert X.shape == Xd.shape and np.abs(X - Xd).max() < 1e-9, level
        print(f"{level}: same as probe.py clr (max abs diff {np.abs(X - Xd).max():.1e}, {X.shape[1]} features)", flush=True)
        del D, Ld, Xd, X
    for tag, mp in (("p001", 0.001), ("p01", 0.01)):
        if tag == "p001" and level in ("genus", "species", "zotu"):
            continue
        X = clr(C, mp); np.save(f"{EMB}/res_{level}_{tag}.npy", X)
        print(f"res_{level}_{tag}: {C.shape[1]} features in table, {X.shape[1]} kept, empty runs {(np.diff(C.indptr) == 0).sum()}, {X.nbytes / 2**30:.2f} GB", flush=True)
