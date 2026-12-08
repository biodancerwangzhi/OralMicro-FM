"""MGM2 的序列输入（图 1，通用模型原生输入）：每个评测样本用自己的去噪序列（zOTU）。env fm-mgm2。

MGM2 每个样本只取丰度最高的 768 个特征，所以只给"会进入某个样本前 768 名"的序列算 NTv3 嵌入
（并列第 768 名的全部保留，前 768 名由 MGM2 官方代码自己取）。丰度表保留全部序列，相对丰度的分母不变。

usage: python f01_whyoral_mgm2seq_prep.py table            写 table.biom、need.fa，并把 need.fa 分成 N 份
       python f01_whyoral_mgm2seq_prep.py merge            把 N 份 NTv3 嵌入合成 zotu_ntv3.h5
       python f01_whyoral_mgm2seq_prep.py collect [目录 标记 缺样本数]   MGM2 输出的 h5 → bench/emb/mgm2_<size>_<标记>_<cls|mean_pool>.npy（默认标记 seq）
"""
import sys, os, glob, numpy as np

W = "/mnt/data/oralfm/mgm2_seq"                       # 工作目录
SRC = "/mnt/data/oralfm/native_silva"                 # bench_zotu_counts.tsv.gz、bench_zotus.fa（f01_whyoral_native_extract.py 的输出）
TOPK, NCHUNK = 768, 4

if sys.argv[1] == "table":
    import pandas as pd, scipy.sparse as sp, biom
    d = pd.read_csv(f"{SRC}/bench_zotu_counts.tsv.gz", sep="\t", usecols=["run", "zotu", "count"])
    runs = sorted(d.run.unique()); zotus = sorted(d.zotu.unique())
    ri = pd.Series(np.arange(len(runs)), runs); zi = pd.Series(np.arange(len(zotus)), zotus)
    M = sp.csr_matrix((d["count"].values.astype(np.float64), (zi[d.zotu].values, ri[d.run].values)), (len(zotus), len(runs)))
    t = biom.Table(M, zotus, runs)
    with biom.util.biom_open(f"{W}/table.biom", "w") as f:
        t.to_hdf5(f, "f01_whyoral_mgm2seq_prep.py")
    d["rk"] = d.groupby("run")["count"].rank(method="min", ascending=False)      # 并列的都算进来
    need = set(d.zotu[d.rk <= TOPK])
    kept = d[d.rk <= TOPK].groupby("run")["count"].sum() / d.groupby("run")["count"].sum()
    print(f"runs {len(runs)} zotus {len(zotus)} nonzero {len(d)}; need NTv3 for {len(need)}; "
          f"reads in top {TOPK}: mean {kept.mean():.4f} min {kept.min():.4f}", flush=True)
    rec, name = [], None
    for l in open(f"{SRC}/bench_zotus.fa"):
        if l[0] == ">":
            name = l[1:].strip()
        elif name in need:
            rec.append((name, l.strip().upper()))
    assert len(rec) == len(need), (len(rec), len(need))
    rec.sort(key=lambda r: len(r[1]))                 # 按长度排序再轮流分份，每份的计算量差不多
    for k in range(NCHUNK):
        open(f"{W}/need_{k}.fa", "w").write("".join(f">{n}\n{s}\n" for n, s in rec[k::NCHUNK]))
    print("non-ACGT sequences:", sum(not set(s) <= set("ACGT") for _, s in rec), "length median", len(rec[len(rec) // 2][1]))

elif sys.argv[1] == "merge":
    import h5py
    E, I = [], []
    for k in range(NCHUNK):
        with h5py.File(f"{W}/ntv3_{k}.h5") as f:
            E.append(f["embeddings"][:]); I.append(f["otu_ids"][:])
    E, I = np.concatenate(E), np.concatenate(I)
    n = sum(1 for k in range(NCHUNK) for l in open(f"{W}/need_{k}.fa") if l[0] == ">")
    assert len(I) == n == len(set(I.tolist())) and np.isfinite(E).all(), (len(I), n)
    with h5py.File(f"{W}/zotu_ntv3.h5", "w") as f:
        f.create_dataset("embeddings", data=E); f.create_dataset("otu_ids", data=I)
    print("merged", E.shape)

elif sys.argv[1] == "collect":
    import h5py
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
    from benchlib import load_runs, save_emb
    runs = load_runs()
    # 可选参数：工作目录、名字里的标记、允许缺多少个样本（缺的样本 = 没有任何 OTU，MGM2 官方代码会跳过，这里给全零向量）
    W2, tag, nzero = (sys.argv[2], sys.argv[3], int(sys.argv[4])) if len(sys.argv) > 2 else (W, "seq", 0)
    for p in sorted(glob.glob(f"{W2}/out_*.h5")):
        with h5py.File(p) as h:
            ids = [x.decode() if isinstance(x, bytes) else x for x in h["sample_ids"][:]]
            E = h["embeddings"][:]
        pos = {r: i for i, r in enumerate(ids)}
        miss = [r for r in runs if r not in pos]
        assert len(miss) == nzero, (p, len(miss))
        X = np.zeros((len(runs), E.shape[1]), np.float32)
        have = np.array([r in pos for r in runs])
        X[have] = E[[pos[r] for r in runs if r in pos]]
        size, strat = os.path.basename(p)[4:-3].split("-")
        save_emb(f"mgm2_{size}_{tag}_{strat}", X)
        print(p, E.shape, "zero-filled", len(miss))
