"""Susagi 的样本向量（图 1，通用模型原生输入）：每个评测样本的 MicrobeAtlas 97% OTU 名单（只看有无，不看丰度）。env fm-mgm2。

全部用 Susagi 官方代码（models/external/Susagi/code，来自 GitHub the-puzzler/Microbiome-Modelling 的 model.py 和 scripts/utils.py）：
  编号翻译：load_otu_rename_map + build_otu_key_resolver（我们的 97_* 是新编号，ProkBERT 向量文件用旧编号 B97_* / A97_*）
  样本向量：build_sample_embeddings（OTU 的 ProkBERT 向量 → 模型 → 隐藏层在 OTU 上取平均），不带文本的权重
输入 otu97_presence.tsv.gz 来自 f01_whyoral_maprefotu_prep.py。
没有任何 OTU、或者 OTU 全都找不到向量的样本，官方代码会跳过，这里给全零向量。

usage: python f01_whyoral_susagi_run.py <large|small>      → bench/emb/susagi_<large|small>_mean.npy
"""
import os, sys, numpy as np, pandas as pd
size = sys.argv[1]
S = os.path.expanduser("~/OralMicro-FM/models/external/Susagi")
sys.path.insert(0, f"{S}/code/scripts"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import utils as U
from benchlib import load_runs, save_emb

CKPT = {"large": "checkpoint_epoch_0_final_newblack_2epoch_notextabl.pt", "small": "checkpoint_epoch_0_final_small_newblack_2epoch_notextabl.pt"}[size]
U.D_MODEL, U.NUM_LAYERS, U.DIM_FF = {"large": (100, 5, 400), "small": (20, 3, 80)}[size]      # 官方 utils.py 里两个大小的设置
PB = f"{S}/data/model/prokbert_embeddings.h5"

runs = load_runs()
d = pd.read_csv("/mnt/data/oralfm/mapref_otu/otu97_presence.tsv.gz", sep="\t")
micro = {r: sorted(g) for r, g in d.groupby("run")["otu"]}
print("runs with OTUs", len(micro), "of", len(runs), "; distinct OTUs", d.otu.nunique(), flush=True)

rmap = U.load_otu_rename_map(f"{S}/data/microbeatlas/otus.rename.map1")
res = U.build_otu_key_resolver(micro, rmap, prokbert_path=PB, prefer="B")
ok = d.otu.isin(res)
per = ok.groupby(d.run).mean()
print(f"OTU-sample pairs with a ProkBERT vector: {ok.mean():.4f}; per run mean {per.mean():.4f} median {per.median():.4f} p10 {per.quantile(.1):.4f}", flush=True)

model, dev = U.load_microbiome_model(f"{S}/data/model/{CKPT}")
emb, nmiss = U.build_sample_embeddings(micro, model, dev, prokbert_path=PB, rename_map=rmap, resolver=res)
X = np.zeros((len(runs), U.D_MODEL), np.float32)
for i, r in enumerate(runs):
    if r in emb:
        X[i] = emb[r].numpy()
print("zero-filled runs", sum(r not in emb for r in runs), "; missing OTU vectors", nmiss, flush=True)
assert np.isfinite(X).all()
save_emb(f"susagi_{size}_mean", X)
