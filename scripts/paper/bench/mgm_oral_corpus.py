"""Genus-level oral corpus for MGM pretraining (three-group experiment). env mgmenv / fm-mgm.

Reads data/preprocess/corpus/16S_subj_v1, keeps split == train and qc == 1 only (no val, no held-out, so no bench run
can enter MGM pretraining), sums species and unresolved-genus tokens per genus, and writes a MicroCorpus pickle
in the format `mgm pretrain -i` expects. Genus naming follows embed_mgm.py variant `syn`.

usage: python mgm_oral_corpus.py <corpus dir> <out.pkl>
"""
import sys, pickle, json, numpy as np, pandas as pd
from mgm.CLI.CLI_utils import find_pkg_resource
from mgm.src.utils import CustomUnpickler
from mgm.src.MicroCorpus import MicroCorpus
from benchlib import GENUS_OLD

src, out = sys.argv[1], sys.argv[2]
runs = pd.read_csv(f"{src}/runs.tsv", sep="\t")
voc = pd.read_csv(f"{src}/vocab.tsv", sep="\t", keep_default_na=False)
z = np.load(f"{src}/tokens.npz")
off, tok, cnt = z["offsets"], z["tok"], z["cnt"]

# token id -> genus column; tech / special tokens have genus_id -1
gname = voc.set_index("id").token.str.split("|").str[0]
gid = voc.genus_id.values.astype(int)
genera = sorted(set(gid[gid >= 0]))
col = {g: i for i, g in enumerate(genera)}
t2c = np.array([col.get(g, -1) for g in gid])

keep = runs[(runs.split == "train") & (runs.qc == 1)]
assert not keep.split.isin(["val", "heldout"]).any()
X = np.zeros((len(keep), len(genera)), np.float32)
for k, r in enumerate(keep.row.values):
    t, c = tok[off[r]:off[r + 1]], cnt[off[r]:off[r + 1]]
    m = t2c[t] >= 0
    np.add.at(X[k], t2c[t[m]], c[m])

names = pd.Series([gname[g] for g in genera])
vt = pd.Series(["g__" + GENUS_OLD.get(g, g).replace(" ", "_") for g in names])
phy = pd.read_csv(find_pkg_resource("resources/phylogeny.csv"), index_col=0)
ok = vt.str.fullmatch(r"g__[A-Za-z0-9_]+").values           # placeholders like "X [G1]" fail MGM's own regex
invocab = ok & vt.isin(phy.index).values
tot = X.sum(1)
abu = pd.DataFrame(X[:, invocab], index=keep.run.values, columns=vt[invocab].values)
abu = abu.T.groupby(level=0).sum().T
with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
    tokenizer = CustomUnpickler(f).load()
# MicroCorpus expands every table to all 9,665 MGM genera in float64 (122k runs -> >30 GB with copies), so build
# it in chunks. Preprocessing is per run (relative abundance, z-score with fixed phylogeny mean/std): same tokens.
import torch
parts, index = [], []
for s in range(0, len(abu), 4000):
    c = MicroCorpus(tokenizer=tokenizer, abu=abu.iloc[s:s + 4000].copy(), max_len=512, preprocess=True)
    parts.append(c.tokens); index += list(c.data.index)
    print("chunk", s, len(index), flush=True)
corpus = c
corpus.tokens = torch.cat(parts)
corpus.data = pd.DataFrame(index=index)                     # run ids only; the dense table is not needed again
pickle.dump(corpus, open(out, "wb"))
info = dict(src=src, n_runs_train_qc=int(len(keep)), n_runs_in_corpus=int(len(corpus.data)),
            n_studies=int(keep.study.nunique()), genera_total=int(len(genera)), genera_in_mgm_vocab=int(invocab.sum()),
            mgm_tokens_used=int(abu.shape[1]), frac_reads_in_vocab=float((X[:, invocab].sum(1) / tot).mean()),
            missing_genera=sorted(names[ok & ~invocab]))
json.dump(info, open(out.replace(".pkl", ".json"), "w"), indent=1)
print(json.dumps(info, indent=1))
