"""Check: package embeddings == the paper's bench/emb/fm_spf_sel_mean.npy (made by scripts/model/c03_embed.py).

Path 1 (exact): package Encoder on the corpus 16S_subj_v1 rows of the bench runs.
Path 2 (user API): tables_16s long table + corpus runs.tsv metadata -> ofm.embed().
usage: python check_paper_emb.py PROJECT_ROOT [n_runs] [device]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import oralmicro_fm as ofm
from oralmicro_fm.data import Corpus

root = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
dev = sys.argv[3] if len(sys.argv) > 3 else "auto"
ref = np.load(root / "bench/emb/fm_spf_sel_mean.npy", mmap_mode="r")
runs = [l.strip() for l in open(root / "data/preprocess/bench/feat/runs.txt") if l.strip()]
pick = np.random.default_rng(0).choice(len(runs), n, replace=False)
fm = ofm.load_pretrained(device=dev)
print("device", fm.device, "dim", fm.dim)


def cmp(name, E, R):
    cos = (E * R).sum(1) / np.maximum(np.linalg.norm(E, axis=1) * np.linalg.norm(R, axis=1), 1e-12)
    print(f"{name}: max |diff| {np.abs(E - R).max():.2e}, cosine min {cos.min():.6f} median {np.median(cos):.6f}")


C = Corpus(root / "data/preprocess/corpus/16S_subj_v1")
t = time.time()
E1 = ofm.embed_corpus(fm, C, rows=[C.row_of[runs[i]] for i in pick])
print(f"path 1: {n} runs in {time.time() - t:.1f}s")
cmp("path 1 corpus rows", E1, ref[pick])

want = set(runs[i] for i in pick)
it = pd.read_csv(root / "data/preprocess/tables_16s/species_counts.tsv.gz", sep="\t", keep_default_na=False,
                 chunksize=2_000_000)
tab = pd.concat(c[c.run.isin(want)] for c in it)
E2, rep = ofm.embed(tab, C.runs[["run", "region", "platform", "mode"]], model=fm, return_report=True)
print("path 2 report", rep)
cmp("path 2 long table", E2.loc[[runs[i] for i in pick]].to_numpy(), ref[pick])
