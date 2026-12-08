"""Build the FM+clr side-branch feature for the MGnify bench (CPU only, seconds).
MGnify has genus counts only, so clr is at genus level (documented caveat vs species clr on our bench).
Writes mgnify/emb/clr_genus_full.npy and mgnify/emb/cat_rsd_clrgenus.npy, row-aligned to mgnify/data/feat/runs.txt.
usage: python make_mgnify_clr.py
"""
import numpy as np, scipy.sparse as sp, os
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402
B = os.path.expanduser("~/OralMicro-FM/bench/mgnify")
BD = bench_data(B)
z = np.load(f"{BD}/feat/genus_counts.npz")
shape = tuple(z["shape"])
C = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape).toarray().astype(np.float64)
keep = (C > 0).mean(0) >= 0.001
L = np.log(C + 0.5)
clr = (L - L.mean(1, keepdims=True))[:, keep]
np.save(f"{B}/emb/clr_genus_full.npy", clr.astype(np.float32))
fm = np.load(f"{B}/emb/fm_comb_rsd_mean.npy")
assert fm.shape[0] == clr.shape[0]
np.save(f"{B}/emb/cat_rsd_clrgenus.npy", np.hstack([fm, clr]).astype(np.float32))
print("genus", shape, "kept", int(keep.sum()), "cat", fm.shape[1] + int(keep.sum()))
