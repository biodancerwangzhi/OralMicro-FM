"""A4-6: rarefy every run to 1000 reads (same draw shared by all models). Genus table is
rarefied, species table rarefied independently (both from the same seed)."""
import os, numpy as np, scipy.sparse as sp
from benchlib import FEAT

rng = np.random.default_rng(20261029)
for kind in ("genus", "species"):
    if not os.path.exists(f"{FEAT}/{kind}_counts.npz"):  # MGnify benchmark: genus only
        continue
    m = sp.load_npz(f"{FEAT}/{kind}_counts.npz").tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        s, e = m.indptr[i], m.indptr[i + 1]
        c = m.data[s:e].astype(np.int64)
        n = min(1000, int(c.sum()))
        d = rng.multivariate_hypergeometric(c, n)
        k = d > 0
        rows.append(np.full(k.sum(), i)); cols.append(m.indices[s:e][k]); vals.append(d[k])
    r = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape)
    sp.save_npz(f"{FEAT}/{kind}_counts_r1k.npz", r)
    print(kind, "nnz base", m.nnz, "r1k", r.nnz)
