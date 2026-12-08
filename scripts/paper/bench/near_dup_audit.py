"""Near-duplicate audit of bench runs (Hellinger cosine of species profiles).

For each run whose nearest other run has cosine > THR, report what the pair shares
(study, sample accession, subject, identical counts, depth) and, per task, whether the pair
sits in different grp folds (possible leakage) or carries different labels (label conflict).
"""
import glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

B = os.path.expanduser("~/OralMicro-FM/data/preprocess/bench")
X = sp.load_npz(f"{B}/feat/species_counts.npz").tocsr().astype(np.float64)
runs = np.array(open(f"{B}/feat/runs.txt").read().split())
keep = np.asarray(X.sum(1)).ravel() > 0
X, runs = X[keep], runs[keep]
dep = np.asarray(X.sum(1)).ravel()
H = (sp.diags(1 / dep) @ X).sqrt()                       # Hellinger: rows have unit L2 norm
nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(H)
d, idx = nn.kneighbors(H)
cos, j = 1 - d[:, 1], idx[:, 1]

tasks = {os.path.basename(f)[:-4]: pd.read_csv(f, sep="\t", dtype=str) for f in sorted(glob.glob(f"{B}/tasks/*.tsv"))}
info = pd.concat(tasks.values())[["run", "study", "sample", "subject"]].drop_duplicates("run").set_index("run")
info = info.reindex(runs)

for thr in (0.999, 0.99):
    a = np.where(cos > thr)[0]; b = j[a]
    P = pd.DataFrame({"a": runs[a], "b": runs[b], "cos": cos[a],
                      "same_study": info.study.values[a] == info.study.values[b],
                      "same_sample": info["sample"].values[a] == info["sample"].values[b],
                      "same_subject": info.subject.values[a] == info.subject.values[b],
                      "same_depth": dep[a] == dep[b],
                      "identical": [(X[x] != X[y]).nnz == 0 for x, y in zip(a, b)]})
    print(f"\n## nearest-neighbour cosine > {thr}: {len(P)} runs")
    print(P[["same_study", "same_sample", "same_subject", "same_depth", "identical"]].mean().round(3).to_string())
    x = P[~P.same_study]
    print(f"cross-study: {len(x)} runs; identical counts {x.identical.sum()}, same sample accession {x.same_sample.sum()}")
    if len(x):
        sp_ = pd.Series([" ~ ".join(sorted(t)) for t in zip(info.study.values[a][~P.same_study], info.study.values[b][~P.same_study])])
        print("top cross-study pairs:\n" + sp_.value_counts().head(8).to_string())
    print("per task (pairs with both runs in the task):")
    for t, T in tasks.items():
        if "run" not in T: continue
        T = T.set_index("run"); m = P.a.isin(T.index) & P.b.isin(T.index)
        if not m.any(): continue
        q = P[m]; fa, fb = T.loc[q.a, "fold_grp"].values, T.loc[q.b, "fold_grp"].values
        ya, yb = T.loc[q.a, "y"].values, T.loc[q.b, "y"].values
        print(f"  {t:7s} pairs {m.sum():5d}  diff grp fold {np.sum(fa != fb):4d}  diff label {np.sum(ya != yb):4d}"
              f"  diff fold & cross-study {np.sum((fa != fb) & ~q.same_study.values):4d}")
