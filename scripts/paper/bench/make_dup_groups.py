"""Merge studies that share re-uploaded data into one split group.

Two runs from different studies count as a duplicate pair when their species profiles have
Hellinger cosine > COS (5 nearest neighbours) and their read depths differ by <= DEPTH_RATIO.
Studies sharing >= MIN_PAIRS such pairs are joined (union-find). Output: data/dup_groups.tsv
(study, group, n_studies_in_group); build_tasks.py uses `group` for the grouped folds.
"""
import glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

COS, DEPTH_RATIO, MIN_PAIRS = 0.99, 1.05, 3
B = os.path.expanduser("~/OralMicro-FM/data/preprocess/bench")
X = sp.load_npz(f"{B}/feat/species_counts.npz").tocsr().astype(np.float64)
runs = np.array(open(f"{B}/feat/runs.txt").read().split())
keep = np.asarray(X.sum(1)).ravel() > 0
X, runs = X[keep], runs[keep]
dep = np.asarray(X.sum(1)).ravel()
H = (sp.diags(1 / dep) @ X).sqrt()
d, idx = NearestNeighbors(n_neighbors=6, metric="cosine").fit(H).kneighbors(H)
T = pd.concat([pd.read_csv(f, sep="\t", dtype=str, usecols=["run", "study"])
               for f in glob.glob(f"{B}/tasks/*.tsv") if not f.endswith("summary.tsv")])
st = T.drop_duplicates("run").set_index("run").study.reindex(runs).values

pairs = set()
for c in range(1, 6):
    b = idx[:, c]; cs = 1 - d[:, c]
    ratio = np.maximum(dep, dep[b]) / np.minimum(dep, dep[b])
    for a in np.where((st != st[b]) & (cs > COS) & (ratio <= DEPTH_RATIO))[0]:
        pairs.add((min(a, b[a]), max(a, b[a])))
cnt = pd.Series([tuple(sorted((st[a], st[b]))) for a, b in pairs]).value_counts()
links = cnt[cnt >= MIN_PAIRS]

parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for (s1, s2) in links.index:
    parent[find(s1)] = find(s2)
studies = sorted(set(st))
root = {s: find(s) for s in studies}
members = pd.Series(root).groupby(lambda s: root[s]).apply(lambda z: sorted(z.index))
name = {r: "+".join(m) if len(m) > 1 else m[0] for r, m in members.items()}
out = pd.DataFrame({"study": studies, "group": [name[root[s]] for s in studies]})
out["n_studies_in_group"] = out.groupby("group").study.transform("size")
out.to_csv(f"{B}/dup_groups.tsv", sep="\t", index=False)
print(f"duplicate run pairs {len(pairs)}; study pairs with >= {MIN_PAIRS}: {len(links)}")
print(links.to_string())
print("\nmerged groups:")
for g, s in out[out.n_studies_in_group > 1].groupby("group").study:
    print(f"  {len(s)} studies: {', '.join(s)}")
