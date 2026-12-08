"""How is variation in the bench species table split between study, technique and labels?

Uses the 37k OralMicro-Bench runs (species counts). Prints:
  1. sparsity and dominance per run
  2. share of variance (R^2 in CLR space, = Aitchison PERMANOVA R^2) explained by study, region, platform, ...
  3. kNN purity: share of the 10 nearest runs from the same study / same label
  4. per disease task: label R^2 overall and within study, and how many studies hold both classes
  5. near-duplicate runs (Hellinger cosine > 0.999) within and across studies
"""
import glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

B = os.path.expanduser("~/OralMicro-FM/data/preprocess/bench")
C = os.path.expanduser("~/OralMicro-FM/data/preprocess/corpus/16S_v1/runs.tsv")
rng = np.random.default_rng(0)

X = sp.load_npz(f"{B}/feat/species_counts.npz").tocsr().astype(np.float32)
runs = open(f"{B}/feat/runs.txt").read().split()
meta = pd.DataFrame({"run": runs})
tasks = {}
for f in sorted(glob.glob(f"{B}/tasks/*.tsv")):
    t = pd.read_csv(f, sep="\t", dtype=str); tasks[os.path.basename(f)[:-4]] = t
info = pd.concat(tasks.values())[["run", "study", "instrument_platform", "body_site"]].drop_duplicates("run")
corp = pd.read_csv(C, sep="\t", usecols=["run", "region", "mode", "depth"])
meta = meta.merge(info, on="run", how="left").merge(corp, on="run", how="left")
keep = np.asarray(X.sum(1)).ravel() > 0
X, meta = X[keep], meta[keep].reset_index(drop=True)
print(f"runs {X.shape[0]:,}  species {X.shape[1]}  studies {meta.study.nunique()}")

# 1. sparsity and dominance
rel = sp.diags(1 / np.asarray(X.sum(1)).ravel()) @ X
nnz = np.diff(X.indptr); top1 = np.asarray(rel.max(1).todense()).ravel()
print(f"\n## 1. sparsity\nspecies per run: median {np.median(nnz):.0f}, IQR {np.percentile(nnz,25):.0f}-{np.percentile(nnz,75):.0f}")
print(f"top-1 species share: median {np.median(top1):.2f}; runs with top-1 > 0.5: {np.mean(top1 > .5):.1%}")
prev = np.asarray((X > 0).mean(0)).ravel()
print(f"species present in >50% of runs: {(prev > .5).sum()}, in <1%: {(prev < .01).sum()} of {len(prev)}")
cum = np.sort(np.asarray(rel.mean(0)).ravel())[::-1].cumsum()
print(f"top 10 / 30 / 100 species cover {cum[9]:.0%} / {cum[29]:.0%} / {cum[99]:.0%} of mean abundance")

# 2. CLR -> PCA, variance explained by each factor
D = np.log(X.toarray() + 0.5); D -= D.mean(1, keepdims=True)
Z = PCA(50, random_state=0).fit(D)
print(f"\nPCA: first 2 / 10 / 50 PCs explain {Z.explained_variance_ratio_[:2].sum():.0%} / "
      f"{Z.explained_variance_ratio_[:10].sum():.0%} / {Z.explained_variance_ratio_.sum():.0%} of CLR variance")
P = Z.transform(D)
Dc = D - D.mean(0)
tot = (Dc ** 2).sum()


def r2(lab, M=Dc, total=None):
    """between-group sum of squares / total, rows with missing labels dropped"""
    ok = np.asarray(pd.notna(lab))
    M, lab = M[ok], np.asarray(lab)[ok]
    M = M - M.mean(0); total = (M ** 2).sum()
    codes, inv = np.unique(lab, return_inverse=True)
    mu = np.zeros((len(codes), M.shape[1])); np.add.at(mu, inv, M)
    n = np.bincount(inv); mu /= n[:, None]
    return (n[:, None] * mu ** 2).sum() / total, len(codes)


print("\n## 2. share of CLR variance explained (R^2; study R^2 is inflated by many small groups)")
for col in ["study", "region", "instrument_platform", "mode", "body_site"]:
    v, k = r2(meta[col]); print(f"  {col:20s} R2 {v:.3f}  groups {k}")
# null for study: same group sizes, shuffled labels
v0 = np.mean([r2(rng.permutation(meta.study.to_numpy()))[0] for _ in range(3)])
print(f"  study (shuffled null)  R2 {v0:.3f}")
dep = pd.qcut(meta.depth, 5, labels=False, duplicates="drop")
print(f"  depth quintile         R2 {r2(dep)[0]:.3f}")

# 3. kNN purity
nn = NearestNeighbors(n_neighbors=11).fit(P)
_, idx = nn.kneighbors(P); idx = idx[:, 1:]
st = meta.study.to_numpy(); bs = meta.body_site.to_numpy(); rg = meta.region.to_numpy()
print("\n## 3. kNN purity (10 nearest runs in CLR-PCA space)")
for name, a in [("same study", st), ("same region", rg), ("same body site", bs)]:
    same = (a[idx] == a[:, None]).mean(); base = pd.Series(a).value_counts(normalize=True).pow(2).sum()
    print(f"  {name:15s} {same:.1%}   (chance {base:.1%})")

# 4. disease tasks: label vs study
print("\n## 4. disease tasks: label R^2 overall vs within study; studies with both classes")
pos = {r: i for i, r in enumerate(meta.run)}
for name in ["perio", "caries", "oscc", "ibd", "covid", "hiv", "sex"]:
    t = tasks[name]; t = t[t.run.isin(pos)]
    ii = t.run.map(pos).to_numpy(); M = Dc[ii]; y = t.y.to_numpy(); s = t.study.to_numpy()
    r_lab = r2(y, M)[0]; r_st = r2(s, M)[0]
    r_st0 = r2(rng.permutation(s), M)[0]
    Mw = M.copy()                                       # remove study means
    for g in np.unique(s): Mw[s == g] -= Mw[s == g].mean(0)
    r_w = r2(y, Mw)[0]
    both = t.groupby("study").y.nunique().gt(1)
    nboth = t[t.study.isin(both[both].index)].shape[0]
    print(f"  {name:6s} runs {len(t):5d} studies {len(both):3d} | R2 label {r_lab:.3f}  study {r_st:.3f} (null {r_st0:.3f})  "
          f"label|within-study {r_w:.3f} | studies with both classes {both.sum()}/{len(both)} ({nboth/len(t):.0%} of runs)")

# 5. near duplicates (Hellinger = sqrt of relative abundance, then cosine)
H = np.sqrt(rel.toarray()).astype(np.float32); H /= np.linalg.norm(H, axis=1, keepdims=True)
best = np.zeros(len(H), np.float32); arg = np.zeros(len(H), np.int64)
for i in range(0, len(H), 2048):
    S = H[i:i + 2048] @ H.T
    S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -1
    arg[i:i + 2048] = S.argmax(1); best[i:i + 2048] = S.max(1)
cross = st[arg] != st
print("\n## 5. nearest other run (Hellinger cosine)")
print(f"  median {np.median(best):.3f}; nearest run is in another study for {cross.mean():.1%} of runs")
for th in (0.999, 0.99, 0.98):
    m = best > th
    print(f"  > {th}: {m.sum():5d} runs ({m.mean():.1%}); of these, nearest in another study {cross[m].sum()}")
