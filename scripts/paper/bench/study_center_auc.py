"""Quick test: does removing each study's mean (label-free, per task) help the grp probe?

For every task run, subtract the mean feature vector of its study (all runs of that study in the task,
no labels used; test studies are centred with their own runs, as one could do at deployment).
Probe = StandardScaler + LogisticRegression, C picked by inner GroupKFold, outer fold_grp.
Reports pooled OOF AUROC and the within-study AUROC (mean over studies with both classes and >=10 runs,
weighted by n). Within-study AUROC ignores calibration shifts between studies, so it shows whether
centering adds real discrimination or only aligns score offsets.
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings("ignore")

H = os.path.expanduser("~/OralMicro-FM/bench")
runs = {r: i for i, r in enumerate(open(f"{H}/data/feat/runs.txt").read().split())}
C = sp.load_npz(f"{H}/data/feat/species_counts.npz").toarray().astype(np.float64)
L = np.log(C + 0.5); clr = (L - L.mean(1, keepdims=True))[:, (C > 0).mean(0) >= 0.001]
FEATS = {"clr-species": clr}
for f in sys.argv[1:] or ["fm_base_mean"]:
    FEATS[f] = np.load(f"{H}/emb/{f}.npy").astype(np.float64)


def center(X, g):
    X = X.copy()
    for s in np.unique(g): X[g == s] -= X[g == s].mean(0)
    return X


def oof(X, y, g, fold):
    p = np.zeros(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        best, bc = -1, 1.0
        for c in (1e-3, 1e-2, 1e-1, 1.0):
            s = []
            for a, b in GroupKFold(min(3, len(np.unique(g[tr])))).split(X[tr], y[tr], g[tr]):
                if len(np.unique(y[tr][b])) < 2 or len(np.unique(y[tr][a])) < 2: continue
                sc = StandardScaler().fit(X[tr][a])
                m = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X[tr][a]), y[tr][a])
                s.append(roc_auc_score(y[tr][b], m.predict_proba(sc.transform(X[tr][b]))[:, 1]))
            if s and np.mean(s) > best: best, bc = np.mean(s), c
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=bc, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return p


def within(y, p, g, nmin=10):
    a, w = [], []
    for s in np.unique(g):
        m = g == s
        if m.sum() >= nmin and len(np.unique(y[m])) == 2:
            a.append(roc_auc_score(y[m], p[m])); w.append(m.sum())
    return np.average(a, weights=w) if a else np.nan, len(a)


print("pooled / within-study AUROC (n studies used)")
print("task   " + "".join(f"{f[:14]:>16s}{'+center':>16s}" for f in FEATS))
for t in ["perio", "caries", "oscc", "ibd", "covid", "hiv", "sex"]:
    d = pd.read_csv(f"{H}/data/tasks/{t}.tsv", sep="\t", dtype={"y": str})
    rows = d.run.map(runs).to_numpy(); g = d.study.to_numpy(); fold = d.fold_grp.to_numpy()
    y = pd.factorize(d.y, sort=True)[0]
    line = f"{t:6s} "
    for f, X in FEATS.items():
        Xt = X[rows]
        for Z in (Xt, center(Xt, g)):
            p = oof(Z, y, g, fold); w, n = within(y, p, g)
            line += f"   {roc_auc_score(y, p):.3f}/{w:.3f}({n:2d})"
    print(line, flush=True)
