"""Abundance readability (A4-4): can a linear map read the abundance of the 30 most common genera
out of a sample embedding? This is a NEGATIVE control for Figure 2d, not a selling point.

Why it is in the paper at all: rank encoding throws away the numeric abundance on purpose, so a
reviewer will ask whether the representation lost abundance altogether. The honest answer is that
log10 relative abundance is largely recoverable (MGM 0.85, Waypoint-170m 0.86 in A4-4) — whereas a
presence-only feature matrix, which carries no abundance at all, scores 0.64. So "we use rank" does
not mean "we cannot read abundance".

Protocol (identical to A4-4, so the numbers sit next to the other FMs):
  * 30 most abundant genera in the genus table; y = log10(relative abundance + 1e-5);
  * ridge (RidgeCV, alpha 1e-2..1e4), 5 folds grouped by study, 12,000 runs.
The presence-only control is the floor; `randinit_rsd` is the same-architecture control.

usage (LAN, fm-bench):
  python abund_probe.py --names fm_comb_rsd_mean,fm_randinit_rsd_mean --out results/abund.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from benchlib import load_runs, load_counts, load_names, EMB, TASKS_DIR, RES

TOP = 30
N_RUNS = 12_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="fm_comb_rsd_mean,fm_randinit_rsd_mean,"
                                      "mgm_base_mean,wp170m_base_mean,mgm2_xlarge_base_cls")
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--out", default=f"{RES}/abund_readability.json")
    a = ap.parse_args()

    runs = load_runs()
    r2i = {r: i for i, r in enumerate(runs)}
    G, gn = load_counts("genus"), load_names("genus")
    RA = G / np.maximum(G.sum(1, keepdims=True), 1)
    top = np.argsort(-RA.mean(0))[:TOP]

    d = pd.concat([pd.read_csv(f"{TASKS_DIR}/{t}.tsv", sep="\t", usecols=["run", "study"])
                   for t in ("perio", "caries", "oscc", "ibd", "covid", "hiv", "site", "sex", "age")])
    d = d[d.run.isin(r2i)].drop_duplicates("run")
    if len(d) > a.runs:
        d = d.sample(a.runs, random_state=0)
    rows = d.run.map(r2i).to_numpy()
    # same fold draw as A4-4: one random 5-fold label per study, seed 0
    rng = np.random.default_rng(0)
    ust = np.unique(d.study.values)
    fold_of = dict(zip(ust, rng.integers(0, 5, len(ust))))
    folds = d.study.map(fold_of).to_numpy()
    Y = np.log10(RA[rows][:, top] + 1e-5)

    feats = {"pres:genus (control)": (G[rows] > 0).astype(np.float64)}
    for n in a.names.split(","):
        feats[n] = np.load(f"{EMB}/{n}.npy").astype(np.float64)[rows]

    out = {"genera": [str(gn[t]) for t in top], "n_runs": len(rows), "features": {}}
    for n, X in feats.items():
        P = np.zeros_like(Y)
        for k in range(5):
            tr, te = folds != k, folds == k
            sc = StandardScaler().fit(X[tr])
            m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(sc.transform(X[tr]), Y[tr])
            P[te] = m.predict(sc.transform(X[te]))
        r2 = 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        out["features"][n] = dict(median=float(np.median(r2)), top5=float(r2[:5].mean()),
                                  per_genus=[float(x) for x in r2])
        print(f"{n:34s} median R2 {np.median(r2):.3f}  top5 {r2[:5].mean():.3f}", flush=True)
    open(a.out, "w").write(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
