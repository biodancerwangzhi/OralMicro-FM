"""Does the region signal in the frozen representation HURT downstream prediction?
Residualise the region direction out of the embedding, then rerun the standard probe (grp0).

For each CV fold: fit LR(region) on the train fold, get region probabilities for both folds,
regress X on those probabilities (train fold only), subtract the fitted part from both folds.
Then the usual StandardScaler + LR probe (C by inner grouped CV, same as probe.py).

Baseline = the existing results/probe/emb-fm_comb_rsd_mean__lr__<task>__grp.json.

usage: python region_residualise.py   -> results/region/residualise.json
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchlib import RES, H, DISEASE, task_list, kind_of, fold_col
from probe import features, load_task, make_model, score_inner, GRID

warnings.filterwarnings("ignore")
OUT = f"{RES}/region"; os.makedirs(OUT, exist_ok=True)
FEAT = "emb:fm_comb_rsd_mean"
TAG = "fm_comb_rsd_mean"


def region_frame():
    reg = pd.read_csv(f"{H}/data/preprocess/metadata/region_inferred.tsv", sep="\t", dtype=str)
    reg = reg[reg.status == "ok"]
    return reg[["run_accession", "region"]].rename(columns={"run_accession": "run"})


def run_task(task):
    d = load_task(task).merge(region_frame(), on="run", how="left")
    d = d[d.region.notna()].reset_index(drop=True)
    kind = kind_of(task)
    if kind == "reg":
        y = d.y.astype(float).values; classes = None
    else:
        classes = sorted(d.y.unique()); y = d.y.map({c: i for i, c in enumerate(classes)}).values
    X = features(FEAT)[d.row.values]
    folds = d[fold_col("grp")].values
    reg_y = pd.factorize(d.region)[0]
    ncls = 0 if kind == "reg" else len(classes)
    P_out = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), ncls))
    P_base = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), ncls))
    for k in np.unique(folds):
        tr = np.where(folds != k)[0]; te = np.where(folds == k)[0]
        # region model on the train fold
        rsc = StandardScaler().fit(X[tr])
        rm = LogisticRegression(C=0.1, max_iter=3000).fit(rsc.transform(X[tr]), reg_y[tr])
        Prtr = rm.predict_proba(rsc.transform(X[tr])); Prte = rm.predict_proba(rsc.transform(X[te]))
        # subtract the part of X explained by region probabilities (fit on train fold only)
        lin = LinearRegression().fit(Prtr, X[tr])
        Xtr = X[tr] - lin.predict(Prtr); Xte = X[te] - lin.predict(Prte)
        # standard probe on residualised features
        C = 1.0
        if kind != "reg":
            C = max(GRID["cls"], key=lambda c: score_inner(Xtr, y[tr], d.study.values[tr], "lr", kind, c))
        sc = StandardScaler().fit(Xtr)
        m = make_model("lr", kind, C).fit(sc.transform(Xtr), y[tr])
        if kind == "reg":
            P_out[te] = m.predict(sc.transform(Xte))
        else:
            p = np.zeros((len(te), ncls)); p[:, m.classes_.astype(int)] = m.predict_proba(sc.transform(Xte))
            P_out[te] = p
        # baseline on the same rows/folds (freshly computed, so row sets match)
        Cb = 1.0
        if kind != "reg":
            Cb = max(GRID["cls"], key=lambda c: score_inner(X[tr], y[tr], d.study.values[tr], "lr", kind, c))
        scb = StandardScaler().fit(X[tr])
        mb = make_model("lr", kind, Cb).fit(scb.transform(X[tr]), y[tr])
        if kind == "reg":
            P_base[te] = mb.predict(scb.transform(X[te]))
        else:
            pb = np.zeros((len(te), ncls)); pb[:, mb.classes_.astype(int)] = mb.predict_proba(scb.transform(X[te]))
            P_base[te] = pb
    def score(P):
        if kind == "reg":
            return dict(spearman=float(spearmanr(y, P)[0]))
        if kind == "bin":
            return dict(auroc=float(roc_auc_score(y, P[:, 1])))
        pred = P.argmax(1)
        return dict(bal_acc=float(balanced_accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average="macro")))
    return dict(n=int(len(d)), n_regions=int(len(np.unique(reg_y))),
                baseline=score(P_base), residualised=score(P_out))


if __name__ == "__main__":
    out = f"{OUT}/residualise.json"
    res = json.load(open(out)) if os.path.exists(out) else {}
    for t in task_list():
        if t in res:
            print(t, "skip", flush=True); continue
        r = run_task(t)
        res[t] = r
        b, q = r["baseline"], r["residualised"]
        key = "spearman" if "spearman" in b else ("auroc" if "auroc" in b else "bal_acc")
        print(f"{t:8s} n={r['n']:5d} base {b[key]:.4f} resid {q[key]:.4f} delta {q[key]-b[key]:+.4f}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
