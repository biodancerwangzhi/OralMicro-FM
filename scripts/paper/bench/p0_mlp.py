"""P0 diagnosis: is the comb_rsd mean embedding linearly unreadable, or does it simply not contain
the abundance x identity signal? Compare, on identical CV folds and identical metric code:
  lr    : StandardScaler + LR/Ridge (exactly probe.py's fit_predict -> reproduces 0.6763)
  mlp   : StandardScaler + MLP (2 seeds averaged)  -> if mlp >> lr, the info IS there but non-linear
  meta  : depth / richness / Shannon / evenness / region one-hot only, lr and mlp
Nothing is trained; read-only w.r.t. model artifacts. env fm-bench, run from scripts/paper/bench.

usage: python p0_mlp.py [--tasks ...] [--splits grp] [--feats emb,meta,embmeta] [--jobs 4]
"""
import argparse, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P
from benchlib import FEAT, H
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier, MLPRegressor

OUT = f"{P.RES}/probe_p0"; os.makedirs(OUT, exist_ok=True)
_CACHE = {}


def load_meta():
    """Cheap per-run summary features that an 'FM-free' baseline can know. Order = benchlib.load_runs()."""
    z = np.load(f"{FEAT}/species_counts.npz")
    indptr, data = z["indptr"], z["data"].astype(np.float64)
    n = len(indptr) - 1
    tot = np.add.reduceat(data, indptr[:-1]) if len(data) else np.zeros(n)
    rich = np.diff(indptr).astype(np.float64)
    sh = np.zeros(n)
    for i in range(n):
        d = data[indptr[i]:indptr[i + 1]]
        if len(d):
            p = d / d.sum()
            sh[i] = -(p * np.log(p)).sum()
    even = sh / np.log(np.maximum(rich, 2))
    runs = pd.read_csv(f"{H}/data/preprocess/corpus/16S_v1/runs.tsv", sep="\t", usecols=["run", "region"], dtype=str)
    reg = pd.Series(runs.region.values, index=runs.run.values)
    order = pd.Series(P.load_runs()).values
    reg = reg.reindex(order).fillna("other").values
    top = pd.Series(reg).value_counts().head(5).index.tolist()
    R = np.zeros((len(order), len(top) + 1))
    for j, t in enumerate(top):
        R[:, j] = (reg == t).astype(float)
    R[:, -1] = ~np.isin(reg, top)
    return np.column_stack([np.log1p(tot), np.log1p(rich), sh, even, R])


def get_feat(feat):
    if feat not in _CACHE:
        if feat == "emb":
            _CACHE[feat] = np.load(f"{P.EMB}/fm_comb_rsd_mean.npy").astype(np.float64)
        elif feat == "meta":
            _CACHE[feat] = load_meta()
        elif feat == "embmeta":
            _CACHE[feat] = np.column_stack([get_feat("emb"), get_feat("meta")])
        else:
            raise KeyError(feat)
    return _CACHE[feat]


def mlp_fit_predict(X, y, tr, te, kind, ncls):
    sc = StandardScaler().fit(X[tr]); A, B = sc.transform(X[tr]), sc.transform(X[te])
    if kind == "reg":
        ps = [MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=600, early_stopping=False,
                           learning_rate_init=1e-3, random_state=sd).fit(A, y[tr]).predict(B) for sd in (0, 1)]
        return np.mean(ps, 0)
    ps = []
    for sd in (0, 1):
        m = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=600, early_stopping=False,
                          learning_rate_init=1e-3, random_state=sd).fit(A, y[tr])
        P_ = np.zeros((len(te), ncls)); P_[:, m.classes_.astype(int)] = m.predict_proba(B)
        ps.append(P_)
    return np.mean(ps, 0)


def run_job(feat, learner, task, split):
    tag = f"{feat}__{learner}__{task}__{split}"
    out = f"{OUT}/{tag}.json"
    if os.path.exists(out):
        return tag, "skip"
    d = P.load_task(task); kind = P.kind_of(task)
    if kind == "reg":
        y = d.y.astype(float).values; ncls = 0
    else:
        cls = sorted(d.y.unique()); y = d.y.map({c: i for i, c in enumerate(cls)}).values; ncls = len(cls)
    X = get_feat(feat)[d.row.values]
    g = d.split_group.values
    folds = d[P.fold_col(split)].values
    Pout = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), ncls))
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if kind != "reg" and len(np.unique(y[tr])) < ncls:
            continue
        if learner == "lr":
            Pout[te], _ = P.fit_predict(X, y, g, tr, te, "lr", kind, ncls)
        else:
            Pout[te] = mlp_fit_predict(X, y, tr, te, kind, ncls)
    r = dict(feat=feat, learner=learner, task=task, split=split, kind=kind, n=len(d), dim=X.shape[1],
             **P.metrics(kind, y, Pout, folds, d.study.values))
    json.dump(r, open(out, "w"), default=float)
    return tag, {k: r[k] for k in ("auroc", "macro_f1", "bal_acc", "spearman") if k in r}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(P.TASKS))
    ap.add_argument("--splits", default="grp")
    ap.add_argument("--feats", default="emb,meta,embmeta")
    ap.add_argument("--learners", default="lr,mlp")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(f, l, t, s) for f in a.feats.split(",") for l in a.learners.split(",")
            for t in a.tasks.split(",") for s in a.splits.split(",")]
    for tag, r in Parallel(n_jobs=a.jobs, verbose=1)(delayed(run_job)(*j) for j in jobs):
        print(tag, r, flush=True)
