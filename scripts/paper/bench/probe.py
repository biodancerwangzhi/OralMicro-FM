"""Frozen-feature evaluation (A2 baselines + A3 linear probes). env fm-bench.

Feature spec:  clr:genus:base | ra:species:r1k | emb:wp45m_base_last  (emb = bench/emb/<name>.npy)
Learner:       lr (logistic / ridge, C tuned by inner grouped CV) | rf | xgb
Split:         grp (study-grouped 5-fold, frozen main split) | grp1..grp4 (same rule, other seeds)
               | rand (random 5-fold) | loso (disease tasks only; one fold per group, see build_tasks.py)
Tasks:         every included task in BENCH_DIR/data/tasks/summary.tsv unless --tasks is given
Results: results/probe/<feat>__<learner>__<task>__<split>.json (+ .oof.npy). Existing files are skipped.

usage: probe.py --feats f1,f2 --learner lr --splits grp,grp1,grp2,grp3,grp4,rand,loso [--tasks site,sex] [--jobs 20]
"""
import argparse, json, os, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from benchlib import load_runs, load_counts, EMB, RES, TASKS_DIR, DISEASE, task_list, kind_of, fold_col

warnings.filterwarnings("ignore")
OUT = f"{RES}/probe"; os.makedirs(OUT, exist_ok=True)
TASKS = task_list()
RUNS = {r: i for i, r in enumerate(load_runs())}
_cache = {}


def features(spec):
    if spec in _cache:
        return _cache[spec]
    kind, *rest = spec.split(":")
    if kind == "emb":
        X = np.load(f"{EMB}/{rest[0]}.npy").astype(np.float64)
    else:
        C = load_counts(rest[0], rest[1])
        if kind == "ra":
            X = C / C.sum(1, keepdims=True)
        elif kind == "clr":
            L = np.log(C + 0.5); X = L - L.mean(1, keepdims=True)
        X = X[:, (C > 0).mean(0) >= 0.001]  # drop features seen in <0.1% of runs
    _cache[spec] = X
    return X


def load_task(t):
    d = pd.read_csv(f"{TASKS_DIR}/{t}.tsv", sep="\t", dtype={"y": str})
    d["row"] = d.run.map(RUNS)
    assert d.row.notna().all()
    if "split_group" not in d:  # tables built before dup_groups.tsv existed
        d["split_group"] = d.study
    return d


def make_model(learner, kind, C=1.0, seed=0):
    if learner == "lr":
        if kind == "reg":
            return Ridge(alpha=C)
        return LogisticRegression(C=C, max_iter=3000)
    if learner == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        cls = RandomForestRegressor if kind == "reg" else RandomForestClassifier
        return cls(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=4, random_state=seed)
    if learner == "xgb":
        import xgboost as xgb
        p = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
                 tree_method="hist", n_jobs=4, random_state=seed, verbosity=0)
        return xgb.XGBRegressor(**p) if kind == "reg" else xgb.XGBClassifier(**p)


GRID = {"cls": [1e-3, 1e-2, 1e-1, 1.0], "reg": [1e0, 1e1, 1e2, 1e3, 1e4]}


def score_inner(Xtr, ytr, gtr, learner, kind, C):
    s = []
    ng = len(np.unique(gtr))  # tasks with few studies: fewer inner folds, random split if only one study
    inner = GroupKFold(min(3, ng)).split(Xtr, ytr, gtr) if ng >= 2 else \
        KFold(3, shuffle=True, random_state=0).split(Xtr)
    for a, b in inner:
        if kind != "reg" and len(np.unique(ytr[a])) < len(np.unique(ytr)):
            continue
        sc = StandardScaler().fit(Xtr[a]); m = make_model(learner, kind, C).fit(sc.transform(Xtr[a]), ytr[a])
        Xb = sc.transform(Xtr[b])
        if kind == "reg":
            s.append(-mean_absolute_error(ytr[b], m.predict(Xb)))
        elif kind == "bin":
            if len(np.unique(ytr[b])) == 2: s.append(roc_auc_score(ytr[b], m.predict_proba(Xb)[:, 1]))
        else:
            s.append(f1_score(ytr[b], m.predict(Xb), average="macro"))
    return np.mean(s) if s else -np.inf


def fit_predict(X, y, g, tr, te, learner, kind, ncls):
    Xtr, ytr = X[tr], y[tr]
    C = 1.0
    if learner == "lr":
        C = max(GRID["reg" if kind == "reg" else "cls"], key=lambda c: score_inner(Xtr, ytr, g[tr], learner, kind, c))
    sc = StandardScaler().fit(Xtr) if learner == "lr" else None
    f = (lambda Z: sc.transform(Z)) if sc else (lambda Z: Z)
    m = make_model(learner, kind, C).fit(f(Xtr), ytr)
    if kind == "reg":
        return m.predict(f(X[te])), C
    p = np.zeros((len(te), ncls)); p[:, m.classes_.astype(int)] = m.predict_proba(f(X[te]))
    return p, C


def metrics(kind, y, P, folds, g):
    r = {}
    if kind == "reg":
        r.update(mae=mean_absolute_error(y, P), spearman=spearmanr(y, P)[0], r2=r2_score(y, P))
        return r
    if kind == "bin":
        r["auroc"] = roc_auc_score(y, P[:, 1])
        per = [roc_auc_score(y[g == s], P[g == s, 1]) for s in np.unique(g) if len(np.unique(y[g == s])) == 2]
        r["auroc_within_study_mean"] = float(np.mean(per)); r["n_study_auroc"] = len(per)
        r["auroc_fold"] = [roc_auc_score(y[folds == k], P[folds == k, 1]) for k in np.unique(folds)
                           if len(np.unique(y[folds == k])) == 2]
    else:
        pred = P.argmax(1)
        r.update(macro_f1=f1_score(y, pred, average="macro"), bal_acc=balanced_accuracy_score(y, pred),
                 auroc_ovr=roc_auc_score(y, P, multi_class="ovr", average="macro"))
        r["macro_f1_fold"] = [f1_score(y[folds == k], pred[folds == k], average="macro") for k in np.unique(folds)]
    return r


def run_job(feat, learner, task, split, frac=None, seed=0):
    tag = f"{feat.replace(':', '-')}__{learner}__{task}__{split}" + (f"__f{frac}s{seed}" if frac else "")
    out = f"{OUT}/{tag}.json"
    if os.path.exists(out):
        return tag, "skip"
    d = load_task(task)
    kind = kind_of(task)
    if kind == "reg":
        y = d.y.astype(float).values; classes = None
    else:
        classes = sorted(d.y.unique()); y = d.y.map({c: i for i, c in enumerate(classes)}).values
    X = features(feat)[d.row.values]; g = d.split_group.values  # CV groups; within-study AUROC still uses study
    folds = pd.factorize(g)[0] if split == "loso" else d[fold_col(split)].values
    ncls = 0 if kind == "reg" else len(classes)
    P = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), ncls))
    Cs = []
    rng = np.random.default_rng(seed)
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if frac:  # learning curve: subsample training studies' samples
            tr = rng.choice(tr, max(20, int(len(tr) * frac)), replace=False)
        if kind != "reg" and len(np.unique(y[tr])) < ncls:
            continue
        P[te], C = fit_predict(X, y, g, tr, te, learner, kind, ncls); Cs.append(C)
    r = dict(feat=feat, learner=learner, task=task, split=split, frac=frac, seed=seed, n=len(d),
             dim=X.shape[1], C=Cs, classes=classes, **metrics(kind, y, P, folds, d.study.values))
    json.dump(r, open(out, "w"), default=float)
    np.save(out.replace(".json", ".oof.npy"), P.astype(np.float32))
    return tag, {k: v for k, v in r.items() if k in ("auroc", "macro_f1", "mae", "spearman")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--learner", default="lr")
    ap.add_argument("--splits", default="grp,rand,loso"); ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--fracs", default=""); ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    jobs = []
    for f in a.feats.split(","):
        for t in a.tasks.split(","):
            for s in a.splits.split(","):
                if s == "loso" and t not in DISEASE:
                    continue
                if a.fracs:
                    jobs += [(f, a.learner, t, s, float(fr), sd) for fr in a.fracs.split(",") for sd in range(a.seeds)]
                else:
                    jobs.append((f, a.learner, t, s))
    nj = a.jobs if a.learner == "lr" else max(1, a.jobs // 4)
    for tag, r in Parallel(n_jobs=nj, verbose=0)(delayed(run_job)(*j) for j in jobs):
        print(tag, r, flush=True)
