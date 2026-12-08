"""Linear probe on frozen features with study-grouped folds.

Core copied from scripts/paper/bench/probe.py (make_model / score_inner / fit_predict / metrics), without the
bench file layout: you pass the feature matrix and the task table yourself.

Task table columns: y (label), split_group (CV group; defaults to study), study, and the fold column of
the chosen split (fold_grp, fold_grp1..4, fold_rand), or none for split="loso".
kind: "bin" (AUROC), "mc" (macro F1 / balanced accuracy), "reg" (MAE / Spearman / R2).
"""
import warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

GRID = {"cls": [1e-3, 1e-2, 1e-1, 1.0], "reg": [1e0, 1e1, 1e2, 1e3, 1e4]}


def fold_col(split):
    """grp | grp1..grp4 | rand -> column name in a task table."""
    return "fold_rand" if split == "rand" else "fold_grp" + split[3:]


def make_model(learner, kind, C=1.0, seed=0):
    if learner == "lr":
        return Ridge(alpha=C) if kind == "reg" else LogisticRegression(C=C, max_iter=3000)
    if learner == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        cls = RandomForestRegressor if kind == "reg" else RandomForestClassifier
        return cls(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=4, random_state=seed)
    raise ValueError(f"unknown learner {learner}")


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
        r["auroc_within_study_mean"] = float(np.mean(per)) if per else float("nan"); r["n_study_auroc"] = len(per)
        r["auroc_fold"] = [roc_auc_score(y[folds == k], P[folds == k, 1]) for k in np.unique(folds)
                           if len(np.unique(y[folds == k])) == 2]
    else:
        pred = P.argmax(1)
        r.update(macro_f1=f1_score(y, pred, average="macro"), bal_acc=balanced_accuracy_score(y, pred),
                 auroc_ovr=roc_auc_score(y, P, multi_class="ovr", average="macro"))
        r["macro_f1_fold"] = [f1_score(y[folds == k], pred[folds == k], average="macro") for k in np.unique(folds)]
    return r


def probe(X, task, kind, split="grp", learner="lr", frac=None, seed=0):
    """Out-of-fold linear probe. X: features row-aligned to `task`. Returns (metrics dict, oof predictions)."""
    warnings.filterwarnings("ignore")
    d = task.reset_index(drop=True)
    g = (d.split_group if "split_group" in d else d.study).values
    if kind == "reg":
        y = d.y.astype(float).values; classes = None
    else:
        classes = sorted(d.y.astype(str).unique()); y = d.y.astype(str).map({c: i for i, c in enumerate(classes)}).values
    X = np.asarray(X, np.float64)
    folds = pd.factorize(g)[0] if split == "loso" else d[fold_col(split)].values
    ncls = 0 if kind == "reg" else len(classes)
    P = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), ncls))
    Cs = []
    rng = np.random.default_rng(seed)
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if frac:  # learning curve: subsample training samples
            tr = rng.choice(tr, max(20, int(len(tr) * frac)), replace=False)
        if kind != "reg" and len(np.unique(y[tr])) < ncls:
            continue
        P[te], C = fit_predict(X, y, g, tr, te, learner, kind, ncls); Cs.append(C)
    r = dict(learner=learner, split=split, frac=frac, seed=seed, n=len(d), dim=X.shape[1], C=Cs, classes=classes,
             **metrics(kind, y, P, folds, d.study.values))
    return r, P
