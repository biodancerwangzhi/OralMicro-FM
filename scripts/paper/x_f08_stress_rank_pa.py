"""Supplementary stress-test baselines for Fig. 3 (f05_stress):
Evaluates rank-only, binary presence-absence (PA), and relative-abundance (RA) hybrid
tabular baselines (both inner-CV Linear Probe and XGBoost) under the EXACT same
perturbations, seeds, prevalence masks, and study-grouped 5-fold splits as
x_f08_stress_pilot.py (runs_paper/f08/pilot_stress.json).

Usage (on oralfm-lan, env fm-bench):
  python scripts/paper/x_f08_stress_rank_pa.py
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT  # noqa: E402
from x_f08_stress_pilot import (  # noqa: E402
    TASKS, DEPTHS, DROPS, CLR_PREV, perturb_runs,
    fit_probes_cv, eval_probes_cv, eval_split,
)

OUT = ROOT / "runs_paper/f08/pilot_stress_rank_pa.json"


def hybrid_matrices(C, samples, keep_mask=None, prev=CLR_PREV):
    """Build hybrid (resolved species + unresolved genus fallback) feature matrices:
    - pa: binary presence-absence (1.0 if present, 0.0 if absent)
    - rank: normalized within-sample abundance rank matching species-first token order:
            present taxa ordered by (-count, species_first) receive score 1 - (r / n_present) in (0, 1],
            absent taxa receive 0.0 (strictly invariant to read counts / pseudocounts, rank-only)
    - ra: relative abundance (count / total_count)
    """
    taxa = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    N, D = len(samples), len(taxa)
    X_cnt = np.zeros((N, D), np.float64)
    X_rank = np.zeros((N, D), np.float64)
    for i, (_, tok, cnt, _) in enumerate(samples):
        cc = col[tok]
        m = cc >= 0
        if not m.any():
            continue
        t_ok = tok[m]
        c_ok = cnt[m]
        cc_ok = cc[m]
        np.add.at(X_cnt[i], cc_ok, c_ok)
        # Species-first abundance rank order (identical to OralMicro-FM tokenization)
        tie = t_ok / float(C.V)
        o = np.lexsort((tie, -c_ok, ~C.is_species[t_ok]))
        cc_ord = cc_ok[o]
        n_p = len(cc_ord)
        # 1.0 for rank 1, tapering linearly to 1/n_p for lowest-rank present taxon; 0 for absent
        X_rank[i, cc_ord] = (n_p - np.arange(n_p, dtype=np.float64)) / float(n_p)

    if keep_mask is None:
        keep_mask = (X_cnt > 0).mean(axis=0) >= prev

    tot = np.maximum(X_cnt.sum(axis=1, keepdims=True), 1.0)
    X_ra = (X_cnt / tot)[:, keep_mask].astype(np.float32)
    X_pa = (X_cnt > 0).astype(np.float32)[:, keep_mask]
    X_rk = X_rank[:, keep_mask].astype(np.float32)
    return {"pa_hybrid": X_pa, "rank_hybrid": X_rk, "ra_hybrid": X_ra}, keep_mask


def make_xgb(kind, seed=0, n_jobs=4):
    p = dict(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.5, tree_method="hist",
        n_jobs=n_jobs, random_state=seed, verbosity=0,
    )
    return xgb.XGBRegressor(**p) if kind == "regression" else xgb.XGBClassifier(**p)


def fit_xgb_cv(F_full, y, folds, kind, n_jobs=5):
    classes = None
    y_use = y
    if kind == "multiclass":
        classes = np.unique(y)
        c2i = {c: i for i, c in enumerate(classes)}
        y_use = np.array([c2i[c] for c in y])
    ufolds = [int(f) for f in np.unique(folds)]

    def _fit_one(f):
        tr = folds != f
        m = make_xgb(kind, seed=0, n_jobs=4)
        m.fit(F_full[tr], y_use[tr])
        return f, m

    results = Parallel(n_jobs=min(n_jobs, len(ufolds)))(delayed(_fit_one)(f) for f in ufolds)
    return {"fold_models": {f: m for f, m in results}, "classes": classes, "y_use": y_use}


def eval_xgb_cv(probes, F_test, folds, kind):
    y_use = probes["y_use"]
    fm = probes["fold_models"]
    if kind == "binary":
        oof = np.zeros(len(y_use), np.float64)
        for f in np.unique(folds):
            te = folds == f
            oof[te] = fm[int(f)].predict_proba(F_test[te])[:, 1]
        return {"auroc": float(roc_auc_score(y_use, oof))}
    elif kind == "multiclass":
        ncls = len(probes["classes"])
        oof_pred = np.zeros(len(y_use), np.int64)
        oof_prob = np.zeros((len(y_use), ncls), np.float64)
        for f in np.unique(folds):
            te_idx = np.where(folds == f)[0]
            clf = fm[int(f)]
            oof_pred[te_idx] = clf.predict(F_test[te_idx])
            oof_prob[np.ix_(te_idx, clf.classes_.astype(int))] = clf.predict_proba(F_test[te_idx])
        return {
            "macro_f1": float(f1_score(y_use, oof_pred, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y_use, oof_pred)),
            "macro_auroc": float(roc_auc_score(y_use, oof_prob, multi_class="ovr", average="macro")),
        }
    else:
        oof = np.zeros(len(y_use), np.float64)
        for f in np.unique(folds):
            te = folds == f
            oof[te] = fm[int(f)].predict(F_test[te])
        return {
            "r2": float(r2_score(y_use, oof)),
            "spearman": float(spearmanr(y_use, oof).statistic),
            "mae": float(mean_absolute_error(y_use, oof)),
        }


def eval_xgb_split(Xtr, ytr, Xte, yte, kind):
    if kind == "multiclass":
        classes = np.unique(np.concatenate([ytr, yte]))
        c2i = {c: i for i, c in enumerate(classes)}
        ytr_i = np.array([c2i[c] for c in ytr])
        yte_i = np.array([c2i[c] for c in yte])
        clf = make_xgb(kind, seed=0, n_jobs=8).fit(Xtr, ytr_i)
        pred = clf.predict(Xte)
        prob = clf.predict_proba(Xte)
        res = {
            "macro_f1": float(f1_score(yte_i, pred, average="macro")),
            "bal_acc": float(balanced_accuracy_score(yte_i, pred)),
        }
        if len(np.unique(yte_i)) == len(clf.classes_):
            res["macro_auroc"] = float(roc_auc_score(yte_i, prob, multi_class="ovr", average="macro"))
        return res
    m = make_xgb(kind, seed=0, n_jobs=8).fit(Xtr, ytr)
    if kind == "binary":
        return {"auroc": float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))}
    pred = m.predict(Xte)
    return {
        "r2": float(r2_score(yte, pred)),
        "spearman": float(spearmanr(yte, pred).statistic),
        "mae": float(mean_absolute_error(yte, pred)),
    }


def main():
    t0 = time.time()
    from data import Corpus
    C = Corpus(str(ROOT / "data/preprocess/corpus/16S_subj_v1"))
    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_region = dict(zip(runs_df["run"], runs_df["region"]))

    task_dfs = {}
    all_rows_set = set()
    for tname, kind in TASKS:
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["fold_grp"] = df["fold_grp"].astype(int)
        if "split_group" not in df.columns:
            df["split_group"] = df["study"]
        df["region"] = df["run"].map(run_region)
        df["y_val"] = df["y"].astype(int if kind == "binary" else (float if kind == "regression" else str))
        task_dfs[tname] = df
        all_rows_set.update(df["row"].tolist())

    all_rows = np.array(sorted(all_rows_set), dtype=np.int64)
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Loaded corpus & {len(all_rows)} unique rows ({time.time()-t0:.1f}s)", flush=True)

    full_samples = perturb_runs(C, all_rows, mode="none")
    F_full, keep_mask = hybrid_matrices(C, full_samples, keep_mask=None)
    print(f"Hybrid mask kept {int(keep_mask.sum())} features ({time.time()-t0:.1f}s)", flush=True)

    # Fit frozen LR and XGBoost probes ONCE on intact full-depth data
    LR_KEYS = ["pa_hybrid", "rank_hybrid"]
    XGB_KEYS = ["pa_hybrid", "rank_hybrid", "ra_hybrid"]
    probes_lr = {t: {} for t, _ in TASKS}
    probes_xgb = {t: {} for t, _ in TASKS}

    for tname, kind in TASKS:
        df = task_dfs[tname]
        pos = np.array([row2pos[int(r)] for r in df.row])
        y = df["y_val"].to_numpy()
        g = df["split_group"].to_numpy()
        folds = df["fold_grp"].to_numpy()
        for mk in LR_KEYS:
            probes_lr[tname][f"{mk}_lr"] = fit_probes_cv(F_full[mk][pos].astype(np.float64), y, g, folds, kind)
        for mk in XGB_KEYS:
            probes_xgb[tname][f"{mk}_xgb"] = fit_xgb_cv(F_full[mk][pos], y, folds, kind)
        print(f"  fitted full probes for {tname:5s} ({time.time()-t0:.1f}s)", flush=True)

    out = {"depth_thinning": {}, "taxon_dropout": {}, "cross_region": {}}

    # 1. Depth thinning
    print("\n=== DEPTH THINNING ===", flush=True)
    for d in DEPTHS:
        dkey = "full" if d is None else str(d)
        F_pert = F_full if d is None else hybrid_matrices(
            C, perturb_runs(C, all_rows, mode="thin", param=d, seed=100 + d), keep_mask=keep_mask
        )[0]
        out["depth_thinning"][dkey] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            pos = np.array([row2pos[int(r)] for r in df.row])
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in LR_KEYS:
                res[f"{mk}_lr"] = eval_probes_cv(probes_lr[tname][f"{mk}_lr"], F_pert[mk][pos].astype(np.float64), folds, kind)
            for mk in XGB_KEYS:
                res[f"{mk}_xgb"] = eval_xgb_cv(probes_xgb[tname][f"{mk}_xgb"], F_pert[mk][pos], folds, kind)
            out["depth_thinning"][dkey][tname] = res
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            print(f"  depth={dkey:4s} {tname:5s}: " + " | ".join(f"{k}={v[metric]:.4f}" for k, v in res.items()), flush=True)

    # 2. Taxon dropout
    print("\n=== TAXON DROPOUT ===", flush=True)
    for p in DROPS:
        pkey = f"{int(round(p*100))}%"
        F_pert = F_full if p == 0.0 else hybrid_matrices(
            C, perturb_runs(C, all_rows, mode="drop", param=p, seed=200 + int(round(p * 100))), keep_mask=keep_mask
        )[0]
        out["taxon_dropout"][pkey] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            pos = np.array([row2pos[int(r)] for r in df.row])
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in LR_KEYS:
                res[f"{mk}_lr"] = eval_probes_cv(probes_lr[tname][f"{mk}_lr"], F_pert[mk][pos].astype(np.float64), folds, kind)
            for mk in XGB_KEYS:
                res[f"{mk}_xgb"] = eval_xgb_cv(probes_xgb[tname][f"{mk}_xgb"], F_pert[mk][pos], folds, kind)
            out["taxon_dropout"][pkey][tname] = res
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            print(f"  drop={pkey:3s}  {tname:5s}: " + " | ".join(f"{k}={v[metric]:.4f}" for k, v in res.items()), flush=True)

    # 3. Cross-V-region transfer
    print("\n=== CROSS-REGION ===", flush=True)
    for src, dst in [("V3-V4", "V4"), ("V4", "V3-V4")]:
        dir_key = f"{src}_to_{dst}"
        out["cross_region"][dir_key] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            overlap = set(df[df.region == src].study) & set(df[df.region == dst].study)
            tr_df = df[(df.region == src) & (~df.study.isin(overlap))]
            te_df = df[(df.region == dst) & (~df.study.isin(overlap))]
            tr_pos = np.array([row2pos[int(r)] for r in tr_df.row])
            te_pos = np.array([row2pos[int(r)] for r in te_df.row])
            ytr, gtr, yte = tr_df["y_val"].to_numpy(), tr_df["split_group"].to_numpy(), te_df["y_val"].to_numpy()
            methods = {}
            for mk in LR_KEYS:
                methods[f"{mk}_lr"] = eval_split(F_full[mk][tr_pos].astype(np.float64), ytr, gtr, F_full[mk][te_pos].astype(np.float64), yte, kind)
            for mk in XGB_KEYS:
                methods[f"{mk}_xgb"] = eval_xgb_split(F_full[mk][tr_pos], ytr, F_full[mk][te_pos], yte, kind)
            out["cross_region"][dir_key][tname] = {"methods": methods}
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            print(f"  {dir_key:11s} {tname:5s}: " + " | ".join(f"{k}={v[metric]:.4f}" for k, v in methods.items()), flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nDONE wrote {OUT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
