"""Step 2: Strict 235-unseen-BioProject evaluation comparing OralMicro-FM vs CLR, RF, and XGBoost."""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path("/mnt/e/OralMicro-FM")
TASKS = ["perio", "caries", "oscc", "ibd", "covid", "hiv", "site", "sex", "age"]
ORAL3 = ["perio", "caries", "oscc"]
SYS3 = ["ibd", "covid", "hiv"]


def load_bench_counts(kind):
    fdir = ROOT / "data/preprocess/bench/feat"
    runs = [l.strip() for l in open(fdir / "runs.txt") if l.strip()]
    z = np.load(fdir / f"{kind}_counts.npz")
    shape = tuple(z["shape"])
    X = np.zeros(shape, dtype=np.float64)
    X[np.repeat(np.arange(shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    return runs, X


def make_features(unseen_runs):
    runs_b, Xsp_all = load_bench_counts("species")
    _, Xgn_all = load_bench_counts("genus")
    # Prevalence mask computed across full bench (same as Table S2: 954 species)
    keep_sp = (Xsp_all > 0).mean(0) >= 0.001
    keep_gn = (Xgn_all > 0).mean(0) >= 0.001
    r2i = {r: i for i, r in enumerate(runs_b)}
    idx = np.array([r2i[r] for r in unseen_runs], dtype=np.int64)

    Xsp = Xsp_all[idx]
    Lsp = np.log(Xsp + 0.5)
    clr_sp = (Lsp - Lsp.mean(1, keepdims=True))[:, keep_sp].astype(np.float32)
    ra_sp = (Xsp / np.maximum(Xsp.sum(1, keepdims=True), 1.0))[:, keep_sp].astype(np.float32)

    Xgn = Xgn_all[idx]
    Lgn = np.log(Xgn + 0.5)
    clr_gn = (Lgn - Lgn.mean(1, keepdims=True))[:, keep_gn].astype(np.float32)

    emb = np.load(ROOT / "runs_paper/f04/unseen235_oralfm_emb.npy").astype(np.float32)
    return {"oralfm": emb, "clr_sp": clr_sp, "ra_sp": ra_sp, "clr_gn": clr_gn}


def make_folds(y, groups, kind):
    ng = len(np.unique(groups))
    n_splits = min(5, ng)
    if kind == "reg":
        splitter = GroupKFold(n_splits=n_splits)
        folds = np.zeros(len(y), dtype=int)
        for f, (_, te) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            folds[te] = f
        return folds, n_splits
    # For classification, try StratifiedGroupKFold so every fold has all classes if possible
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    folds = np.zeros(len(y), dtype=int)
    for f, (_, te) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        folds[te] = f
    return folds, n_splits


def eval_lr(X, y, groups, folds, n_splits, kind, n_cls):
    if kind == "reg":
        oof = np.zeros(len(y), dtype=np.float64)
        for f in range(n_splits):
            tr, te = folds != f, folds == f
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            ng_tr = len(np.unique(groups[tr]))
            gkf = GroupKFold(n_splits=min(3, ng_tr))
            best_a, best_s = 100.0, -1e9
            for a in [1.0, 10.0, 100.0, 1000.0, 10000.0]:
                ss = [spearmanr(y[tr][iva], Ridge(alpha=a).fit(Xtr[itr], y[tr][itr]).predict(Xtr[iva])).statistic
                      for itr, iva in gkf.split(Xtr, y[tr], groups[tr])]
                if np.nanmean(ss) > best_s:
                    best_s, best_a = np.nanmean(ss), a
            oof[te] = Ridge(alpha=best_a).fit(Xtr, y[tr]).predict(Xte)
        return oof
    oof = np.zeros((len(y), n_cls), dtype=np.float64)
    for f in range(n_splits):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ng_tr = len(np.unique(groups[tr]))
        k_in = min(3, ng_tr)
        best_c, best_s = 0.1, -1e9
        if k_in >= 2:
            gkf = StratifiedGroupKFold(n_splits=k_in)
            for c in [1e-3, 1e-2, 1e-1, 1.0]:
                ss = []
                for itr, iva in gkf.split(Xtr, y[tr], groups[tr]):
                    if len(np.unique(y[tr][itr])) < n_cls or len(np.unique(y[tr][iva])) < 2:
                        continue
                    clf = LogisticRegression(C=c, max_iter=1000).fit(Xtr[itr], y[tr][itr])
                    if kind == "bin":
                        ss.append(roc_auc_score(y[tr][iva], clf.predict_proba(Xtr[iva])[:, 1]))
                    else:
                        ss.append(balanced_accuracy_score(y[tr][iva], clf.predict(Xtr[iva])))
                if ss and np.mean(ss) > best_s:
                    best_s, best_c = np.mean(ss), c
        oof[te] = LogisticRegression(C=best_c, max_iter=1000).fit(Xtr, y[tr]).predict_proba(Xte)
    return oof


def eval_tree(X, y, folds, n_splits, kind, n_cls, learner):
    if kind == "reg":
        oof = np.zeros(len(y), dtype=np.float64)
        for f in range(n_splits):
            tr, te = folds != f, folds == f
            if learner == "rf":
                m = RandomForestRegressor(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=16, random_state=f)
            else:
                m = XGBRegressor(tree_method="hist", n_estimators=400, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.5, n_jobs=16, random_state=f, verbosity=0)
            oof[te] = m.fit(X[tr], y[tr]).predict(X[te])
        return oof
    oof = np.zeros((len(y), n_cls), dtype=np.float64)
    for f in range(n_splits):
        tr, te = folds != f, folds == f
        if learner == "rf":
            m = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=16, random_state=f)
        else:
            obj = "binary:logistic" if kind == "bin" else "multi:softprob"
            m = XGBClassifier(tree_method="hist", n_estimators=400, learning_rate=0.05, max_depth=6,
                              subsample=0.8, colsample_bytree=0.5, objective=obj, n_jobs=16, random_state=f, verbosity=0)
        oof[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])
    return oof


def score_oof(y, oof, studies, kind):
    if kind == "reg":
        return float(spearmanr(y, oof).statistic), None
    if kind == "mc":
        return float(balanced_accuracy_score(y, oof.argmax(1))), None
    auc = float(roc_auc_score(y, oof[:, 1]))
    ws = []
    for s in np.unique(studies):
        m = studies == s
        if len(np.unique(y[m])) == 2:
            ws.append((s, float(roc_auc_score(y[m], oof[m, 1]))))
    return auc, ws


def main():
    t0 = time.time()
    unseen_runs = [l.strip() for l in open(ROOT / "runs_paper/f04/unseen235_runs.txt") if l.strip()]
    r2i = {r: i for i, r in enumerate(unseen_runs)}
    unseen_set = set(unseen_runs)

    print(f"Loading features for {len(unseen_runs)} unseen-BioProject runs...", flush=True)
    F = make_features(unseen_runs)
    tdir = ROOT / "data/preprocess/bench/tasks"

    methods = [
        ("oralfm_lr", "OralMicro-FM (frozen + LR)"),
        ("ra_xgb", "Species RA + XGBoost"),
        ("clr_xgb", "Species CLR + XGBoost"),
        ("clr_sp_lr", "Species CLR + LR"),
        ("ra_rf", "Species RA + Random Forest"),
        ("clr_rf", "Species CLR + Random Forest"),
        ("clr_gn_lr", "Genus CLR + LR"),
    ]
    scores = {k: {} for k, _ in methods}
    ws_scores = {k: {} for k, _ in methods}
    ws_per_study = {k: {} for k, _ in methods}
    task_meta = {}

    for t in TASKS:
        df = pd.read_csv(tdir / f"{t}.tsv", sep="\t", dtype=str)
        df = df[df["run"].isin(unseen_set)].reset_index(drop=True)
        idx = np.array([r2i[r] for r in df["run"]], dtype=np.int64)
        studies = df["study"].to_numpy()
        groups = df["split_group"].to_numpy() if "split_group" in df.columns else studies
        if t == "age":
            kind, n_cls, y = "reg", 0, df["y"].astype(float).to_numpy()
        elif t == "site":
            classes = sorted(df["y"].unique())
            kind, n_cls, y = "mc", len(classes), df["y"].map({c: i for i, c in enumerate(classes)}).to_numpy(int)
        else:
            classes = sorted(df["y"].unique())
            kind, n_cls, y = "bin", 2, df["y"].map({c: i for i, c in enumerate(classes)}).to_numpy(int)

        folds, n_splits = make_folds(y, groups, kind)
        task_meta[t] = {"n": int(len(df)), "n_studies": int(df["study"].nunique()), "n_splits": int(n_splits)}

        oofs = {
            "oralfm_lr": eval_lr(F["oralfm"][idx], y, groups, folds, n_splits, kind, n_cls),
            "clr_sp_lr": eval_lr(F["clr_sp"][idx], y, groups, folds, n_splits, kind, n_cls),
            "clr_gn_lr": eval_lr(F["clr_gn"][idx], y, groups, folds, n_splits, kind, n_cls),
            "ra_xgb": eval_tree(F["ra_sp"][idx], y, folds, n_splits, kind, n_cls, "xgb"),
            "clr_xgb": eval_tree(F["clr_sp"][idx], y, folds, n_splits, kind, n_cls, "xgb"),
            "ra_rf": eval_tree(F["ra_sp"][idx], y, folds, n_splits, kind, n_cls, "rf"),
            "clr_rf": eval_tree(F["clr_sp"][idx], y, folds, n_splits, kind, n_cls, "rf"),
        }
        for k, _ in methods:
            sc, ws = score_oof(y, oofs[k], studies, kind)
            scores[k][t] = sc
            if ws is not None:
                ws_scores[k][t] = float(np.mean([v for _, v in ws]))
                ws_per_study[k][t] = dict(ws)
        print(
            f"  {t:7s} (n={len(df):4d}, st={df.study.nunique():3d}, k={n_splits}): "
            f"FM={scores['oralfm_lr'][t]:.3f} | CLR={scores['clr_sp_lr'][t]:.3f} | "
            f"RA+XGB={scores['ra_xgb'][t]:.3f} | CLR+XGB={scores['clr_xgb'][t]:.3f} | RA+RF={scores['ra_rf'][t]:.3f}",
            flush=True,
        )

    print("\n=== STRICT 235 UNSEEN BIOPROJECTS SUMMARY (9 TASKS) ===")
    header = f"{'Method':28s} | {'Mean9':>6s} | {'Oral3':>6s} | " + " ".join(f"{t:>6s}" for t in TASKS)
    print(header)
    print("-" * len(header))
    for k, lab in methods:
        m9 = np.mean([scores[k][t] for t in TASKS])
        o3 = np.mean([scores[k][t] for t in ORAL3])
        print(f"{lab:28s} | {m9:6.4f} | {o3:6.4f} | " + " ".join(f"{scores[k][t]:6.3f}" for t in TASKS))

    print("\n=== STRICT UNSEEN BIOPROJECTS WITHIN-STUDY AUROC (6 DISEASES) ===")
    h2 = f"{'Method':28s} | {'Oral3':>6s} | {'Sys3':>6s} | {'All6':>6s} | " + " ".join(f"{t:>6s}" for t in ORAL3 + SYS3)
    print(h2)
    print("-" * len(h2))
    for k, lab in methods:
        o3 = np.mean([ws_scores[k][t] for t in ORAL3])
        s3 = np.mean([ws_scores[k][t] for t in SYS3])
        a6 = (o3 + s3) / 2.0
        print(f"{lab:28s} | {o3:6.4f} | {s3:6.4f} | {a6:6.4f} | " + " ".join(f"{ws_scores[k][t]:6.3f}" for t in ORAL3 + SYS3))

    # Paired Wilcoxon across individual unseen disease studies (FM vs CLR, FM vs RA+XGB)
    ws_tests = {}
    for pool_name, tlist in [("oral3_unseen_studies", ORAL3), ("all6_unseen_studies", ORAL3 + SYS3)]:
        fm_v, cl_v, xg_v = [], [], []
        for t in tlist:
            for s in sorted(ws_per_study["oralfm_lr"][t]):
                fm_v.append(ws_per_study["oralfm_lr"][t][s])
                cl_v.append(ws_per_study["clr_sp_lr"][t][s])
                xg_v.append(ws_per_study["ra_xgb"][t][s])
        fm_v, cl_v, xg_v = np.array(fm_v), np.array(cl_v), np.array(xg_v)
        p_cl = float(wilcoxon(fm_v, cl_v).pvalue)
        p_xg = float(wilcoxon(fm_v, xg_v).pvalue)
        ws_tests[pool_name] = {
            "n_studies": len(fm_v),
            "fm_mean": float(fm_v.mean()),
            "clr_mean": float(cl_v.mean()),
            "ra_xgb_mean": float(xg_v.mean()),
            "fm_wins_vs_clr": int((fm_v > cl_v).sum()),
            "p_vs_clr": p_cl,
            "fm_wins_vs_ra_xgb": int((fm_v > xg_v).sum()),
            "p_vs_ra_xgb": p_xg,
        }
        print(f"  {pool_name} (n={len(fm_v)}): FM={fm_v.mean():.4f} vs CLR={cl_v.mean():.4f} (wins={(fm_v>cl_v).sum()}/{len(fm_v)}, P={p_cl:.3e}) | vs RA+XGB={xg_v.mean():.4f} (wins={(fm_v>xg_v).sum()}/{len(fm_v)}, P={p_xg:.3e})")

    out = {
        "n_unseen_bioprojects": 235,
        "n_unseen_runs": len(unseen_runs),
        "task_meta": task_meta,
        "scores_grp": scores,
        "within_study_auroc": ws_scores,
        "within_study_paired_tests": ws_tests,
    }
    p_out = ROOT / "runs_paper/f04/f04_unseen235_eval.json"
    json.dump(out, open(p_out, "w"), indent=2)
    print(f"\nSaved {p_out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
