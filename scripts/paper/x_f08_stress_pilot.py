"""Figure 3 (f05_stress) stress-test script on final selected model (d512_l12_h8).

Evaluates real-world deployment robustness vs CLR baselines (species, genus, hybrid) and untrained control
across 4 core tasks (site, perio, oscc, age) from 16S_subj_v1 (zero lockbox), using the EXACT same linear-probe
protocol as Fig. 2 (scripts/paper/bench/probe.py):
  - Inner 3-fold GroupKFold (by split_group) selects L2 regularization C in [1e-3, 1e-2, 1e-1, 1.0]
    (Ridge alpha in [1, 10, 100, 1000, 10000] for age) on intact full-depth training folds only.
  - The resulting fold probes are frozen and reused across all perturbed test folds.
  - CLR baselines follow probe.py: log(X + 0.5) centered across all columns, filtered at prevalence >= 0.001.

Tests:
  1. Sequencing depth thinning (full, 2500, 1000, 500, 250 reads): train on full, test on thinned (fold_grp CV)
  2. Random taxon dropout (0%, 25%, 50%, 75%): train on 0%, test on dropped (fold_grp CV)
  3. Cross-V-region zero-shot transfer (V3-V4 -> V4 and V4 -> V3-V4), excluding studies present in both regions

Usage (LAN, env fm-bench):
  python scripts/paper/x_f08_stress_pilot.py --device cuda
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
ALT_SEL = ROOT / "models/oralmicro_fm"
OUT = ROOT / "runs_paper/f08/pilot_stress.json"

TASKS = [
    ("site", "multiclass"),
    ("perio", "binary"),
    ("oscc", "binary"),
    ("age", "regression"),
]
DEPTHS = [None, 2500, 1000, 500, 250]
DROPS = [0.0, 0.25, 0.50, 0.75]
GRID = {"cls": [1e-3, 1e-2, 1e-1, 1.0], "reg": [1e0, 1e1, 1e2, 1e3, 1e4]}
CLR_PREV = 0.001


def encode_custom(enc, row, tok, cnt, depth):
    c = enc.c
    tok = np.asarray(tok, np.int64)
    cnt = np.asarray(cnt, np.int64)
    depth = max(int(depth), 1)
    if enc.tax == "genus":
        tok = c.to_genus[tok]
    elif enc.tax == "species":
        keep = c.is_species[tok]
        tok, cnt = tok[keep], cnt[keep]
    if enc.tax != "species" and len(tok):
        u, inv = np.unique(tok, return_inverse=True)
        tok, cnt = u, np.bincount(inv, weights=cnt).astype(np.int64)
    tie = tok / c.V
    o = np.lexsort((tie, -cnt, ~c.is_species[tok])) if enc.sp_first else np.lexsort((tie, -cnt))
    tok, cnt = tok[o], cnt[o]
    prefix = [enc.cls, c.modal[row]]
    if enc.use_tech:
        t = list(c.tech[row])
        name = DEPTH_NAMES[int(np.searchsorted(DEPTH_EDGES, depth, side="right"))]
        dt = c.id.get(f"[DEPTH:{name}]")
        if dt is not None and len(t) > 3:
            t[3] = dt
        prefix += t
    room = enc.max_len - len(prefix)
    n = min(len(tok), room)
    tok, cnt = tok[:n], cnt[:n]
    b = enc._bins(cnt, depth) if enc.has_bin else np.zeros(n, np.int64)
    pos = np.arange(1, n + 1) if enc.has_pos else np.zeros(n, np.int64)
    P = len(prefix)
    return {
        "id": np.concatenate([prefix, tok]).astype(np.int64),
        "bin": np.concatenate([np.zeros(P, np.int64), b]),
        "pos": np.concatenate([np.zeros(P, np.int64), pos]),
        "is_tax": np.concatenate([np.zeros(P, bool), np.ones(n, bool)]),
    }


def perturb_runs(C, rows, mode="none", param=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for r in rows:
        tok, cnt = C.run_tokens(int(r))
        tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
        depth = int(C.runs.depth.iloc[int(r)])
        tot = int(cnt.sum())
        if mode == "thin" and param is not None and tot > param:
            p = cnt / float(tot)
            k = rng.multinomial(int(param), p)
            m = k > 0
            if m.sum() >= 1:
                tok, cnt = tok[m], k[m].astype(np.int64)
                depth = max(1, int(round(depth * (k.sum() / float(tot)))))
        elif mode == "drop" and param is not None and param > 0 and len(tok) > 2:
            keep = rng.random(len(tok)) >= param
            if keep.sum() < 2:
                # keep top 2 by count so sample is non-empty
                top2 = np.argsort(-cnt)[:2]
                keep[top2] = True
            tok, cnt = tok[keep], cnt[keep]
            depth = max(1, int(cnt.sum()))
        out.append((int(r), tok, cnt, depth))
    return out


@torch.no_grad()
def embed_perturbed(model, enc, samples, dev, bs=64):
    xs = [encode_custom(enc, r, tok, cnt, depth) for (r, tok, cnt, depth) in samples]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s:s + bs]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = model(b)
            z = model.pool(h, b)["mean"]
        parts.append(z.float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def clr_from_samples(C, samples, kind="species", keep_mask=None, prev=CLR_PREV):
    if kind == "species":
        taxa = np.where(C.is_taxon & C.is_species)[0]
    elif kind == "genus":
        taxa = np.where(C.is_taxon & ~C.is_species)[0]
    else:
        taxa = np.where(C.is_taxon)[0]
    col = -np.ones(C.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    X = np.zeros((len(samples), len(taxa)), np.float64)
    for i, (_, tok, cnt, _) in enumerate(samples):
        if kind == "genus":
            tok = C.to_genus[tok]
        cc = col[tok]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], cnt[m])
    if keep_mask is None:
        keep_mask = (X > 0).mean(axis=0) >= prev
    # Match probe.py exactly: center log(X + 0.5) over ALL columns, then slice prevalence mask
    lg = np.log(X + 0.5)
    X_clr = (lg - lg.mean(axis=1, keepdims=True))[:, keep_mask]
    return X_clr, keep_mask


def score_inner(Xtr, ytr, gtr, kind, val):
    """Match scripts/paper/bench/probe.py inner 3-fold GroupKFold C/alpha selection."""
    s = []
    ng = len(np.unique(gtr))
    inner = (GroupKFold(min(3, ng)).split(Xtr, ytr, gtr) if ng >= 2
             else KFold(3, shuffle=True, random_state=0).split(Xtr))
    for a, b in inner:
        if kind != "regression" and len(np.unique(ytr[a])) < len(np.unique(ytr)):
            continue
        sc = StandardScaler().fit(Xtr[a])
        m = (Ridge(alpha=val) if kind == "regression"
             else LogisticRegression(C=val, max_iter=3000))
        m.fit(sc.transform(Xtr[a]), ytr[a])
        Xb = sc.transform(Xtr[b])
        if kind == "regression":
            s.append(-mean_absolute_error(ytr[b], m.predict(Xb)))
        elif kind == "binary":
            if len(np.unique(ytr[b])) == 2:
                s.append(roc_auc_score(ytr[b], m.predict_proba(Xb)[:, 1]))
        else:
            s.append(f1_score(ytr[b], m.predict(Xb), average="macro"))
    return float(np.mean(s)) if s else -np.inf


def fit_single_probe(Xtr, ytr, gtr, kind):
    grid = GRID["reg" if kind == "regression" else "cls"]
    best = max(grid, key=lambda v: score_inner(Xtr, ytr, gtr, kind, v))
    sc = StandardScaler().fit(Xtr)
    m = (Ridge(alpha=best) if kind == "regression"
         else LogisticRegression(C=best, max_iter=3000))
    m.fit(sc.transform(Xtr), ytr)
    return sc, m, best


def eval_split(Xtr, ytr, gtr, Xte, yte, kind):
    if kind == "multiclass":
        classes = np.unique(np.concatenate([ytr, yte]))
        c2i = {c: i for i, c in enumerate(classes)}
        ytr_i = np.array([c2i[c] for c in ytr])
        yte_i = np.array([c2i[c] for c in yte])
        sc, clf, best = fit_single_probe(Xtr, ytr_i, gtr, kind)
        Xte_s = sc.transform(Xte)
        pred = clf.predict(Xte_s)
        prob = clf.predict_proba(Xte_s)
        res = {
            "macro_f1": float(f1_score(yte_i, pred, average="macro")),
            "bal_acc": float(balanced_accuracy_score(yte_i, pred)),
            "C": float(best),
        }
        if len(np.unique(yte_i)) == len(clf.classes_):
            res["macro_auroc"] = float(roc_auc_score(yte_i, prob, multi_class="ovr", average="macro"))
        return res
    sc, model, best = fit_single_probe(Xtr, ytr, gtr, kind)
    Xte_s = sc.transform(Xte)
    if kind == "binary":
        p = model.predict_proba(Xte_s)[:, 1]
        return {"auroc": float(roc_auc_score(yte, p)), "C": float(best)}
    pred = model.predict(Xte_s)
    rho = float(spearmanr(yte, pred).statistic)
    return {
        "r2": float(r2_score(yte, pred)),
        "spearman": rho,
        "mae": float(mean_absolute_error(yte, pred)),
        "alpha": float(best),
    }


def fit_probes_cv(F_full, y, g, folds, kind, n_jobs=5):
    """Fit one frozen inner-CV-tuned linear probe per outer fold on intact full-depth data."""
    classes = None
    y_use = y
    if kind == "multiclass":
        classes = np.unique(y)
        c2i = {c: i for i, c in enumerate(classes)}
        y_use = np.array([c2i[c] for c in y])
    ufolds = [int(f) for f in np.unique(folds)]

    def _fit_one(f):
        tr = folds != f
        return f, fit_single_probe(F_full[tr], y_use[tr], g[tr], kind)

    results = Parallel(n_jobs=min(n_jobs, len(ufolds)))(delayed(_fit_one)(f) for f in ufolds)
    fold_models = {f: res for f, res in results}
    cs = [float(fold_models[f][2]) for f in ufolds]
    return {"fold_models": fold_models, "classes": classes, "y_use": y_use, "Cs": cs}


def eval_probes_cv(probes, F_test, folds, kind):
    """Evaluate frozen full-depth fold probes on any perturbed test features."""
    y_use = probes["y_use"]
    fold_models = probes["fold_models"]
    if kind == "binary":
        oof = np.zeros(len(y_use), np.float64)
        for f in np.unique(folds):
            te = folds == f
            sc, clf, _ = fold_models[int(f)]
            oof[te] = clf.predict_proba(sc.transform(F_test[te]))[:, 1]
        return {"auroc": float(roc_auc_score(y_use, oof)), "Cs": probes["Cs"]}
    elif kind == "multiclass":
        ncls = len(probes["classes"])
        oof_pred = np.zeros(len(y_use), np.int64)
        oof_prob = np.zeros((len(y_use), ncls), np.float64)
        for f in np.unique(folds):
            te_idx = np.where(folds == f)[0]
            sc, clf, _ = fold_models[int(f)]
            Xte_s = sc.transform(F_test[te_idx])
            oof_pred[te_idx] = clf.predict(Xte_s)
            oof_prob[np.ix_(te_idx, clf.classes_.astype(int))] = clf.predict_proba(Xte_s)
        return {
            "macro_f1": float(f1_score(y_use, oof_pred, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y_use, oof_pred)),
            "macro_auroc": float(roc_auc_score(y_use, oof_prob, multi_class="ovr", average="macro")),
            "Cs": probes["Cs"],
        }
    else:
        oof = np.zeros(len(y_use), np.float64)
        for f in np.unique(folds):
            te = folds == f
            sc, reg, _ = fold_models[int(f)]
            oof[te] = reg.predict(sc.transform(F_test[te]))
        return {
            "r2": float(r2_score(y_use, oof)),
            "spearman": float(spearmanr(y_use, oof).statistic),
            "mae": float(mean_absolute_error(y_use, oof)),
            "alphas": probes["Cs"],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.model_dir:
        sel = Path(a.model_dir)
        ckpt = a.ckpt or ("last" if (sel / "last.pt").exists() else "best")
    elif (SEL / "last.pt").exists():
        sel, ckpt = SEL, "last"
    else:
        sel, ckpt = ALT_SEL, "best"
    print(f"Loading model from {sel} ({ckpt}.pt) on {dev}...", flush=True)
    model, enc, args, C, _ = PL.load(sel, ckpt=ckpt, dev=dev)
    unt = PL.load(sel, C=C, ckpt=ckpt, trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_region = dict(zip(runs_df["run"], runs_df["region"]))

    # Load all 4 tasks and collect unique union of rows
    task_dfs = {}
    all_rows_set = set()
    for tname, kind in TASKS:
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["fold_grp"] = df["fold_grp"].astype(int)
        if "split_group" not in df.columns:
            df["split_group"] = df["study"]
        df["region"] = df["run"].map(run_region)
        if kind == "binary":
            df["y_val"] = df["y"].astype(int)
        elif kind == "regression":
            df["y_val"] = df["y"].astype(float)
        else:
            df["y_val"] = df["y"].astype(str)
        task_dfs[tname] = df
        all_rows_set.update(df["row"].tolist())
        print(f"Task {tname:5s}: n={len(df)}, studies={df.study.nunique()}, "
              f"V3-V4={(df.region=='V3-V4').sum()}, V4={(df.region=='V4').sum()}", flush=True)

    all_rows = np.array(sorted(all_rows_set), dtype=np.int64)
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Total unique rows across 4 tasks: {len(all_rows)}", flush=True)

    # Helper to compute all 5 representations for a perturbed sample list
    keep_masks = {}

    def compute_reps(samples, fit_masks=False):
        reps = {
            "oralfm": embed_perturbed(model, enc, samples, dev, bs=a.batch),
            "untrained": embed_perturbed(unt, enc, samples, dev, bs=a.batch),
        }
        for k in ("species", "genus", "hybrid"):
            X, km = clr_from_samples(C, samples, kind=k, keep_mask=None if fit_masks else keep_masks[k])
            if fit_masks:
                keep_masks[k] = km
            reps[f"clr_{k}"] = X
        return reps

    # Full (unperturbed) features
    print(f"\nComputing FULL features ({time.time()-t0:.1f}s)...", flush=True)
    full_samples = perturb_runs(C, all_rows, mode="none")
    F_full = compute_reps(full_samples, fit_masks=True)
    print(f"FULL features done ({time.time()-t0:.1f}s)", flush=True)

    # Fit frozen inner-CV-tuned probes ONCE on intact full-depth data (exact probe.py protocol)
    print(f"\nFitting frozen full-depth probes with inner GroupKFold CV ({time.time()-t0:.1f}s)...", flush=True)
    frozen_probes = {}
    for tname, kind in TASKS:
        df = task_dfs[tname]
        pos = np.array([row2pos[int(r)] for r in df.row])
        y = df["y_val"].to_numpy()
        g = df["split_group"].to_numpy()
        folds = df["fold_grp"].to_numpy()
        frozen_probes[tname] = {}
        for mk in F_full:
            frozen_probes[tname][mk] = fit_probes_cv(F_full[mk][pos], y, g, folds, kind)
        print(f"  fitted {tname:5s} probes: FM Cs={frozen_probes[tname]['oralfm']['Cs']}, "
              f"CLRsp Cs={frozen_probes[tname]['clr_species']['Cs']} ({time.time()-t0:.1f}s)", flush=True)

    out = {
        "model": str(sel),
        "ckpt": ckpt,
        "probe_protocol": "inner_3fold_GroupKFold_split_group_aligned_with_probe_py",
        "clr_prev": CLR_PREV,
        "depth_thinning": {},
        "taxon_dropout": {},
        "cross_region": {},
    }

    # ============================================================
    # 1. DEPTH THINNING
    # ============================================================
    print("\n=== TEST 1: SEQUENCING DEPTH THINNING ===", flush=True)
    for d in DEPTHS:
        dkey = "full" if d is None else str(d)
        if d is None:
            F_pert = F_full
        else:
            s_pert = perturb_runs(C, all_rows, mode="thin", param=d, seed=100 + d)
            F_pert = compute_reps(s_pert, fit_masks=False)
        out["depth_thinning"][dkey] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            pos = np.array([row2pos[int(r)] for r in df.row])
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in F_full:
                res[mk] = eval_probes_cv(frozen_probes[tname][mk], F_pert[mk][pos], folds, kind)
            out["depth_thinning"][dkey][tname] = res
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            print(f"  depth={dkey:4s} {tname:5s} ({metric:11s}): "
                  f"FM={res['oralfm'][metric]:.3f} CLRsp={res['clr_species'][metric]:.3f} "
                  f"CLRgn={res['clr_genus'][metric]:.3f} CLRhyb={res['clr_hybrid'][metric]:.3f} "
                  f"Unt={res['untrained'][metric]:.3f}", flush=True)

    # ============================================================
    # 2. RANDOM TAXON DROPOUT
    # ============================================================
    print("\n=== TEST 2: RANDOM TAXON DROPOUT ===", flush=True)
    for p in DROPS:
        pkey = f"{int(round(p*100))}%"
        if p == 0.0:
            F_pert = F_full
        else:
            s_pert = perturb_runs(C, all_rows, mode="drop", param=p, seed=200 + int(round(p * 100)))
            F_pert = compute_reps(s_pert, fit_masks=False)
        out["taxon_dropout"][pkey] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            pos = np.array([row2pos[int(r)] for r in df.row])
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in F_full:
                res[mk] = eval_probes_cv(frozen_probes[tname][mk], F_pert[mk][pos], folds, kind)
            out["taxon_dropout"][pkey][tname] = res
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            print(f"  drop={pkey:3s} {tname:5s} ({metric:11s}): "
                  f"FM={res['oralfm'][metric]:.3f} CLRsp={res['clr_species'][metric]:.3f} "
                  f"CLRgn={res['clr_genus'][metric]:.3f} CLRhyb={res['clr_hybrid'][metric]:.3f} "
                  f"Unt={res['untrained'][metric]:.3f}", flush=True)

    # ============================================================
    # 3. CROSS-V-REGION ZERO-SHOT TRANSFER (V3-V4 <-> V4)
    # ============================================================
    print("\n=== TEST 3: CROSS-V-REGION ZERO-SHOT TRANSFER ===", flush=True)
    for src, dst in [("V3-V4", "V4"), ("V4", "V3-V4")]:
        dir_key = f"{src}_to_{dst}"
        out["cross_region"][dir_key] = {}
        for tname, kind in TASKS:
            df = task_dfs[tname]
            st_src = set(df[df.region == src].study)
            st_dst = set(df[df.region == dst].study)
            overlap = st_src & st_dst
            tr_df = df[(df.region == src) & (~df.study.isin(overlap))]
            te_df = df[(df.region == dst) & (~df.study.isin(overlap))]
            if len(tr_df) < 30 or len(te_df) < 30:
                continue
            if kind != "regression" and (tr_df["y_val"].nunique() < 2 or te_df["y_val"].nunique() < 2):
                continue
            tr_pos = np.array([row2pos[int(r)] for r in tr_df.row])
            te_pos = np.array([row2pos[int(r)] for r in te_df.row])
            ytr = tr_df["y_val"].to_numpy()
            gtr = tr_df["split_group"].to_numpy()
            yte = te_df["y_val"].to_numpy()
            res = {"n_tr": int(len(tr_df)), "n_te": int(len(te_df)),
                   "n_st_tr": int(tr_df.study.nunique()), "n_st_te": int(te_df.study.nunique()),
                   "n_overlap_excluded": int(len(overlap)), "methods": {}}
            for mk in F_full:
                res["methods"][mk] = eval_split(F_full[mk][tr_pos], ytr, gtr, F_full[mk][te_pos], yte, kind)
            out["cross_region"][dir_key][tname] = res
            metric = "macro_auroc" if kind == "multiclass" else ("auroc" if kind == "binary" else "spearman")
            m = res["methods"]
            print(f"  {dir_key:11s} {tname:5s} (tr={res['n_tr']}/{res['n_st_tr']}st, te={res['n_te']}/{res['n_st_te']}st): "
                  f"FM={m['oralfm'][metric]:.3f} CLRsp={m['clr_species'][metric]:.3f} "
                  f"CLRgn={m['clr_genus'][metric]:.3f} CLRhyb={m['clr_hybrid'][metric]:.3f} "
                  f"Unt={m['untrained'][metric]:.3f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_F08_PILOT", flush=True)


if __name__ == "__main__":
    main()
