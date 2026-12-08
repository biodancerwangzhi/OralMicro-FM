"""Figure 8 stress-test pilot on final selected model (runs_paper/gs_spf/s2/d512_l12_h8, last.pt).

Evaluates real-world deployment robustness vs CLR baselines (species, genus, hybrid) and untrained control
across 4 core tasks (site, perio, oscc, age) from 16S_subj_v1 (zero lockbox):
  1. Sequencing depth thinning (full, 2500, 1000, 500, 250 reads): train on full, test on thinned (fold_grp CV)
  2. Random taxon dropout (0%, 25%, 50%, 75%): train on 0%, test on dropped (fold_grp CV)
  3. Cross-V-region zero-shot transfer (V3-V4 -> V4 and V4 -> V3-V4), excluding studies present in both regions

Usage (LAN, env fm-bench):
  python scripts/paper/x_f08_stress_pilot.py --device cuda
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f08/pilot_stress.json"

TASKS = [
    ("site", "multiclass"),
    ("perio", "binary"),
    ("oscc", "binary"),
    ("age", "regression"),
]
DEPTHS = [None, 2500, 1000, 500, 250]
DROPS = [0.0, 0.25, 0.50, 0.75]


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
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def clr_from_samples(C, samples, kind="species", keep_mask=None):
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
        keep_mask = (X > 0).mean(axis=0) >= 0.01
    Xk = X[:, keep_mask] + 0.5
    lg = np.log(Xk)
    return lg - lg.mean(axis=1, keepdims=True), keep_mask


def eval_split(Xtr, ytr, Xte, yte, kind):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    if kind == "binary":
        clf = LogisticRegression(C=0.01, max_iter=1000)
        clf.fit(Xtr_s, ytr)
        p = clf.predict_proba(Xte_s)[:, 1]
        return {"auroc": float(roc_auc_score(yte, p))}
    elif kind == "multiclass":
        clf = LogisticRegression(C=0.01, max_iter=1000)
        clf.fit(Xtr_s, ytr)
        pred = clf.predict(Xte_s)
        prob = clf.predict_proba(Xte_s)
        # align classes if test misses a class
        f1 = float(f1_score(yte, pred, average="macro"))
        res = {"macro_f1": f1}
        if len(np.unique(yte)) == len(clf.classes_):
            res["macro_auroc"] = float(roc_auc_score(yte, prob, multi_class="ovr", average="macro"))
        return res
    else:
        reg = Ridge(alpha=1000.0)
        reg.fit(Xtr_s, ytr)
        pred = reg.predict(Xte_s)
        rho = float(spearmanr(yte, pred).statistic)
        return {"r2": float(r2_score(yte, pred)), "spearman": rho}


def eval_cv_train_full_test_pert(F_full, F_test, y, folds, kind):
    if kind == "binary":
        oof = np.zeros(len(y), np.float64)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            sc = StandardScaler()
            clf = LogisticRegression(C=0.01, max_iter=1000)
            clf.fit(sc.fit_transform(F_full[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(F_test[te]))[:, 1]
        return {"auroc": float(roc_auc_score(y, oof))}
    elif kind == "multiclass":
        classes = np.unique(y)
        c2i = {c: i for i, c in enumerate(classes)}
        yi = np.array([c2i[c] for c in y])
        oof_pred = np.zeros(len(y), np.int64)
        oof_prob = np.zeros((len(y), len(classes)), np.float64)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            sc = StandardScaler()
            clf = LogisticRegression(C=0.01, max_iter=1000)
            clf.fit(sc.fit_transform(F_full[tr]), yi[tr])
            oof_pred[te] = clf.predict(sc.transform(F_test[te]))
            oof_prob[te] = clf.predict_proba(sc.transform(F_test[te]))
        return {
            "macro_f1": float(f1_score(yi, oof_pred, average="macro")),
            "macro_auroc": float(roc_auc_score(yi, oof_prob, multi_class="ovr", average="macro")),
        }
    else:
        oof = np.zeros(len(y), np.float64)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            sc = StandardScaler()
            reg = Ridge(alpha=1000.0)
            reg.fit(sc.fit_transform(F_full[tr]), y[tr])
            oof[te] = reg.predict(sc.transform(F_test[te]))
        return {"r2": float(r2_score(y, oof)), "spearman": float(spearmanr(y, oof).statistic)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_region = dict(zip(runs_df["run"], runs_df["region"]))

    # Load all 4 tasks and collect unique union of rows
    task_dfs = {}
    all_rows_set = set()
    for tname, kind in TASKS:
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["fold_grp"] = df["fold_grp"].astype(int)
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
            "oralfm": embed_perturbed(model, enc, samples, dev),
            "untrained": embed_perturbed(unt, enc, samples, dev),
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

    out = {"model": str(SEL), "ckpt": "last", "depth_thinning": {}, "taxon_dropout": {}, "cross_region": {}}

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
            y = df["y_val"].to_numpy()
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in F_full:
                res[mk] = eval_cv_train_full_test_pert(F_full[mk][pos], F_pert[mk][pos], y, folds, kind)
            out["depth_thinning"][dkey][tname] = res
            metric = "macro_f1" if kind == "multiclass" else ("auroc" if kind == "binary" else "r2")
            print(f"  depth={dkey:4s} {tname:5s} ({metric:8s}): "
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
            y = df["y_val"].to_numpy()
            folds = df["fold_grp"].to_numpy()
            res = {}
            for mk in F_full:
                res[mk] = eval_cv_train_full_test_pert(F_full[mk][pos], F_pert[mk][pos], y, folds, kind)
            out["taxon_dropout"][pkey][tname] = res
            metric = "macro_f1" if kind == "multiclass" else ("auroc" if kind == "binary" else "r2")
            print(f"  drop={pkey:3s} {tname:5s} ({metric:8s}): "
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
            yte = te_df["y_val"].to_numpy()
            res = {"n_tr": int(len(tr_df)), "n_te": int(len(te_df)),
                   "n_st_tr": int(tr_df.study.nunique()), "n_st_te": int(te_df.study.nunique()),
                   "n_overlap_excluded": int(len(overlap)), "methods": {}}
            for mk in F_full:
                res["methods"][mk] = eval_split(F_full[mk][tr_pos], ytr, F_full[mk][te_pos], yte, kind)
            out["cross_region"][dir_key][tname] = res
            metric = "macro_f1" if kind == "multiclass" else ("auroc" if kind == "binary" else "r2")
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
