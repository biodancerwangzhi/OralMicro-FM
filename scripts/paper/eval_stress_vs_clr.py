"""Targeted stress tests: OralMicro-FM vs CLR-species under degradation.

Three tests that strip away the mixed-V-region compensation in standard eval:
  A  Paired retrieval (thinned query vs full gallery, no labels)
  B  Cross-V-region transfer + controlled folding drop curve
  C  Depth-thinning retention curve

Usage:  python eval_stress_vs_clr.py --test A,B,C --device cuda
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from paperlib import load, model_run, ROOT  # 同时把 scripts/model 和 paper/bench 加进 sys.path
from data import Corpus
from model import OralFM, collate
from benchlib import load_runs, load_counts, load_names, FEAT, EMB, RES, kind_of, DISEASE

EMB = Path(EMB)
SEED = 42
BENCH_TASKS = Path(os.path.expanduser("~/OralMicro-FM/data/preprocess/bench/tasks"))

# ── data loading ────────────────────────────────────────────

def load_data():
    """Return corpus, bench counts, lineage, region map, depth array."""
    sel = json.load(open(ROOT / "runs_paper/gs/selected.json"))
    run_dir = Path(sel["run"])
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    C = Corpus(str(ROOT / "data/preprocess/corpus/16S_v1"))
    runs = load_runs()
    X_counts = load_counts("species", "base")
    sp_names = load_names("species")
    import pandas as pd
    lineage = pd.read_csv(f"{FEAT}/species_lineage.tsv", sep="\t", keep_default_na=False)
    sp2genus = dict(zip(lineage.species, lineage.genus))
    sp_resolved = dict(zip(lineage.species, lineage.resolved.astype(str) == "True"))
    run2row = {r: i for i, r in enumerate(runs)}
    corpus_row = np.array([C.row_of.get(r, -1) for r in runs])
    region_map = dict(zip(C.runs.run, C.runs.region))
    bench_region = np.array([region_map.get(r, "?") for r in runs])
    bench_depth = X_counts.sum(axis=1)
    return dict(C=C, run_dir=run_dir, runs=runs, X_counts=X_counts, sp_names=sp_names,
                sp2genus=sp2genus, sp_resolved=sp_resolved, run2row=run2row,
                corpus_row=corpus_row, bench_region=bench_region, bench_depth=bench_depth)


def load_fm(run_dir, C, dev, trained=True):
    model, enc, args, C2, ck = load(run_dir, C=C, trained=trained, ckpt="best", dev=str(dev))
    model._d = args.d
    return model, enc


# ── CLR utilities ───────────────────────────────────────────

def build_genus_col_map(sp_names, sp2genus):
    """Map species column index → genus bucket column index."""
    genus_bucket = {}
    for i, name in enumerate(sp_names):
        if name.endswith("(unresolved)"):
            g = name.split("(")[0].strip()
            genus_bucket[g] = i
    col_map = {}
    for i, name in enumerate(sp_names):
        if not name.endswith("(unresolved)"):
            g = sp2genus.get(name, "")
            if g in genus_bucket:
                col_map[i] = genus_bucket[g]
    return col_map


def fold_counts(X, fold_cols, col_map):
    """Fold species columns into genus bucket columns. X is modified in place."""
    X = X.copy()
    for sc in fold_cols:
        gc = col_map.get(sc)
        if gc is not None:
            X[:, gc] += X[:, sc]
        X[:, sc] = 0
    return X


def thin_counts(X, target_depth, rng):
    """Binomial rarefaction to target_depth per sample."""
    X = X.copy()
    for i in range(X.shape[0]):
        total = X[i].sum()
        if total <= target_depth or total == 0:
            continue
        p = target_depth / total
        X[i] = rng.binomial(X[i].astype(np.int64), p).astype(np.float64)
    return X


def clr_transform(X, prev_thresh=0.001):
    """CLR with prevalence filter. Returns (X_clr, mask)."""
    mask = (X > 0).mean(0) >= prev_thresh
    L = np.log(X + 0.5)
    X_clr = L - L.mean(1, keepdims=True)
    return X_clr[:, mask], mask


# ── FM re-embedding ─────────────────────────────────────────

def embed_fm_batch(model, enc, C, corpus_rows, tok_cnt_map, dev, batch_size=128, drop_reg=False):
    """Re-embed runs with modified tok/cnt via monkey-patching C.run_tokens.
    drop_reg: remove the [REG:x] token (prefix position 2) before forward pass."""
    orig_fn = C.run_tokens
    def patched(r):
        if r in tok_cnt_map:
            return tok_cnt_map[r]
        return orig_fn(r)
    C.run_tokens = patched
    try:
        n = len(corpus_rows)
        out = np.zeros((n, model._d), np.float32)
        with torch.no_grad():
            for s in range(0, n, batch_size):
                idx = corpus_rows[s:s+batch_size]
                samples = [enc.encode(int(r)) for r in idx]
                if drop_reg:
                    samples = [{k: np.delete(v, 2) for k, v in d.items()} for d in samples]
                batch = collate(samples)
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    z = model.pool(model(batch), batch)
                out[s:s+len(idx)] = z["mean"].float().cpu().numpy()
    finally:
        C.run_tokens = orig_fn
    return out


def thin_corpus_tokens(C, corpus_rows, target_depth, rng):
    """Thin corpus-level tok/cnt for a set of rows. Returns tok_cnt_map."""
    tok_cnt_map = {}
    for row in corpus_rows:
        tok, cnt = C.run_tokens(int(row))
        tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
        total = cnt.sum()
        if total > target_depth and total > 0:
            p = target_depth / total
            cnt = rng.binomial(cnt, min(p, 1.0))
            keep = cnt > 0
            tok, cnt = tok[keep], cnt[keep]
        tok_cnt_map[int(row)] = (tok, cnt)
    return tok_cnt_map


def fold_corpus_tokens(C, corpus_rows, fold_token_set, rng, fold_frac=1.0):
    """Fold species tokens into genus tokens at corpus level."""
    tok_cnt_map = {}
    for row in corpus_rows:
        tok, cnt = C.run_tokens(int(row))
        tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
        is_fold = C.is_species[tok] & np.isin(tok, list(fold_token_set))
        if fold_frac < 1.0:
            is_fold = is_fold & (rng.random(len(tok)) < fold_frac)
        tok = np.where(is_fold, C.to_genus[tok], tok)
        u, inv = np.unique(tok, return_inverse=True)
        tok = u
        cnt = np.bincount(inv, weights=cnt).astype(np.int64)
        keep = cnt > 0
        tok_cnt_map[int(row)] = (tok[keep], cnt[keep])
    return tok_cnt_map


def embed_fm_rows(model, enc, C, corpus_rows, dev, drop_reg=False, batch_size=128):
    """Embed corpus rows without any token modification (optionally dropping REG token)."""
    n = len(corpus_rows)
    out = np.zeros((n, model._d), np.float32)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = corpus_rows[s:s+batch_size]
            samples = [enc.encode(int(r)) for r in idx]
            if drop_reg:
                samples = [{k: np.delete(v, 2) for k, v in d.items()} for d in samples]
            batch = collate(samples)
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = model.pool(model(batch), batch)
            out[s:s+len(idx)] = z["mean"].float().cpu().numpy()
    return out


# ── linear probe (simplified) ──────────────────────────────

def fit_lr(X_train, y_train, X_test, kind, C_val=1.0):
    """Fit StandardScaler + LR/Ridge, return predictions."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    sc = StandardScaler().fit(X_train)
    if kind == "reg":
        m = Ridge(alpha=C_val).fit(sc.transform(X_train), y_train)
        return m.predict(sc.transform(X_test)), m
    else:
        m = LogisticRegression(C=C_val, max_iter=3000).fit(sc.transform(X_train), y_train)
        if kind == "bin":
            return m.predict_proba(sc.transform(X_test)), m
        return m.predict_proba(sc.transform(X_test)), m


def eval_metric(kind, y_true, y_pred):
    from sklearn.metrics import roc_auc_score, f1_score
    if kind == "bin":
        if y_pred.ndim == 2:
            y_pred = y_pred[:, 1]
        try:
            return roc_auc_score(y_true, y_pred)
        except ValueError:
            return float("nan")
    elif kind == "mc":
        pred = y_pred.argmax(1) if y_pred.ndim == 2 else y_pred
        return f1_score(y_true, pred, average="macro")
    else:
        from sklearn.metrics import mean_absolute_error
        return -mean_absolute_error(y_true, y_pred)


def cosine_retrieval(gallery, queries):
    """Cosine Top-1/5 accuracy and MRR. gallery[i] matches queries[i]."""
    G = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-12)
    Q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12)
    sim = Q @ G.T
    ranks = np.argsort(-sim, axis=1)
    n = len(gallery)
    top1 = top5 = mrr = 0.0
    for i in range(n):
        pos = np.where(ranks[i] == i)[0][0] + 1
        if pos == 1: top1 += 1
        if pos <= 5: top5 += 1
        mrr += 1.0 / pos
    return dict(top1=top1/n, top5=top5/n, mrr=mrr/n)


# ── Stress Test A: Paired Retrieval ─────────────────────────

def stress_a(D, dev):
    print("\n" + "="*60)
    print("TEST A: Paired retrieval (thinned query vs full gallery)")
    print("="*60)
    rng = np.random.default_rng(SEED)

    depth = D["bench_depth"]
    ok = depth >= 10000
    ok_idx = np.where(ok & (D["corpus_row"] >= 0))[0]
    gallery_idx = rng.choice(ok_idx, size=min(2000, len(ok_idx)), replace=False)
    gallery_idx.sort()
    print(f"Gallery: {len(gallery_idx)} runs (depth >= 10000)")

    model, enc = load_fm(D["run_dir"], D["C"], dev, trained=True)
    model_u, enc_u = load_fm(D["run_dir"], D["C"], dev, trained=False)

    # FM gallery: pre-computed full embeddings
    E_fm_full = np.load(EMB / "fm_gs_selected_mean.npy")
    E_un_full = np.load(EMB / "fm_gs_untrained_mean.npy")
    fm_gallery = E_fm_full[gallery_idx]
    un_gallery = E_un_full[gallery_idx]

    # FM query: thin to 500 reads, re-embed
    corpus_rows_g = D["corpus_row"][gallery_idx]
    tcm = thin_corpus_tokens(D["C"], corpus_rows_g, 500, rng)
    fm_query = embed_fm_batch(model, enc, D["C"], corpus_rows_g, tcm, dev)
    un_query = embed_fm_batch(model_u, enc_u, D["C"], corpus_rows_g, tcm, dev)

    # CLR gallery and query
    X_g = D["X_counts"][gallery_idx]
    clr_gal, mask = clr_transform(X_g)
    X_q = thin_counts(X_g, 500, rng)
    clr_que = clr_transform(X_q, prev_thresh=0.0)[0][:, mask]

    results = {}
    for name, gal, que in [("FM", fm_gallery, fm_query),
                           ("Untrained", un_gallery, un_query),
                           ("CLR", clr_gal, clr_que)]:
        r = cosine_retrieval(gal, que)
        results[name] = r
        print(f"  {name:12s}  Top-1={r['top1']:.3f}  Top-5={r['top5']:.3f}  MRR={r['mrr']:.3f}")
    return results


# ── Stress Test B: Cross-region + Folding Curve ─────────────

def stress_b(D, dev):
    print("\n" + "="*60)
    print("TEST B: Cross-V-region transfer + folding drop curve")
    print("="*60)
    import pandas as pd
    rng = np.random.default_rng(SEED)

    model, enc = load_fm(D["run_dir"], D["C"], dev, trained=True)
    model_u, enc_u = load_fm(D["run_dir"], D["C"], dev, trained=False)
    E_fm = np.load(EMB / "fm_gs_selected_mean.npy")
    E_un = np.load(EMB / "fm_gs_untrained_mean.npy")

    col_map = build_genus_col_map(D["sp_names"], D["sp2genus"])

    results = {"B1": {}, "B2": {}}

    # ── B-1: train on V3-V4, test on other regions ──
    print("\n--- B-1: V-region transfer ---")
    for task_name in ["perio", "caries", "site"]:
        task_file = BENCH_TASKS / f"{task_name}.tsv"
        if not task_file.exists():
            continue
        df = pd.read_csv(task_file, sep="\t")
        run2row = D["run2row"]
        df = df[df.run.isin(run2row)]
        df["bench_idx"] = df.run.map(run2row)
        df["region"] = df.run.map(lambda r: D["bench_region"][run2row[r]])
        kind = kind_of(task_name)

        train_mask = df.region == "V3-V4"
        train_idx = df.loc[train_mask, "bench_idx"].values
        y_train = df.loc[train_mask, "y"].values

        if kind != "reg":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder().fit(y_train)
            y_train = le.transform(y_train)

        test_regions = [r for r in df.region.unique()
                        if r != "V3-V4" and (df.region == r).sum() >= 50]

        if len(train_idx) < 50:
            continue

        for feat_name, X_all in [("FM", E_fm), ("Untrained", E_un),
                                  ("CLR", None)]:
            if X_all is None:
                X_clr, clr_mask = clr_transform(D["X_counts"])
                X_tr = X_clr[train_idx]
                y_tr = y_train
            else:
                X_tr = X_all[train_idx]
                y_tr = y_train

            pred_tr, mdl = fit_lr(X_tr, y_tr, X_tr, kind)

            for reg in test_regions:
                te_mask = df.region == reg
                te_idx = df.loc[te_mask, "bench_idx"].values
                y_te = df.loc[te_mask, "y"].values
                if kind != "reg":
                    y_te = le.transform(y_te)

                if X_all is not None:
                    X_te = X_all[te_idx]
                else:
                    X_te = X_clr[te_idx]

                from sklearn.preprocessing import StandardScaler
                sc = StandardScaler().fit(X_tr)
                if kind == "reg":
                    pred = mdl.predict(sc.transform(X_te))
                else:
                    pred = mdl.predict_proba(sc.transform(X_te))
                m = eval_metric(kind, y_te, pred)
                key = f"{task_name}_{reg}"
                results["B1"].setdefault(key, {})[feat_name] = m
                print(f"  {feat_name:12s}  {task_name:8s}  train=V3-V4 → test={reg:8s}  metric={m:.4f}")

    # ── B-2: Controlled folding drop curve ──
    print("\n--- B-2: Folding drop curve (perio) ---")
    task_file = BENCH_TASKS / "perio.tsv"
    if task_file.exists():
        df = pd.read_csv(task_file, sep="\t")
        df = df[df.run.isin(D["run2row"])]
        df["bench_idx"] = df.run.map(D["run2row"])

        fold_col = "fold_grp"
        train_mask = df[fold_col] != 0
        test_mask = df[fold_col] == 0
        train_idx = df.loc[train_mask, "bench_idx"].values
        test_idx = df.loc[test_mask, "bench_idx"].values
        y_train = df.loc[train_mask, "y"].values
        y_test = df.loc[test_mask, "y"].values

        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder().fit(np.concatenate([y_train, y_test]))
        y_train = le.transform(y_train)
        y_test = le.transform(y_test)

        # Build fold-able species list: species that are resolvable in V3-V4
        C = D["C"]
        resolvable_v34 = set()
        if "V3-V4" in C.resolvable:
            mask_r = C.resolvable["V3-V4"]
            for tok_id in range(len(mask_r)):
                if mask_r[tok_id] and C.is_species[tok_id]:
                    resolvable_v34.add(tok_id)
        all_foldable = sorted(resolvable_v34)
        n_foldable = len(all_foldable)
        print(f"  Foldable species tokens: {n_foldable}")

        # Species name → column index
        sp_name2col = {n: i for i, n in enumerate(D["sp_names"])}
        vocab_name = dict(enumerate(C.vocab["name"])) if hasattr(C, "vocab") else {}

        fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        results["B2"] = {"fracs": fracs, "curves": {}}

        for feat_name in ["FM", "Untrained", "CLR"]:
            curve = []
            for frac in fracs:
                n_fold = int(n_foldable * frac)
                fold_tokens = set(rng.choice(all_foldable, size=n_fold, replace=False)) if n_fold > 0 else set()

                if feat_name in ("FM", "Untrained"):
                    is_trained = (feat_name == "FM")
                    mdl_f = model if is_trained else model_u
                    enc_f = enc if is_trained else enc_u
                    E_base = E_fm if is_trained else E_un

                    X_tr = E_base[train_idx]
                    pred_tr, lr_mdl = fit_lr(X_tr, y_train, X_tr, "bin")

                    if frac == 0.0:
                        X_te = E_base[test_idx]
                    else:
                        corpus_rows_te = D["corpus_row"][test_idx]
                        tcm = fold_corpus_tokens(C, corpus_rows_te, fold_tokens, rng)
                        X_te = embed_fm_batch(mdl_f, enc_f, C, corpus_rows_te, tcm, dev)

                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(X_tr)
                    pred = lr_mdl.predict_proba(sc.transform(X_te))
                    m = eval_metric("bin", y_test, pred)
                else:
                    # CLR: fold count matrix
                    X_train_counts = D["X_counts"][train_idx]
                    X_test_counts = D["X_counts"][test_idx]

                    clr_tr, clr_mask = clr_transform(X_train_counts)
                    pred_tr, lr_mdl = fit_lr(clr_tr, y_train, clr_tr, "bin")

                    if frac == 0.0:
                        X_test_clr = clr_transform(X_test_counts, prev_thresh=0.0)[0][:, clr_mask]
                    else:
                        fold_col_idx = []
                        for tok_id in fold_tokens:
                            name = vocab_name.get(tok_id, "")
                            if name in sp_name2col:
                                fold_col_idx.append(sp_name2col[name])
                        X_folded = fold_counts(X_test_counts, fold_col_idx, col_map)
                        X_test_clr = clr_transform(X_folded, prev_thresh=0.0)[0][:, clr_mask]

                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(clr_tr)
                    pred = lr_mdl.predict_proba(sc.transform(X_test_clr))
                    m = eval_metric("bin", y_test, pred)

                curve.append(m)
                print(f"  {feat_name:12s}  fold={frac:.0%}  AUROC={m:.4f}")
            results["B2"]["curves"][feat_name] = curve

    # ── B-2R: Realistic per-region deterministic folding ──
    print("\n--- B-2R: Realistic V-region folding (eHOMD rates) ---")
    C = D["C"]
    TARGET_REGIONS = ["V4", "V1-V2", "V3", "V1-V3"]
    B2R_TASKS = ["perio", "caries", "oscc"]
    results["B2R"] = {}

    for task_name in B2R_TASKS:
        task_file = BENCH_TASKS / f"{task_name}.tsv"
        if not task_file.exists():
            continue
        import pandas as pd
        df = pd.read_csv(task_file, sep="\t")
        df = df[df.run.isin(D["run2row"])]
        df["bench_idx"] = df.run.map(D["run2row"])
        kind = kind_of(task_name)

        fold_col = "fold_grp"
        train_mask = df[fold_col] != 0
        test_mask = df[fold_col] == 0
        train_idx = df.loc[train_mask, "bench_idx"].values
        test_idx = df.loc[test_mask, "bench_idx"].values
        y_train = df.loc[train_mask, "y"].values
        y_test = df.loc[test_mask, "y"].values

        if kind != "reg":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder().fit(np.concatenate([y_train, y_test]))
            y_train_enc = le.transform(y_train)
            y_test_enc = le.transform(y_test)
        else:
            y_train_enc, y_test_enc = y_train, y_test

        task_res = {}
        for feat_name in ["FM", "Untrained", "CLR"]:
            feat_res = {}

            if feat_name in ("FM", "Untrained"):
                is_tr = (feat_name == "FM")
                E_base = E_fm if is_tr else E_un
                mdl_f = model if is_tr else model_u
                enc_f = enc if is_tr else enc_u
                X_tr = E_base[train_idx]
                _, lr_mdl = fit_lr(X_tr, y_train_enc, X_tr, kind)
                from sklearn.preprocessing import StandardScaler
                sc = StandardScaler().fit(X_tr)

                m_full = eval_metric(kind, y_test_enc,
                                     lr_mdl.predict_proba(sc.transform(E_base[test_idx]))
                                     if kind != "reg" else lr_mdl.predict(sc.transform(E_base[test_idx])))
                feat_res["none"] = m_full

                for region in TARGET_REGIONS:
                    if region not in C.resolvable:
                        continue
                    res_mask = C.resolvable[region]
                    fold_tokens = set()
                    for tid in range(len(res_mask)):
                        if C.is_species[tid] and not res_mask[tid]:
                            fold_tokens.add(tid)

                    corpus_rows_te = D["corpus_row"][test_idx]
                    tcm = fold_corpus_tokens(C, corpus_rows_te, fold_tokens, rng)
                    X_te = embed_fm_batch(mdl_f, enc_f, C, corpus_rows_te, tcm, dev)
                    pred = lr_mdl.predict_proba(sc.transform(X_te)) if kind != "reg" else lr_mdl.predict(sc.transform(X_te))
                    m = eval_metric(kind, y_test_enc, pred)
                    feat_res[region] = m
                    pct = m / m_full * 100 if m_full > 0 else 0
                    print(f"  {feat_name:12s}  {task_name:8s}  fold={region:8s}  AUROC={m:.4f}  retain={pct:.1f}%")
            else:
                X_train_counts = D["X_counts"][train_idx]
                X_test_counts = D["X_counts"][test_idx]
                clr_tr, clr_mask = clr_transform(X_train_counts)
                _, lr_mdl = fit_lr(clr_tr, y_train_enc, clr_tr, kind)
                from sklearn.preprocessing import StandardScaler
                sc = StandardScaler().fit(clr_tr)

                X_test_clr_full = clr_transform(X_test_counts, prev_thresh=0.0)[0][:, clr_mask]
                m_full = eval_metric(kind, y_test_enc,
                                     lr_mdl.predict_proba(sc.transform(X_test_clr_full))
                                     if kind != "reg" else lr_mdl.predict(sc.transform(X_test_clr_full)))
                feat_res["none"] = m_full

                sp_name2col = {n: i for i, n in enumerate(D["sp_names"])}
                vocab_name = dict(enumerate(C.vocab["name"])) if hasattr(C, "vocab") else {}

                for region in TARGET_REGIONS:
                    if region not in C.resolvable:
                        continue
                    res_mask = C.resolvable[region]
                    fold_col_idx = []
                    for tid in range(len(res_mask)):
                        if C.is_species[tid] and not res_mask[tid]:
                            name = vocab_name.get(tid, "")
                            if name in sp_name2col:
                                fold_col_idx.append(sp_name2col[name])
                    X_folded = fold_counts(X_test_counts, fold_col_idx, col_map)
                    X_test_clr = clr_transform(X_folded, prev_thresh=0.0)[0][:, clr_mask]
                    pred = lr_mdl.predict_proba(sc.transform(X_test_clr)) if kind != "reg" else lr_mdl.predict(sc.transform(X_test_clr))
                    m = eval_metric(kind, y_test_enc, pred)
                    feat_res[region] = m
                    pct = m / m_full * 100 if m_full > 0 else 0
                    print(f"  {feat_name:12s}  {task_name:8s}  fold={region:8s}  AUROC={m:.4f}  retain={pct:.1f}%")

            task_res[feat_name] = feat_res
        results["B2R"][task_name] = task_res

    # ── B-1F: Cross-region transfer fixes ──
    # Fix a: drop [REG:x] token + per-region mean centering
    # Fix b: probe-time fold augmentation (fold_p=0.25 on V3-V4 training set)
    print("\n--- B-1F: Cross-region transfer fixes ---")
    results["B1F"] = {}
    B1F_TASKS = ["perio", "caries"]

    for task_name in B1F_TASKS:
        task_file = BENCH_TASKS / f"{task_name}.tsv"
        if not task_file.exists():
            continue
        import pandas as pd
        df = pd.read_csv(task_file, sep="\t")
        run2row = D["run2row"]
        df = df[df.run.isin(run2row)]
        df["bench_idx"] = df.run.map(run2row)
        df["region"] = df.run.map(lambda r: D["bench_region"][run2row[r]])
        kind = kind_of(task_name)

        train_mask = df.region == "V3-V4"
        train_idx = df.loc[train_mask, "bench_idx"].values
        y_train = df.loc[train_mask, "y"].values

        if kind != "reg":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder().fit(y_train)
            y_train_enc = le.transform(y_train)
        else:
            y_train_enc = y_train

        test_regions = [r for r in df.region.unique()
                        if r != "V3-V4" and (df.region == r).sum() >= 50]
        if len(train_idx) < 50 or not test_regions:
            continue

        task_res = {}

        # --- Fix a: REG-mask + region centering ---
        corpus_rows_tr = D["corpus_row"][train_idx]
        E_tr_noreg = embed_fm_rows(model, enc, C, corpus_rows_tr, dev, drop_reg=True)
        E_tr_noreg_centered = E_tr_noreg - E_tr_noreg.mean(0)

        _, lr_fix_a = fit_lr(E_tr_noreg_centered, y_train_enc, E_tr_noreg_centered, kind)
        from sklearn.preprocessing import StandardScaler
        sc_a = StandardScaler().fit(E_tr_noreg_centered)

        for reg in test_regions:
            te_mask = df.region == reg
            te_idx = df.loc[te_mask, "bench_idx"].values
            y_te = df.loc[te_mask, "y"].values
            if kind != "reg":
                y_te_enc = le.transform(y_te)
            else:
                y_te_enc = y_te

            corpus_rows_te = D["corpus_row"][te_idx]
            E_te_noreg = embed_fm_rows(model, enc, C, corpus_rows_te, dev, drop_reg=True)
            E_te_noreg_centered = E_te_noreg - E_te_noreg.mean(0)

            pred = lr_fix_a.predict_proba(sc_a.transform(E_te_noreg_centered)) if kind != "reg" else lr_fix_a.predict(sc_a.transform(E_te_noreg_centered))
            m = eval_metric(kind, y_te_enc, pred)
            key = f"{task_name}_{reg}"
            task_res.setdefault(key, {})["FM_fix_a"] = m
            orig = results["B1"].get(key, {}).get("FM", 0)
            print(f"  FM_fix_a     {task_name:8s}  V3-V4→{reg:8s}  metric={m:.4f}  (was {orig:.4f})")

        # --- Fix b: probe-time fold augmentation ---
        # Re-embed V3-V4 training samples with fold_p=0.25 stochastic folding
        fold_p = 0.25
        v34_res_mask = C.resolvable.get("V3-V4", None)
        if v34_res_mask is not None:
            foldable_v34 = set()
            for tid in range(len(v34_res_mask)):
                if C.is_species[tid] and v34_res_mask[tid]:
                    foldable_v34.add(tid)

            tcm_aug = fold_corpus_tokens(C, corpus_rows_tr, foldable_v34, rng, fold_frac=fold_p)
            E_tr_aug = embed_fm_batch(model, enc, C, corpus_rows_tr, tcm_aug, dev)

            E_tr_combined = np.concatenate([E_fm[train_idx], E_tr_aug], axis=0)
            y_combined = np.concatenate([y_train_enc, y_train_enc], axis=0)
            _, lr_fix_b = fit_lr(E_tr_combined, y_combined, E_tr_combined, kind)
            sc_b = StandardScaler().fit(E_tr_combined)

            for reg in test_regions:
                te_mask = df.region == reg
                te_idx = df.loc[te_mask, "bench_idx"].values
                y_te = df.loc[te_mask, "y"].values
                if kind != "reg":
                    y_te_enc = le.transform(y_te)
                else:
                    y_te_enc = y_te

                X_te = E_fm[te_idx]
                pred = lr_fix_b.predict_proba(sc_b.transform(X_te)) if kind != "reg" else lr_fix_b.predict(sc_b.transform(X_te))
                m = eval_metric(kind, y_te_enc, pred)
                key = f"{task_name}_{reg}"
                task_res.setdefault(key, {})["FM_fix_b"] = m
                orig = results["B1"].get(key, {}).get("FM", 0)
                print(f"  FM_fix_b     {task_name:8s}  V3-V4→{reg:8s}  metric={m:.4f}  (was {orig:.4f})")

        results["B1F"][task_name] = task_res

    return results


# ── Stress Test C: Depth Thinning Retention ──────────────

def stress_c(D, dev):
    print("\n" + "="*60)
    print("TEST C: Depth-thinning retention curves")
    print("="*60)
    import pandas as pd
    rng = np.random.default_rng(SEED)

    model, enc = load_fm(D["run_dir"], D["C"], dev, trained=True)
    model_u, enc_u = load_fm(D["run_dir"], D["C"], dev, trained=False)
    E_fm = np.load(EMB / "fm_gs_selected_mean.npy")
    E_un = np.load(EMB / "fm_gs_untrained_mean.npy")

    col_map = build_genus_col_map(D["sp_names"], D["sp2genus"])
    C = D["C"]
    depths = [2000, 1000, 500, 200]
    tasks = ["perio", "caries", "oscc", "site"]
    results = {}

    for task_name in tasks:
        task_file = BENCH_TASKS / f"{task_name}.tsv"
        if not task_file.exists():
            continue
        df = pd.read_csv(task_file, sep="\t")
        df = df[df.run.isin(D["run2row"])]
        df["bench_idx"] = df.run.map(D["run2row"])
        kind = kind_of(task_name)

        fold_col = "fold_grp"
        if fold_col not in df.columns:
            continue
        train_mask = df[fold_col] != 0
        test_mask = df[fold_col] == 0
        train_idx = df.loc[train_mask, "bench_idx"].values
        test_idx = df.loc[test_mask, "bench_idx"].values
        y_train = df.loc[train_mask, "y"].values
        y_test = df.loc[test_mask, "y"].values

        if kind != "reg":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder().fit(np.concatenate([y_train, y_test]))
            y_train = le.transform(y_train)
            y_test = le.transform(y_test)

        print(f"\n--- {task_name} (train={len(train_idx)}, test={len(test_idx)}) ---")
        task_res = {"depths": depths, "curves": {}}

        for feat_name in ["FM", "Untrained", "CLR"]:
            is_trained = (feat_name == "FM")

            if feat_name in ("FM", "Untrained"):
                E_base = E_fm if is_trained else E_un
                mdl_f = model if is_trained else model_u
                enc_f = enc if is_trained else enc_u
                X_tr = E_base[train_idx]
            else:
                X_clr_tr, clr_mask = clr_transform(D["X_counts"][train_idx])
                X_tr = X_clr_tr

            pred_tr, lr_mdl = fit_lr(X_tr, y_train, X_tr, kind)

            # Full-depth baseline
            if feat_name in ("FM", "Untrained"):
                X_te_full = E_base[test_idx]
            else:
                X_te_full = clr_transform(D["X_counts"][test_idx], prev_thresh=0.0)[0][:, clr_mask]

            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(X_tr)
            if kind == "reg":
                pred_full = lr_mdl.predict(sc.transform(X_te_full))
            else:
                pred_full = lr_mdl.predict_proba(sc.transform(X_te_full))
            m_full = eval_metric(kind, y_test, pred_full)

            curve = []
            for depth in depths:
                if feat_name in ("FM", "Untrained"):
                    corpus_rows_te = D["corpus_row"][test_idx]
                    tcm = thin_corpus_tokens(C, corpus_rows_te, depth, rng)
                    X_te = embed_fm_batch(mdl_f, enc_f, C, corpus_rows_te, tcm, dev)
                else:
                    X_thin = thin_counts(D["X_counts"][test_idx], depth, rng)
                    X_te = clr_transform(X_thin, prev_thresh=0.0)[0][:, clr_mask]

                if kind == "reg":
                    pred = lr_mdl.predict(sc.transform(X_te))
                else:
                    pred = lr_mdl.predict_proba(sc.transform(X_te))
                m = eval_metric(kind, y_test, pred)
                retention = m / m_full if m_full != 0 else float("nan")
                curve.append(dict(depth=depth, metric=m, retention=retention))
                print(f"  {feat_name:12s}  depth={depth:5d}  metric={m:.4f}  retention={retention:.3f}")

            task_res["curves"][feat_name] = curve
            task_res.setdefault("full", {})[feat_name] = m_full
        results[task_name] = task_res

    return results


# ── main ─────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="A,B,C", help="comma-separated: A,B,C")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    tests = [t.strip().upper() for t in args.test.split(",")]
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    print("Loading data...")
    t0 = time.time()
    D = load_data()
    print(f"Data loaded in {time.time()-t0:.1f}s  ({len(D['runs'])} runs, {D['X_counts'].shape[1]} species cols)")

    all_results = {}
    for t in tests:
        t1 = time.time()
        if t == "A":
            all_results["A"] = stress_a(D, dev)
        elif t == "B":
            all_results["B"] = stress_b(D, dev)
        elif t == "C":
            all_results["C"] = stress_c(D, dev)
        else:
            print(f"Unknown test: {t}")
            continue
        print(f"Test {t} done in {time.time()-t1:.1f}s")

    out = Path(os.path.expanduser("~/OralMicro-FM/bench/results"))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stress_vs_clr.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out / 'stress_vs_clr.json'}")


if __name__ == "__main__":
    main()
