"""Figure 5 rehearsal (cross-modality 16S -> Metagenome / WGS) on final gs_spf model.

Not official paper results — rehearsal only to decide Figure 5's panels.
Never reads old runs/, never touches lockbox, no training.

Steps (--only func,transfer,recover):
  func     16S -> HUMAnN 3.9 functional prediction (409 pathways + 5,838 KOs)
           on 442 unique biological samples across 10 studies (LOSO CV).
  transfer 16S-trained linear probe -> WGS zero-shot test (site, sex, age)
           using gs_spf (fm_spf_sel_mean / rb_gsspf_m015_mean) vs controls.
  recover  Zero-shot WGS masked species recovery (top-10 accuracy, species-only
           masking, matching Fig 3c) on 1,000 WGS_985_test runs.

usage (LAN, env fm-bench):
  python scripts/paper/x_f05_rehearsal.py --device cpu --only func,transfer,recover
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import Corpus, ROOT, collate  # noqa: E402
import f03_pretrain_run as F  # noqa: E402
import probe  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
WGS = ROOT / "data/preprocess/corpus/WGS_985_test"
FUNC_DIR = ROOT / "data/preprocess/func/tables"
B16, BW = ROOT / "bench", ROOT / "bench/wgs"
BD16, BWD = bench_data(B16), bench_data(BW)
OUT = ROOT / "runs_paper/x_f05_rehearsal"


def dump(obj, name):
    p = OUT / name
    json.dump(obj, open(p, "w"), indent=1)
    print(f"wrote {p}", flush=True)


@torch.no_grad()
def embed(model, enc, rows, dev, batch=128):
    out = []
    for s in range(0, len(rows), batch):
        b = {k: v.to(dev) for k, v in collate([enc.encode(int(r)) for r in rows[s:s + batch]]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model.pool(model(b), b)["mean"]
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def clr(X, keep=None, pseudo=0.5):
    L = np.log(X + pseudo)
    L = L - L.mean(1, keepdims=True)
    return L if keep is None else L[:, keep]


def token_counts(C, rows, mode="species"):
    """Extract taxon counts from corpus C for given rows.
    mode='species': species tokens only (810); mode='genus': all taxa folded to genus.
    """
    if mode == "species":
        taxa = np.where(C.is_species)[0]
        col = -np.ones(C.V, np.int64)
        col[taxa] = np.arange(len(taxa))
        X = np.zeros((len(rows), len(taxa)), np.float64)
        for i, r in enumerate(rows):
            tok, cnt = C.run_tokens(int(r))
            tok = tok.astype(np.int64)
            m = C.is_species[tok]
            np.add.at(X[i], col[tok[m]], cnt[m])
        return X
    elif mode == "genus":
        taxa = np.where(C.is_taxon & ~C.is_species)[0]
        # also include any genus target of to_genus
        g_ids = np.unique(C.to_genus[C.is_taxon])
        g_ids = g_ids[g_ids >= 0]
        col = -np.ones(C.V, np.int64)
        col[g_ids] = np.arange(len(g_ids))
        X = np.zeros((len(rows), len(g_ids)), np.float64)
        for i, r in enumerate(rows):
            tok, cnt = C.run_tokens(int(r))
            tok = tok.astype(np.int64)
            m = C.is_taxon[tok]
            g = C.to_genus[tok[m]]
            ok = g >= 0
            np.add.at(X[i], col[g[ok]], cnt[m][ok])
        return X
    raise ValueError(mode)


def _svd_ridge_fit_predict(Xtr, Ytr, Xte, alphas):
    """Exact multi-output Ridge with intercept via a single SVD of centered Xtr.
    Returns dict {alpha: Yte_pred}.
    """
    xm = Xtr.mean(0, keepdims=True)
    ym = Ytr.mean(0, keepdims=True)
    Xc = Xtr - xm
    Yc = Ytr - ym
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc  # (r, P)
    Xte_V = (Xte - xm) @ Vt.T  # (n_te, r)
    s2 = s * s
    preds = {}
    for a in alphas:
        # W = V @ diag(s / (s^2 + a)) @ UtY -> Xte_c @ W = Xte_V @ (scale[:, None] * UtY)
        scale = s / (s2 + float(a))
        preds[float(a)] = Xte_V @ (scale[:, None] * UtY) + ym
    return preds


def ridge_loso_multi(X, Y, groups, alphas=np.logspace(-2, 4, 13)):
    """Multi-output Ridge with LOSO outer CV and nested GroupKFold inner alpha selection."""
    N, P = Y.shape
    pred = np.zeros((N, P), np.float64)
    uniq_g = np.unique(groups)
    alphas = [float(a) for a in alphas]
    for g in uniq_g:
        te = groups == g
        tr = ~te
        Xtr, Xte = X[tr], X[te]
        Ytr = Y[tr]
        gtr = groups[tr]

        # Standardize on train only
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)

        # Nested inner CV for alpha via SVD (one SVD per inner split evaluates all alphas)
        n_inner = min(5, len(np.unique(gtr)))
        gkf = GroupKFold(n_splits=n_inner)
        mse_sum = {a: 0.0 for a in alphas}
        for itr, iva in gkf.split(Xtr_s, Ytr, gtr):
            p_dict = _svd_ridge_fit_predict(Xtr_s[itr], Ytr[itr], Xtr_s[iva], alphas)
            Yva = Ytr[iva]
            for a in alphas:
                mse_sum[a] += float(np.mean((Yva - p_dict[a]) ** 2))
        best_a = min(alphas, key=lambda a: mse_sum[a])
        pred[te] = _svd_ridge_fit_predict(Xtr_s, Ytr, Xte_s, [best_a])[best_a]
    return pred


def eval_multi(Y_true, Y_pred, names, mask=None):
    """Per-feature Spearman rho & R2, plus per-sample profile Spearman rho."""
    if mask is not None:
        Yt, Yp = Y_true[mask], Y_pred[mask]
    else:
        Yt, Yp = Y_true, Y_pred
    P = Yt.shape[1]
    rhos = np.zeros(P)
    r2s = np.zeros(P)
    for j in range(P):
        if np.std(Yt[:, j]) < 1e-12 or np.std(Yp[:, j]) < 1e-12:
            rhos[j] = np.nan
            r2s[j] = np.nan
        else:
            rhos[j] = spearmanr(Yt[:, j], Yp[:, j])[0]
            r2s[j] = r2_score(Yt[:, j], Yp[:, j])
    ok = ~np.isnan(rhos)
    sample_rhos = np.array([spearmanr(Yt[i], Yp[i])[0] for i in range(len(Yt))])
    order = np.argsort(-np.nan_to_num(rhos, nan=-9.0))
    top10 = [(names[j], round(float(rhos[j]), 4), round(float(r2s[j]), 4)) for j in order[:10]]
    return dict(
        n_samples=int(len(Yt)),
        n_targets=int(ok.sum()),
        rho_median=float(np.nanmedian(rhos)),
        rho_mean=float(np.nanmean(rhos)),
        rho_gt_03=float(np.mean(rhos[ok] > 0.3)),
        rho_gt_05=float(np.mean(rhos[ok] > 0.5)),
        r2_median=float(np.nanmedian(r2s)),
        r2_mean=float(np.nanmean(r2s)),
        sample_rho_median=float(np.nanmedian(sample_rhos)),
        top10=top10,
    )


# ---------------------------------------------------------------- 1. 16S -> HUMAnN 3.9 function
def step_func(dev):
    print("\n=== STEP 1: 16S -> HUMAnN 3.9 Functional Prediction ===", flush=True)
    model, enc16, args, C16, _ = PL.load(SEL, ckpt="last", dev=dev)
    un = PL.load(SEL, C=C16, trained=False, seed=0, dev=dev)[0]

    fruns = pd.read_csv(FUNC_DIR / "runs.tsv", sep="\t")
    # Deduplicate to unique biological sample (keep highest reads_to_humann)
    fruns = fruns.sort_values("reads_to_humann", ascending=False).drop_duplicates("sample").reset_index(drop=True)

    # Resolve run_16s (handle ';' separated paired 16S runs) and check qc == 1 in 16S_subj_v1
    qc_ok = set(C16.runs.loc[C16.runs.qc == 1, "run"])
    resolved_16s, resolved_split, keep_idx = [], [], []
    for idx, row in fruns.iterrows():
        cands = str(row["run_16s"]).split(";")
        splits = str(row["split_16s"]).split(";")
        picked = None
        for r16, sp in zip(cands, splits):
            if r16 in qc_ok:
                picked = (r16, sp)
                break
        if picked is not None:
            resolved_16s.append(picked[0])
            resolved_split.append(picked[1])
            keep_idx.append(idx)

    df = fruns.iloc[keep_idx].copy().reset_index(drop=True)
    df["run_16s_clean"] = resolved_16s
    df["split_16s_clean"] = resolved_split
    rows_16s = np.array([C16.row_of[r] for r in df["run_16s_clean"]])
    studies = df["study"].to_numpy()
    is_heldout = (df["split_16s_clean"] == "heldout").to_numpy()
    print(f"func: {len(df)} unique samples across {df.study.nunique()} studies "
          f"(heldout={int(is_heldout.sum())}, val={int((df.split_16s_clean=='val').sum())}, "
          f"train={int((df.split_16s_clean=='train').sum())})", flush=True)

    # Compute 16S features
    t0 = time.time()
    X_fm = embed(model, enc16, rows_16s, dev).astype(np.float64)
    X_un = embed(un, enc16, rows_16s, dev).astype(np.float64)
    print(f"func: embedded {len(rows_16s)} 16S runs (oralfm + untrained) in {time.time()-t0:.1f}s", flush=True)

    sp_cnt = token_counts(C16, rows_16s, "species")
    gn_cnt = token_counts(C16, rows_16s, "genus")
    sp_keep = (sp_cnt > 0).mean(0) >= 0.01
    gn_keep = (gn_cnt > 0).mean(0) >= 0.01
    X_clr_sp = clr(sp_cnt, sp_keep)
    X_clr_gn = clr(gn_cnt, gn_keep)
    X_pres_sp = (sp_cnt[:, sp_keep] > 0).astype(np.float64)

    # Reference ceiling: WGS MetaPhlAn 4 species CLR from the SAME WGS sample
    mpa = pd.read_csv(FUNC_DIR / "mpa_species_relab.tsv.gz", sep="\t", index_col=0)
    mpa_mat = mpa[df["run"].tolist()].T.to_numpy(dtype=np.float64)
    mpa_keep = (mpa_mat > 0).mean(0) >= 0.01
    X_wgs_mpa = clr(mpa_mat, mpa_keep, pseudo=1e-4)

    feats = {
        "oralfm": X_fm,
        "untrained": X_un,
        "clr_species": X_clr_sp,
        "clr_genus": X_clr_gn,
        "pres_species": X_pres_sp,
        "wgs_mpa_clr": X_wgs_mpa,
    }
    print("func: feature dims:", {k: v.shape[1] for k, v in feats.items()}, flush=True)

    out = {
        "n_samples": int(len(df)),
        "n_heldout": int(is_heldout.sum()),
        "n_studies": int(df.study.nunique()),
        "studies": df.groupby(["study", "split_16s_clean"]).size().reset_index(name="n").to_dict("records"),
        "feature_dims": {k: int(v.shape[1]) for k, v in feats.items()},
        "targets": {},
    }

    for tname, fname, top_k in [
        ("pathways", "pathabundance.tsv.gz", 50),
        ("ko", "ko_rpk.tsv.gz", 200),
    ]:
        tbl = pd.read_csv(FUNC_DIR / fname, sep="\t", index_col=0)
        mat = tbl[df["run"].tolist()].T.to_numpy(dtype=np.float64)  # (N, F)
        rel = mat / np.maximum(mat.sum(1, keepdims=True), 1e-12)
        prev = (mat > 0).mean(0)
        keep = prev >= 0.20
        names_all = tbl.index.to_numpy()[keep].tolist()
        Y_all = np.log10(rel[:, keep] + 1e-5)

        # Also top-K most abundant among prevalent
        mean_ab = rel[:, keep].mean(0)
        top_idx = np.argsort(-mean_ab)[:min(top_k, len(names_all))]

        print(f"\nfunc [{tname}]: total={tbl.shape[0]}, prev>=20%={len(names_all)}, top_k={len(top_idx)}", flush=True)
        res_t = {"n_total": int(tbl.shape[0]), "n_prev20": int(len(names_all)), "top_k": int(len(top_idx)), "features": {}}
        for fk, X in feats.items():
            t1 = time.time()
            pred = ridge_loso_multi(X, Y_all, studies)
            ev_all = eval_multi(Y_all, pred, names_all)
            ev_ho = eval_multi(Y_all, pred, names_all, mask=is_heldout)
            ev_top = eval_multi(Y_all[:, top_idx], pred[:, top_idx], [names_all[i] for i in top_idx])
            ev_top_ho = eval_multi(Y_all[:, top_idx], pred[:, top_idx], [names_all[i] for i in top_idx], mask=is_heldout)
            res_t["features"][fk] = {
                "all_prev20": ev_all,
                "heldout_prev20": ev_ho,
                "all_top": ev_top,
                "heldout_top": ev_top_ho,
            }
            print(
                f"  {fk:13s} | prev20 ALL rho={ev_all['rho_median']:.3f} R2={ev_all['r2_median']:.3f} (>0.5: {100*ev_all['rho_gt_05']:.1f}%) "
                f"| HO rho={ev_ho['rho_median']:.3f} R2={ev_ho['r2_median']:.3f} "
                f"| top{top_k} HO rho={ev_top_ho['rho_median']:.3f} R2={ev_top_ho['r2_median']:.3f} ({time.time()-t1:.1f}s)",
                flush=True,
            )
        out["targets"][tname] = res_t
    dump(out, "func.json")


# ---------------------------------------------------------------- 2. 16S -> WGS phenotype transfer
def load_feat(B, kind):
    z = np.load(bench_data(B) / f"feat/{kind}_counts.npz")
    shape = tuple(z["shape"])
    X = np.zeros(shape)
    X[np.repeat(np.arange(shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    names = [l.rstrip("\n") for l in open(bench_data(B) / f"feat/{kind}_names.txt") if l.strip()]
    assert len(names) == shape[1]
    return X, names


def runs_of(B):
    return [l.strip() for l in open(bench_data(B) / "feat/runs.txt") if l.strip()]


def score(kind, y, p):
    if kind == "reg":
        return dict(spearman=float(spearmanr(y, p)[0]), mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)),
                    bias=float(np.mean(p - y)))
    return dict(auroc=float(roc_auc_score(y, p[:, 1])), bal_acc=float(balanced_accuracy_score(y, p.argmax(1))),
                pred_pos=float((p.argmax(1) == 1).mean()), true_pos=float(np.mean(y)))


def step_transfer(dev):
    print("\n=== STEP 2: 16S -> WGS Phenotype Transfer (gs_spf) ===", flush=True)
    r16, rw = runs_of(B16), runs_of(BW)
    i16, iw = {r: i for i, r in enumerate(r16)}, {r: i for i, r in enumerate(rw)}

    X16, Xw = {}, {}
    X16["oralfm"] = np.load(B16 / "emb/fm_spf_sel_mean.npy").astype(np.float64)
    X16["untrained"] = np.load(B16 / "emb/fm_spf_untrained_mean.npy").astype(np.float64)
    Xw["oralfm"] = np.load(BW / "emb/rb_gsspf_m015_mean.npy").astype(np.float64)

    # Compute gs_spf untrained embedding on bench_wgs (2100 runs)
    t0 = time.time()
    _, _, args, C16, _ = PL.load(SEL, ckpt="last", dev="cpu")
    un = PL.load(SEL, C=C16, trained=False, seed=0, dev=dev)[0]
    Cw = Corpus(str(WGS))
    encw = PL.make_encoder(Cw, args, train=False)
    rows_w = np.array([Cw.row_of[r] for r in rw])
    Xw["untrained"] = embed(un, encw, rows_w, dev).astype(np.float64)
    print(f"transfer: embedded {len(rows_w)} WGS bench runs (untrained) in {time.time()-t0:.1f}s", flush=True)

    for kind in ("species", "genus"):
        A, na = load_feat(B16, kind)
        Bm, nb = load_feat(BW, kind)
        names = sorted(set(na) | set(nb))
        ix = {n: i for i, n in enumerate(names)}
        UA = np.zeros((len(A), len(names)))
        UA[:, [ix[n] for n in na]] = A
        UB = np.zeros((len(Bm), len(names)))
        UB[:, [ix[n] for n in nb]] = Bm
        keep = (UA > 0).mean(0) >= 0.001
        X16[f"clr_{kind}"], Xw[f"clr_{kind}"] = clr(UA, keep), clr(UB, keep)

    FEATS = ["oralfm", "untrained", "clr_species", "clr_genus"]
    out = {"model": str(SEL), "tasks": {}}
    for t in ("site", "sex", "age"):
        a = pd.read_csv(BD16 / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        w = pd.read_csv(BWD / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        if t == "site":
            a = a[a.y.isin(["saliva", "subgingival_plaque"])]
        n_before = len(a)
        a = a[~a.study.isin(set(w.study))].reset_index(drop=True)
        shared = len(set(a["sample"]) & set(w["sample"]))
        kind = "reg" if t == "age" else "bin"
        if kind == "reg":
            ya, yw = a.y.astype(float).to_numpy(), w.y.astype(float).to_numpy()
        else:
            cls = sorted(set(a.y))
            assert set(w.y) <= set(cls), (cls, set(w.y))
            ya, yw = a.y.map(cls.index).to_numpy(), w.y.map(cls.index).to_numpy()
        ra, rwi = a.run.map(i16).to_numpy(), w.run.map(iw).to_numpy()
        g = np.concatenate([a.split_group.to_numpy(), w.split_group.to_numpy()])
        tr, te = np.arange(len(a)), len(a) + np.arange(len(w))
        y = np.concatenate([ya, yw])
        T = dict(n_train_16s=int(len(a)), n_train_dropped_shared_study=int(n_before - len(a)),
                 train_studies=int(a.study.nunique()), n_test_wgs=int(len(w)), test_studies=int(w.study.nunique()),
                 shared_samples_after_drop=int(shared), res={})
        fold = w.fold_grp.to_numpy()
        for k in FEATS:
            X = np.vstack([X16[k][ra], Xw[k][rwi]])
            p, C_ = probe.fit_predict(X, y, g, tr, te, "lr", kind, 2)
            r = dict(transfer=dict(score(kind, yw, p), C=C_))
            pw = np.zeros(len(w)) if kind == "reg" else np.zeros((len(w), 2))
            Xo, go = Xw[k][rwi], w.split_group.to_numpy()
            for f in np.unique(fold):
                a_, b_ = np.where(fold != f)[0], np.where(fold == f)[0]
                pw[b_] = probe.fit_predict(Xo, yw, go, a_, b_, "lr", kind, 2)[0]
            r["within_wgs"] = score(kind, yw, pw)
            T["res"][k] = r
            key = "spearman" if kind == "reg" else "auroc"
            print(f"  {t:5s} {k:12s} | 16S->WGS {key}={r['transfer'][key]:.3f} | within-WGS={r['within_wgs'][key]:.3f}", flush=True)
        out["tasks"][t] = T
    dump(out, "transfer.json")


# ---------------------------------------------------------------- 3. Zero-shot WGS masked species recovery (top-10)
def step_recover(dev, n_wgs=1000):
    print(f"\n=== STEP 3: Zero-Shot WGS Masked Species Recovery (top-10, n={n_wgs}) ===", flush=True)
    P, Q = F.G["recover"], F.G["recover_bc"]
    model, enc16, args, C16, _ = PL.load(SEL, ckpt="last", dev=dev)
    un = PL.load(SEL, C=C16, trained=False, seed=0, dev=dev)[0]
    Cw = Corpus(str(WGS))
    encw = PL.make_encoder(Cw, args, train=False)

    tgt = F.targets(encw, C16)
    taxa = np.where(C16.is_taxon)[0]
    col = -np.ones(C16.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    tmask = np.isin(taxa, tgt)

    def restrict_tax(q):
        q = q * tmask
        return q / np.maximum(q.sum(1, keepdims=True), 1e-12)

    va_elig, n_lt2, n_nosp = F.usable(encw, np.where((Cw.runs.qc == 1).to_numpy())[0])
    rng = np.random.default_rng(P["seed"])
    if len(va_elig) > n_wgs:
        va = np.sort(rng.choice(va_elig, n_wgs, replace=False))
    else:
        va = va_elig

    ok, split = (C16.runs.qc == 1).to_numpy(), C16.runs.split.to_numpy()
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = F.rank_prior(C16, enc16, tr, args.max_len, P["prior_alpha"])
    Ptr, Ptr_n, Trank = F.knn_tables(enc16, C16, tr, taxa, col)

    st = Cw.runs.study.to_numpy()[va]
    seen = set(C16.runs.study[np.isin(split, ["train", "val"])])
    is_new = ~np.isin(st, list(seen))
    print(f"recover: eligible={len(va_elig)}, sampled={len(va)}, studies={len(set(st))}, "
          f"unseen_study_runs={int(is_new.sum())}, n_targets={len(tgt)}", flush=True)

    out = {
        "n_wgs_eligible": int(len(va_elig)),
        "n_wgs_sampled": int(len(va)),
        "n_wgs_unseen_study": int(is_new.sum()),
        "n_studies": int(len(set(st))),
        "n_species": int(len(tgt)),
        "random_top10": float(10.0 / len(tgt)),
        "curves": {},
        "curves_new_study": {},
    }

    for h in P["hidden"]:
        t0 = time.time()
        items, meta = F.make_items(encw, va, h, P["seed"])
        meta_new = [m for m, flag in zip(meta, is_new) if flag]

        # Single forward pass per model (no duplicate pass for is_new!)
        p_sel = [restrict_tax(q) for q in F.position_probs(model, items, meta, dev, taxa)]
        p_un = [restrict_tax(q) for q in F.position_probs(un, items, meta, dev, taxa)]
        p_rp = [restrict_tax(prior[np.minimum(m["tpos"], len(prior) - 1)][:, taxa]) for m in meta]
        p_knn = [restrict_tax(q) for q in F.knn_pos_probs(items, meta, col, Ptr, Ptr_n, Trank, Q["knn"], Q["knn_pos_mix"])]

        for k, pr in [("selected", p_sel), ("knn_pos", p_knn), ("rank_prior", p_rp), ("untrained", p_un)]:
            s_all = F.score_probs(pr, meta, col)
            s_all.update(hidden=h, visible=round(1 - h, 2))
            out["curves"].setdefault(k, []).append(s_all)
            pr_new = [q for q, flag in zip(pr, is_new) if flag]
            s_new = F.score_probs(pr_new, meta_new, col)
            s_new.update(hidden=h, visible=round(1 - h, 2))
            out["curves_new_study"].setdefault(k, []).append(s_new)

        print(
            f"  vis={100*(1-h):2.0f}% | "
            + "  ".join(f"{k}={100*out['curves'][k][-1]['top10']:.1f}%" for k in ("selected", "knn_pos", "rank_prior", "untrained"))
            + f" | new_study sel={100*out['curves_new_study']['selected'][-1]['top10']:.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
    for k in ("selected", "knn_pos", "rank_prior", "untrained"):
        c = next(r for r in out["curves"][k] if abs(r["hidden"] - 0.15) < 1e-6)
        t3 = [round(100 * b["top10"], 1) for b in c["by_tercile"]]
        print(f"  terciles@85% {k:11s}: high={t3[0]}%  mid={t3[1]}%  low={t3[2]}%", flush=True)
    dump(out, "recover.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", default="func,transfer,recover")
    ap.add_argument("--n-wgs", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    steps = a.only.split(",")
    for s in steps:
        t0 = time.time()
        if s == "func":
            step_func(dev)
        elif s == "transfer":
            step_transfer(dev)
        elif s == "recover":
            step_recover(dev, n_wgs=a.n_wgs)
        print(f"Step {s} finished in {time.time()-t0:.1f}s", flush=True)
    print("DONE_F05_REHEARSAL", flush=True)


if __name__ == "__main__":
    main()
