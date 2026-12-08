"""图 5（跨模态泛化：16S -> 宏基因组 / WGS）的计算脚本：只用选定模型，不训练、不动锁盒、不读旧 runs/。

步骤（可单独跑，也可用 run 依次跑完并汇总）：
  recover   零样本 WGS 遮盖物种恢复（top-10 准确率，只遮种，与图 3c/d 同口径；抽样 1,000 个 WGS 样本）
  transfer  16S 探针 -> WGS 零样本表型迁移（site / age / sex，与 bench_wgs 同口径）
  func      16S -> HUMAnN 3.9 宏基因组功能谱预测（2,215 KO + 271 MetaCyc 通路，10 研究 LOSO）
  collect   汇总 results/{recover,transfer,func}.json 到 f05_wgs_results.json

usage (LAN, env fm-bench):
  python scripts/paper/f05_wgs_run.py run --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE / "bench"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import Corpus, ROOT, collate  # noqa: E402
import f03_pretrain_run as F  # noqa: E402
import probe  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

G = json.load(open(HERE / "f05_wgs_grid.json"))
OUT = ROOT / G["out"]
RES = OUT / "results"
B16, BW = ROOT / "bench", ROOT / "bench/wgs"
BD16, BWD = bench_data(B16), bench_data(BW)


def dump(obj, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(p, "w"), indent=1)
    print(f"wrote {p}", flush=True)


def done(p, tag):
    if p.exists():
        print(f"skip {tag}: {p} exists", flush=True)
        return True
    return False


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
    xm = Xtr.mean(0, keepdims=True)
    ym = Ytr.mean(0, keepdims=True)
    Xc = Xtr - xm
    Yc = Ytr - ym
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    Xte_V = (Xte - xm) @ Vt.T
    s2 = s * s
    preds = {}
    for a in alphas:
        scale = s / (s2 + float(a))
        preds[float(a)] = Xte_V @ (scale[:, None] * UtY) + ym
    return preds


def ridge_loso_multi(X, Y, groups, alphas):
    N, P = Y.shape
    pred = np.zeros((N, P), np.float64)
    alphas = [float(a) for a in alphas]
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X[tr])
        Xte_s = sc.transform(X[te])
        Ytr = Y[tr]
        gtr = groups[tr]
        gkf = GroupKFold(n_splits=min(5, len(np.unique(gtr))))
        mse_sum = {a: 0.0 for a in alphas}
        for itr, iva in gkf.split(Xtr_s, Ytr, gtr):
            p_dict = _svd_ridge_fit_predict(Xtr_s[itr], Ytr[itr], Xtr_s[iva], alphas)
            Yva = Ytr[iva]
            for a in alphas:
                mse_sum[a] += float(np.mean((Yva - p_dict[a]) ** 2))
        best_a = min(alphas, key=lambda a: mse_sum[a])
        pred[te] = _svd_ridge_fit_predict(Xtr_s, Ytr, Xte_s, [best_a])[best_a]
    return pred


def eval_multi(Y_true, Y_pred, names, mask=None, save_rhos=True):
    Yt, Yp = (Y_true[mask], Y_pred[mask]) if mask is not None else (Y_true, Y_pred)
    P = Yt.shape[1]
    rhos = np.full(P, np.nan)
    r2s = np.full(P, np.nan)
    for j in range(P):
        if np.std(Yt[:, j]) >= 1e-12 and np.std(Yp[:, j]) >= 1e-12:
            rhos[j] = spearmanr(Yt[:, j], Yp[:, j])[0]
            r2s[j] = r2_score(Yt[:, j], Yp[:, j])
    ok = ~np.isnan(rhos)
    sample_rhos = np.array([spearmanr(Yt[i], Yp[i])[0] for i in range(len(Yt))])
    order = np.argsort(-np.nan_to_num(rhos, nan=-9.0))
    top10 = [(names[j], round(float(rhos[j]), 4), round(float(r2s[j]), 4)) for j in order[:10]]
    res = dict(
        n_samples=int(len(Yt)),
        n_targets=int(ok.sum()),
        rho_median=float(np.nanmedian(rhos)),
        rho_mean=float(np.nanmean(rhos)),
        rho_q25=float(np.nanquantile(rhos, 0.25)),
        rho_q75=float(np.nanquantile(rhos, 0.75)),
        rho_gt_03=float(np.mean(rhos[ok] > 0.3)),
        rho_gt_05=float(np.mean(rhos[ok] > 0.5)),
        r2_median=float(np.nanmedian(r2s)),
        r2_mean=float(np.nanmean(r2s)),
        sample_rho_median=float(np.nanmedian(sample_rhos)),
        top10=top10,
    )
    if save_rhos:
        res["rhos"] = [round(float(v), 4) for v in rhos[ok]]
    return res


def step_func(run_dir, dev):
    p = RES / "func.json"
    if done(p, "func"):
        return
    P = G["func"]
    func_dir = ROOT / G["func_dir"]
    model, enc16, args, C16, _ = PL.load(run_dir, ckpt=G["model"]["ckpt"], dev=dev)
    un = PL.load(run_dir, C=C16, trained=False, seed=G["untrained"]["seed"], dev=dev)[0]

    fruns = pd.read_csv(func_dir / "runs.tsv", sep="\t")
    fruns = fruns.sort_values("reads_to_humann", ascending=False).drop_duplicates("sample").reset_index(drop=True)
    qc_ok = set(C16.runs.loc[C16.runs.qc == 1, "run"])
    resolved_16s, resolved_split, keep_idx = [], [], []
    for idx, row in fruns.iterrows():
        for r16, sp in zip(str(row["run_16s"]).split(";"), str(row["split_16s"]).split(";")):
            if r16 in qc_ok:
                resolved_16s.append(r16)
                resolved_split.append(sp)
                keep_idx.append(idx)
                break

    df = fruns.iloc[keep_idx].copy().reset_index(drop=True)
    df["run_16s_clean"] = resolved_16s
    df["split_16s_clean"] = resolved_split
    rows_16s = np.array([C16.row_of[r] for r in df["run_16s_clean"]])
    studies = df["study"].to_numpy()
    is_heldout = (df["split_16s_clean"] == "heldout").to_numpy()

    X_fm = embed(model, enc16, rows_16s, dev).astype(np.float64)
    X_un = embed(un, enc16, rows_16s, dev).astype(np.float64)
    sp_cnt = token_counts(C16, rows_16s, "species")
    gn_cnt = token_counts(C16, rows_16s, "genus")
    sp_keep = (sp_cnt > 0).mean(0) >= 0.01
    gn_keep = (gn_cnt > 0).mean(0) >= 0.01

    mpa = pd.read_csv(func_dir / "mpa_species_relab.tsv.gz", sep="\t", index_col=0)
    mpa_mat = mpa[df["run"].tolist()].T.to_numpy(dtype=np.float64)
    mpa_keep = (mpa_mat > 0).mean(0) >= 0.01

    feats = {
        "oralfm": X_fm,
        "clr_genus": clr(gn_cnt, gn_keep),
        "clr_species": clr(sp_cnt, sp_keep),
        "pres_species": (sp_cnt[:, sp_keep] > 0).astype(np.float64),
        "untrained": X_un,
        "wgs_mpa_clr": clr(mpa_mat, mpa_keep, pseudo=1e-4),
    }
    alphas = np.logspace(*P["ridge_alphas_logspace"])
    out = {
        "n_samples": int(len(df)),
        "n_heldout": int(is_heldout.sum()),
        "n_studies": int(df.study.nunique()),
        "feature_dims": {k: int(v.shape[1]) for k, v in feats.items()},
        "targets": {},
    }
    for tname, fname in [("ko", "ko_rpk.tsv.gz"), ("pathways", "pathabundance.tsv.gz")]:
        tbl = pd.read_csv(func_dir / fname, sep="\t", index_col=0)
        mat = tbl[df["run"].tolist()].T.to_numpy(dtype=np.float64)
        rel = mat / np.maximum(mat.sum(1, keepdims=True), 1e-12)
        keep = (mat > 0).mean(0) >= P["min_prevalence"]
        names_all = tbl.index.to_numpy()[keep].tolist()
        Y_all = np.log10(rel[:, keep] + P["pseudo"])
        res_t = {"n_total": int(tbl.shape[0]), "n_prev20": int(len(names_all)), "features": {}}
        for fk, X in feats.items():
            pred = ridge_loso_multi(X, Y_all, studies, alphas)
            ev_all = eval_multi(Y_all, pred, names_all, save_rhos=True)
            ev_ho = eval_multi(Y_all, pred, names_all, mask=is_heldout, save_rhos=True)
            res_t["features"][fk] = {"all_prev20": ev_all, "heldout_prev20": ev_ho}
            print(f"func {tname:8s} {fk:12s} | ALL rho={ev_all['rho_median']:.3f} | HO rho={ev_ho['rho_median']:.3f}", flush=True)
        out["targets"][tname] = res_t
    dump(out, p)


def load_feat(B, kind):
    z = np.load(bench_data(B) / f"feat/{kind}_counts.npz")
    shape = tuple(z["shape"])
    X = np.zeros(shape)
    X[np.repeat(np.arange(shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    names = [l.rstrip("\n") for l in open(bench_data(B) / f"feat/{kind}_names.txt") if l.strip()]
    return X, names


def runs_of(B):
    return [l.strip() for l in open(bench_data(B) / "feat/runs.txt") if l.strip()]


def score_task(kind, y, p):
    if kind == "reg":
        return dict(spearman=float(spearmanr(y, p)[0]), mae=float(mean_absolute_error(y, p)),
                    r2=float(r2_score(y, p)), bias=float(np.mean(p - y)))
    return dict(auroc=float(roc_auc_score(y, p[:, 1])), bal_acc=float(balanced_accuracy_score(y, p.argmax(1))),
                pred_pos=float((p.argmax(1) == 1).mean()), true_pos=float(np.mean(y)))


DISEASE_WGS = {
    "perio": {"periodontitis", "aggressive periodontitis"},
    "caries": {"dental caries", "severe early childhood caries", "early childhood caries"},
}


def step_transfer(run_dir, dev):
    p = RES / "transfer.json"
    if done(p, "transfer"):
        return
    r16, rw = runs_of(B16), runs_of(BW)
    i16, iw = {r: i for i, r in enumerate(r16)}, {r: i for i, r in enumerate(rw)}
    X16, Xw = {}, {}
    X16["oralfm"] = np.load(B16 / "emb/fm_spf_sel_mean.npy").astype(np.float64)
    X16["untrained"] = np.load(B16 / "emb/fm_spf_untrained_mean.npy").astype(np.float64)
    Xw["oralfm"] = np.load(BW / "emb/rb_gsspf_m015_mean.npy").astype(np.float64)

    model, _, args, C16, _ = PL.load(run_dir, ckpt=G["model"]["ckpt"], dev=dev)
    un = PL.load(run_dir, C=C16, trained=False, seed=G["untrained"]["seed"], dev=dev)[0]
    Cw = Corpus(str(ROOT / G["corpus_wgs"]))
    encw = PL.make_encoder(Cw, args, train=False)
    Xw["untrained"] = embed(un, encw, np.array([Cw.row_of[r] for r in rw]), dev).astype(np.float64)

    for kind in ("species", "genus"):
        A, na = load_feat(B16, kind)
        Bm, nb = load_feat(BW, kind)
        names = sorted(set(na) | set(nb))
        ix = {n: i for i, n in enumerate(names)}
        UA = np.zeros((len(A), len(names))); UA[:, [ix[n] for n in na]] = A
        UB = np.zeros((len(Bm), len(names))); UB[:, [ix[n] for n in nb]] = Bm
        keep = (UA > 0).mean(0) >= 0.001
        X16[f"clr_{kind}"], Xw[f"clr_{kind}"] = clr(UA, keep), clr(UB, keep)

    # Preload bench_wgs metadata parquet for disease tasks not in bench_wgs/tasks/
    dw_all = pd.read_parquet(BWD / "run_meta_joined.parquet")
    dw_all["reads_mapped"] = pd.to_numeric(dw_all.reads_mapped)
    dw_all = dw_all.sort_values("reads_mapped", ascending=False).drop_duplicates("sample_accession")
    dw_all = dw_all[dw_all.multi_sample_run.fillna("") != "1"]
    dw_all["study"] = dw_all.study.fillna("").replace("", "0_no_study")
    dw_all["subject"] = np.where(
        dw_all.subject_id.fillna("") != "",
        dw_all.study + ":" + dw_all.subject_id.fillna(""),
        dw_all.sample_accession,
    )
    dw_all = dw_all[dw_all.run.isin(Cw.row_of)].copy()

    out = {"model": str(run_dir), "tasks": {}}
    for t in G["transfer"]["tasks"]:
        if t in DISEASE_WGS:
            conds = DISEASE_WGS[t]
            sub = dw_all[(dw_all.status == "case") & dw_all.condition.isin(conds)]
            st_ok = set(sub.study)
            w = dw_all[
                dw_all.study.isin(st_ok)
                & (((dw_all.status == "case") & dw_all.condition.isin(conds)) | (dw_all.status == "control"))
            ].copy()
            w = w.sort_values("run").drop_duplicates("subject")
            both = {st for st, g_ in w.groupby("study") if g_.status.nunique() == 2}
            w = w[w.study.isin(both)].reset_index(drop=True)
            a = pd.read_csv(BD16 / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
            n_before = len(a)
            a = a[~a.study.isin(set(w.study))].reset_index(drop=True)
            shared = len(set(a["sample"]) & set(w["sample_accession"]))
            ya = a.y.astype(int).to_numpy()
            yw = (w.status == "case").astype(int).to_numpy()
            ra = a.run.map(i16).to_numpy()
            rows_16 = np.array([C16.row_of[r] for r in a.run])
            rows_w = np.array([Cw.row_of[r] for r in w.run])
            xw_fm = embed(model, encw, rows_w, dev).astype(np.float64)
            xw_un = embed(un, encw, rows_w, dev).astype(np.float64)
            sp16, spw = token_counts(C16, rows_16, "species"), token_counts(Cw, rows_w, "species")
            gn16, gnw = token_counts(C16, rows_16, "genus"), token_counts(Cw, rows_w, "genus")
            sp_keep = (sp16 > 0).mean(0) >= 0.001
            gn_keep = (gn16 > 0).mean(0) >= 0.001
            pair_feats = {
                "oralfm": (X16["oralfm"][ra], xw_fm),
                "untrained": (X16["untrained"][ra], xw_un),
                "clr_species": (clr(sp16, sp_keep), clr(spw, sp_keep)),
                "clr_genus": (clr(gn16, gn_keep), clr(gnw, gn_keep)),
            }
            g = np.concatenate([a.split_group.to_numpy(), w.study.to_numpy()])
            tr, te = np.arange(len(a)), len(a) + np.arange(len(w))
            y = np.concatenate([ya, yw])
            n_st = int(w.study.nunique())
            if n_st >= 5:
                cv_splits = list(StratifiedGroupKFold(n_splits=5).split(xw_fm, yw, w.study.to_numpy()))
                cv_label = "5-fold"
            else:
                cv_splits = [
                    (np.where(w.study.to_numpy() != s)[0], np.where(w.study.to_numpy() == s)[0])
                    for s in sorted(w.study.unique())
                ]
                cv_label = f"{n_st}-study LOSO"
            T = dict(
                n_train_16s=int(len(a)), n_train_dropped_shared_study=int(n_before - len(a)),
                train_studies=int(a.study.nunique()), n_test_wgs=int(len(w)), test_studies=n_st,
                shared_samples_after_drop=int(shared), within_wgs_cv=cv_label, res={},
            )
            go = w.study.to_numpy()
            for k in G["transfer"]["features"]:
                xtr, xte = pair_feats[k]
                X = np.vstack([xtr, xte])
                pred, C_ = probe.fit_predict(X, y, g, tr, te, "lr", "bin", 2)
                r = dict(transfer=dict(score_task("bin", yw, pred), C=C_))
                pw = np.zeros((len(w), 2))
                for a_, b_ in cv_splits:
                    pw[b_] = probe.fit_predict(xte, yw, go, a_, b_, "lr", "bin", 2)[0]
                r["within_wgs"] = score_task("bin", yw, pw)
                T["res"][k] = r
            out["tasks"][t] = T
            print(f"transfer {t:6s}: n16={len(a)} -> nw={len(w)} ({n_st} st) | FM={T['res']['oralfm']['transfer']['auroc']:.3f} (within={T['res']['oralfm']['within_wgs']['auroc']:.3f})", flush=True)
            continue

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
            ya, yw = a.y.map(cls.index).to_numpy(), w.y.map(cls.index).to_numpy()
        ra, rwi = a.run.map(i16).to_numpy(), w.run.map(iw).to_numpy()
        g = np.concatenate([a.split_group.to_numpy(), w.split_group.to_numpy()])
        tr, te = np.arange(len(a)), len(a) + np.arange(len(w))
        y = np.concatenate([ya, yw])
        T = dict(n_train_16s=int(len(a)), n_train_dropped_shared_study=int(n_before - len(a)),
                 train_studies=int(a.study.nunique()), n_test_wgs=int(len(w)), test_studies=int(w.study.nunique()),
                 shared_samples_after_drop=int(shared), within_wgs_cv="5-fold", res={})
        fold = w.fold_grp.to_numpy()
        for k in G["transfer"]["features"]:
            X = np.vstack([X16[k][ra], Xw[k][rwi]])
            pred, C_ = probe.fit_predict(X, y, g, tr, te, "lr", kind, 2)
            r = dict(transfer=dict(score_task(kind, yw, pred), C=C_))
            pw = np.zeros(len(w)) if kind == "reg" else np.zeros((len(w), 2))
            Xo, go = Xw[k][rwi], w.split_group.to_numpy()
            for f in np.unique(fold):
                a_, b_ = np.where(fold != f)[0], np.where(fold == f)[0]
                pw[b_] = probe.fit_predict(Xo, yw, go, a_, b_, "lr", kind, 2)[0]
            r["within_wgs"] = score_task(kind, yw, pw)
            T["res"][k] = r
        out["tasks"][t] = T
    dump(out, p)


def step_recover(run_dir, dev):
    p = RES / "recover.json"
    if done(p, "recover"):
        return
    P = G["recover"]
    model, enc16, args, C16, _ = PL.load(run_dir, ckpt=G["model"]["ckpt"], dev=dev)
    un = PL.load(run_dir, C=C16, trained=False, seed=G["untrained"]["seed"], dev=dev)[0]
    Cw = Corpus(str(ROOT / G["corpus_wgs"]))
    encw = PL.make_encoder(Cw, args, train=False)

    tgt = F.targets(encw, C16)
    taxa = np.where(C16.is_taxon)[0]
    col = -np.ones(C16.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    tmask = np.isin(taxa, tgt)

    def restrict_tax(q):
        q = q * tmask
        return q / np.maximum(q.sum(1, keepdims=True), 1e-12)

    va_elig, _, _ = F.usable(encw, np.where((Cw.runs.qc == 1).to_numpy())[0])
    rng = np.random.default_rng(P["seed"])
    va = np.sort(rng.choice(va_elig, P["n_wgs"], replace=False)) if P["n_wgs"] and len(va_elig) > P["n_wgs"] else va_elig

    ok, split = (C16.runs.qc == 1).to_numpy(), C16.runs.split.to_numpy()
    tr = np.where(ok & (split == "train"))[0]
    tr = np.random.default_rng(P["seed"]).choice(tr, min(P["prior_runs"], len(tr)), replace=False)
    prior = F.rank_prior(C16, enc16, tr, args.max_len, P["prior_alpha"])
    Ptr, Ptr_n, Trank = F.knn_tables(enc16, C16, tr, taxa, col)

    st = Cw.runs.study.to_numpy()[va]
    seen = set(C16.runs.study[np.isin(split, ["train", "val"])])
    is_new = ~np.isin(st, list(seen))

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
        p_sel = [restrict_tax(q) for q in F.position_probs(model, items, meta, dev, taxa)]
        p_un = [restrict_tax(q) for q in F.position_probs(un, items, meta, dev, taxa)]
        p_rp = [restrict_tax(prior[np.minimum(m["tpos"], len(prior) - 1)][:, taxa]) for m in meta]
        p_knn = [restrict_tax(q) for q in F.knn_pos_probs(items, meta, col, Ptr, Ptr_n, Trank, P["knn"], P["knn_pos_mix"])]
        for k, pr in [("selected", p_sel), ("knn_pos", p_knn), ("rank_prior", p_rp), ("untrained", p_un)]:
            s_all = F.score_probs(pr, meta, col)
            s_all.update(hidden=h, visible=round(1 - h, 2))
            out["curves"].setdefault(k, []).append(s_all)
            s_new = F.score_probs([q for q, flag in zip(pr, is_new) if flag], meta_new, col)
            s_new.update(hidden=h, visible=round(1 - h, 2))
            out["curves_new_study"].setdefault(k, []).append(s_new)
        print(f"recover vis={100*(1-h):2.0f}% sel={100*out['curves']['selected'][-1]['top10']:.1f}% "
              f"new={100*out['curves_new_study']['selected'][-1]['top10']:.1f}% ({time.time()-t0:.1f}s)", flush=True)
    dump(out, p)


def step_collect(run_dir):
    rec_p = RES / "recover_all5769.json" if (RES / "recover_all5769.json").exists() else RES / "recover.json"
    func_d = json.load(open(RES / "func.json"))
    if (RES / "func_extra.json").exists():
        fe = json.load(open(RES / "func_extra.json"))
        for k, v in fe.get("targets", {}).items():
            func_d["targets"][k] = v
    out = {
        "figure": G["figure"],
        "model": {"run": str(run_dir), "name": run_dir.name, "ckpt": G["model"]["ckpt"]},
        "recover": json.load(open(rec_p)),
        "transfer": json.load(open(RES / "transfer.json")),
        "func": func_d,
    }
    dump(out, OUT / "f05_wgs_results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "func", "transfer", "recover", "collect"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    run_dir, _ = PL.model_run(G)
    RES.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("run", "func"):
        step_func(run_dir, dev)
    if a.cmd in ("run", "transfer"):
        step_transfer(run_dir, dev)
    if a.cmd in ("run", "recover"):
        step_recover(run_dir, dev)
    if a.cmd in ("run", "collect"):
        step_collect(run_dir)
    print("DONE_F05_RUN", flush=True)


if __name__ == "__main__":
    main()
