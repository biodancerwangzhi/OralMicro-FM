"""Supplementary Task T1 pilot: Sample-level 512-d vector debiasing & zero-shot cross-study patient retrieval.

Evaluates frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, precomputed bench/emb/fm_spf_sel_mean.npy)
vs CLR (species), CLR (genus), and Untrained control (zero fine-tuning, zero lockbox):
  Part A (2.1): Unsupervised bio-conservation vs batch/V-region/depth debiasing on Oral site cohort.
  Part B (2.2): Zero-shot cross-study similar-patient retrieval (leave-one-study-out cosine k-NN,
                no classifier head) across site, perio, oscc, caries, and age.

Usage (LAN, env fm-bench):
  python scripts/paper/x_supp_t1_retrieval_debias.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score, silhouette_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs_paper/supp/t1_retrieval_debias.json"

TASKS = [
    ("site", "multiclass"),
    ("perio", "binary"),
    ("oscc", "binary"),
    ("caries", "binary"),
    ("age", "regression"),
]
KS = [1, 5, 10, 20]


def l2_norm(X):
    X = np.asarray(X, dtype=np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(nrm, 1e-12)


def make_clr(M_csr, idx, min_prev=0.01):
    sub = M_csr[idx].toarray().astype(np.float64)
    keep = (sub > 0).mean(axis=0) >= min_prev
    if keep.sum() < 2:
        keep = np.ones(sub.shape[1], dtype=bool)
    Xk = sub[:, keep] + 0.5
    lg = np.log(Xk)
    clr = lg - lg.mean(axis=1, keepdims=True)
    return l2_norm(clr)


def cosine_sim_matrix(X):
    return X @ X.T


def eval_debias(X_dict, df_site, seed=0, max_n=4000):
    rng = np.random.default_rng(seed)
    # Keep runs with valid major V-region
    valid_regions = {"V1-V2", "V1-V3", "V3-V4", "V4", "V4-V5"}
    m = df_site["region"].isin(valid_regions).values
    df = df_site.loc[m].reset_index(drop=True)
    if len(df) > max_n:
        # Stratified subsample by site
        picks = []
        for s, grp in df.groupby("y"):
            take = max(1, int(round(max_n * len(grp) / len(df))))
            picks.append(rng.choice(grp.index.values, size=min(take, len(grp)), replace=False))
        sel = np.sort(np.concatenate(picks))
        df = df.iloc[sel].reset_index(drop=True)
        sub_idx = np.where(m)[0][sel]
    else:
        sub_idx = np.where(m)[0]

    sites = df["y"].to_numpy(dtype=object)
    studies = df["study"].to_numpy(dtype=object)
    regions = df["region"].to_numpy(dtype=object)
    log_depth = np.log10(np.maximum(df["depth"].astype(float).to_numpy(), 1.0))

    n = len(df)
    same_site = sites[:, None] == sites[None, :]
    same_study = studies[:, None] == studies[None, :]
    same_region = regions[:, None] == regions[None, :]

    # Filter studies with >= 5 samples for study silhouette
    st_counts = pd.Series(studies).value_counts()
    valid_st = np.isin(studies, st_counts[st_counts >= 5].index.values)

    out = {
        "n_samples": int(n),
        "n_studies": int(len(np.unique(studies))),
        "n_regions": int(len(np.unique(regions))),
        "region_counts": {k: int(v) for k, v in pd.Series(regions).value_counts().items()},
        "site_counts": {k: int(v) for k, v in pd.Series(sites).value_counts().items()},
        "methods": {},
    }

    for mname, X_all in X_dict.items():
        X = X_all[sub_idx]
        S = cosine_sim_matrix(X)
        np.fill_diagonal(S, -2.0)

        # 1. All-neighbor 10-NN
        top10 = np.argpartition(-S, 10, axis=1)[:, :10]
        rows_i = np.arange(n)[:, None]
        site_pur_all = float(same_site[rows_i, top10].mean())
        study_mix_10 = float((~same_study[rows_i, top10]).mean())
        region_mix_10 = float((~same_region[rows_i, top10]).mean())

        # 2. Cross-study 10-NN site purity
        S_cs = S.copy()
        S_cs[same_study] = -2.0
        top10_cs = np.argpartition(-S_cs, 10, axis=1)[:, :10]
        site_pur_cs = float(same_site[rows_i, top10_cs].mean())

        # 3. Cross-V-region 10-NN site purity
        S_cr = S.copy()
        S_cr[same_region] = -2.0
        top10_cr = np.argpartition(-S_cr, 10, axis=1)[:, :10]
        site_pur_cr = float(same_site[rows_i, top10_cr].mean())

        # 4. Cosine silhouettes (sample up to 2500 for speed)
        s_idx = rng.choice(n, size=min(2500, n), replace=False)
        site_asw = float(silhouette_score(X[s_idx], sites[s_idx], metric="cosine"))
        region_asw = float(silhouette_score(X[s_idx], regions[s_idx], metric="cosine"))
        st_idx = np.where(valid_st)[0]
        if len(st_idx) > 2500:
            st_idx = rng.choice(st_idx, size=2500, replace=False)
        study_asw = float(silhouette_score(X[st_idx], studies[st_idx], metric="cosine"))

        # 5. Depth confounding: max |Spearman rho| across top-5 PCs
        pcs = PCA(n_components=5, random_state=0).fit_transform(X)
        pc_rhos = [abs(float(spearmanr(log_depth, pcs[:, j]).statistic)) for j in range(5)]

        out["methods"][mname] = {
            "site_10nn_purity": site_pur_all,
            "site_10nn_cross_study_purity": site_pur_cs,
            "site_10nn_cross_region_purity": site_pur_cr,
            "study_10nn_mixing": study_mix_10,
            "region_10nn_mixing": region_mix_10,
            "site_asw": site_asw,
            "study_asw": study_asw,
            "region_asw": region_asw,
            "depth_max_pc5_abs_rho": float(max(pc_rhos)),
            "depth_pc1_abs_rho": float(pc_rhos[0]),
        }
    return out


def eval_retrieval(X_dict, df, kind):
    studies = df["study"].to_numpy(dtype=object)
    n = len(df)
    same_study = studies[:, None] == studies[None, :]

    res = {
        "kind": kind,
        "n_samples": int(n),
        "n_studies": int(len(np.unique(studies))),
        "methods": {},
    }

    if kind == "binary":
        y = df["y"].astype(int).to_numpy()
        res["pos_rate"] = float(y.mean())
    elif kind == "multiclass":
        y_raw = df["y"].to_numpy(dtype=object)
        classes = np.unique(y_raw)
        c2i = {c: i for i, c in enumerate(classes)}
        y = np.array([c2i[c] for c in y_raw], dtype=np.int64)
        res["n_classes"] = int(len(classes))
    else:
        y = df["y"].astype(float).to_numpy()

    max_k = max(KS)
    rows_i = np.arange(n)[:, None]

    for mname, X in X_dict.items():
        S = cosine_sim_matrix(X)
        S[same_study] = -2.0  # strict leave-one-study-out retrieval pool

        # Get sorted top-max_k cross-study neighbors
        part = np.argpartition(-S, max_k, axis=1)[:, :max_k]
        part_scores = S[rows_i, part]
        order = np.argsort(-part_scores, axis=1)
        topk = part[rows_i, order]
        topk_sim = part_scores[rows_i, order]
        # Positive cosine weights (shifted/clipped)
        w = np.maximum(topk_sim, 1e-6)

        mres = {}
        for k in KS:
            nb = topk[:, :k]
            wk = w[:, :k]
            nb_y = y[nb]
            if kind == "binary":
                # Weighted neighbor positive fraction as zero-shot score
                score = (nb_y * wk).sum(axis=1) / wk.sum(axis=1)
                pos_mask = y == 1
                prec_pos = float(nb_y[pos_mask].mean())
                acc_all = float((nb_y == y[:, None]).mean())
                auroc = float(roc_auc_score(y, score))
                mres[f"k{k}"] = {
                    "auroc": auroc,
                    "precision_pos": prec_pos,
                    "same_class_rate": acc_all,
                }
            elif kind == "multiclass":
                same = (nb_y == y[:, None]).mean()
                # Weighted majority vote
                votes = np.zeros((n, len(classes)), dtype=np.float64)
                for c in range(len(classes)):
                    votes[:, c] = ((nb_y == c) * wk).sum(axis=1)
                pred = votes.argmax(axis=1)
                mf1 = float(f1_score(y, pred, average="macro"))
                acc = float((pred == y).mean())
                mres[f"k{k}"] = {
                    "purity": float(same),
                    "vote_acc": acc,
                    "macro_f1": mf1,
                }
            else:
                pred = (nb_y * wk).sum(axis=1) / wk.sum(axis=1)
                rho = float(spearmanr(y, pred).statistic)
                mae = float(np.abs(y - pred).mean())
                mres[f"k{k}"] = {"spearman": rho, "mae": mae}
        res["methods"][mname] = mres
    return res


def main():
    t0 = time.time()
    bench_runs = [l.strip() for l in open(ROOT / "data/preprocess/bench/feat/runs.txt") if l.strip()]
    run2idx = {r: i for i, r in enumerate(bench_runs)}

    emb_fm = l2_norm(np.load(ROOT / "bench/emb/fm_spf_sel_mean.npy"))
    emb_un = l2_norm(np.load(ROOT / "bench/emb/fm_spf_untrained_mean.npy"))
    sp_csr = sp.load_npz(ROOT / "data/preprocess/bench/feat/species_counts.npz").tocsr()
    gn_csr = sp.load_npz(ROOT / "data/preprocess/bench/feat/genus_counts.npz").tocsr()

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_region = dict(zip(runs_df["run"], runs_df["region"]))
    run_depth = dict(zip(runs_df["run"], runs_df["depth"]))
    run_split = dict(zip(runs_df["run"], runs_df["split"]))

    out = {
        "task": "T1_retrieval_debias",
        "model": "runs_paper/gs_spf/s2/d512_l12_h8 (bench/emb/fm_spf_sel_mean.npy)",
        "untrained": "bench/emb/fm_spf_untrained_mean.npy",
        "debias": {},
        "retrieval": {},
    }

    for tname, kind in TASKS:
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["region"] = df["run"].map(run_region)
        df["depth"] = df["run"].map(run_depth)
        df["split"] = df["run"].map(run_split)
        # Strict guard: never touch lockbox
        assert not (df["split"] == "lockbox").any(), f"lockbox leak in {tname}"
        df = df[df["run"].isin(run2idx)].reset_index(drop=True)
        idx = np.array([run2idx[r] for r in df["run"].values], dtype=np.int64)

        X_dict = {
            "oralfm": emb_fm[idx],
            "clr_species": make_clr(sp_csr, idx),
            "clr_genus": make_clr(gn_csr, idx),
            "untrained": emb_un[idx],
        }

        if tname == "site":
            print(f"[T1] Evaluating debiasing on {tname} (n={len(df)}) ...", flush=True)
            out["debias"]["site"] = eval_debias(X_dict, df)

        print(f"[T1] Evaluating zero-shot cross-study retrieval on {tname} (n={len(df)}) ...", flush=True)
        out["retrieval"][tname] = eval_retrieval(X_dict, df, kind)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T1] Done in {out['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
