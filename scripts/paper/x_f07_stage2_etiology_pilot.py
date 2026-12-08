"""Stage 2 Pilot: Per-species contextual caries driver scan & caries ecological subtyping.

Strictly heldout QC=1 samples in data/preprocess/bench/tasks/caries.tsv (18 studies, 2,453 samples:
1,190 caries cases + 1,263 healthy controls). Zero fine-tuning, zero lockbox, strictly out-of-fold
by study group (fold_grp) for the linear caries risk probe.

Part 1: Exact per-species contextual caries score (s_{i,t} = w_eff^T h_{i,t} + b_eff) for every
        present species in every sample, via a single forward pass of frozen OralMicro-FM.
        Summarizes top cariogenic drivers vs protective commensals across all 1,190 caries cases.
Part 2: Ecological subtyping of the 1,190 caries patients by their per-species positive-driver
        contribution vectors (testing K=2..5 with KMeans / Ward, checking silhouette, study mixing,
        and subtype-specific top drivers).
Part 3: True in-silico single-species / top-driver knockout validation (re-running the frozen
        12-layer Transformer after deleting the target species token) to test whether knocking out
        each subtype's target drivers specifically lowers P(caries) in that subtype vs others.

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_stage2_etiology_pilot.py --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_stage2_etiology.json"


@torch.no_grad()
def forward_all_tokens(model, enc, rows, dev, bs=64):
    """Returns Z [N, D] and list of (tok_ids [L_i], H_tax [L_i, D]) for each row."""
    xs = [enc.encode(int(r)) for r in rows]
    Z_parts = []
    per_sample = []
    for s in range(0, len(xs), bs):
        batch_xs = xs[s:s + bs]
        b = {k: v.to(dev) for k, v in collate(batch_xs).items()}
        h = model(b)
        z = model.pool(h, b)["mean"].float().cpu().numpy()
        Z_parts.append(z)
        h_np = h.float().cpu().numpy()
        for bi, x in enumerate(batch_xs):
            m = x["is_tax"]
            tids = x["id"][m].astype(np.int64)
            ht = h_np[bi, :len(m)][m].astype(np.float32)
            per_sample.append((tids, ht))
    Z = np.concatenate(Z_parts, axis=0).astype(np.float64)
    return Z, per_sample, xs


@torch.no_grad()
def eval_knockout_items(model, items, dev, bs=128):
    """Forward pass over a list of encoded dicts, returning mean-pooled embeddings [M, D]."""
    parts = []
    for s in range(0, len(items), bs):
        b = {k: v.to(dev) for k, v in collate(items[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def remove_tokens(x, drop_set):
    """Return a copy of encoded dict x with any taxon token in drop_set removed."""
    keep = np.ones(len(x["id"]), dtype=bool)
    for pos, (tid, is_t) in enumerate(zip(x["id"], x["is_tax"])):
        if is_t and int(tid) in drop_set:
            keep[pos] = False
    if keep.sum() < 2 or not x["is_tax"][keep].any():
        return None
    out = {}
    for k, v in x.items():
        if isinstance(v, np.ndarray) and len(v) == len(keep):
            out[k] = v[keep].copy()
        else:
            out[k] = v
    if "pos" in out:
        out["pos"] = np.arange(len(out["id"]), dtype=out["pos"].dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--C", type=float, default=0.01)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    sp_names = C.vocab.name.to_numpy()
    is_sp = C.is_species

    df = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    runs = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs["row"] = runs["row"].astype(int)
    df = df.merge(runs[["run", "row", "split", "qc"]], on="run", how="inner")
    df = df[(df.split == "heldout") & (df.qc == "1")].reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    df["fold"] = df["fold_grp"].astype(int)
    rows = df["row"].to_numpy()
    y = df["y"].to_numpy()
    folds = df["fold"].to_numpy()
    studies = df["study"].to_numpy()

    print(f"Loaded {len(df)} heldout caries.tsv samples (cases={y.sum()}, ctrl={(1-y).sum()}, "
          f"studies={df['study'].nunique()}) [{time.time()-t0:.1f}s]", flush=True)

    Z, per_sample, xs = forward_all_tokens(model, enc, rows, dev, bs=64)
    print(f"Forward pass done: Z={Z.shape} [{time.time()-t0:.1f}s]", flush=True)

    # Fit strictly out-of-fold linear caries probe by fold_grp (no study leakage)
    oof_p = np.zeros(len(df), dtype=np.float64)
    oof_logit = np.zeros(len(df), dtype=np.float64)
    fold_params = {}
    for f in sorted(np.unique(folds)):
        tr = folds != f
        te = folds == f
        sc = StandardScaler()
        clf = LogisticRegression(C=a.C, max_iter=1000)
        clf.fit(sc.fit_transform(Z[tr]), y[tr])
        w_eff = clf.coef_[0] / sc.scale_
        b_eff = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))
        fold_params[int(f)] = (w_eff, b_eff, sc, clf)
        logits_te = Z[te] @ w_eff + b_eff
        oof_logit[te] = logits_te
        oof_p[te] = 1.0 / (1.0 + np.exp(-logits_te))

    oof_auc = float(roc_auc_score(y, oof_p))
    print(f"Out-of-fold caries AUROC (5-fold fold_grp): {oof_auc:.4f}", flush=True)

    # ---- Part 1: Exact per-species contextual caries score ----
    # For each sample i and each present species token t:
    #   s_{i,t} = w_eff^T h_{i,t} + b_eff   (in log-odds; sample logit == mean_t(s_{i,t}))
    #   contrib_{i,t} = (s_{i,t} - mean_t(s_{i,.})) / L_i  (linear marginal push on sample logit)
    # Check exactness on first 10 samples
    max_err = 0.0
    sp_scores_case = {}
    sp_scores_ctrl = {}
    sp_contrib_case = {}
    case_indices = np.where(y == 1)[0]

    # Build sparse-like matrix of per-species score for caries cases over all species tokens
    sp_tids = np.where(is_sp)[0]
    tid2col = {int(t): j for j, t in enumerate(sp_tids)}
    M_score = np.zeros((len(case_indices), len(sp_tids)), dtype=np.float32)  # raw contextual score (0 if absent)
    M_pos = np.zeros((len(case_indices), len(sp_tids)), dtype=np.float32)    # positive caries push only
    M_pres = np.zeros((len(case_indices), len(sp_tids)), dtype=np.bool_)

    case_pos_map = {int(idx): ci for ci, idx in enumerate(case_indices)}
    for i in range(len(df)):
        w_eff, b_eff, _, _ = fold_params[int(folds[i])]
        tids, ht = per_sample[i]
        s_tok = ht @ w_eff + b_eff
        if i < 10:
            max_err = max(max_err, abs(float(s_tok.mean()) - float(oof_logit[i])))
        s_mean = float(s_tok.mean())
        L = len(tids)
        is_case = (y[i] == 1)
        ci = case_pos_map.get(i, -1)
        for tid, sv in zip(tids, s_tok):
            tid_i = int(tid)
            if not is_sp[tid_i]:
                continue
            sv_f = float(sv)
            ct = (sv_f - s_mean) / L
            if is_case:
                sp_scores_case.setdefault(tid_i, []).append(sv_f)
                sp_contrib_case.setdefault(tid_i, []).append(ct)
                col = tid2col[tid_i]
                M_score[ci, col] = sv_f
                M_pos[ci, col] = max(0.0, sv_f)
                M_pres[ci, col] = True
            else:
                sp_scores_ctrl.setdefault(tid_i, []).append(sv_f)

    print(f"Exact linear decomposition max |mean(s_tok) - sample_logit|: {max_err:.2e}", flush=True)

    # Summarize species with >= 50 caries cases present
    sp_summary = []
    for tid_i, vals in sp_scores_case.items():
        if len(vals) < 50:
            continue
        arr = np.array(vals, float)
        carr = np.array(sp_contrib_case[tid_i], float)
        ctrl_vals = sp_scores_ctrl.get(tid_i, [])
        prev_case = len(vals) / len(case_indices)
        prev_ctrl = len(ctrl_vals) / int((y == 0).sum())
        sp_summary.append({
            "tid": tid_i,
            "name": str(sp_names[tid_i]),
            "n_case": len(vals),
            "prev_case": float(prev_case),
            "prev_ctrl": float(prev_ctrl),
            "mean_score": float(arr.mean()),
            "sd_score": float(arr.std()),
            "mean_contrib": float(carr.mean()),
            "total_pos_load": float(np.maximum(arr, 0.0).sum() / len(case_indices)),
        })

    sp_by_score = sorted(sp_summary, key=lambda d: d["mean_score"], reverse=True)
    sp_by_load = sorted(sp_summary, key=lambda d: d["total_pos_load"], reverse=True)

    print("\n=== Top 15 Cariogenic Species (by mean contextual caries score, n_case>=50) ===")
    for d in sp_by_score[:15]:
        print(f"  {d['name']:36s} | score={d['mean_score']:+.3f} ± {d['sd_score']:.3f} | "
              f"prev={100*d['prev_case']:4.1f}% (ctrl {100*d['prev_ctrl']:4.1f}%) | load={d['total_pos_load']:.3f}")

    print("\n=== Top 15 Protective Commensals (most negative contextual caries score, n_case>=50) ===")
    for d in sp_by_score[-15:][::-1]:
        print(f"  {d['name']:36s} | score={d['mean_score']:+.3f} ± {d['sd_score']:.3f} | "
              f"prev={100*d['prev_case']:4.1f}% (ctrl {100*d['prev_ctrl']:4.1f}%)")

    print("\n=== Top 15 Species by Population Caries Load (mean_pos_score * prev_case) ===")
    for d in sp_by_load[:15]:
        print(f"  {d['name']:36s} | load={d['total_pos_load']:.3f} | score={d['mean_score']:+.3f} | "
              f"prev={100*d['prev_case']:4.1f}% (ctrl {100*d['prev_ctrl']:4.1f}%)")

    # ---- Part 2: Caries patient ecological subtyping ----
    # Test clustering on L2-normalized positive caries driver profiles (top species with prev_case >= 0.05)
    keep_cols = np.where(M_pres.mean(axis=0) >= 0.05)[0]
    X_drv = M_pos[:, keep_cols]
    row_norms = np.linalg.norm(X_drv, axis=1)
    valid_c = row_norms > 1e-6
    X_drv_norm = normalize(X_drv[valid_c], norm="l2")
    pca_d = PCA(n_components=min(20, X_drv_norm.shape[1]), random_state=0).fit_transform(X_drv_norm)

    # Also test clustering directly on FM 512-d embeddings of caries cases (L2-normalized)
    Z_cases = normalize(Z[case_indices], norm="l2")
    pca_z = PCA(n_components=20, random_state=0).fit_transform(Z_cases)

    case_studies = studies[case_indices]
    case_sites = df["body_site"].to_numpy()[case_indices]

    print("\n=== Clustering Sweep (Driver-Profile Space vs FM-Embedding Space) ===")
    subtyping_summary = {}
    for space_name, X_cl, valid_mask in [
        ("driver_profile", pca_d, valid_c),
        ("fm_embedding", pca_z, np.ones(len(case_indices), dtype=bool)),
    ]:
        print(f"\n--- Space: {space_name} (n={valid_mask.sum()}) ---")
        subtyping_summary[space_name] = {}
        for K in (2, 3, 4, 5):
            km = KMeans(n_clusters=K, n_init=30, random_state=0).fit(X_cl)
            lab = km.labels_
            sil = float(silhouette_score(X_cl, lab))
            counts = [int((lab == k).sum()) for k in range(K)]
            # Check study diversity per cluster (number of studies with >= 5 cases in cluster)
            st_sub = case_studies[valid_mask]
            st_divs = []
            max_st_fracs = []
            for k in range(K):
                vc = pd.Series(st_sub[lab == k]).value_counts()
                st_divs.append(int((vc >= 5).sum()))
                max_st_fracs.append(float(vc.iloc[0] / vc.sum()))
            print(f"  K={K}: sil={sil:.3f} | sizes={counts} | studies(>=5)={st_divs} | max_study_frac={[round(v,2) for v in max_st_fracs]}")
            subtyping_summary[space_name][str(K)] = {
                "silhouette": sil, "sizes": counts, "studies_ge5": st_divs, "max_study_frac": max_st_fracs
            }

    # Inspect K=3 and K=4 in driver_profile space in detail!
    keep_tids = sp_tids[keep_cols]
    keep_names = [str(sp_names[t]) for t in keep_tids]
    cluster_details = {}
    for K in (3, 4):
        km = KMeans(n_clusters=K, n_init=30, random_state=0).fit(pca_d)
        lab = km.labels_
        print(f"\n=== Driver-Profile Subtypes (K={K}) ===")
        cinfo = []
        for k in range(K):
            mk = (lab == k)
            # Mean positive caries score in cluster k vs rest
            mean_k = X_drv[valid_c][mk].mean(axis=0)
            mean_rest = X_drv[valid_c][~mk].mean(axis=0)
            diff_k = mean_k - mean_rest
            top_enriched = np.argsort(diff_k)[::-1][:6]
            top_abs = np.argsort(mean_k)[::-1][:5]
            p_k = oof_p[case_indices][valid_c][mk].mean()
            st_vc = pd.Series(case_studies[valid_c][mk]).value_counts()
            site_vc = pd.Series(case_sites[valid_c][mk]).value_counts()
            print(f"  Subtype {k+1} (n={mk.sum()}, mean P={p_k:.3f}, n_studies={len(st_vc)}, top_site={site_vc.index[0]} {100*site_vc.iloc[0]/mk.sum():.0f}%):")
            print("    Enriched drivers:", ", ".join(f"{keep_names[j]} (+{diff_k[j]:.2f}, mean {mean_k[j]:.2f})" for j in top_enriched[:5]))
            print("    Top abs drivers: ", ", ".join(f"{keep_names[j]} ({mean_k[j]:.2f})" for j in top_abs[:5]))
            cinfo.append({
                "subtype": k + 1,
                "n": int(mk.sum()),
                "mean_p": float(p_k),
                "n_studies": int(len(st_vc)),
                "top_sites": {str(kk): int(vv) for kk, vv in site_vc.head(3).items()},
                "top_enriched": [{"name": keep_names[j], "tid": int(keep_tids[j]),
                                  "mean_in": float(mean_k[j]), "mean_out": float(mean_rest[j]),
                                  "diff": float(diff_k[j])} for j in top_enriched],
                "top_abs": [{"name": keep_names[j], "tid": int(keep_tids[j]),
                             "mean_in": float(mean_k[j])} for j in top_abs],
            })
        cluster_details[f"K{K}"] = cinfo

        # ---- Part 3: True In-Silico Knockout Validation for K=3 (subtype-specific targeting) ----
        if K == 3:
            print(f"\n=== Part 3: True In-Silico Top-3 Driver Panel Knockout Validation (K=3) ===")
            # For each subtype k, define its target panel = top 3 enriched species
            panels = {k: set(d["tid"] for d in cinfo[k]["top_enriched"][:3]) for k in range(K)}
            for k in range(K):
                print(f"  Panel {k+1}: {[d['name'] for d in cinfo[k]['top_enriched'][:3]]}")
            # Also a protective control panel = top 3 most negative commensals globally
            prot_panel = set(d["tid"] for d in sp_by_score[-3:])
            print(f"  Protective ctrl panel: {[d['name'] for d in sp_by_score[-3:]]}")

            # Evaluate knockout across ALL valid caries cases (1,190 * 4 panels = ~4,700 forward passes, ~30-60s!)
            valid_case_idx = case_indices[valid_c]
            ko_matrix = {}
            for pname, drop_set in [("Panel_1", panels[0]), ("Panel_2", panels[1]),
                                    ("Panel_3", panels[2]), ("Protective", prot_panel)]:
                ko_items = []
                ko_map = []
                for pos_i, orig_i in enumerate(valid_case_idx):
                    x_ko = remove_tokens(xs[orig_i], drop_set)
                    if x_ko is not None:
                        ko_items.append(x_ko)
                        ko_map.append(pos_i)
                Z_ko = eval_knockout_items(model, ko_items, dev, bs=128)
                deltas = np.zeros(len(valid_case_idx), dtype=np.float64)
                for m_i, pos_i in enumerate(ko_map):
                    orig_i = valid_case_idx[pos_i]
                    w_eff, b_eff, _, _ = fold_params[int(folds[orig_i])]
                    lg_ko = float(Z_ko[m_i] @ w_eff + b_eff)
                    p_ko = 1.0 / (1.0 + np.exp(-lg_ko))
                    deltas[pos_i] = p_ko - oof_p[orig_i]  # negative = risk drops!
                row_res = {}
                for sk in range(K):
                    vals_sk = deltas[lab == sk]
                    p_w = float(wilcoxon(vals_sk).pvalue) if np.any(vals_sk != 0) else 1.0
                    row_res[f"Subtype_{sk+1}"] = {
                        "mean_delta_p": float(vals_sk.mean()),
                        "median_delta_p": float(np.median(vals_sk)),
                        "frac_dropped": float((vals_sk < 0).mean()),
                        "wilcoxon_p": p_w,
                    }
                ko_matrix[pname] = row_res
                print(f"  KO {pname:10s} -> " + " | ".join(
                    f"Sub{sk+1}: {row_res[f'Subtype_{sk+1}']['mean_delta_p']:+.4f} ({100*row_res[f'Subtype_{sk+1}']['frac_dropped']:.0f}%↓)"
                    for sk in range(K)
                ), flush=True)

    out = {
        "model": str(SEL),
        "n_samples": len(df),
        "n_cases": int(y.sum()),
        "n_studies": int(df["study"].nunique()),
        "oof_auroc": oof_auc,
        "exact_decomp_max_err": float(max_err),
        "top_cariogenic": sp_by_score[:25],
        "top_protective": sp_by_score[-25:][::-1],
        "top_by_load": sp_by_load[:25],
        "subtyping_sweep": subtyping_summary,
        "cluster_details": cluster_details,
        "knockout_matrix_K3": ko_matrix,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_STAGE2_ETIOLOGY_PILOT", flush=True)


if __name__ == "__main__":
    main()
