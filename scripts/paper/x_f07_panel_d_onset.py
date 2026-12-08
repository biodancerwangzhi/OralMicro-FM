"""Compute Panel d (single-tooth onset-aligned trajectory) & healthy-teeth-only trajectory on PRJEB86033.

Uses frozen final selected model (runs_paper/gs_spf/s2/d512_l12_h8, last.pt), heldout QC=1 only, zero lockbox.
Zero-shot caries risk probe trained on bench/tasks/caries.tsv excluding PRJEB86033.

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_panel_d_onset.py --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/panel_d_onset.json"


@torch.no_grad()
def embed_rows(model, enc, rows, dev, bs=64):
    xs = [enc.encode(int(r)) for r in rows]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def token_counts(C, rows, genus_only=False):
    taxa = np.where(C.is_taxon & (~C.is_species if genus_only else C.is_species))[0]
    col = -np.ones(C.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    X = np.zeros((len(rows), len(taxa)), np.float64)
    for i, r in enumerate(rows):
        sl = slice(C.offsets[int(r)], C.offsets[int(r) + 1])
        t = C.tok[sl]
        c = C.cnt[sl]
        cc = col[t]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], c[m])
    return X, taxa


def clr_matrix(X, min_prev=0.01):
    keep = (X > 0).mean(axis=0) >= min_prev
    Xk = X[:, keep] + 0.5
    lg = np.log(Xk)
    return lg - lg.mean(axis=1, keepdims=True)


def fit_predict_lr(Xtr, ytr, Xte, C_reg=0.01):
    sc = StandardScaler()
    clf = LogisticRegression(C=C_reg, max_iter=1000)
    clf.fit(sc.fit_transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def boot_mean_ci(vals, groups, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    ix = {u: np.where(groups == u)[0] for u in ug}
    ms = []
    for _ in range(n_boot):
        idx = np.concatenate([ix[u] for u in rng.choice(ug, len(ug), replace=True)])
        ms.append(float(vals[idx].mean()))
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs_df["row"] = runs_df["row"].astype(int)
    attr = pd.read_csv(ROOT / "data/preprocess/apps/caries/PRJEB86033_attr.tsv", sep="\t", dtype=str)
    r1 = runs_df[(runs_df.study == "PRJEB86033") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d1 = r1.merge(attr, on="run", how="inner").reset_index(drop=True)

    task_caries = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    tr_df = task_caries[task_caries.study != "PRJEB86033"].reset_index(drop=True)
    tr_df["row"] = tr_df["run"].map(C.row_of).astype(int)
    tr_df["y"] = tr_df["y"].astype(int)

    all_rows = np.unique(np.concatenate([d1.row.to_numpy(), tr_df.row.to_numpy()]))
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Extracting features for {len(all_rows)} unique runs ({time.time()-t0:.1f}s)...", flush=True)
    F = {
        "oralfm": embed_rows(model, enc, all_rows, dev),
        "untrained": embed_rows(unt, enc, all_rows, dev),
    }
    Xsp, sp_toks = token_counts(C, all_rows, genus_only=False)
    F["clr_species"] = clr_matrix(Xsp, 0.01)
    sp_names = C.vocab.name.to_numpy()[sp_toks]
    sm_idx = np.where(sp_names == "Streptococcus mutans")[0][0]
    sm_rel = Xsp[:, sm_idx] / np.maximum(Xsp.sum(axis=1), 1.0)
    print(f"Features done ({time.time()-t0:.1f}s)", flush=True)

    tr_pos = np.array([row2pos[int(r)] for r in tr_df.row])
    te_pos = np.array([row2pos[int(r)] for r in d1.row])
    tr_y = tr_df.y.to_numpy()

    scores = {k: fit_predict_lr(F[k][tr_pos], tr_y, F[k][te_pos]) for k in F}
    scores["s_mutans"] = sm_rel[te_pos]
    for k, v in scores.items():
        d1[f"s_{k}"] = v

    # Identify transitioning teeth (H -> C)
    tp_num = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}
    d1["t"] = d1["timepoint"].map(tp_num)
    d1["tooth_id"] = d1["host_subject_id"] + ":" + d1["position"]
    onset = d1[d1.status_tooth == "C"].groupby("tooth_id")["t"].min()
    d1["t_onset"] = d1["tooth_id"].map(onset)
    d1["rel_t"] = d1["t"] - d1["t_onset"]

    trans_teeth = d1[(d1.status_tooth == "H") & (d1.rel_t < 0)]["tooth_id"].unique()
    sub = d1[d1.tooth_id.isin(trans_teeth)].copy().reset_index(drop=True)
    conf = d1[d1.future_status_tooth == "ConfidentH"].copy().reset_index(drop=True)

    out = {
        "model": str(SEL),
        "n_trans_teeth": int(len(trans_teeth)),
        "n_trans_children": int(sub.host_subject_id.nunique()),
        "n_conf_samples": int(len(conf)),
        "n_conf_children": int(conf.host_subject_id.nunique()),
        "confident_h_baseline": {},
        "onset_aligned": {},
        "paired_pre_to_onset": {},
        "healthy_only_hostgroup_tp": [],
    }

    print("\n=== ConfidentH baseline (sustained healthy teeth) ===", flush=True)
    for k in scores:
        v = conf[f"s_{k}"].to_numpy()
        g = conf["host_subject_id"].to_numpy()
        out["confident_h_baseline"][k] = {
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))],
            "ci95_child": boot_mean_ci(v, g),
        }
        b = out["confident_h_baseline"][k]
        print(f"  {k:12s}: mean={b['mean']:.3f} (95% CI {b['ci95_child'][0]:.3f}-{b['ci95_child'][1]:.3f}), median={b['median']:.3f}", flush=True)

    print("\n=== Single-tooth onset-aligned trajectory (rel_t = t - t_onset) ===", flush=True)
    for k in scores:
        rows_k = []
        conf_v = conf[f"s_{k}"].to_numpy()
        for rt in [-4, -3, -2, -1, 0, 1, 2]:
            s_rt = sub[sub.rel_t == rt]
            v = s_rt[f"s_{k}"].to_numpy()
            g = s_rt["host_subject_id"].to_numpy()
            y_bin = np.concatenate([np.ones(len(v)), np.zeros(len(conf_v))])
            s_bin = np.concatenate([v, conf_v])
            auc_vs_conf = float(roc_auc_score(y_bin, s_bin))
            p_vs_conf = float(mannwhitneyu(v, conf_v, alternative="greater").pvalue)
            rows_k.append({
                "rel_t": int(rt),
                "n_teeth": int(len(v)),
                "n_children": int(len(np.unique(g))),
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "ci95_child": boot_mean_ci(v, g),
                "auc_vs_confH": auc_vs_conf,
                "mwu_vs_confH_p": p_vs_conf,
            })
        # Trend from -4..0
        pre_to_0 = sub[sub.rel_t.isin([-4, -3, -2, -1, 0])]
        rho = spearmanr(pre_to_0["rel_t"], pre_to_0[f"s_{k}"])
        out["onset_aligned"][k] = {"by_rel_t": rows_k, "spearman_m4_to_0": float(rho.statistic), "spearman_p": float(rho.pvalue)}

        # Paired within-tooth Wilcoxon tests (-1 -> 0, -2 -> 0, -2 -> -1)
        piv = sub.pivot_table(index="tooth_id", columns="rel_t", values=f"s_{k}", aggfunc="mean")
        pairs = {}
        for a_t, b_t in [(-2, -1), (-1, 0), (-2, 0), (-3, 0)]:
            if a_t in piv.columns and b_t in piv.columns:
                p_df = piv[[a_t, b_t]].dropna()
                if len(p_df) >= 5:
                    diff = (p_df[b_t] - p_df[a_t]).to_numpy()
                    wp = float(wilcoxon(p_df[a_t], p_df[b_t]).pvalue) if np.any(diff != 0) else 1.0
                    pairs[f"{a_t}_to_{b_t}"] = {
                        "n_teeth": int(len(p_df)),
                        "mean_a": float(p_df[a_t].mean()),
                        "mean_b": float(p_df[b_t].mean()),
                        "mean_delta": float(diff.mean()),
                        "frac_increased": float((diff > 0).mean()),
                        "wilcoxon_p": wp,
                    }
        out["paired_pre_to_onset"][k] = pairs

        line = " | ".join([f"{r['rel_t']:+d}:{r['mean']:.3f}(AUC={r['auc_vs_confH']:.2f})" for r in rows_k if r["rel_t"] in [-3, -2, -1, 0, 1]])
        p10 = pairs.get("-1_to_0", {})
        print(f"  {k:12s} | {line} | rho(-4..0)={rho.statistic:.3f}(p={rho.pvalue:.2e}) | -1->0: {p10.get('mean_delta', float('nan')):+.3f} (inc={p10.get('frac_increased', float('nan'))*100:.0f}%, p={p10.get('wilcoxon_p', float('nan')):.2e})", flush=True)

    # Also compute healthy-teeth-only hostgroup x tp trajectory
    print("\n=== Healthy-teeth-only (status_tooth=='H') hostgroup x T1..T5 ===", flush=True)
    dh = d1[d1.status_tooth == "H"]
    for hg in ["H2H", "H2C", "C2C"]:
        vals_str = []
        for tp in ["T1", "T2", "T3", "T4", "T5"]:
            s = dh[(dh.hostgroup == hg) & (dh.timepoint == tp)]
            if len(s) >= 5:
                rec = {
                    "hostgroup": hg, "tp": tp, "n_healthy_teeth": int(len(s)),
                    "n_children": int(s.host_subject_id.nunique()),
                }
                for k in scores:
                    rec[f"{k}_mean"] = float(s[f"s_{k}"].mean())
                    rec[f"{k}_ci95"] = boot_mean_ci(s[f"s_{k}"].to_numpy(), s["host_subject_id"].to_numpy())
                out["healthy_only_hostgroup_tp"].append(rec)
                vals_str.append(f"{tp}:{rec['oralfm_mean']:.3f}(n={rec['n_healthy_teeth']})")
        print(f"  {hg:3s} (FM): " + "  ".join(vals_str), flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_PANEL_D", flush=True)


if __name__ == "__main__":
    main()
