"""MGM2-Fig-4-style feasibility pilot: community state transition & recovery prediction.

Tests frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt) on 3 strictly heldout
longitudinal/intervention oral cohorts (QC=1, zero fine-tuning, zero lockbox):
  1. PRJEB18651: Periodontitis Antibiotic vs Placebo RCT (before -> after)
  2. PRJEB51017: Stage III-IV Periodontitis 26-month therapy & recovery (V2 -> V4/V8/V12, V4 -> V8/V12)
  3. PRJEB86033: ECC single-tooth longitudinal progression (T_k -> T_{k+1}, T1 -> T2/T3)

Metrics (exact MGM2 Fig 4c/g):
  - Bray-Curtis dissimilarity (lower is better)
  - Response cosine similarity: cos(y_true - y_init, y_pred - y_init) (higher is better)

Strict subject-grouped 5-fold CV with inner RidgeCV alpha selection.

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_state_transition_pilot.py --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_state_transition.json"
ALPHAS = np.logspace(-1, 5, 13)


@torch.no_grad()
def embed_rows(model, enc, rows, dev, bs=64):
    xs = [enc.encode(int(r)) for r in rows]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def species_rel_and_clr(C, rows):
    sp_toks = np.where(C.is_taxon & C.is_species)[0]
    col = -np.ones(C.V, np.int64)
    col[sp_toks] = np.arange(len(sp_toks))
    X = np.zeros((len(rows), len(sp_toks)), np.float64)
    for i, r in enumerate(rows):
        sl = slice(C.offsets[int(r)], C.offsets[int(r) + 1])
        cc = col[C.tok[sl]]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], C.cnt[sl][m])
    rel = X / np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    lg = np.log(X + 0.5)
    clr = lg - lg.mean(axis=1, keepdims=True)
    names = C.vocab.name.to_numpy()[sp_toks].tolist()
    return rel, clr, names


def bray_curtis(y_true, y_pred):
    # Both rows sum to 1 -> BC = 0.5 * L1
    return 0.5 * np.abs(y_true - y_pred).sum(axis=1)


def response_cosine(y_init, y_true, y_pred):
    dt = y_true - y_init
    dp = y_pred - y_init
    nt = np.linalg.norm(dt, axis=1)
    np_ = np.linalg.norm(dp, axis=1)
    denom = nt * np_
    out = np.zeros(len(dt), np.float64)
    m = denom > 1e-12
    out[m] = np.sum(dt[m] * dp[m], axis=1) / denom[m]
    return out


def project_simplex(y_init, dy_pred):
    yp = np.clip(y_init + dy_pred, 0.0, None)
    s = yp.sum(axis=1, keepdims=True)
    m = s[:, 0] > 1e-12
    yp[m] = yp[m] / s[m]
    yp[~m] = y_init[~m]
    return yp


def eval_transition(y_init, y_true, feats_dict, groups, cond=None, n_splits=5):
    """Subject-grouped 5-fold CV predicting y_true - y_init."""
    n = len(y_init)
    dy_true = y_true - y_init
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    splits = list(gkf.split(np.zeros(n), groups=groups))

    results = {}

    # 1. No-change persistence baseline
    bc0 = bray_curtis(y_true, y_init)
    results["no_change"] = {"bc": float(bc0.mean()), "cos": 0.0}

    # 2. Mean-shift baseline (arm-conditioned if cond is provided)
    yp_mean = np.zeros_like(y_true)
    for tr, te in splits:
        if cond is None:
            dy_hat = np.broadcast_to(dy_true[tr].mean(axis=0), (len(te), y_true.shape[1]))
        else:
            dy_hat = np.zeros((len(te), y_true.shape[1]))
            for cval in np.unique(cond[tr]):
                m_tr = cond[tr] == cval
                m_te = cond[te] == cval
                if m_te.any():
                    dy_hat[m_te] = dy_true[tr][m_tr].mean(axis=0)
        yp_mean[te] = project_simplex(y_init[te], dy_hat)
    results["mean_shift"] = {
        "bc": float(bray_curtis(y_true, yp_mean).mean()),
        "cos": float(response_cosine(y_init, y_true, yp_mean).mean()),
    }

    # 3. Feature-based RidgeCV models
    preds_oof = {"mean_shift": yp_mean}
    for name, X in feats_dict.items():
        yp = np.zeros_like(y_true)
        for tr, te in splits:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xte = sc.transform(X[te])
            if cond is not None:
                c_tr = cond[tr].reshape(-1, 1)
                c_te = cond[te].reshape(-1, 1)
                Xtr = np.hstack([Xtr, c_tr])
                Xte = np.hstack([Xte, c_te])
            reg = RidgeCV(alphas=ALPHAS)
            reg.fit(Xtr, dy_true[tr])
            dy_hat = reg.predict(Xte)
            yp[te] = project_simplex(y_init[te], dy_hat)
        results[name] = {
            "bc": float(bray_curtis(y_true, yp).mean()),
            "cos": float(response_cosine(y_init, y_true, yp).mean()),
        }
        preds_oof[name] = yp

    return results, preds_oof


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
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str,
                     usecols=["run_accession", "sample_accession"])
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, low_memory=False)
    sm = sm[["sample_accession", "subject_id", "body_site", "group", "timepoint_raw"]]

    # Load 3 cohorts
    d_rct = runs_df[(runs_df.study == "PRJEB18651") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d_rct = d_rct.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession").reset_index(drop=True)

    d_per = runs_df[(runs_df.study == "PRJEB51017") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d_per = d_per.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession").reset_index(drop=True)
    tp_map = {
        "baseline (V2, pre-therapy)": "V2",
        "2 months post-therapy (V4)": "V4",
        "14 months post-therapy (V8)": "V8",
        "26 months post-therapy (V12)": "V12",
    }
    d_per["tp"] = d_per["group"].map(tp_map)
    d_per = d_per[d_per["tp"].notna()].reset_index(drop=True)

    attr_c1 = pd.read_csv(ROOT / "data/preprocess/apps/caries/PRJEB86033_attr.tsv", sep="\t", dtype=str)
    d_c1 = runs_df[(runs_df.study == "PRJEB86033") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d_c1 = d_c1.merge(attr_c1, on="run", how="inner").reset_index(drop=True)

    all_rows = np.unique(np.concatenate([d_rct.row.to_numpy(), d_per.row.to_numpy(), d_c1.row.to_numpy()]))
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Extracting embeddings & species rel/CLR for {len(all_rows)} unique runs ({time.time()-t0:.1f}s)...", flush=True)
    E_fm = embed_rows(model, enc, all_rows, dev)
    E_un = embed_rows(unt, enc, all_rows, dev)
    REL, CLR, sp_names = species_rel_and_clr(C, all_rows)
    print(f"Features done ({time.time()-t0:.1f}s)", flush=True)

    def make_feats(pos_init):
        return {
            "raw_abund": REL[pos_init],
            "clr_species": CLR[pos_init],
            "untrained": E_un[pos_init],
            "untrained_plus_abund": np.hstack([E_un[pos_init], REL[pos_init]]),
            "oralfm": E_fm[pos_init],
            "oralfm_plus_abund": np.hstack([E_fm[pos_init], REL[pos_init]]),
        }

    out = {"model": str(SEL), "tasks": {}}

    # ---- Cohort A: PRJEB18651 Antibiotic vs Placebo RCT (before -> after) ----
    pairs_a = []
    for (sid, arm), g in d_rct.groupby(["subject_id", "group"]):
        if arm not in ("antibiotic", "placebo"):
            continue
        b = g[g.timepoint_raw == "before"]
        af = g[g.timepoint_raw == "after"]
        if len(b) >= 1 and len(af) >= 1:
            pairs_a.append((sid, 1.0 if arm == "antibiotic" else 0.0, int(b.iloc[0]["row"]), int(af.iloc[0]["row"])))
    sids = np.array([p[0] for p in pairs_a])
    cond = np.array([p[1] for p in pairs_a])
    p0 = np.array([row2pos[p[2]] for p in pairs_a])
    p1 = np.array([row2pos[p[3]] for p in pairs_a])

    res_a, oof_a = eval_transition(REL[p0], REL[p1], make_feats(p0), sids, cond=cond)
    # Top 10 changing species under antibiotic
    m_abx = cond == 1.0
    m_pbo = cond == 0.0
    dy_obs = REL[p1] - REL[p0]
    dy_fm = oof_a["oralfm_plus_abund"] - REL[p0]
    top_idx = np.argsort(np.abs(dy_obs[m_abx].mean(axis=0)))[::-1][:12]
    top_sp_a = [
        {
            "species": sp_names[i],
            "obs_abx": float(dy_obs[m_abx, i].mean()),
            "pred_abx": float(dy_fm[m_abx, i].mean()),
            "obs_pbo": float(dy_obs[m_pbo, i].mean()),
            "pred_pbo": float(dy_fm[m_pbo, i].mean()),
        }
        for i in top_idx
    ]
    out["tasks"]["PRJEB18651_rct"] = {
        "n_pairs": len(pairs_a), "n_abx": int(m_abx.sum()), "n_pbo": int(m_pbo.sum()),
        "metrics": res_a, "top_species": top_sp_a,
    }
    print(f"\n=== PRJEB18651 RCT (n={len(pairs_a)}: Abx={int(m_abx.sum())}, Pbo={int(m_pbo.sum())}) ===", flush=True)
    for k, v in res_a.items():
        print(f"  {k:20s} | BC={v['bc']:.4f} | Cos={v['cos']:.4f}", flush=True)

    # ---- Cohort B: PRJEB51017 Periodontitis 26-mo therapy & recovery ----
    out["tasks"]["PRJEB51017"] = {}
    for ta, tb in [("V2", "V4"), ("V2", "V8"), ("V2", "V12"), ("V4", "V8"), ("V4", "V12")]:
        pairs_b = []
        for sid, g in d_per.groupby("subject_id"):
            ga = g[g.tp == ta]
            gb = g[g.tp == tb]
            if len(ga) >= 1 and len(gb) >= 1:
                pairs_b.append((sid, int(ga.iloc[0]["row"]), int(gb.iloc[0]["row"])))
        sids_b = np.array([p[0] for p in pairs_b])
        pb0 = np.array([row2pos[p[1]] for p in pairs_b])
        pb1 = np.array([row2pos[p[2]] for p in pairs_b])
        res_b, oof_b = eval_transition(REL[pb0], REL[pb1], make_feats(pb0), sids_b)
        out["tasks"]["PRJEB51017"][f"{ta}_to_{tb}"] = {"n_pairs": len(pairs_b), "metrics": res_b}
        print(f"\n=== PRJEB51017 {ta}->{tb} (n={len(pairs_b)}) ===", flush=True)
        for k, v in res_b.items():
            print(f"  {k:20s} | BC={v['bc']:.4f} | Cos={v['cos']:.4f}", flush=True)

    # ---- Cohort C: PRJEB86033 ECC single-tooth longitudinal transitions ----
    tp_num = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}
    d_c1["t"] = d_c1["timepoint"].map(tp_num)
    d_c1["tooth_id"] = d_c1["host_subject_id"] + ":" + d_c1["position"]
    pairs_c = []
    for tid, g in d_c1.groupby("tooth_id"):
        g = g.sort_values("t")
        rows_g = g.to_dict("records")
        for i in range(len(rows_g) - 1):
            if rows_g[i + 1]["t"] == rows_g[i]["t"] + 1:
                pairs_c.append((rows_g[i]["host_subject_id"], int(rows_g[i]["row"]), int(rows_g[i + 1]["row"])))
    sids_c = np.array([p[0] for p in pairs_c])
    pc0 = np.array([row2pos[p[1]] for p in pairs_c])
    pc1 = np.array([row2pos[p[2]] for p in pairs_c])
    res_c, _ = eval_transition(REL[pc0], REL[pc1], make_feats(pc0), sids_c)
    out["tasks"]["PRJEB86033_next_visit"] = {
        "n_pairs": len(pairs_c), "n_children": int(len(np.unique(sids_c))), "metrics": res_c,
    }
    print(f"\n=== PRJEB86033 next-visit tooth transition (n={len(pairs_c)}, children={len(np.unique(sids_c))}) ===", flush=True)
    for k, v in res_c.items():
        print(f"  {k:20s} | BC={v['bc']:.4f} | Cos={v['cos']:.4f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_STATE_TRANSITION", flush=True)


if __name__ == "__main__":
    main()
