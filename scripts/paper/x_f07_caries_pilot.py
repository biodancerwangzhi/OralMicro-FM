"""Figure 7 pilot on final selected model (runs_paper/gs_spf/s2/d512_l12_h8, last.pt).

Evaluates both longitudinal early childhood caries (ECC) cohorts (all heldout, zero lockbox):
  1. PRJEB86033 (Yang 2025 Cell Host Microbe): single-tooth plaque, 89 children, T1-T5 (~11 mo)
     - Within-cohort 5-fold child-grouped CV & zero-shot cross-study transfer (caries.tsv minus study)
     - Pre-onset healthy teeth (C_H vs ConfidentH; C_H vs all non-C_H healthy) & current caries
     - Longitudinal trajectory of zero-shot risk score by hostgroup (H2H / H2C / C2C) & visits to onset
  2. PRJNA803343 (Kahharova 2023 J Dent Res): child saliva + supragingival plaque, 1/2.5/4 y -> 6.5 y
     - Within-cohort 5-fold child-grouped CV & zero-shot cross-study transfer (caries.tsv minus study)
     - Longitudinal trajectory of zero-shot risk score across T1/T2/T3 by onset group (CFAT/C6.5/C4/C2.5)

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_caries_pilot.py --device cuda
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_caries.json"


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
    """Build count matrix [len(rows), n_taxa] from corpus CSR."""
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
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    clf = LogisticRegression(C=C_reg, max_iter=1000)
    clf.fit(Xtr_s, ytr)
    return clf.predict_proba(Xte_s)[:, 1]


def cv_child_auc(X, y, groups, n_splits=5, reps=5, C_reg=0.01):
    aucs = []
    for r in range(reps):
        oof = np.zeros(len(y), np.float64)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for tr, te in sgkf.split(X, y, groups):
            oof[te] = fit_predict_lr(X[tr], y[tr], X[te], C_reg=C_reg)
        aucs.append(float(roc_auc_score(y, oof)))
    return float(np.mean(aucs)), float(np.std(aucs))


def boot_group_auc(y, s, groups, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    ix = {u: np.where(groups == u)[0] for u in ug}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([ix[u] for u in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs_df["row"] = runs_df["row"].astype(int)
    task_caries = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    task_caries["row"] = task_caries["run"].map(C.row_of).astype(int)
    task_caries["y"] = task_caries["y"].astype(int)

    # ---- Load Cohort 1: PRJEB86033 ----
    attr1 = pd.read_csv(ROOT / "data/preprocess/apps/caries/PRJEB86033_attr.tsv", sep="\t", dtype=str)
    r1 = runs_df[(runs_df.study == "PRJEB86033") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d1 = r1.merge(attr1, on="run", how="inner").reset_index(drop=True)
    print(f"Cohort 1 PRJEB86033: {len(d1)} heldout QC runs, {d1.host_subject_id.nunique()} children "
          f"| future_status_tooth: {d1.future_status_tooth.value_counts().to_dict()}", flush=True)

    # ---- Load Cohort 2: PRJNA803343 ----
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, low_memory=False)
    sm2 = sm[sm.study_accession == "PRJNA803343"][["sample_accession", "subject_id", "timepoint_raw", "body_site", "group"]]
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str, low_memory=False,
                     usecols=["run_accession", "sample_accession"])
    r2 = runs_df[(runs_df.study == "PRJNA803343") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d2 = r2.merge(rm, left_on="run", right_on="run_accession").merge(sm2, on="sample_accession")
    d2 = d2.rename(columns={"timepoint_raw": "tp", "body_site": "site"}).reset_index(drop=True)
    print(f"Cohort 2 PRJNA803343: {len(d2)} heldout QC runs, {d2.subject_id.nunique()} children", flush=True)

    # ---- Extract features for unique union of rows ----
    all_rows = np.unique(np.concatenate([d1.row.to_numpy(), d2.row.to_numpy(), task_caries.row.to_numpy()]))
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Extracting features for {len(all_rows)} unique runs ({time.time() - t0:.1f}s)...", flush=True)
    F_all = {
        "oralfm": embed_rows(model, enc, all_rows, dev),
        "untrained": embed_rows(unt, enc, all_rows, dev),
    }
    Xsp, sp_toks = token_counts(C, all_rows, genus_only=False)
    Xgn, _ = token_counts(C, all_rows, genus_only=True)
    F_all["clr_species"] = clr_matrix(Xsp, 0.01)
    F_all["clr_genus"] = clr_matrix(Xgn, 0.01)
    # S. mutans relative abundance (out of all species counts)
    sp_names = C.vocab.name.to_numpy()[sp_toks]
    sm_idx = np.where(sp_names == "Streptococcus mutans")[0]
    assert len(sm_idx) == 1
    sm_rel = Xsp[:, sm_idx[0]] / np.maximum(Xsp.sum(axis=1), 1.0)
    print(f"Feature extraction done ({time.time() - t0:.1f}s)", flush=True)

    out = {"model": str(SEL), "ckpt": "last", "cohort1": {}, "cohort2": {}}

    # ============================================================
    # COHORT 1: PRJEB86033 (Single-tooth ECC)
    # ============================================================
    pos1 = np.array([row2pos[int(r)] for r in d1.row])
    tr1_df = task_caries[task_caries.study != "PRJEB86033"].reset_index(drop=True)
    tr1_pos = np.array([row2pos[int(r)] for r in tr1_df.row])
    tr1_y = tr1_df.y.to_numpy()

    # Zero-shot cross-study scores on all d1 samples
    zs1 = {k: fit_predict_lr(F_all[k][tr1_pos], tr1_y, F_all[k][pos1]) for k in F_all}
    zs1["s_mutans"] = sm_rel[pos1]

    c1_tasks = [
        ("pre_CH_vs_ConfH", (d1.status_tooth == "H") & d1.future_status_tooth.isin(["C_H", "ConfidentH"]),
         lambda df: (df.future_status_tooth == "C_H").astype(int).to_numpy()),
        ("pre_CH_vs_AllStayH", (d1.status_tooth == "H") & d1.future_status_tooth.isin(["C_H", "ConfidentH", "RelativeH"]),
         lambda df: (df.future_status_tooth == "C_H").astype(int).to_numpy()),
        ("pre_CH_vs_RelH", (d1.status_tooth == "H") & d1.future_status_tooth.isin(["C_H", "RelativeH"]),
         lambda df: (df.future_status_tooth == "C_H").astype(int).to_numpy()),
        ("current_C_vs_ConfH", d1.future_status_tooth.isin(["Caries", "ConfidentH"]) | (d1.status_tooth == "C"),
         lambda df: (df.status_tooth == "C").astype(int).to_numpy()),
    ]
    c1_res = {}
    print("\n=== COHORT 1: PRJEB86033 (Single-tooth ECC) ===", flush=True)
    for tname, mask, yfn in c1_tasks:
        sub = d1[mask].reset_index(drop=True)
        idx_local = np.where(mask.to_numpy())[0]
        y = yfn(sub)
        g = sub.host_subject_id.to_numpy()
        rec = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "n_children": int(len(np.unique(g))), "methods": {}}
        for mk in list(F_all) + ["s_mutans"]:
            zs_auc = float(roc_auc_score(y, zs1[mk][idx_local]))
            zs_ci = boot_group_auc(y, zs1[mk][idx_local], g)
            if mk in F_all:
                cv_m, cv_sd = cv_child_auc(F_all[mk][pos1[idx_local]], y, g)
            else:
                cv_m, cv_sd = zs_auc, 0.0
            rec["methods"][mk] = {"within_cv": cv_m, "within_cv_sd": cv_sd, "zeroshot": zs_auc, "zeroshot_ci": zs_ci}
        c1_res[tname] = rec
        m = rec["methods"]
        print(f"{tname:20s} n={rec['n_pos']}/{rec['n_neg']} | "
              f"CV: FM={m['oralfm']['within_cv']:.3f} CLRsp={m['clr_species']['within_cv']:.3f} Unt={m['untrained']['within_cv']:.3f} | "
              f"ZS: FM={m['oralfm']['zeroshot']:.3f} CLRsp={m['clr_species']['zeroshot']:.3f} Unt={m['untrained']['zeroshot']:.3f} Smut={m['s_mutans']['zeroshot']:.3f}",
              flush=True)

    # Longitudinal trajectory on PRJEB86033 (zero-shot OralMicro-FM risk score by hostgroup x timepoint)
    d1["zs_fm"] = zs1["oralfm"]
    d1["zs_clr"] = zs1["clr_species"]
    d1["zs_unt"] = zs1["untrained"]
    traj1 = []
    for hg in ["H2H", "H2C", "C2C"]:
        for tp in ["T1", "T2", "T3", "T4", "T5"]:
            s = d1[(d1.hostgroup == hg) & (d1.timepoint == tp)]
            if len(s) >= 5:
                traj1.append({
                    "hostgroup": hg, "tp": tp, "n": int(len(s)),
                    "n_healthy_teeth": int((s.status_tooth == "H").sum()),
                    "fm_mean": float(s.zs_fm.mean()), "clr_mean": float(s.zs_clr.mean()), "unt_mean": float(s.zs_unt.mean()),
                })
    out["cohort1"] = {"tasks": c1_res, "traj_hostgroup_tp": traj1}

    # ============================================================
    # COHORT 2: PRJNA803343 (Child-level ECC, 1 / 2.5 / 4 y -> 6.5 y)
    # ============================================================
    pos2 = np.array([row2pos[int(r)] for r in d2.row])
    tr2_df = task_caries[task_caries.study != "PRJNA803343"].reset_index(drop=True)
    tr2_pos = np.array([row2pos[int(r)] for r in tr2_df.row])
    tr2_y = tr2_df.y.to_numpy()
    zs2 = {k: fit_predict_lr(F_all[k][tr2_pos], tr2_y, F_all[k][pos2]) for k in F_all}
    zs2["s_mutans"] = sm_rel[pos2]

    PRE = {"T1": ["C2.5", "C4", "C6.5"], "T2": ["C4", "C6.5"], "T3": ["C6.5"]}
    c2_res = []
    print("\n=== COHORT 2: PRJNA803343 (Pre-onset Child ECC, 1/2.5/4 y -> 6.5 y) ===", flush=True)
    for site in ("saliva", "supragingival_plaque"):
        for tp, pos_grps in PRE.items():
            mask = (d2.site == site) & (d2.tp == tp) & d2.group.isin(pos_grps + ["CFAT"])
            sub = d2[mask].reset_index(drop=True)
            idx_local = np.where(mask.to_numpy())[0]
            y = sub.group.isin(pos_grps).astype(int).to_numpy()
            g = sub.subject_id.to_numpy()
            rec = {"site": site, "tp": tp, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "methods": {}}
            for mk in list(F_all) + ["s_mutans"]:
                zs_auc = float(roc_auc_score(y, zs2[mk][idx_local]))
                zs_ci = boot_group_auc(y, zs2[mk][idx_local], g)
                if mk in F_all:
                    cv_m, cv_sd = cv_child_auc(F_all[mk][pos2[idx_local]], y, g)
                else:
                    cv_m, cv_sd = zs_auc, 0.0
                rec["methods"][mk] = {"within_cv": cv_m, "within_cv_sd": cv_sd, "zeroshot": zs_auc, "zeroshot_ci": zs_ci}
            c2_res.append(rec)
            m = rec["methods"]
            print(f"{site:20s} {tp} n={rec['n_pos']:3d}/{rec['n_neg']:2d} | "
                  f"CV: FM={m['oralfm']['within_cv']:.3f} CLRsp={m['clr_species']['within_cv']:.3f} Unt={m['untrained']['within_cv']:.3f} | "
                  f"ZS: FM={m['oralfm']['zeroshot']:.3f} CLRsp={m['clr_species']['zeroshot']:.3f} Unt={m['untrained']['zeroshot']:.3f} Smut={m['s_mutans']['zeroshot']:.3f}",
                  flush=True)

    # Trajectory on PRJNA803343 by onset group x timepoint (plaque + saliva)
    d2["zs_fm"] = zs2["oralfm"]
    traj2 = []
    for site in ("saliva", "supragingival_plaque"):
        for grp in ("CFAT", "C6.5", "C4", "C2.5"):
            for tp in ("T1", "T2", "T3"):
                s = d2[(d2.site == site) & (d2.group == grp) & (d2.tp == tp)]
                if len(s) >= 5:
                    traj2.append({"site": site, "group": grp, "tp": tp, "n": int(len(s)), "fm_mean": float(s.zs_fm.mean())})
    out["cohort2"] = {"pre_onset": c2_res, "traj_group_tp": traj2}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time() - t0:.1f}s)\nDONE_F07_PILOT", flush=True)


if __name__ == "__main__":
    main()
