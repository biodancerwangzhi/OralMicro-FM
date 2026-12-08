"""Supplement Scheme 3 pilot: longitudinal treatment/intervention tracking on final gs_spf model.

Evaluates 5 heldout longitudinal treatment/intervention cohorts (all QC=1, zero lockbox, zero fine-tuning):
  1. PRJEB51017: Stage III-IV periodontitis subgingival plaque (84 patients: V2 pre -> V4 2mo -> V8 14mo -> V12 26mo)
  2. PRJNA321534: Periodontitis plaque & saliva (pre D1 vs post D2 vs healthy H)
  3. PRJNA606501: Periodontitis vs health dental plaque (Baseline -> after_plaque_control -> Treatment)
  4. PRJNA997108: OSCC saliva (healthy_control vs oscc_pre_treatment vs oscc_follow_up, 31 paired)
  5. PRJEB18651: Periodontitis RCT (antibiotic vs placebo, before -> after)

Zero-shot probes trained on bench/tasks/perio.tsv and bench/tasks/oscc.tsv (excluding target study).
Compares OralMicro-FM vs CLR (species, genus) and untrained control.

Usage (LAN, env fm-bench):
  python scripts/paper/x_s_treatment_pilot.py --device cuda
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/s_treatment/pilot_treatment.json"

STUDIES = ["PRJEB51017", "PRJNA321534", "PRJNA606501", "PRJNA997108", "PRJEB18651"]


@torch.no_grad()
def embed_rows(model, enc, rows, dev, bs=64):
    xs = [enc.encode(int(r)) for r in rows]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def clr_matrix(C, rows, kind="species", min_prev=0.01):
    taxa = np.where(C.is_taxon & (C.is_species if kind == "species" else ~C.is_species))[0]
    col = -np.ones(C.V, np.int64)
    col[taxa] = np.arange(len(taxa))
    X = np.zeros((len(rows), len(taxa)), np.float64)
    for i, r in enumerate(rows):
        sl = slice(C.offsets[int(r)], C.offsets[int(r) + 1])
        t = C.tok[sl]
        c = C.cnt[sl]
        if kind == "genus":
            t = C.to_genus[t]
        cc = col[t]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], c[m])
    keep = (X > 0).mean(axis=0) >= min_prev
    Xk = X[:, keep] + 0.5
    lg = np.log(Xk)
    return lg - lg.mean(axis=1, keepdims=True)


def fit_predict_lr(Xtr, ytr, Xte, C_reg=0.01):
    sc = StandardScaler()
    clf = LogisticRegression(C=C_reg, max_iter=1000)
    clf.fit(sc.fit_transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def cos_dist(a, b):
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return 1.0 - np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)


def paired_summary(df, col_score, tp_a, tp_b, tp_col="tp", subj_col="subject_id"):
    a = df[df[tp_col] == tp_a].groupby(subj_col)[col_score].mean()
    b = df[df[tp_col] == tp_b].groupby(subj_col)[col_score].mean()
    common = a.index.intersection(b.index)
    if len(common) < 5:
        return {"n_paired": int(len(common))}
    va, vb = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    diff = vb - va
    p = float(wilcoxon(va, vb).pvalue) if np.any(diff != 0) else 1.0
    return {
        "n_paired": int(len(common)),
        "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
        "mean_delta": float(diff.mean()), "median_delta": float(np.median(diff)),
        "frac_decreased": float((diff < 0).mean()),
        "wilcoxon_p": p,
    }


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
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str,
                     usecols=["run_accession", "sample_accession"])
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, low_memory=False)
    sm = sm[["sample_accession", "subject_id", "body_site", "status", "condition", "group", "timepoint_raw"]]

    task_perio = pd.read_csv(ROOT / "data/preprocess/bench/tasks/perio.tsv", sep="\t", dtype=str)
    task_perio["row"] = task_perio["run"].map(C.row_of).astype(int)
    task_perio["y"] = task_perio["y"].astype(int)

    task_oscc = pd.read_csv(ROOT / "data/preprocess/bench/tasks/oscc.tsv", sep="\t", dtype=str)
    task_oscc["row"] = task_oscc["run"].map(C.row_of).astype(int)
    task_oscc["y"] = task_oscc["y"].astype(int)

    cohorts = {}
    all_rows_set = set(task_perio.row.tolist()) | set(task_oscc.row.tolist())
    for st in STUDIES:
        sub = runs_df[(runs_df.study == st) & (runs_df.split == "heldout") & (runs_df.qc == "1")]
        df = sub.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession")
        cohorts[st] = df.reset_index(drop=True)
        all_rows_set.update(df.row.tolist())
        print(f"Loaded {st}: {len(df)} heldout QC runs, {df.subject_id.nunique()} subjects", flush=True)

    all_rows = np.array(sorted(all_rows_set), dtype=np.int64)
    row2pos = {int(r): i for i, r in enumerate(all_rows)}
    print(f"Extracting features for {len(all_rows)} unique runs ({time.time()-t0:.1f}s)...", flush=True)
    F = {
        "oralfm": embed_rows(model, enc, all_rows, dev),
        "untrained": embed_rows(unt, enc, all_rows, dev),
        "clr_species": clr_matrix(C, all_rows, "species"),
        "clr_genus": clr_matrix(C, all_rows, "genus"),
    }
    print(f"Feature extraction done ({time.time()-t0:.1f}s)", flush=True)

    def zeroshot_scores(task_df, target_study, target_rows):
        tr = task_df[task_df.study != target_study]
        tr_pos = np.array([row2pos[int(r)] for r in tr.row])
        te_pos = np.array([row2pos[int(r)] for r in target_rows])
        ytr = tr.y.to_numpy()
        return {k: fit_predict_lr(F[k][tr_pos], ytr, F[k][te_pos]) for k in F}, te_pos

    out = {"model": str(SEL), "ckpt": "last", "cohorts": {}}

    # ---- 1. PRJEB51017: Periodontitis 4-timepoint longitudinal therapy (V2 -> V4 -> V8 -> V12) ----
    df = cohorts["PRJEB51017"].copy()
    tp_map = {
        "baseline (V2, pre-therapy)": "V2_pre",
        "2 months post-therapy (V4)": "V4_2mo",
        "14 months post-therapy (V8)": "V8_14mo",
        "26 months post-therapy (V12)": "V12_26mo",
    }
    df["tp"] = df["group"].map(tp_map)
    df = df[df["tp"].notna()].reset_index(drop=True)
    zs, te_pos = zeroshot_scores(task_perio, "PRJEB51017", df.row)
    res1 = {"n_runs": int(len(df)), "n_subjects": int(df.subject_id.nunique()), "methods": {}}
    print("\n=== PRJEB51017: Stage III-IV Periodontitis (V2 pre -> V4 2mo -> V8 14mo -> V12 26mo) ===", flush=True)
    for k in F:
        df["s"] = zs[k]
        by_tp = {tp: {"n": int((df.tp == tp).sum()), "mean": float(df[df.tp == tp]["s"].mean()),
                      "sd": float(df[df.tp == tp]["s"].std())}
                 for tp in ["V2_pre", "V4_2mo", "V8_14mo", "V12_26mo"]}
        pairs = {f"V2_to_{tp}": paired_summary(df, "s", "V2_pre", tp) for tp in ["V4_2mo", "V8_14mo", "V12_26mo"]}
        res1["methods"][k] = {"by_tp": by_tp, "paired": pairs}
        p2 = pairs["V2_to_V4_2mo"]
        print(f"  {k:12s} | V2={by_tp['V2_pre']['mean']:.3f} V4={by_tp['V4_2mo']['mean']:.3f} "
              f"V8={by_tp['V8_14mo']['mean']:.3f} V12={by_tp['V12_26mo']['mean']:.3f} | "
              f"V2->V4 dec={p2['frac_decreased']*100:.1f}% (n={p2['n_paired']}, p={p2['wilcoxon_p']:.2e})", flush=True)
    out["cohorts"]["PRJEB51017"] = res1

    # ---- 2. PRJNA321534: Periodontitis plaque & saliva (pre D1 vs post D2 vs healthy H) ----
    df = cohorts["PRJNA321534"].copy()
    zs, _ = zeroshot_scores(task_perio, "PRJNA321534", df.row)
    res2 = {"n_runs": int(len(df)), "n_subjects": int(df.subject_id.nunique()), "sites": {}}
    print("\n=== PRJNA321534: Periodontitis pre (D1) vs post (D2) vs healthy (H) ===", flush=True)
    for site, grps in [
        ("plaque", ("healthy_plaque", "diseased_plaque_pre_treatment", "diseased_plaque_post_treatment")),
        ("saliva", ("healthy_saliva", "diseased_saliva_pre_treatment", "diseased_saliva_post_treatment")),
    ]:
        g_h, g_pre, g_post = grps
        m_site = df["group"].isin(grps)
        sub = df[m_site].copy().reset_index(drop=True)
        idx_s = np.where(m_site.to_numpy())[0]
        sres = {"counts": sub["group"].value_counts().to_dict(), "methods": {}}
        for k in F:
            sub["s"] = zs[k][idx_s]
            means = {g: float(sub[sub.group == g]["s"].mean()) for g in grps}
            m_dh = sub.group.isin([g_pre, g_h])
            auc_dh = float(roc_auc_score((sub[m_dh].group == g_pre).astype(int), sub[m_dh]["s"]))
            m_dp = sub.group.isin([g_pre, g_post])
            auc_dp = float(roc_auc_score((sub[m_dp].group == g_pre).astype(int), sub[m_dp]["s"]))
            paired = paired_summary(sub, "s", g_pre, g_post, tp_col="group")
            sres["methods"][k] = {"means": means, "auc_pre_vs_H": auc_dh, "auc_pre_vs_post": auc_dp, "paired": paired}
            print(f"  {site:6s} {k:12s} | H={means[g_h]:.3f} Post={means[g_post]:.3f} Pre={means[g_pre]:.3f} | "
                  f"AUC(Pre/H)={auc_dh:.3f} AUC(Pre/Post)={auc_dp:.3f} paired_n={paired['n_paired']} "
                  f"dec={paired.get('frac_decreased', float('nan'))*100:.1f}% p={paired.get('wilcoxon_p', float('nan')):.2e}", flush=True)
        res2["sites"][site] = sres
    out["cohorts"]["PRJNA321534"] = res2

    # ---- 3. PRJNA606501: Periodontitis vs Health (Baseline -> after_plaque_control -> Treatment) ----
    df = cohorts["PRJNA606501"].copy()
    df["tp"] = df["timepoint_raw"].replace({"after_plaque_contrololar": "after_plaque_control"})
    zs, _ = zeroshot_scores(task_perio, "PRJNA606501", df.row)
    res3 = {"n_runs": int(len(df)), "n_subjects": int(df.subject_id.nunique()), "methods": {}}
    print("\n=== PRJNA606501: Periodontitis vs Health (Baseline -> after_plaque_control -> Treatment) ===", flush=True)
    for k in F:
        df["s"] = zs[k]
        tbl = {}
        for g in ["health", "periodontitis"]:
            tbl[g] = {}
            for tp in ["Baseline", "after_plaque_control", "Treatment"]:
                s = df[(df.group == g) & (df.tp == tp)]["s"]
                if len(s):
                    tbl[g][tp] = {"n": int(len(s)), "mean": float(s.mean()), "sd": float(s.std())}
        p_perio_pc = paired_summary(df[df.group == "periodontitis"], "s", "Baseline", "after_plaque_control")
        p_perio_tr = paired_summary(df[df.group == "periodontitis"], "s", "Baseline", "Treatment")
        p_hlth_pc = paired_summary(df[df.group == "health"], "s", "Baseline", "after_plaque_control")
        res3["methods"][k] = {"by_group_tp": tbl, "perio_base_to_pc": p_perio_pc,
                              "perio_base_to_tx": p_perio_tr, "health_base_to_pc": p_hlth_pc}
        print(f"  {k:12s} | Perio: Base={tbl['periodontitis']['Baseline']['mean']:.3f} "
              f"PC={tbl['periodontitis']['after_plaque_control']['mean']:.3f} "
              f"Tx={tbl['periodontitis']['Treatment']['mean']:.3f} "
              f"(Base->Tx dec={p_perio_tr.get('frac_decreased', float('nan'))*100:.1f}%, p={p_perio_tr.get('wilcoxon_p', float('nan')):.2e}) | "
              f"Health: Base={tbl['health']['Baseline']['mean']:.3f} PC={tbl['health']['after_plaque_control']['mean']:.3f}", flush=True)
    out["cohorts"]["PRJNA606501"] = res3

    # ---- 4. PRJNA997108: OSCC saliva (healthy_control vs oscc_pre_treatment vs oscc_follow_up) ----
    df = cohorts["PRJNA997108"].copy()
    zs, _ = zeroshot_scores(task_oscc, "PRJNA997108", df.row)
    res4 = {"n_runs": int(len(df)), "n_subjects": int(df.subject_id.nunique()), "methods": {}}
    print("\n=== PRJNA997108: OSCC Saliva (healthy vs pre-treatment vs follow-up) ===", flush=True)
    for k in F:
        df["s"] = zs[k]
        means = {g: {"n": int((df.group == g).sum()), "mean": float(df[df.group == g]["s"].mean())}
                 for g in ["healthy_control", "oscc_pre_treatment", "oscc_follow_up"]}
        m_ph = df.group.isin(["oscc_pre_treatment", "healthy_control"])
        auc_ph = float(roc_auc_score((df[m_ph].group == "oscc_pre_treatment").astype(int), df[m_ph]["s"]))
        m_pf = df.group.isin(["oscc_pre_treatment", "oscc_follow_up"])
        auc_pf = float(roc_auc_score((df[m_pf].group == "oscc_pre_treatment").astype(int), df[m_pf]["s"]))
        paired = paired_summary(df, "s", "oscc_pre_treatment", "oscc_follow_up", tp_col="group")
        res4["methods"][k] = {"means": means, "auc_pre_vs_H": auc_ph, "auc_pre_vs_followup": auc_pf, "paired": paired}
        print(f"  {k:12s} | H={means['healthy_control']['mean']:.3f} Pre={means['oscc_pre_treatment']['mean']:.3f} "
              f"FU={means['oscc_follow_up']['mean']:.3f} | AUC(Pre/H)={auc_ph:.3f} AUC(Pre/FU)={auc_pf:.3f} "
              f"paired_n={paired['n_paired']} dec={paired.get('frac_decreased', float('nan'))*100:.1f}% p={paired.get('wilcoxon_p', float('nan')):.2e}", flush=True)
    out["cohorts"]["PRJNA997108"] = res4

    # ---- 5. PRJEB18651: Periodontitis RCT (antibiotic vs placebo, before -> after) ----
    df = cohorts["PRJEB18651"].copy()
    zs, te_pos = zeroshot_scores(task_perio, "PRJEB18651", df.row)
    res5 = {"n_runs": int(len(df)), "n_subjects": int(df.subject_id.nunique()), "methods": {}}
    print("\n=== PRJEB18651: Periodontitis RCT (antibiotic vs placebo, before -> after) ===", flush=True)
    for k in F:
        df["s"] = zs[k]
        arm_res = {}
        deltas = {}
        shifts = {}
        for arm in ["antibiotic", "placebo"]:
            sub = df[df.group == arm]
            p_sum = paired_summary(sub, "s", "before", "after", tp_col="timepoint_raw")
            # per-subject deltas and cosine shifts
            b_rows = sub[sub.timepoint_raw == "before"].groupby("subject_id")["row"].first()
            a_rows = sub[sub.timepoint_raw == "after"].groupby("subject_id")["row"].first()
            common = b_rows.index.intersection(a_rows.index)
            b_s = sub[sub.timepoint_raw == "before"].groupby("subject_id")["s"].mean().loc[common].to_numpy()
            a_s = sub[sub.timepoint_raw == "after"].groupby("subject_id")["s"].mean().loc[common].to_numpy()
            deltas[arm] = a_s - b_s
            vb = F[k][np.array([row2pos[int(r)] for r in b_rows.loc[common]])]
            va = F[k][np.array([row2pos[int(r)] for r in a_rows.loc[common]])]
            sh = cos_dist(vb, va)
            shifts[arm] = sh
            p_sum["mean_cos_shift"] = float(sh.mean())
            p_sum["median_cos_shift"] = float(np.median(sh))
            arm_res[arm] = p_sum
        mwu_delta_p = float(mannwhitneyu(deltas["antibiotic"], deltas["placebo"], alternative="less").pvalue)
        mwu_shift_p = float(mannwhitneyu(shifts["antibiotic"], shifts["placebo"], alternative="greater").pvalue)
        res5["methods"][k] = {"arms": arm_res, "mwu_delta_abx_less_p": mwu_delta_p, "mwu_shift_abx_greater_p": mwu_shift_p}
        ab, pl = arm_res["antibiotic"], arm_res["placebo"]
        print(f"  {k:12s} | Abx(n={ab['n_paired']}): {ab['mean_a']:.3f}->{ab['mean_b']:.3f} (d={ab['mean_delta']:+.3f}, dec={ab['frac_decreased']*100:.0f}%, cos={ab['mean_cos_shift']:.3f}) | "
              f"Pbo(n={pl['n_paired']}): {pl['mean_a']:.3f}->{pl['mean_b']:.3f} (d={pl['mean_delta']:+.3f}, dec={pl['frac_decreased']*100:.0f}%, cos={pl['mean_cos_shift']:.3f}) | "
              f"p_delta={mwu_delta_p:.2e} p_shift={mwu_shift_p:.2e}", flush=True)
    out["cohorts"]["PRJEB18651"] = res5

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_S_TREATMENT_PILOT", flush=True)


if __name__ == "__main__":
    main()
