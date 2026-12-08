"""Compute clinical temporal risk inference analyses on Cohort 1 (PRJEB86033) for Fig 7a.

1. Prospective risk stratification from T1 clinically healthy teeth (and T1 caries-free children):
   stratify by T1 zero-shot OralMicro-FM risk tertiles (Low / Mid / High) -> cumulative onset T2..T5.
2. Real representative individual tooth & child temporal risk profiles (T1..T5) with clinical H/C labels.

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_temporal_inference.py --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/c1_temporal_inference.json"


@torch.no_grad()
def embed_rows(model, enc, rows, dev, bs=64):
    xs = [enc.encode(int(r)) for r in rows]
    parts = []
    for s in range(0, len(xs), bs):
        b = {k: v.to(dev) for k, v in collate(xs[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)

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
    X = embed_rows(model, enc, all_rows, dev)
    tr_pos = np.array([row2pos[int(r)] for r in tr_df.row])
    te_pos = np.array([row2pos[int(r)] for r in d1.row])

    sc = StandardScaler()
    clf = LogisticRegression(C=0.01, max_iter=1000)
    clf.fit(sc.fit_transform(X[tr_pos]), tr_df.y.to_numpy())
    d1["fm_risk"] = clf.predict_proba(sc.transform(X[te_pos]))[:, 1]

    tp_num = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}
    d1["t"] = d1["timepoint"].map(tp_num)
    d1["tooth_id"] = d1["host_subject_id"] + ":" + d1["position"]

    # 1. Prospective risk stratification from T1 clinically healthy teeth with >=1 follow-up
    t1_h = d1[(d1.t == 1) & (d1.status_tooth == "H")].copy()
    fu = d1[d1.t > 1]
    fu_teeth = set(fu["tooth_id"].unique())
    t1_h = t1_h[t1_h.tooth_id.isin(fu_teeth)].copy()

    # For each T1 healthy tooth, find earliest C timepoint (or None) and last observed timepoint
    onset_t = fu[fu.status_tooth == "C"].groupby("tooth_id")["t"].min()
    last_t = fu.groupby("tooth_id")["t"].max()
    t1_h["onset_t"] = t1_h["tooth_id"].map(onset_t)
    t1_h["last_t"] = t1_h["tooth_id"].map(last_t)
    t1_h["ever_c"] = t1_h["onset_t"].notna().astype(int)

    # Tertiles of T1 fm_risk
    q33, q67 = np.percentile(t1_h["fm_risk"], [33.333, 66.667])
    t1_h["risk_tertile"] = pd.cut(
        t1_h["fm_risk"], bins=[-1, q33, q67, 2], labels=["Low", "Mid", "High"]
    )

    # Kaplan-Meier style cumulative incidence across T2..T5 (accounts for censoring at last_t)
    strat_tooth = {"n_teeth": int(len(t1_h)), "n_children": int(t1_h.host_subject_id.nunique()),
                   "tertile_cuts": [float(q33), float(q67)], "groups": {}}
    for grp in ["Low", "Mid", "High"]:
        sub = t1_h[t1_h.risk_tertile == grp]
        surv = 1.0
        km_inc = [0.0]  # T1 = 0% (all healthy at T1)
        at_risk_list = [int(len(sub))]
        events_list = [0]
        for tp in [2, 3, 4, 5]:
            # At risk at tp: still followed to >= tp AND not yet onset before tp
            at_risk = sub[(sub.last_t >= tp) & (sub.onset_t.isna() | (sub.onset_t >= tp))]
            events = sub[sub.onset_t == tp]
            n_ar = len(at_risk)
            n_ev = len(events)
            if n_ar > 0:
                surv *= (1.0 - n_ev / n_ar)
            km_inc.append(float(1.0 - surv))
            at_risk_list.append(int(n_ar))
            events_list.append(int(n_ev))
        strat_tooth["groups"][grp] = {
            "n_teeth": int(len(sub)),
            "n_ever_c": int(sub.ever_c.sum()),
            "raw_ever_c_rate": float(sub.ever_c.mean()),
            "km_cum_inc_T1_to_T5": km_inc,
            "at_risk_T1_to_T5": at_risk_list,
            "events_T1_to_T5": events_list,
            "mean_t1_risk": float(sub.fm_risk.mean()),
        }
        print(f"Tooth T1 tertile {grp:4s} (n={len(sub):3d}, everC={sub.ever_c.sum():2d}/{len(sub):3d}={sub.ever_c.mean():.3f}): KM T1..T5 = {[round(v, 3) for v in km_inc]}", flush=True)

    # Fisher exact High vs Low ever_c, and chi2 across all 3 tertiles
    lo_s = t1_h[t1_h.risk_tertile == "Low"]["ever_c"]
    hi_s = t1_h[t1_h.risk_tertile == "High"]["ever_c"]
    _, p_hl = fisher_exact([[int(hi_s.sum()), int((1 - hi_s).sum())],
                            [int(lo_s.sum()), int((1 - lo_s).sum())]])
    ct = pd.crosstab(t1_h["risk_tertile"], t1_h["ever_c"])
    chi2_p = float(chi2_contingency(ct).pvalue)
    strat_tooth["high_vs_low_fisher_p"] = float(p_hl)
    strat_tooth["tertile_chi2_p"] = chi2_p
    print(f"Tooth High vs Low Fisher p = {p_hl:.2e}, 3-tertile chi2 p = {chi2_p:.2e}", flush=True)

    # 2. Same but restricted to children who are 100% caries-free at T1 (H2H + H2C only)
    t1_cf = t1_h[t1_h.hostgroup.isin(["H2H", "H2C"])].copy()
    q33c, q67c = np.percentile(t1_cf["fm_risk"], [33.333, 66.667])
    t1_cf["risk_tertile"] = pd.cut(t1_cf["fm_risk"], bins=[-1, q33c, q67c, 2], labels=["Low", "Mid", "High"])
    strat_cf = {"n_teeth": int(len(t1_cf)), "n_children": int(t1_cf.host_subject_id.nunique()),
                "tertile_cuts": [float(q33c), float(q67c)], "groups": {}}
    for grp in ["Low", "Mid", "High"]:
        sub = t1_cf[t1_cf.risk_tertile == grp]
        surv = 1.0
        km_inc = [0.0]
        for tp in [2, 3, 4, 5]:
            at_risk = sub[(sub.last_t >= tp) & (sub.onset_t.isna() | (sub.onset_t >= tp))]
            events = sub[sub.onset_t == tp]
            if len(at_risk) > 0:
                surv *= (1.0 - len(events) / len(at_risk))
            km_inc.append(float(1.0 - surv))
        strat_cf["groups"][grp] = {
            "n_teeth": int(len(sub)), "n_ever_c": int(sub.ever_c.sum()),
            "raw_ever_c_rate": float(sub.ever_c.mean()),
            "km_cum_inc_T1_to_T5": km_inc,
        }
        print(f"Caries-free-at-T1 tooth {grp:4s} (n={len(sub):3d}, everC={sub.ever_c.sum():2d}): KM = {[round(v, 3) for v in km_inc]}", flush=True)

    # 3. Real representative individual tooth & child trajectories (all 5 timepoints T1..T5)
    # Find children with all 5 timepoints for H2H, H2C, C2C
    child_tp = d1.groupby(["host_subject_id", "hostgroup", "t"]).agg(
        fm_mean=("fm_risk", "mean"),
        n_teeth=("tooth_id", "count"),
        n_c=("status_tooth", lambda s: int((s == "C").sum())),
    ).reset_index()
    full_children = child_tp.groupby("host_subject_id")["t"].nunique()
    full_ids = set(full_children[full_children == 5].index)

    rep_children = {}
    for hg in ["H2H", "H2C", "C2C"]:
        cands = []
        for cid, g in child_tp[(child_tp.host_subject_id.isin(full_ids)) & (child_tp.hostgroup == hg)].groupby("host_subject_id"):
            g = g.sort_values("t")
            cands.append({
                "child_id": cid,
                "t": g["t"].astype(int).tolist(),
                "fm_mean": [float(v) for v in g["fm_mean"]],
                "n_teeth": g["n_teeth"].astype(int).tolist(),
                "n_c": g["n_c"].astype(int).tolist(),
            })
        rep_children[hg] = cands
        print(f"\nFull-5-visit children in {hg}: {len(cands)}", flush=True)
        for c in cands[:5]:
            print(f"  {c['child_id']}: risk={[round(x, 2) for x in c['fm_mean']]}, nC={c['n_c']}/{c['n_teeth']}", flush=True)

    out = {
        "model": str(SEL),
        "prospective_t1_healthy_teeth": strat_tooth,
        "prospective_t1_caries_free_children_teeth": strat_cf,
        "full5_children": rep_children,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_TEMPORAL_INF", flush=True)


if __name__ == "__main__":
    main()
