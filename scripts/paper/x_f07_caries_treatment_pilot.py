"""Zero-shot caries treatment & longitudinal colonization pilot on final gs_spf model.

Evaluates 4 strictly heldout QC=1 caries cohorts (zero fine-tuning, zero lockbox):
  1. PRJNA904481: S-ECC comprehensive caries treatment (n=33 paired children: 0m pre -> 1m post, supragingival plaque)
  2. PRJNA1321970: Duraphat fluoride varnish 6-month dynamic study (n=27 preschoolers: F0 baseline -> F1 24h -> F2 1mo -> F3 3mo -> F4 6mo, supragingival plaque)
  3. PRJNA699569: Silver Diamine Fluoride (SDF) caries arrest (n=15 paired pre-SDF -> post-SDF surface biofilm + n=14 intact enamel controls)
  4. PRJNA803343: COHRA2 pediatric caries longitudinal cohort (supragingival plaque T1->T2, T2->T3)

Part 1: Label-free generative zero-shot next-visit new-species colonization (exact E2 MLM, K=4, sp_only=True)
        vs kNN-100, co-occurrence, untrained control (reuses fm_mix_scores & eval_within_sample).
Part 2: Zero-shot caries risk response after caries treatment (frozen cross-study linear probe
        trained on bench/tasks/caries.tsv excluding target study) vs species CLR, genus CLR, untrained.

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_caries_treatment_pilot.py --device cpu --K 4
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
sys.path.insert(0, str(HERE / "rebuild"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
import t01_lib as T  # noqa: E402
from x_f07_colonization_pilot import fm_mix_scores, eval_within_sample  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_caries_treatment.json"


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


def eval_across_sample_species(pairs, view, taxon_ids, scores_map, prev, cond, C, min_pos=15):
    per_sp = {}
    sp_names = C.vocab.name.to_numpy()
    for tid in taxon_ids:
        ys = []
        ms = {m: [] for m in ("oralfm", "knn_h100", "cooc", "untrained")}
        for p in pairs:
            ra, rb = p["a"], p["b"]
            ta, tb = view[ra][0], view[rb][0]
            if tid in ta:
                continue
            ys.append(1 if tid in tb else 0)
            ms["oralfm"].append(float(scores_map["oralfm"][ra][tid]))
            ms["untrained"].append(float(scores_map["untrained"][ra][tid]))
            ms["knn_h100"].append(float(scores_map["knn_h100"][ra][tid]))
            ms["cooc"].append(float(cond[ta, tid].mean()) if len(ta) > 0 else float(prev[tid]))
        ys = np.array(ys, int)
        n_pos = int(ys.sum())
        n_neg = int(len(ys) - n_pos)
        if n_pos < min_pos or n_neg < min_pos:
            continue
        rec = {"n_absent": int(len(ys)), "n_pos": n_pos}
        for mk, arr in ms.items():
            rec[mk] = float(roc_auc_score(ys, np.array(arr, float)))
        per_sp[str(sp_names[int(tid)])] = rec

    summary = {"n_species": len(per_sp)}
    if per_sp:
        for mk in ("oralfm", "knn_h100", "cooc", "untrained"):
            vals = [v[mk] for v in per_sp.values()]
            summary[mk] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
        summary["fm_beats_knn100_frac"] = float(np.mean([v["oralfm"] > v["knn_h100"] for v in per_sp.values()]))
        summary["fm_beats_cooc_frac"] = float(np.mean([v["oralfm"] > v["cooc"] for v in per_sp.values()]))
    return summary, per_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--prior-runs", type=int, default=20000)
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

    def load_study(st):
        d = runs_df[(runs_df.study == st) & (runs_df.split == "heldout") & (runs_df.qc == "1")]
        return d.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession").reset_index(drop=True)

    d_904 = load_study("PRJNA904481")
    d_132 = load_study("PRJNA1321970")
    d_699 = load_study("PRJNA699569")
    d_803 = load_study("PRJNA803343")
    d_803_plq = d_803[d_803.body_site == "supragingival_plaque"].reset_index(drop=True)

    pair_sets = {}

    # 1. PRJNA904481: 0m (before) -> 1m (after) S-ECC comprehensive treatment
    p904 = []
    for sid, g in d_904.groupby("subject_id"):
        g0 = g[g.group == "before"]
        g1 = g[g.group == "after"]
        if len(g0) >= 1 and len(g1) >= 1:
            p904.append({"study": "PRJNA904481", "subject": sid, "a": int(g0.iloc[0]["row"]), "b": int(g1.iloc[0]["row"])})
    pair_sets["PRJNA904481_SECC_0m_to_1m"] = p904

    # 2. PRJNA1321970: Duraphat fluoride varnish 6-month dynamic study
    tp132 = ["F0_baseline", "F1_24h", "F2_1month", "F3_3months", "F4_6months"]
    p132_consec, p132_f0_f2, p132_f0_f4 = [], [], []
    for sid, g in d_132.groupby("subject_id"):
        by_tp = {r["group"]: int(r["row"]) for _, r in g.iterrows() if r["group"] in tp132}
        for i in range(len(tp132) - 1):
            if tp132[i] in by_tp and tp132[i + 1] in by_tp:
                p132_consec.append({"study": "PRJNA1321970", "subject": sid, "a": by_tp[tp132[i]], "b": by_tp[tp132[i + 1]]})
        if "F0_baseline" in by_tp and "F2_1month" in by_tp:
            p132_f0_f2.append({"study": "PRJNA1321970", "subject": sid, "a": by_tp["F0_baseline"], "b": by_tp["F2_1month"]})
        if "F0_baseline" in by_tp and "F4_6months" in by_tp:
            p132_f0_f4.append({"study": "PRJNA1321970", "subject": sid, "a": by_tp["F0_baseline"], "b": by_tp["F4_6months"]})
    pair_sets["PRJNA1321970_fluoride_consec"] = p132_consec
    pair_sets["PRJNA1321970_fluoride_F0_to_1mo"] = p132_f0_f2
    pair_sets["PRJNA1321970_fluoride_F0_to_6mo"] = p132_f0_f4

    # 3. PRJNA699569: SDF caries arrest (pre-SDF -> post-SDF surface biofilm)
    p699 = []
    for sid, g in d_699.groupby("subject_id"):
        g0 = g[g.group == "pre-SDF surface biofilm"]
        g1 = g[g.group == "post-SDF surface biofilm"]
        if len(g0) >= 1 and len(g1) >= 1:
            p699.append({"study": "PRJNA699569", "subject": sid, "a": int(g0.iloc[0]["row"]), "b": int(g1.iloc[0]["row"])})
    pair_sets["PRJNA699569_SDF_pre_to_post"] = p699

    # 4. PRJNA803343: COHRA2 longitudinal supragingival plaque (T1->T2, T2->T3)
    p803 = []
    for sid, g in d_803_plq.groupby("subject_id"):
        by_tp = {r["timepoint_raw"]: int(r["row"]) for _, r in g.iterrows() if r["timepoint_raw"] in ("T1", "T2", "T3")}
        if "T1" in by_tp and "T2" in by_tp:
            p803.append({"study": "PRJNA803343", "subject": sid, "a": by_tp["T1"], "b": by_tp["T2"]})
        if "T2" in by_tp and "T3" in by_tp:
            p803.append({"study": "PRJNA803343", "subject": sid, "a": by_tp["T2"], "b": by_tp["T3"]})
    pair_sets["PRJNA803343_COHRA2_plaque"] = p803

    all_pairs = [p for pl in pair_sets.values() for p in pl]
    all_run_ids = np.unique([p["a"] for p in all_pairs] + [p["b"] for p in all_pairs])
    view = {}
    for r in all_run_ids:
        x = enc.encode(int(r))
        ids = x["id"][x["is_tax"]]
        view[int(r)] = (ids[C.is_species[ids]], len(x["id"]) >= enc.max_len)

    def filter_pairs(pl):
        return [p for p in pl if (not view[p["a"]][1]) and (not view[p["b"]][1]) and len(view[p["a"]][0]) >= 3]

    pair_sets_f = {k: filter_pairs(v) for k, v in pair_sets.items()}
    print("Filtered pairs:", {k: f"{len(pair_sets_f[k])}/{len(pair_sets[k])}" for k in pair_sets}, flush=True)

    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    pool = np.where(ok & (split == "train"))[0]
    tr = np.sort(np.random.default_rng(0).choice(pool, min(a.prior_runs, len(pool)), replace=False))
    prev, cond = T.train_stats(C, tr)
    lprev = np.log(prev + 1e-6)
    taxon_ids = np.where(C.is_species & (prev > 0))[0]

    all_f = [p for pl in pair_sets_f.values() for p in pl]
    st_cnt, st_n, sub_vec = {}, {}, {}
    seen_sub = set()
    for p in all_f:
        key = (p["study"], p["subject"])
        if key in seen_sub:
            continue
        seen_sub.add(key)
        v = np.zeros(C.V, float)
        v[view[p["a"]][0]] = 1.0
        sub_vec[key] = v
        st_cnt[p["study"]] = st_cnt.get(p["study"], 0.0) + v
        st_n[p["study"]] = st_n.get(p["study"], 0) + 1

    a_runs = np.unique([p["a"] for p in all_f])
    a_sorted = a_runs[np.argsort([len(view[int(r)][0]) for r in a_runs])]
    print(f"Scoring {len(a_sorted)} unique source runs (kNN + FM + untrained, K={a.K})...", flush=True)
    knn_all = T.knn_scores(C, a_sorted, pool)
    print(f"kNN done [{time.time()-t0:.1f}s]", flush=True)

    fm_s = fm_mix_scores(model, enc, C, a_sorted, dev, K=a.K, seed=0)
    print(f"OralMicro-FM scored [{time.time()-t0:.1f}s]", flush=True)
    un_s = fm_mix_scores(unt, enc, C, a_sorted, dev, K=a.K, seed=0)
    print(f"Untrained scored [{time.time()-t0:.1f}s]", flush=True)
    cache_path = OUT.parent / f"pilot_caries_treatment_scores_K{a.K}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, rows=a_sorted,
                        fm=np.stack([fm_s[int(r)] for r in a_sorted]).astype(np.float32),
                        unt=np.stack([un_s[int(r)] for r in a_sorted]).astype(np.float32))

    scores_map = {
        "oralfm": fm_s,
        "untrained": un_s,
        "knn_h100": knn_all["knn_hell100"],
        "knn_h20": knn_all["knn_hell20"],
    }

    part1_within = {}
    part1_across = {}
    for name, pairs in pair_sets_f.items():
        if not pairs:
            continue
        res_w = eval_within_sample(pairs, view, taxon_ids, scores_map, st_cnt, st_n, sub_vec, prev, cond, lprev)
        part1_within[name] = res_w
        print(f"\n[Part 1 Within-Sample] {name} (n_pairs={len(pairs)}):", flush=True)
        for mk in ("oralfm", "knn_h100", "cooc", "studyprev", "untrained"):
            if mk in res_w:
                v = res_w[mk]
                print(f"  {mk:10s} | AUROC={v['auroc']:.4f} | R@10={100*v['recall_at_10']:.1f}%", flush=True)
        if len(pairs) >= 80:
            min_p = 20 if len(pairs) >= 200 else 10
            summ, _ = eval_across_sample_species(pairs, view, taxon_ids, scores_map, prev, cond, C, min_pos=min_p)
            part1_across[name] = {"summary": summ, "min_pos": min_p}
            print(f"  [Across-sample min_pos={min_p}, n_sp={summ['n_species']}]: "
                  f"FM={summ['oralfm']['mean']:.4f} vs kNN={summ['knn_h100']['mean']:.4f} "
                  f"(FM>kNN {100*summ['fm_beats_knn100_frac']:.1f}%, FM>cooc {100*summ['fm_beats_cooc_frac']:.1f}%)", flush=True)

    # ---- Part 2: Zero-shot caries risk response after caries treatment ----
    print(f"\n=== Part 2: Zero-shot caries risk response ({time.time()-t0:.1f}s) ===", flush=True)
    caries_df = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    caries_df = caries_df.merge(runs_df[["run", "row"]], on="run", how="inner")
    caries_df["y"] = (caries_df["y"].astype(int) == 1).astype(int)

    trt_rows = np.unique(np.concatenate([
        caries_df["row"].to_numpy(),
        d_904["row"].to_numpy(),
        d_132["row"].to_numpy(),
        d_699["row"].to_numpy(),
    ]))
    row2pos_t = {int(r): i for i, r in enumerate(trt_rows)}
    E_fm = embed_rows(model, enc, trt_rows, dev)
    E_un = embed_rows(unt, enc, trt_rows, dev)
    CLR_sp = clr_matrix(C, trt_rows, kind="species")
    CLR_ge = clr_matrix(C, trt_rows, kind="genus")
    feats = {"oralfm": E_fm, "clr_species": CLR_sp, "clr_genus": CLR_ge, "untrained": E_un}

    def score_cohort(df_sub, exclude_study):
        tr_df = caries_df[caries_df["study"] != exclude_study]
        tr_pos = np.array([row2pos_t[int(r)] for r in tr_df["row"]])
        y_tr = tr_df["y"].to_numpy()
        te_pos = np.array([row2pos_t[int(r)] for r in df_sub["row"]])
        out_df = df_sub.copy()
        for mk, X in feats.items():
            out_df[f"p_{mk}"] = fit_predict_lr(X[tr_pos], y_tr, X[te_pos], C_reg=0.01)
        return out_df

    part2 = {}

    # 2A. PRJNA904481 (S-ECC comprehensive treatment: before 0m -> after 1m)
    s904 = score_cohort(d_904, "PRJNA904481")
    res_904 = {"n_runs": len(s904), "methods": {}}
    print("\n[Part 2A] PRJNA904481 S-ECC comprehensive treatment (0m before -> 1m after):", flush=True)
    for mk in feats:
        ps = paired_summary(s904, f"p_{mk}", "before", "after", tp_col="group")
        res_904["methods"][mk] = ps
        print(f"  {mk:12s} | {ps['mean_a']:.3f} -> {ps['mean_b']:.3f} (delta={ps['mean_delta']:+.3f}, "
              f"{100*ps['frac_decreased']:.0f}% down, p={ps['wilcoxon_p']:.4g}, n={ps['n_paired']})", flush=True)
    part2["PRJNA904481"] = res_904

    # 2B. PRJNA1321970 (Duraphat fluoride varnish 6-mo dynamic study: F0 -> F1 -> F2 -> F3 -> F4)
    s132 = score_cohort(d_132, "PRJNA1321970")
    res_132 = {"n_runs": len(s132), "methods": {}}
    print("\n[Part 2B] PRJNA1321970 Duraphat fluoride varnish (F0 -> F1 24h -> F2 1mo -> F3 3mo -> F4 6mo):", flush=True)
    for mk in feats:
        by_tp = {}
        for tp in tp132:
            v = s132[s132.group == tp][f"p_{mk}"].to_numpy()
            by_tp[tp] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
        paired = {}
        for tp in tp132[1:]:
            paired[f"F0_to_{tp}"] = paired_summary(s132, f"p_{mk}", "F0_baseline", tp, tp_col="group")
        res_132["methods"][mk] = {"by_tp": by_tp, "paired": paired}
        traj = " -> ".join(f"{by_tp[t]['mean']:.3f}" for t in tp132)
        p1m = paired["F0_to_F2_1month"]["wilcoxon_p"]
        p3m = paired["F0_to_F3_3months"]["wilcoxon_p"]
        p6m = paired["F0_to_F4_6months"]["wilcoxon_p"]
        print(f"  {mk:12s} | {traj} | p(1m)={p1m:.3g}, p(3m)={p3m:.3g}, p(6m)={p6m:.3g}", flush=True)
    part2["PRJNA1321970"] = res_132

    # 2C. PRJNA699569 (SDF caries arrest: pre-SDF -> post-SDF vs intact enamel)
    s699 = score_cohort(d_699, "PRJNA699569")
    res_699 = {"n_runs": len(s699), "methods": {}}
    print("\n[Part 2C] PRJNA699569 SDF caries arrest (pre-SDF -> post-SDF vs intact enamel):", flush=True)
    for mk in feats:
        by_g = {}
        for gname in ["pre-SDF surface biofilm", "post-SDF surface biofilm", "intact enamel"]:
            v = s699[s699.group == gname][f"p_{mk}"].to_numpy()
            by_g[gname] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
        ps = paired_summary(s699, f"p_{mk}", "pre-SDF surface biofilm", "post-SDF surface biofilm", tp_col="group")
        v_pre = s699[s699.group == "pre-SDF surface biofilm"][f"p_{mk}"].to_numpy()
        v_int = s699[s699.group == "intact enamel"][f"p_{mk}"].to_numpy()
        p_pre_int = float(mannwhitneyu(v_pre, v_int, alternative="greater").pvalue)
        res_699["methods"][mk] = {"by_group": by_g, "paired_pre_to_post": ps, "mwu_pre_gt_intact_p": p_pre_int}
        print(f"  {mk:12s} | pre={by_g['pre-SDF surface biofilm']['mean']:.3f} -> post={by_g['post-SDF surface biofilm']['mean']:.3f} "
              f"(paired p={ps['wilcoxon_p']:.3g}, {100*ps['frac_decreased']:.0f}% down, n={ps['n_paired']}) | "
              f"intact={by_g['intact enamel']['mean']:.3f} (pre>intact p={p_pre_int:.3g})", flush=True)
    part2["PRJNA699569"] = res_699

    out = {
        "model": str(SEL),
        "K": a.K,
        "sp_only": True,
        "part1_within_sample": part1_within,
        "part1_across_sample": part1_across,
        "part2_treatment_risk": part2,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_CARIES_TREATMENT_PILOT", flush=True)


if __name__ == "__main__":
    main()
