"""Route A feasibility pilot for Fig 7: Zero-shot generative colonization & pathogen invasion prediction.

Tests frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt, sp_only=True) on 3 strictly
heldout clinical longitudinal cohorts (QC=1, zero fine-tuning, zero lockbox):
  1. PRJEB86033: ECC single-tooth longitudinal progression (T_k -> T_{k+1})
  2. PRJEB51017: Stage III-IV Periodontitis 26-month therapy & post-therapy recolonization (V2->V4, V4->V8, V4->V12)
  3. PRJEB18651: Periodontitis Antibiotic vs Placebo RCT (before -> after)

Three evaluations (all zero-shot, no disease labels used for colonization scoring):
  Part 1: Within-sample next-visit new-species colonization AUROC (exact E2 protocol, sp_only=True)
          comparing OralMicro-FM vs untrained, knn_h100, knn_h20, studyprev, cooc, prev.
  Part 2: Across-sample pathogen-specific future colonization / post-therapy relapse AUROC
          among currently pathogen-negative (count == 0) teeth / patients.
  Part 3: Label-free ecological susceptibility test on ECC healthy teeth currently negative for
          S. mutans: does P_FM(S. mutans | healthy community) predict both future S. mutans
          colonization and future clinical caries onset (H -> C)?

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_colonization_pilot.py --device cpu --K 4
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE / "rebuild"))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
import t01_lib as T  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_colonization.json"

CARIES_TARGETS = [
    "Streptococcus mutans",
    "Scardovia wiggsiae",
    "Veillonella parvula",
    "Veillonella dispar",
    "Veillonella atypica",
    "Prevotella melaninogenica",
    "Prevotella salivae",
    "Leptotrichia wadei",
    "Actinomyces naeslundii",
    "Streptococcus sobrinus",
    "Streptococcus sanguinis",
    "Streptococcus gordonii",
]

PERIO_TARGETS = [
    "Porphyromonas gingivalis",
    "Tannerella forsythia",
    "Treponema denticola",
    "Fusobacterium nucleatum_sensu_stricto",
    "Prevotella intermedia",
    "Parvimonas micra",
    "Campylobacter rectus",
    "Filifactor alocis",
    "Porphyromonas endodontalis",
    "Treponema medium",
    "Fretibacterium fastidiosum",
    "Aggregatibacter actinomycetemcomitans",
]


@torch.no_grad()
def fm_mix_scores(model, enc, C, rows, dev, K=4, batch=64, seed=0):
    """Exact E2 rotating-mask zero-shot species probability distribution (sp_only=True)."""
    tax = torch.from_numpy(C.is_species).to(dev)
    mix, cnt, items = {}, {}, []

    def flush():
        b = {k: v.to(dev) for k, v in collate([it for it, _ in items]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model.tok_head(model(b))
        lp = lg.float().masked_fill(~tax, -1e9).log_softmax(-1)
        for j, (_, (r, sel)) in enumerate(items):
            p = lp[j, torch.as_tensor(sel, device=dev)]
            mix[r] = mix.get(r, 0.0) + p.exp().sum(0).double().cpu().numpy()
            cnt[r] = cnt.get(r, 0) + len(sel)
        items.clear()

    for r in rows:
        x = enc.encode(int(r))
        tp = np.where(x["is_tax"] & C.is_species[x["id"]])[0]
        if len(tp) == 0:
            mix[int(r)] = np.full(C.V, -1e9, np.float64)
            cnt[int(r)] = 1
            continue
        perm = np.random.default_rng(seed + int(r)).permutation(tp)
        chunks = [c for c in np.array_split(perm, min(K, len(perm))) if len(c)]
        for sel in chunks:
            it = {k: v.copy() for k, v in x.items()}
            it["id"][sel] = enc.mask_id
            items.append((it, (int(r), sel)))
            if len(items) >= batch:
                flush()
    if items:
        flush()
    return {r: np.log(mix[r] / max(cnt[r], 1) + 1e-12) for r in mix}


def eval_within_sample(pairs, view, taxon_ids, scores_map, st_cnt, st_n, sub_vec, prev, cond, lprev):
    """Within-sample next-visit new-species colonization AUROC and Recall@10."""
    aucs = {}
    rec10 = {}
    for p in pairs:
        ra, rb = p["a"], p["b"]
        ta, tb = view[ra][0], view[rb][0]
        ina = np.zeros(len(prev), bool); ina[ta] = True
        inb = np.zeros(len(prev), bool); inb[tb] = True
        cand = taxon_ids[~ina[taxon_ids]]
        y = inb[cand].astype(int)
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == len(y):
            continue
        n_o = st_n[p["study"]] - 1
        stp = (st_cnt[p["study"]] - sub_vec[(p["study"], p["subject"])]) / n_o if n_o > 0 else prev
        co = cond[ta].mean(0) if len(ta) > 0 else prev
        m_scores = {
            "prev": lprev[cand],
            "studyprev": stp[cand],
            "cooc": co[cand],
            "knn_h100": scores_map["knn_h100"][ra][cand],
            "knn_h20": scores_map["knn_h20"][ra][cand],
            "untrained": scores_map["untrained"][ra][cand],
            "oralfm": scores_map["oralfm"][ra][cand],
        }
        for name, sc in m_scores.items():
            aucs.setdefault(name, []).append(float(roc_auc_score(y, sc)))
            top10 = np.argsort(-sc)[:10]
            rec10.setdefault(name, []).append(float(y[top10].sum() / min(10, n_pos)))
    out = {}
    for name in aucs:
        out[name] = {
            "auroc": round(float(np.mean(aucs[name])), 4),
            "auroc_median": round(float(np.median(aucs[name])), 4),
            "recall_at_10": round(float(np.mean(rec10[name])), 4),
            "n_pairs": len(aucs[name]),
        }
    return out


def eval_across_sample_species(pairs, view, tok_ids, tok_names, scores_map, cond, prev, min_pos=5, min_neg=5):
    """Across-sample prediction for each species s among pairs where s is ABSENT at visit t."""
    res = {}
    methods = ["oralfm", "untrained", "knn_h100", "knn_h20", "cooc"]
    for tid, name in zip(tok_ids, tok_names):
        ys = []
        ms = {m: [] for m in methods}
        for p in pairs:
            ra, rb = p["a"], p["b"]
            ta, tb = view[ra][0], view[rb][0]
            if tid in ta:
                continue  # only evaluate when currently ABSENT (count == 0)
            y = 1 if (tid in tb) else 0
            ys.append(y)
            ms["oralfm"].append(float(scores_map["oralfm"][ra][tid]))
            ms["untrained"].append(float(scores_map["untrained"][ra][tid]))
            ms["knn_h100"].append(float(scores_map["knn_h100"][ra][tid]))
            ms["knn_h20"].append(float(scores_map["knn_h20"][ra][tid]))
            co_val = float(cond[ta, tid].mean()) if len(ta) > 0 else float(prev[tid])
            ms["cooc"].append(co_val)
        ys = np.array(ys, int)
        n_pos = int(ys.sum())
        n_neg = int(len(ys) - n_pos)
        if n_pos < min_pos or n_neg < min_neg:
            continue
        entry = {"n_absent": int(len(ys)), "n_colonized": n_pos, "rate": round(n_pos / len(ys), 4)}
        for m in methods:
            arr = np.array(ms[m], float)
            entry[m] = round(float(roc_auc_score(ys, arr)), 4)
            entry[f"{m}_ap"] = round(float(average_precision_score(ys, arr)), 4)
        res[name] = entry
    return res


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

    # Map species names -> token IDs (species only)
    sp_mask = C.is_taxon & C.is_species
    sp_toks = np.where(sp_mask)[0]
    name2tok = {}
    for tid in sp_toks:
        nm = str(C.vocab.name.iloc[int(tid)])
        if nm not in name2tok:
            name2tok[nm] = int(tid)

    # Load metadata for all 3 heldout clinical cohorts
    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs_df["row"] = runs_df["row"].astype(int)
    rm = pd.read_csv(ROOT / "data/preprocess/metadata/run_metadata.tsv", sep="\t", dtype=str,
                     usecols=["run_accession", "sample_accession"])
    sm = pd.read_csv(ROOT / "data/preprocess/metadata/sample_metadata.tsv", sep="\t", dtype=str, low_memory=False)
    sm = sm[["sample_accession", "subject_id", "body_site", "group", "timepoint_raw"]]

    # 1. PRJEB86033 (ECC single-tooth)
    attr_c1 = pd.read_csv(ROOT / "data/preprocess/apps/caries/PRJEB86033_attr.tsv", sep="\t", dtype=str)
    d_c1 = runs_df[(runs_df.study == "PRJEB86033") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d_c1 = d_c1.merge(attr_c1, on="run", how="inner").reset_index(drop=True)
    tp_num = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5}
    d_c1["t"] = d_c1["timepoint"].map(tp_num)
    d_c1["tooth_id"] = d_c1["host_subject_id"] + ":" + d_c1["position"]

    pairs_c1 = []
    for tid, g in d_c1.groupby("tooth_id"):
        g = g.sort_values("t")
        rows_g = g.to_dict("records")
        for i in range(len(rows_g) - 1):
            if rows_g[i + 1]["t"] == rows_g[i]["t"] + 1:
                pairs_c1.append({
                    "study": "PRJEB86033",
                    "subject": rows_g[i]["host_subject_id"],
                    "tooth_id": tid,
                    "a": int(rows_g[i]["row"]),
                    "b": int(rows_g[i + 1]["row"]),
                    "st_a": rows_g[i]["status_tooth"],
                    "st_b": rows_g[i + 1]["status_tooth"],
                    "hostgroup": rows_g[i]["hostgroup"],
                    "ta": int(rows_g[i]["t"]),
                })

    # 2. PRJEB51017 (Periodontitis 26-month therapy & recovery)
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

    pairs_per = {}
    for ta, tb in [("V2", "V4"), ("V4", "V8"), ("V4", "V12")]:
        pl = []
        for sid, g in d_per.groupby("subject_id"):
            ga = g[g.tp == ta]
            gb = g[g.tp == tb]
            if len(ga) >= 1 and len(gb) >= 1:
                pl.append({"study": "PRJEB51017", "subject": sid,
                           "a": int(ga.iloc[0]["row"]), "b": int(gb.iloc[0]["row"])})
        pairs_per[f"{ta}_to_{tb}"] = pl

    # 3. PRJEB18651 (Periodontitis Antibiotic vs Placebo RCT)
    d_rct = runs_df[(runs_df.study == "PRJEB18651") & (runs_df.split == "heldout") & (runs_df.qc == "1")]
    d_rct = d_rct.merge(rm, left_on="run", right_on="run_accession").merge(sm, on="sample_accession").reset_index(drop=True)
    pairs_rct = []
    for (sid, arm), g in d_rct.groupby(["subject_id", "group"]):
        if arm not in ("antibiotic", "placebo"):
            continue
        b = g[g.timepoint_raw == "before"]
        af = g[g.timepoint_raw == "after"]
        if len(b) >= 1 and len(af) >= 1:
            pairs_rct.append({"study": "PRJEB18651", "subject": sid, "arm": arm,
                              "a": int(b.iloc[0]["row"]), "b": int(af.iloc[0]["row"])})

    # Encode all unique runs and build species-only views (excluding truncated pairs per E2 rule)
    all_pairs = pairs_c1 + [p for pl in pairs_per.values() for p in pl] + pairs_rct
    all_run_ids = np.unique([p["a"] for p in all_pairs] + [p["b"] for p in all_pairs])
    view = {}
    for r in all_run_ids:
        x = enc.encode(int(r))
        ids = x["id"][x["is_tax"]]
        view[int(r)] = (ids[C.is_species[ids]], len(x["id"]) >= enc.max_len)

    def filter_pairs(pl):
        return [p for p in pl if (not view[p["a"]][1]) and (not view[p["b"]][1]) and len(view[p["a"]][0]) >= 3]

    pairs_c1_f = filter_pairs(pairs_c1)
    pairs_per_f = {k: filter_pairs(v) for k, v in pairs_per.items()}
    pairs_rct_f = filter_pairs(pairs_rct)
    per_str = {k: f"{len(pairs_per_f[k])}/{len(pairs_per[k])}" for k in pairs_per}
    print(f"Filtered non-truncated pairs: PRJEB86033={len(pairs_c1_f)}/{len(pairs_c1)}, "
          f"PRJEB51017={per_str}, PRJEB18651={len(pairs_rct_f)}/{len(pairs_rct)} [{time.time()-t0:.1f}s]", flush=True)

    # Train statistics & kNN over 16S_subj_v1 train runs
    ok, split = (C.runs.qc == 1).to_numpy(), C.runs.split.to_numpy()
    pool = np.where(ok & (split == "train"))[0]
    tr = np.sort(np.random.default_rng(0).choice(pool, min(a.prior_runs, len(pool)), replace=False))
    prev, cond = T.train_stats(C, tr)
    lprev = np.log(prev + 1e-6)
    taxon_ids = np.where(C.is_species & (prev > 0))[0]

    # Study prevalence (leave-one-subject-out)
    all_f = pairs_c1_f + [p for pl in pairs_per_f.values() for p in pl] + pairs_rct_f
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

    # Unique source runs a_runs to score
    a_runs = np.unique([p["a"] for p in all_f])
    print(f"Scoring {len(a_runs)} unique source runs (kNN + FM + untrained, K={a.K})...", flush=True)
    knn_all = T.knn_scores(C, a_runs, pool)
    print(f"kNN done [{time.time()-t0:.1f}s]", flush=True)

    cache_path = OUT.parent / f"pilot_colonization_scores_K{a.K}.npz"
    a_sorted = a_runs[np.argsort([len(view[int(r)][0]) for r in a_runs])]
    if cache_path.exists():
        z = np.load(cache_path)
        c_rows = z["rows"]
        if len(c_rows) == len(a_sorted) and np.array_equal(c_rows, a_sorted):
            fm_s = {int(r): z["fm"][i] for i, r in enumerate(c_rows)}
            un_s = {int(r): z["unt"][i] for i, r in enumerate(c_rows)}
            print(f"Loaded cached FM/untrained scores from {cache_path} [{time.time()-t0:.1f}s]", flush=True)
        else:
            fm_s = fm_mix_scores(model, enc, C, a_sorted, dev, K=a.K, seed=0)
            print(f"OralMicro-FM scored [{time.time()-t0:.1f}s]", flush=True)
            un_s = fm_mix_scores(unt, enc, C, a_sorted, dev, K=a.K, seed=0)
            print(f"Untrained scored [{time.time()-t0:.1f}s]", flush=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, rows=a_sorted,
                                fm=np.stack([fm_s[int(r)] for r in a_sorted]).astype(np.float32),
                                unt=np.stack([un_s[int(r)] for r in a_sorted]).astype(np.float32))
    else:
        fm_s = fm_mix_scores(model, enc, C, a_sorted, dev, K=a.K, seed=0)
        print(f"OralMicro-FM scored [{time.time()-t0:.1f}s]", flush=True)
        un_s = fm_mix_scores(unt, enc, C, a_sorted, dev, K=a.K, seed=0)
        print(f"Untrained scored [{time.time()-t0:.1f}s]", flush=True)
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

    out = {"model": str(SEL), "K": a.K, "part1_within_sample": {}, "part2_across_sample": {}, "part3_ecc_susceptibility": {}}

    # ---- PART 1: Within-sample next-visit new-species colonization ----
    c1_hh = [p for p in pairs_c1_f if p["st_a"] == "H" and p["st_b"] == "H"]
    c1_hc = [p for p in pairs_c1_f if p["st_a"] == "H" and p["st_b"] == "C"]
    c1_cc = [p for p in pairs_c1_f if p["st_a"] == "C" and p["st_b"] == "C"]
    rct_abx = [p for p in pairs_rct_f if p["arm"] == "antibiotic"]
    rct_pbo = [p for p in pairs_rct_f if p["arm"] == "placebo"]

    p1_sets = [
        ("PRJEB86033_all", pairs_c1_f),
        ("PRJEB86033_H_to_H", c1_hh),
        ("PRJEB86033_H_to_C", c1_hc),
        ("PRJEB86033_C_to_C", c1_cc),
        ("PRJEB51017_V2_to_V4", pairs_per_f["V2_to_V4"]),
        ("PRJEB51017_V4_to_V8", pairs_per_f["V4_to_V8"]),
        ("PRJEB51017_V4_to_V12", pairs_per_f["V4_to_V12"]),
        ("PRJEB18651_all", pairs_rct_f),
        ("PRJEB18651_abx", rct_abx),
        ("PRJEB18651_placebo", rct_pbo),
    ]
    print("\n=== PART 1: Within-sample next-visit new-species colonization AUROC (sp_only) ===", flush=True)
    for label, pl in p1_sets:
        r = eval_within_sample(pl, view, taxon_ids, scores_map, st_cnt, st_n, sub_vec, prev, cond, lprev)
        out["part1_within_sample"][label] = r
        if "oralfm" in r:
            print(f"  {label:24s} (n={r['oralfm']['n_pairs']:4d}) | "
                  f"FM={r['oralfm']['auroc']:.4f} (R@10={r['oralfm']['recall_at_10']:.3f}) | "
                  f"kNN100={r['knn_h100']['auroc']:.4f} | studyprev={r['studyprev']['auroc']:.4f} | "
                  f"cooc={r['cooc']['auroc']:.4f} | unt={r['untrained']['auroc']:.4f}", flush=True)

    # ---- PART 2: Across-sample pathogen-specific future colonization / relapse (count == 0 at t) ----
    c1_tids = [name2tok[n] for n in CARIES_TARGETS if n in name2tok]
    c1_tnms = [n for n in CARIES_TARGETS if n in name2tok]
    p2_c1_targets = eval_across_sample_species(pairs_c1_f, view, c1_tids, c1_tnms, scores_map, cond, prev, min_pos=10, min_neg=10)

    # Also all species in PRJEB86033 with >= 30 colonizations and >= 30 non-colonizations
    all_sp_names = [str(C.vocab.name.iloc[int(t)]) for t in taxon_ids]
    p2_c1_all = eval_across_sample_species(pairs_c1_f, view, taxon_ids, all_sp_names, scores_map, cond, prev, min_pos=30, min_neg=30)
    c1_all_summary = {}
    if p2_c1_all:
        for m in ["oralfm", "untrained", "knn_h100", "knn_h20", "cooc"]:
            vals = [v[m] for v in p2_c1_all.values()]
            c1_all_summary[m] = {"mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
                                 "n_species": len(vals)}
        c1_all_summary["fm_beats_knn100_frac"] = round(
            float(np.mean([v["oralfm"] > v["knn_h100"] for v in p2_c1_all.values()])), 4
        )
        c1_all_summary["fm_beats_cooc_frac"] = round(
            float(np.mean([v["oralfm"] > v["cooc"] for v in p2_c1_all.values()])), 4
        )

    per_tids = [name2tok[n] for n in PERIO_TARGETS if n in name2tok]
    per_tnms = [n for n in PERIO_TARGETS if n in name2tok]
    p2_per_v4v8 = eval_across_sample_species(pairs_per_f["V4_to_V8"], view, per_tids, per_tnms, scores_map, cond, prev, min_pos=5, min_neg=5)
    p2_per_v4v12 = eval_across_sample_species(pairs_per_f["V4_to_V12"], view, per_tids, per_tnms, scores_map, cond, prev, min_pos=5, min_neg=5)
    p2_per_all_v4v8 = eval_across_sample_species(pairs_per_f["V4_to_V8"], view, taxon_ids, all_sp_names, scores_map, cond, prev, min_pos=8, min_neg=8)
    per_all_summary = {}
    if p2_per_all_v4v8:
        for m in ["oralfm", "untrained", "knn_h100", "knn_h20", "cooc"]:
            vals = [v[m] for v in p2_per_all_v4v8.values()]
            per_all_summary[m] = {"mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
                                  "n_species": len(vals)}

    out["part2_across_sample"] = {
        "PRJEB86033_targets": p2_c1_targets,
        "PRJEB86033_all_ge30_summary": c1_all_summary,
        "PRJEB86033_all_ge30": p2_c1_all,
        "PRJEB51017_V4_to_V8_targets": p2_per_v4v8,
        "PRJEB51017_V4_to_V12_targets": p2_per_v4v12,
        "PRJEB51017_V4_to_V8_all_ge8_summary": per_all_summary,
        "PRJEB51017_V4_to_V8_all_ge8": p2_per_all_v4v8,
    }

    print("\n=== PART 2: Across-sample pathogen-specific future colonization AUROC (when count == 0 at t) ===", flush=True)
    print("-- PRJEB86033 (ECC single-tooth next-visit) --", flush=True)
    print("  ALL species (n_pos>=30):", c1_all_summary, flush=True)
    for nm, v in p2_c1_targets.items():
        print(f"  {nm:30s} (pos={v['n_colonized']:3d}/{v['n_absent']:4d}) | "
              f"FM={v['oralfm']:.4f} | kNN100={v['knn_h100']:.4f} | cooc={v['cooc']:.4f} | unt={v['untrained']:.4f}", flush=True)
    print("-- PRJEB51017 (Periodontitis post-therapy relapse V4->V8) --", flush=True)
    print("  ALL species (n_pos>=8):", per_all_summary, flush=True)
    for nm, v in p2_per_v4v8.items():
        print(f"  {nm:36s} (pos={v['n_colonized']:2d}/{v['n_absent']:2d}) | "
              f"FM={v['oralfm']:.4f} | kNN100={v['knn_h100']:.4f} | cooc={v['cooc']:.4f} | unt={v['untrained']:.4f}", flush=True)
    print("-- PRJEB51017 (Periodontitis post-therapy relapse V4->V12) --", flush=True)
    for nm, v in p2_per_v4v12.items():
        print(f"  {nm:36s} (pos={v['n_colonized']:2d}/{v['n_absent']:2d}) | "
              f"FM={v['oralfm']:.4f} | kNN100={v['knn_h100']:.4f} | cooc={v['cooc']:.4f} | unt={v['untrained']:.4f}", flush=True)

    # ---- PART 3: Label-free ecological susceptibility on ECC healthy teeth (S. mutans absent) ----
    sm_tid = name2tok.get("Streptococcus mutans")
    sw_tid = name2tok.get("Scardovia wiggsiae")
    if sm_tid is not None:
        h_pairs_no_sm = [p for p in pairs_c1_f if p["st_a"] == "H" and (sm_tid not in view[p["a"]][0])]
        y_col_sm = np.array([1 if (sm_tid in view[p["b"]][0]) else 0 for p in h_pairs_no_sm], int)
        y_onset = np.array([1 if p["st_b"] == "C" else 0 for p in h_pairs_no_sm], int)

        part3 = {"n_healthy_sm_neg_pairs": len(h_pairs_no_sm),
                 "n_next_sm_colonized": int(y_col_sm.sum()),
                 "n_next_clinical_onset": int(y_onset.sum()),
                 "predict_next_sm_colonization": {},
                 "predict_next_clinical_onset_label_free": {}}
        for m in ["oralfm", "untrained", "knn_h100", "cooc"]:
            if m == "cooc":
                sc_sm = np.array([float(cond[view[p["a"]][0], sm_tid].mean()) for p in h_pairs_no_sm])
            else:
                sc_sm = np.array([float(scores_map[m][p["a"]][sm_tid]) for p in h_pairs_no_sm])
            part3["predict_next_sm_colonization"][m] = round(float(roc_auc_score(y_col_sm, sc_sm)), 4)
            part3["predict_next_clinical_onset_label_free"][m] = round(float(roc_auc_score(y_onset, sc_sm)), 4)

        # Tertile stratification of P_FM(S. mutans) on healthy S. mutans-negative teeth
        sc_fm = np.array([float(scores_map["oralfm"][p["a"]][sm_tid]) for p in h_pairs_no_sm])
        q33, q67 = np.percentile(sc_fm, [33.333, 66.667])
        lo = sc_fm < q33
        hi = sc_fm >= q67
        _, p_col = fisher_exact([[int(y_col_sm[hi].sum()), int((1 - y_col_sm[hi]).sum())],
                                 [int(y_col_sm[lo].sum()), int((1 - y_col_sm[lo]).sum())]])
        _, p_ons = fisher_exact([[int(y_onset[hi].sum()), int((1 - y_onset[hi]).sum())],
                                 [int(y_onset[lo].sum()), int((1 - y_onset[lo]).sum())]])
        part3["tertile_stratification"] = {
            "low_sm_col_rate": round(float(y_col_sm[lo].mean()), 4),
            "high_sm_col_rate": round(float(y_col_sm[hi].mean()), 4),
            "sm_col_fisher_p": float(p_col),
            "low_onset_rate": round(float(y_onset[lo].mean()), 4),
            "high_onset_rate": round(float(y_onset[hi].mean()), 4),
            "onset_fisher_p": float(p_ons),
        }
        out["part3_ecc_susceptibility"] = part3
        print("\n=== PART 3: Label-free P(S. mutans | healthy, S. mutans-negative tooth) ===", flush=True)
        print(f"  n={len(h_pairs_no_sm)} healthy S. mutans-negative visits (next S.m+ = {int(y_col_sm.sum())}, next H->C = {int(y_onset.sum())})", flush=True)
        print("  Predict next S. mutans colonization:", part3["predict_next_sm_colonization"], flush=True)
        print("  Predict next clinical H->C onset (LABEL-FREE!):", part3["predict_next_clinical_onset_label_free"], flush=True)
        print("  Tertiles (High vs Low):", part3["tertile_stratification"], flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_COLONIZATION_PILOT", flush=True)


if __name__ == "__main__":
    main()
