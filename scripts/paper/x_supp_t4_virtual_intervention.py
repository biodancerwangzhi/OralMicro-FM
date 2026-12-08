"""Supplementary Task T4 pilot: Virtual microbiome intervention (probiotic addition vs pathogen knockout).

Evaluates frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt) vs Untrained control
across 3 oral diseases (perio, oscc, caries) using strict 5-fold cross-study (fold_grp) OOF
linear probes (zero fine-tuning, zero lockbox):
  1. Single-species probiotic/commensal addition (at 5% relative abundance)
  2. Pathogen addition (positive/opposite-direction control) & random neutral species addition (null)
  3. Dose-response curve (1%, 5%, 15% relative abundance) for S. salivarius & S. sanguinis
  4. Multi-species probiotic consortium addition (3-species combo)
  5. Disease-specific pathogen knockout (single & consortium)
  6. Combined intervention (pathogen knockout + 3-species probiotic consortium)

Metrics per intervention (averaged over OOF cases):
  - mean_delta_p: mean P(disease | perturbed) - P(disease | original) (negative = toward health)
  - mean_delta_logit: mean log-odds shift
  - frac_improved: fraction of cases with delta_p < 0
  - mean_health_proj: projection of (Z_pert - Z_orig) onto fold-train (mean_ctrl - mean_case) unit vector
  - wilcoxon_p: two-sided Wilcoxon signed-rank p-value of delta_p != 0

Usage (LAN, env fm-bench):
  python scripts/paper/x_supp_t4_virtual_intervention.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/supp/t4_virtual_intervention.json"


def encode_custom(enc, row, tok, cnt, depth):
    c = enc.c
    tok = np.asarray(tok, np.int64)
    cnt = np.asarray(cnt, np.int64)
    depth = max(int(depth), 1)
    if len(tok) == 0:
        tok = np.array([c.id.get("[UNK]", 0)], np.int64)
        cnt = np.array([1], np.int64)
    tie = tok / c.V
    o = np.lexsort((tie, -cnt, ~c.is_species[tok])) if enc.sp_first else np.lexsort((tie, -cnt))
    tok, cnt = tok[o], cnt[o]
    prefix = [enc.cls, c.modal[row]]
    if enc.use_tech:
        t = list(c.tech[row])
        name = DEPTH_NAMES[int(np.searchsorted(DEPTH_EDGES, depth, side="right"))]
        dt = c.id.get(f"[DEPTH:{name}]")
        if dt is not None and len(t) > 3:
            t[3] = dt
        prefix += t
    room = enc.max_len - len(prefix)
    n = min(len(tok), room)
    tok, cnt = tok[:n], cnt[:n]
    b = enc._bins(cnt, depth) if enc.has_bin else np.zeros(n, np.int64)
    pos = np.arange(1, n + 1) if enc.has_pos else np.zeros(n, np.int64)
    P = len(prefix)
    return {
        "id": np.concatenate([prefix, tok]).astype(np.int64),
        "bin": np.concatenate([np.zeros(P, np.int64), b]),
        "pos": np.concatenate([np.zeros(P, np.int64), pos]),
        "is_tax": np.concatenate([np.zeros(P, bool), np.ones(n, bool)]),
    }


@torch.no_grad()
def embed_items(model, items, dev, bs=128):
    outs = []
    for s in range(0, len(items), bs):
        b = {k: v.to(dev) for k, v in collate(items[s:s + bs]).items()}
        h = model(b)
        z = model.pool(h, b)["mean"].float().cpu().numpy()
        outs.append(z)
    return np.vstack(outs)


def find_species_id(C, target_name):
    names = C.vocab["name"].to_numpy(dtype=object)
    exact = [i for i in range(C.V) if C.is_species[i] and str(names[i]).strip().lower() == target_name.lower()]
    if exact:
        return int(exact[0])
    pref = [i for i in range(C.V) if C.is_species[i] and str(names[i]).strip().lower().startswith(target_name.lower())]
    if pref:
        return int(pref[0])
    return None


def apply_intervention(C, enc, row, add_toks=None, add_frac=0.05, ko_toks=None):
    tok, cnt = C.run_tokens(int(row))
    tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
    depth = int(C.runs.depth.iloc[int(row)])
    d = {int(t): int(c) for t, c in zip(tok, cnt)}

    ko_hit = False
    if ko_toks:
        for kt in ko_toks:
            if kt in d:
                depth -= d.pop(kt)
                ko_hit = True

    if add_toks:
        add_c = max(int(round(max(depth, 100) * add_frac)), 1)
        for at in add_toks:
            d[int(at)] = d.get(int(at), 0) + add_c
            depth += add_c

    new_tok = np.array(list(d.keys()), dtype=np.int64)
    new_cnt = np.array(list(d.values()), dtype=np.int64)
    return encode_custom(enc, int(row), new_tok, new_cnt, max(depth, 1)), ko_hit


def logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def summarize_delta(dp, dl, proj):
    if len(dp) == 0:
        return {"n": 0}
    try:
        _, wp = wilcoxon(dp) if np.any(dp != 0) else (0.0, 1.0)
    except Exception:
        wp = 1.0
    return {
        "n": int(len(dp)),
        "mean_delta_p": float(np.mean(dp)),
        "median_delta_p": float(np.median(dp)),
        "se_delta_p": float(np.std(dp, ddof=1) / np.sqrt(len(dp))) if len(dp) > 1 else 0.0,
        "mean_delta_logit": float(np.mean(dl)),
        "frac_improved": float(np.mean(dp < 0)),
        "mean_health_proj": float(np.mean(proj)),
        "wilcoxon_p": float(wp),
    }


def main():
    t0 = time.time()
    torch.set_num_threads(20)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_split = dict(zip(runs_df["run"], runs_df["split"]))

    # Resolve candidate species IDs
    sp_catalog = [
        "Streptococcus salivarius",
        "Streptococcus sanguinis",
        "Actinomyces naeslundii",
        "Rothia dentocariosa",
        "Haemophilus parainfluenzae",
        "Veillonella parvula",
        "Porphyromonas gingivalis",
        "Tannerella forsythia",
        "Treponema denticola",
        "Filifactor alocis",
        "Fusobacterium nucleatum",
        "Prevotella intermedia",
        "Peptostreptococcus stomatis",
        "Streptococcus mutans",
        "Streptococcus sobrinus",
        "Scardovia wiggsiae",
    ]
    sp_id = {}
    for s in sp_catalog:
        tid = find_species_id(C, s)
        if tid is not None:
            sp_id[s] = tid
        else:
            print(f"[T4] WARN: species not found in vocab: {s}", flush=True)
    print(f"[T4] Resolved {len(sp_id)}/{len(sp_catalog)} candidate species", flush=True)

    sp_all = np.where(C.is_species)[0]
    rng = np.random.default_rng(42)

    # Disease-specific pathogen sets
    disease_pathogens = {
        "perio": {
            "ko_single": ("P. gingivalis", ["Porphyromonas gingivalis"]),
            "ko_consortium": ("Red complex", ["Porphyromonas gingivalis", "Tannerella forsythia", "Treponema denticola"]),
            "add_pathogen": ("P. gingivalis", ["Porphyromonas gingivalis"]),
        },
        "oscc": {
            "ko_single": ("F. nucleatum", ["Fusobacterium nucleatum"]),
            "ko_consortium": ("OSCC triad", ["Fusobacterium nucleatum", "Porphyromonas gingivalis", "Prevotella intermedia"]),
            "add_pathogen": ("F. nucleatum", ["Fusobacterium nucleatum"]),
        },
        "caries": {
            "ko_single": ("S. mutans", ["Streptococcus mutans"]),
            "ko_consortium": ("Caries triad", ["Streptococcus mutans", "Streptococcus sobrinus", "Scardovia wiggsiae"]),
            "add_pathogen": ("S. mutans", ["Streptococcus mutans"]),
        },
    }

    probiotic_singles = [
        ("add_S_salivarius",   "S. salivarius",   ["Streptococcus salivarius"]),
        ("add_S_sanguinis",    "S. sanguinis",    ["Streptococcus sanguinis"]),
        ("add_A_naeslundii",   "A. naeslundii",   ["Actinomyces naeslundii"]),
        ("add_R_dentocariosa", "R. dentocariosa", ["Rothia dentocariosa"]),
        ("add_H_parainfl",     "H. parainfluenzae", ["Haemophilus parainfluenzae"]),
    ]
    probiotic_combo = ["Streptococcus salivarius", "Streptococcus sanguinis", "Rothia dentocariosa"]

    results = {"task": "T4_virtual_intervention", "model": str(SEL), "diseases": {}}

    for dk in ("perio", "oscc", "caries"):
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{dk}.tsv", sep="\t", dtype=str)
        df["split"] = df["run"].map(run_split)
        assert not (df["split"] == "lockbox").any(), f"Lockbox leak in {dk}!"
        df = df[df["run"].isin(C.row_of)].copy()
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["y_int"] = df["y"].astype(int)
        df["fold"] = df["fold_grp"].astype(int)

        all_rows = df["row"].to_numpy()
        y_all = df["y_int"].to_numpy()
        folds_all = df["fold"].to_numpy()

        # Encode all original samples once
        orig_items = [enc.encode(int(r)) for r in all_rows]

        # Select up to 240 cases (stratified across folds) for virtual interventions
        case_idx = np.where(y_all == 1)[0]
        if len(case_idx) > 240:
            pick = rng.choice(case_idx, size=240, replace=False)
            pick.sort()
        else:
            pick = case_idx
        case_rows = all_rows[pick]
        case_folds = folds_all[pick]

        # Build intervention item lists once (shared between OralMicro-FM and Untrained)
        dp_cfg = disease_pathogens[dk]
        interventions = {}  # key -> (label, category, items, hit_mask)

        # 1. Single probiotics (5%)
        for key, lab, s_list in probiotic_singles:
            tids = [sp_id[s] for s in s_list if s in sp_id]
            items = [apply_intervention(C, enc, r, add_toks=tids, add_frac=0.05)[0] for r in case_rows]
            interventions[key] = (lab, "probiotic_single", items, np.ones(len(case_rows), dtype=bool))

        # 2. Probiotic 3-species combo (5% each)
        combo_tids = [sp_id[s] for s in probiotic_combo if s in sp_id]
        items_combo = [apply_intervention(C, enc, r, add_toks=combo_tids, add_frac=0.05)[0] for r in case_rows]
        interventions["add_probiotic_combo"] = ("3-sp. probiotic combo", "probiotic_combo", items_combo, np.ones(len(case_rows), dtype=bool))

        # 3. Dose-response for S. salivarius (1%, 5%, 15%)
        sal_tid = [sp_id["Streptococcus salivarius"]]
        for frac, ftag in ((0.01, "1pct"), (0.05, "5pct"), (0.15, "15pct")):
            items_d = [apply_intervention(C, enc, r, add_toks=sal_tid, add_frac=frac)[0] for r in case_rows]
            interventions[f"dose_S_salivarius_{ftag}"] = (f"S. salivarius ({ftag})", "dose", items_d, np.ones(len(case_rows), dtype=bool))

        # 4. Random absent species addition (null control, 5%)
        items_rand = []
        for r in case_rows:
            tok_r, _ = C.run_tokens(int(r))
            pset = set(tok_r.tolist())
            cands = [int(a) for a in sp_all if int(a) not in pset]
            rt = int(rng.choice(cands))
            items_rand.append(apply_intervention(C, enc, r, add_toks=[rt], add_frac=0.05)[0])
        interventions["add_random_ctrl"] = ("Random species (5%)", "control", items_rand, np.ones(len(case_rows), dtype=bool))

        # 5. Pathogen addition (opposite-direction control, 5%)
        p_lab, p_list = dp_cfg["add_pathogen"]
        p_tids = [sp_id[s] for s in p_list if s in sp_id]
        items_padd = [apply_intervention(C, enc, r, add_toks=p_tids, add_frac=0.05)[0] for r in case_rows]
        interventions["add_pathogen_ctrl"] = (f"+ {p_lab} (5%)", "pathogen_add", items_padd, np.ones(len(case_rows), dtype=bool))

        # 6. Pathogen knockout (single & consortium)
        for ko_key in ("ko_single", "ko_consortium"):
            klab, klist = dp_cfg[ko_key]
            ktids = [sp_id[s] for s in klist if s in sp_id]
            res_ko = [apply_intervention(C, enc, r, ko_toks=ktids) for r in case_rows]
            items_ko = [x[0] for x in res_ko]
            hits_ko = np.array([x[1] for x in res_ko], dtype=bool)
            interventions[ko_key] = (f"KO {klab}", "knockout", items_ko, hits_ko)

        # 7. Combined: pathogen consortium KO + 3-species probiotic combo
        klab_c, klist_c = dp_cfg["ko_consortium"]
        ktids_c = [sp_id[s] for s in klist_c if s in sp_id]
        res_both = [apply_intervention(C, enc, r, add_toks=combo_tids, add_frac=0.05, ko_toks=ktids_c) for r in case_rows]
        interventions["combined_ko_plus_probiotic"] = (
            f"KO {klab_c} + 3-sp. combo",
            "combined",
            [x[0] for x in res_both],
            np.ones(len(case_rows), dtype=bool),
        )

        # Evaluate OralMicro-FM and Untrained
        dis_out = {"n_total": int(len(df)), "n_cases_eval": int(len(case_rows)), "methods": {}}
        for mname, mobj in (("oralfm", model), ("untrained", unt)):
            Z_all = embed_items(mobj, orig_items, dev)
            # Fit 5-fold cross-study OOF linear probes & health directions
            probes = {}
            hdirs = {}
            oof_p = np.zeros(len(df), dtype=np.float64)
            for f in sorted(np.unique(folds_all)):
                tr = folds_all != f
                te = folds_all == f
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                clf.fit(Z_all[tr], y_all[tr])
                probes[int(f)] = clf
                oof_p[te] = clf.predict_proba(Z_all[te])[:, 1]
                vec = Z_all[tr & (y_all == 0)].mean(axis=0) - Z_all[tr & (y_all == 1)].mean(axis=0)
                hdirs[int(f)] = vec / (np.linalg.norm(vec) + 1e-12)
            oof_auc = float(roc_auc_score(y_all, oof_p))

            Z_case0 = Z_all[pick]
            p0 = oof_p[pick]
            l0 = logit(p0)

            iv_res = {}
            for ikey, (ilab, icat, items_iv, hit_mask) in interventions.items():
                Z_pert = embed_items(mobj, items_iv, dev)
                p1 = np.zeros(len(case_rows), dtype=np.float64)
                proj = np.zeros(len(case_rows), dtype=np.float64)
                for f in np.unique(case_folds):
                    m_f = case_folds == f
                    p1[m_f] = probes[int(f)].predict_proba(Z_pert[m_f])[:, 1]
                    proj[m_f] = (Z_pert[m_f] - Z_case0[m_f]) @ hdirs[int(f)]
                dp = p1 - p0
                dl = logit(p1) - l0
                entry = {
                    "label": ilab,
                    "category": icat,
                    "all_cases": summarize_delta(dp, dl, proj),
                }
                if icat == "knockout":
                    entry["present_cases"] = summarize_delta(dp[hit_mask], dl[hit_mask], proj[hit_mask])
                iv_res[ikey] = entry

            dis_out["methods"][mname] = {
                "oof_auroc": oof_auc,
                "mean_baseline_p": float(np.mean(p0)),
                "interventions": iv_res,
            }

        results["diseases"][dk] = dis_out
        fm_m = dis_out["methods"]["oralfm"]
        print(
            f"[T4] {dk} (OOF AUROC={fm_m['oof_auroc']:.3f}, n_eval={len(case_rows)}): "
            f"3-sp combo dP={fm_m['interventions']['add_probiotic_combo']['all_cases']['mean_delta_p']:+.4f} | "
            f"KO cons (present) dP={fm_m['interventions']['ko_consortium']['present_cases']['mean_delta_p']:+.4f} | "
            f"Combined dP={fm_m['interventions']['combined_ko_plus_probiotic']['all_cases']['mean_delta_p']:+.4f} | "
            f"+Pathogen dP={fm_m['interventions']['add_pathogen_ctrl']['all_cases']['mean_delta_p']:+.4f} | "
            f"+Rand dP={fm_m['interventions']['add_random_ctrl']['all_cases']['mean_delta_p']:+.4f}",
            flush=True,
        )

    results["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else int(x))
    print(f"[T4] Done in {results['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
