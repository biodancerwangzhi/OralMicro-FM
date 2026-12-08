"""Stage 2 True In-Silico Knockout Pilot:
  Part A: Single-species in-silico knockout driver scan (ΔP_KO = P_ko - P_orig)
          distinguishing true cariogenic drivers (ΔP_KO < 0) vs protective commensals (ΔP_KO > 0).
  Part B: Ecological guild in-silico knockout across ALL heldout plaque caries patients
          (caries.tsv, dental_plaque + supragingival_plaque, strictly 5-fold fold_grp OOF)
          to stratify caries patients into major mechanistic subtypes (大类) with distinct
          in-silico therapeutic targets.

Zero fine-tuning, zero lockbox, frozen final gs_spf model (runs_paper/gs_spf/s2/d512_l12_h8).

Usage (LAN, env fm-bench):
  python scripts/paper/x_f07_stage2_ko_pilot.py --device cpu
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/f07/pilot_stage2_ko.json"


@torch.no_grad()
def eval_items(model, items, dev, bs=128):
    parts = []
    for s in range(0, len(items), bs):
        b = {k: v.to(dev) for k, v in collate(items[s:s + bs]).items()}
        h = model(b)
        parts.append(model.pool(h, b)["mean"].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def remove_tokens(x, drop_set):
    keep = np.ones(len(x["id"]), dtype=bool)
    removed = 0
    for pos, (tid, is_t) in enumerate(zip(x["id"], x["is_tax"])):
        if is_t and int(tid) in drop_set:
            keep[pos] = False
            removed += 1
    if removed == 0 or keep.sum() < 2 or not x["is_tax"][keep].any():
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


def match_guild_tids(sp_names, is_sp):
    """Map species token IDs into 5 mutually exclusive cariogenic ecological guilds
    + 1 protective commensal control guild based on standard oral taxonomy."""
    guilds = {
        "Mutans": set(),        # S. mutans, S. sobrinus
        "Aciduric": set(),      # Scardovia, Parascardovia, Bifidobacterium, *lactobacillus, Olsenella, P. acidifaciens, Cryptobacterium
        "Prevotella": set(),    # Prevotella, Segatella, Alloprevotella, Hallella
        "Veillonella": set(),   # Veillonella, Selenomonas, Mitsuokella
        "Actino_Lepto": set(),  # Actinomyces, Schaalia, Leptotrichia, Pseudoleptotrichia
        "Commensal": set(),     # S. sanguinis, S. gordonii, Neisseria, Haemophilus, Capnocytophaga, Corynebacterium, Lautropia, Rothia
    }
    acid_prefixes = ("Scardovia ", "Parascardovia ", "Bifidobacterium ", "Lactobacillus ",
                     "Limosilactobacillus ", "Lacticaseibacillus ", "Ligilactobacillus ",
                     "Olsenella ", "Cryptobacterium ")
    prev_prefixes = ("Prevotella ", "Segatella ", "Alloprevotella ", "Hallella ")
    veil_prefixes = ("Veillonella ", "Selenomonas ", "Mitsuokella ")
    acti_prefixes = ("Actinomyces ", "Schaalia ", "Leptotrichia ", "Pseudoleptotrichia ")
    comm_prefixes = ("Neisseria ", "Haemophilus ", "Capnocytophaga ", "Corynebacterium ",
                     "Lautropia ", "Rothia ")
    comm_exact = {"Streptococcus sanguinis", "Streptococcus gordonii", "Streptococcus cristatus"}

    for tid, (nm, sp_flag) in enumerate(zip(sp_names, is_sp)):
        if not sp_flag:
            continue
        s = str(nm)
        if s in ("Streptococcus mutans", "Streptococcus sobrinus"):
            guilds["Mutans"].add(tid)
        elif s.startswith(acid_prefixes) or s == "Propionibacterium acidifaciens":
            guilds["Aciduric"].add(tid)
        elif s.startswith(prev_prefixes):
            guilds["Prevotella"].add(tid)
        elif s.startswith(veil_prefixes):
            guilds["Veillonella"].add(tid)
        elif s.startswith(acti_prefixes):
            guilds["Actino_Lepto"].add(tid)
        elif s.startswith(comm_prefixes) or s in comm_exact:
            guilds["Commensal"].add(tid)
    return guilds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--n-sp-cases", type=int, default=250)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    sp_names = C.vocab.name.to_numpy()
    is_sp = C.is_species
    name2tid = {str(nm): int(i) for i, (nm, f) in enumerate(zip(sp_names, is_sp)) if f}

    df = pd.read_csv(ROOT / "data/preprocess/bench/tasks/caries.tsv", sep="\t", dtype=str)
    runs = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    runs["row"] = runs["row"].astype(int)
    df = df.merge(runs[["run", "row", "split", "qc"]], on="run", how="inner")
    df = df[(df.split == "heldout") & (df.qc == "1")].reset_index(drop=True)
    # Plaque-only to avoid saliva vs plaque site confounding
    df = df[df.body_site.isin(["dental_plaque", "supragingival_plaque"])].reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    df["fold"] = df["fold_grp"].astype(int)

    rows = df["row"].to_numpy()
    y = df["y"].to_numpy()
    folds = df["fold"].to_numpy()
    studies = df["study"].to_numpy()

    print(f"Loaded {len(df)} heldout plaque caries.tsv samples (cases={y.sum()}, ctrl={(1-y).sum()}, "
          f"studies={df['study'].nunique()}) [{time.time()-t0:.1f}s]", flush=True)

    xs = [enc.encode(int(r)) for r in rows]
    Z = eval_items(model, xs, dev, bs=128)
    print(f"Baseline embeddings done: {Z.shape} [{time.time()-t0:.1f}s]", flush=True)

    # Fit strictly out-of-fold linear caries probe by fold_grp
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
        fold_params[int(f)] = (w_eff, b_eff)
        lg = Z[te] @ w_eff + b_eff
        oof_logit[te] = lg
        oof_p[te] = 1.0 / (1.0 + np.exp(-lg))

    oof_auc = float(roc_auc_score(y, oof_p))
    print(f"Plaque OOF caries AUROC (5-fold fold_grp): {oof_auc:.4f}", flush=True)

    case_idx = np.where(y == 1)[0]

    # ---- Part A: Single-species in-silico knockout scan ----
    cand_species = [
        # Classic cariogenic pathogens
        "Streptococcus mutans", "Streptococcus sobrinus",
        "Scardovia wiggsiae", "Parascardovia denticolens", "Bifidobacterium dentium",
        "Limosilactobacillus fermentum", "Limosilactobacillus vaginalis", "Lacticaseibacillus rhamnosus",
        "Propionibacterium acidifaciens", "Olsenella profusa", "Cryptobacterium curtum",
        "Veillonella parvula", "Veillonella dispar", "Veillonella atypica",
        "Prevotella melaninogenica", "Prevotella denticola", "Prevotella histicola", "Prevotella veroralis",
        "Segatella salivae", "Segatella oulorum", "Segatella maculosa",
        "Mitsuokella sp. HMT-521", "Selenomonas noxia", "Selenomonas sputigena",
        "Actinomyces naeslundii", "Schaalia odontolytica", "Leptotrichia wadei",
        # Classic protective / health-associated commensals
        "Streptococcus sanguinis", "Streptococcus gordonii", "Streptococcus mitis",
        "Streptococcus oralis", "Streptococcus cristatus",
        "Neisseria flavescens", "Neisseria subflava",
        "Haemophilus parainfluenzae", "Rothia dentocariosa",
        "Corynebacterium matruchotii", "Corynebacterium durum",
        "Capnocytophaga sputigena", "Capnocytophaga leadbetteri",
        "Lautropia mirabilis", "Porphyromonas pasteri",
        "Aggregatibacter segnis", "Kingella denitrificans",
    ]
    cand_tids = [(nm, name2tid[nm]) for nm in cand_species if nm in name2tid]
    print(f"\nMatched {len(cand_tids)}/{len(cand_species)} candidate species in vocab.", flush=True)

    # Sample up to n_sp_cases caries cases (stratified by study) for single-species KO
    rng = np.random.default_rng(0)
    if len(case_idx) > a.n_sp_cases:
        sub_idx = np.sort(rng.choice(case_idx, a.n_sp_cases, replace=False))
    else:
        sub_idx = case_idx

    ko_items_a, ko_meta_a = [], []
    for ci in sub_idx:
        present = set(int(t) for t in xs[ci]["id"][xs[ci]["is_tax"]])
        for nm, tid in cand_tids:
            if tid in present:
                x_ko = remove_tokens(xs[ci], {tid})
                if x_ko is not None:
                    ko_items_a.append(x_ko)
                    ko_meta_a.append((ci, nm, tid))

    print(f"Part A: running {len(ko_items_a)} single-species KO forward passes across {len(sub_idx)} caries cases...", flush=True)
    Z_ko_a = eval_items(model, ko_items_a, dev, bs=128)
    print(f"Part A forward done [{time.time()-t0:.1f}s]", flush=True)

    sp_deltas = {}
    sp_dlogits = {}
    for m_i, (ci, nm, tid) in enumerate(ko_meta_a):
        w_eff, b_eff = fold_params[int(folds[ci])]
        lg_ko = float(Z_ko_a[m_i] @ w_eff + b_eff)
        p_ko = 1.0 / (1.0 + np.exp(-lg_ko))
        sp_deltas.setdefault(nm, []).append(p_ko - oof_p[ci])
        sp_dlogits.setdefault(nm, []).append(lg_ko - oof_logit[ci])

    sp_ko_res = []
    for nm, tid in cand_tids:
        arr = np.array(sp_deltas.get(nm, []), float)
        larr = np.array(sp_dlogits.get(nm, []), float)
        if len(arr) < 10:
            continue
        p_w = float(wilcoxon(arr).pvalue) if np.any(arr != 0) else 1.0
        sp_ko_res.append({
            "name": nm, "tid": int(tid), "n_present": int(len(arr)),
            "prev_in_sub": float(len(arr) / len(sub_idx)),
            "mean_dp": float(arr.mean()), "median_dp": float(np.median(arr)),
            "sem_dp": float(arr.std(ddof=1) / np.sqrt(len(arr))),
            "mean_dlogit": float(larr.mean()),
            "frac_dropped": float((arr < 0).mean()),
            "wilcoxon_p": p_w,
        })
    sp_ko_res.sort(key=lambda d: d["mean_dp"])

    print("\n=== Part A: Single-Species True In-Silico KO (ΔP = P_ko - P_orig; negative = cariogenic driver) ===")
    print("  -- Top Cariogenic Drivers (KO drops risk) --")
    for d in sp_ko_res[:15]:
        print(f"  {d['name']:32s} | n={d['n_present']:3d} | ΔP={d['mean_dp']:+.4f} ± {d['sem_dp']:.4f} | "
              f"Δlg={d['mean_dlogit']:+.3f} | {100*d['frac_dropped']:4.0f}%↓ | p={d['wilcoxon_p']:.2e}")
    print("  -- Top Protective Commensals (KO raises risk) --")
    for d in sp_ko_res[-12:][::-1]:
        print(f"  {d['name']:32s} | n={d['n_present']:3d} | ΔP={d['mean_dp']:+.4f} ± {d['sem_dp']:.4f} | "
              f"Δlg={d['mean_dlogit']:+.3f} | {100*d['frac_dropped']:4.0f}%↓ | p={d['wilcoxon_p']:.2e}")

    # ---- Part B: Ecological Guild In-Silico KO across ALL 1,021 plaque caries cases ----
    guilds = match_guild_tids(sp_names, is_sp)
    print("\nGuild vocab sizes:", {k: len(v) for k, v in guilds.items()}, flush=True)
    guild_order = ["Mutans", "Aciduric", "Prevotella", "Veillonella", "Actino_Lepto", "Commensal"]

    ko_items_b, ko_meta_b = [], []
    n_removed_mat = np.zeros((len(case_idx), len(guild_order)), dtype=np.int32)
    for pos_i, ci in enumerate(case_idx):
        present = set(int(t) for t in xs[ci]["id"][xs[ci]["is_tax"]])
        for gi, gname in enumerate(guild_order):
            hit = present & guilds[gname]
            n_removed_mat[pos_i, gi] = len(hit)
            if hit:
                x_ko = remove_tokens(xs[ci], hit)
                if x_ko is not None:
                    ko_items_b.append(x_ko)
                    ko_meta_b.append((pos_i, ci, gi))

    print(f"Part B: running {len(ko_items_b)} guild KO forward passes across ALL {len(case_idx)} plaque caries cases...", flush=True)
    Z_ko_b = eval_items(model, ko_items_b, dev, bs=128)
    print(f"Part B forward done [{time.time()-t0:.1f}s]", flush=True)

    dp_mat = np.zeros((len(case_idx), len(guild_order)), dtype=np.float64)
    dlg_mat = np.zeros((len(case_idx), len(guild_order)), dtype=np.float64)
    for m_i, (pos_i, ci, gi) in enumerate(ko_meta_b):
        w_eff, b_eff = fold_params[int(folds[ci])]
        lg_ko = float(Z_ko_b[m_i] @ w_eff + b_eff)
        p_ko = 1.0 / (1.0 + np.exp(-lg_ko))
        dp_mat[pos_i, gi] = p_ko - oof_p[ci]
        dlg_mat[pos_i, gi] = lg_ko - oof_logit[ci]

    print("\n=== Part B1: Overall Guild KO Effect across ALL Plaque Caries Cases (n=1,021) ===")
    guild_overall = {}
    for gi, gname in enumerate(guild_order):
        pres = n_removed_mat[:, gi] > 0
        vals = dp_mat[pres, gi]
        p_w = float(wilcoxon(vals).pvalue) if len(vals) > 5 and np.any(vals != 0) else 1.0
        guild_overall[gname] = {
            "n_present": int(pres.sum()), "prev": float(pres.mean()),
            "mean_dp_when_present": float(vals.mean()), "median_dp_when_present": float(np.median(vals)),
            "mean_dp_all": float(dp_mat[:, gi].mean()),
            "frac_dropped": float((vals < 0).mean()), "wilcoxon_p": p_w,
        }
        print(f"  {gname:14s} | prev={100*pres.mean():5.1f}% (n={pres.sum():4d}) | "
              f"ΔP(present)={vals.mean():+.4f} | ΔP(all)={dp_mat[:, gi].mean():+.4f} | "
              f"{100*(vals<0).mean():4.0f}%↓ | p={p_w:.2e}")

    # ---- Part B2: Mechanistic Caries Subtyping by Dominant Knockout Driver Guild ----
    # Consider the 5 cariogenic guilds (indices 0..4)
    cario_guilds = guild_order[:5]
    dp_cario = dp_mat[:, :5]  # negative = risk drops!
    best_g = np.argmin(dp_cario, axis=1)
    best_drop = np.min(dp_cario, axis=1)
    # Assign each patient to the guild whose KO drops risk most (if best_drop < -0.005, else "Non-specific/Mild")
    subtypes = {}
    print("\n=== Part B2: Mechanistic Caries Subtypes (Assigned by Dominant KO Target, ΔP < -0.005) ===")
    case_studies = studies[case_idx]
    for gi, gname in enumerate(cario_guilds):
        mk = (best_g == gi) & (best_drop < -0.005)
        if mk.sum() == 0:
            continue
        st_vc = pd.Series(case_studies[mk]).value_counts()
        row = {
            "n": int(mk.sum()), "frac": float(mk.mean()),
            "n_studies": int(len(st_vc)),
            "mean_p0": float(oof_p[case_idx[mk]].mean()),
            "ko_response": {gn: float(dp_mat[mk, gj].mean()) for gj, gn in enumerate(guild_order)},
        }
        subtypes[gname] = row
        resp_str = " | ".join(f"{gn[:5]}:{row['ko_response'][gn]:+.3f}" for gn in guild_order)
        print(f"  {gname:13s}-dominant (n={mk.sum():3d}, {100*mk.mean():4.1f}%, {len(st_vc):2d} studies, P0={row['mean_p0']:.2f}) -> {resp_str}")

    mk_none = best_drop >= -0.005
    if mk_none.sum() > 0:
        row_n = {
            "n": int(mk_none.sum()), "frac": float(mk_none.mean()),
            "n_studies": int(pd.Series(case_studies[mk_none]).nunique()),
            "mean_p0": float(oof_p[case_idx[mk_none]].mean()),
            "ko_response": {gn: float(dp_mat[mk_none, gj].mean()) for gj, gn in enumerate(guild_order)},
        }
        subtypes["Diffuse_low"] = row_n
        print(f"  {'Diffuse/low':13s}          (n={mk_none.sum():3d}, {100*mk_none.mean():4.1f}%, {row_n['n_studies']:2d} studies, P0={row_n['mean_p0']:.2f})")

    out = {
        "model": str(SEL),
        "n_plaque_samples": len(df),
        "n_plaque_cases": int(len(case_idx)),
        "n_studies": int(df["study"].nunique()),
        "oof_auroc": oof_auc,
        "partA_species_ko": sp_ko_res,
        "partB_guild_overall": guild_overall,
        "partB_subtypes": subtypes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({time.time()-t0:.1f}s)\nDONE_STAGE2_KO_PILOT", flush=True)


if __name__ == "__main__":
    main()
