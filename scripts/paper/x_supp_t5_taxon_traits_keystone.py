"""Supplementary Task T5 pilot: Single-taxon contextual embeddings — physiological/ecological
trait decoding (Part A, 1.1) and disease context-shift vs abundance fold-change Keystone
localization (Part B, 1.3).

Evaluates frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt) vs:
  - OralMicro-FM static token embedding (model.tok.weight)
  - Co-occurrence log-PMI SVD (64-d) on the same 4,000 heldout samples
  - Untrained control (seed 0, contextual embeddings)
Zero fine-tuning, zero lockbox.

Part A (GroupKFold by genus, 5 folds — zero cross-genus leakage):
  Official eHOMD v4.3 + body-sites v1.0 traits:
    1. gram_stain: Gram-positive vs Gram-negative (from phylum/class taxonomy)
    2. oral_habitat: Oral vs Non-oral (major_body_site)
    3. subgingival_niche: Subgingival/Periodontitis vs Supragingival/Mucosal (subsite_of_primary)
    4. cultivation_status: Cultivated vs Uncultivated

Part B (Keystone driver localization across perio, oscc, caries):
  For each species present in >= 15 cases and >= 15 controls:
    - log2FC of mean relative abundance (case vs ctrl)
    - Contextual role shift: cosine distance (1 - cos) between mean 512-d contextual embeddings
      in cases vs controls (plus Untrained control shift)

Usage (LAN, env fm-bench):
  python scripts/paper/x_supp_t5_taxon_traits_keystone.py
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/supp/t5_taxon_traits_keystone.json"
EHOMD_TAX = ROOT / "data/external/ehomd/HOMD_taxon_table_v4.3.csv"
EHOMD_SITE = ROOT / "data/external/ehomd/HOMD_body_sites_table_v1.0.csv"


def norm_hmt(s: str):
    s = str(s).strip()
    if "HMT-" not in s:
        return None
    try:
        return int(s.split("HMT-")[1].split()[0].split("_")[0])
    except Exception:
        return None


def load_ehomd_traits():
    tax_by_num = {}
    with open(EHOMD_TAX) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = norm_hmt(r["HMT_ID"])
            if n is not None:
                tax_by_num[n] = r
    site_by_num = {}
    with open(EHOMD_SITE) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = norm_hmt(r["otid"])
            if n is not None:
                site_by_num[n] = r
    return tax_by_num, site_by_num


def gram_label(phylum: str, klass: str):
    p = phylum.strip()
    k = klass.strip()
    if p in ("Actinomycetota",):
        return 1  # Gram+
    if p in ("Bacillota",):
        if k in ("Negativicutes",):
            return 0  # Gram- (Veillonella, Selenomonas, Dialister, Megasphaera...)
        return 1  # Gram+
    if p in ("Bacteroidota", "Pseudomonadota", "Fusobacteriota", "Spirochaetota",
             "Synergistota", "Campylobacterota", "Chloroflexota", "Chlorobiota",
             "Verrucomicrobiota", "Deinococcota"):
        return 0  # Gram-
    return None  # wall-less / CPR (Mycoplasmatota, Patescibacteria)


@torch.no_grad()
def aggregate_taxon_ctx(model, enc, C, rows, dev, bs=128):
    """Return (sum_emb [V, d], count [V]) of contextual embeddings for species tokens."""
    d = model.tok.embedding_dim
    emb_sum = np.zeros((C.V, d), dtype=np.float64)
    emb_cnt = np.zeros(C.V, dtype=np.int64)
    items = [enc.encode(int(r)) for r in rows]
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        b = {k: v.to(dev) for k, v in collate(chunk).items()}
        h = model(b).float().cpu().numpy()  # [B, T, d]
        ids = b["id"].cpu().numpy()
        is_tax = b["is_tax"].cpu().numpy()
        for bi in range(len(chunk)):
            mask = is_tax[bi]
            tids = ids[bi][mask]
            vecs = h[bi][mask]
            sp_m = C.is_species[tids]
            for tid, v in zip(tids[sp_m], vecs[sp_m]):
                emb_sum[int(tid)] += v
                emb_cnt[int(tid)] += 1
    return emb_sum, emb_cnt


def cooc_svd_embeddings(C, rows, sp_ids, n_comp=64):
    """Build log-PMI co-occurrence SVD embeddings strictly on `rows`."""
    id2idx = {int(t): i for i, t in enumerate(sp_ids)}
    M = len(sp_ids)
    cooc = np.zeros((M, M), dtype=np.float64)
    marg = np.zeros(M, dtype=np.float64)
    for r in rows:
        tok, _ = C.run_tokens(int(r))
        present = [id2idx[int(t)] for t in tok if int(t) in id2idx]
        if not present:
            continue
        p = np.array(present, dtype=np.int64)
        marg[p] += 1.0
        cooc[np.ix_(p, p)] += 1.0
    N = float(len(rows))
    p_ij = (cooc + 0.5) / (N + 1.0)
    p_i = (marg + 0.5) / (N + 1.0)
    pmi = np.log(p_ij / (np.outer(p_i, p_i) + 1e-12))
    ppmi = np.maximum(pmi, 0.0)
    svd = TruncatedSVD(n_components=min(n_comp, M - 2), random_state=0)
    return svd.fit_transform(ppmi)


def eval_group_cv(X, y, groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof[te] = p
        fold_aucs.append(float(roc_auc_score(y[te], p)))
    return {
        "oof_auroc": float(roc_auc_score(y, oof)),
        "mean_fold_auroc": float(np.mean(fold_aucs)),
        "std_fold_auroc": float(np.std(fold_aucs)),
        "n_species": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "n_genera": int(len(np.unique(groups))),
    }


def cos_dist(a, b):
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return float(1.0 - np.dot(a, b) / (na * nb))


def main():
    t0 = time.time()
    torch.set_num_threads(20)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    tax_by_num, site_by_num = load_ehomd_traits()
    vocab_names = C.vocab["name"].to_numpy(dtype=object)
    vocab_toks = C.vocab["token"].to_numpy(dtype=object)

    # ---------------- Part A: Physiological & ecological trait decoding ----------------
    rng = np.random.default_rng(0)
    splits = C.runs["split"].to_numpy(dtype=object)
    qcs = C.runs["qc"].to_numpy()
    held_rows = np.where((splits == "heldout") & (qcs == 1))[0]
    assert not np.any(splits[held_rows] == "lockbox")
    pick_rows = rng.choice(held_rows, size=min(4000, len(held_rows)), replace=False)
    print(f"[T5] Part A: extracting contextual embeddings on {len(pick_rows)} heldout runs...", flush=True)

    fm_sum, fm_cnt = aggregate_taxon_ctx(model, enc, C, pick_rows, dev)
    unt_sum, unt_cnt = aggregate_taxon_ctx(unt, enc, C, pick_rows, dev)

    sp_ids = np.where(C.is_species & (fm_cnt >= 20))[0]
    print(f"[T5] Part A: {len(sp_ids)} species with >= 20 heldout occurrences", flush=True)

    X_fm_ctx = fm_sum[sp_ids] / fm_cnt[sp_ids, None]
    X_unt_ctx = unt_sum[sp_ids] / np.maximum(unt_cnt[sp_ids, None], 1)
    X_fm_static = model.tok.weight.detach().float().cpu().numpy()[sp_ids]
    X_cooc = cooc_svd_embeddings(C, pick_rows, sp_ids, n_comp=64)

    reps = {
        "oralfm_ctx": X_fm_ctx,
        "oralfm_static": X_fm_static,
        "cooc_svd": X_cooc,
        "untrained_ctx": X_unt_ctx,
    }

    # Build trait vectors aligned to sp_ids
    genera = []
    y_gram, y_oral, y_subg, y_cult = [], [], [], []
    for tid in sp_ids:
        hnum = norm_hmt(vocab_toks[tid])
        tr = tax_by_num.get(hnum)
        sr = site_by_num.get(hnum)
        if tr is None:
            genera.append(str(vocab_names[tid]).split()[0])
            y_gram.append(None)
            y_oral.append(None)
            y_subg.append(None)
            y_cult.append(None)
            continue
        genera.append(tr["genus"].strip() or str(vocab_names[tid]).split()[0])
        y_gram.append(gram_label(tr["phylum"], tr["klass"]))

        mbs = tr["major_body_site"].strip()
        if mbs == "Oral":
            y_oral.append(1)
        elif mbs in ("Nasal", "Skin", "Vaginal", "Gastrointestinal Tract", "Environmental"):
            y_oral.append(0)
        else:
            y_oral.append(None)

        cs = tr["cultivation_status"].strip()
        if cs == "Cultivated":
            y_cult.append(1)
        elif cs == "Uncultivated":
            y_cult.append(0)
        else:
            y_cult.append(None)

        sub = sr["subsite_of_primary"].strip() if sr is not None else ""
        if sub in ("Subgingival plaque", "Periodontitis"):
            y_subg.append(1)
        elif sub in ("Supragingival plaque", "Tongue dorsum", "Palatine tonsils",
                     "Buccal mucosa", "Keratinized gingiva", "Throat", "Hard palate", "Saliva"):
            y_subg.append(0)
        else:
            y_subg.append(None)

    genera = np.array(genera, dtype=object)
    trait_defs = {
        "gram_stain":         ("Gram-positive vs Gram-negative", y_gram),
        "oral_habitat":       ("Oral vs non-oral habitat",       y_oral),
        "subgingival_niche":  ("Subgingival/perio vs surface",   y_subg),
        "cultivation_status": ("Cultivated vs uncultivated",     y_cult),
    }

    part_a = {}
    for tkey, (tlabel, y_raw) in trait_defs.items():
        valid = np.array([v is not None for v in y_raw], dtype=bool)
        yv = np.array([y_raw[i] for i in range(len(y_raw)) if valid[i]], dtype=np.int64)
        gv = genera[valid]
        res_t = {"label": tlabel, "methods": {}}
        for rname, Xmat in reps.items():
            res_t["methods"][rname] = eval_group_cv(Xmat[valid], yv, gv, n_splits=5)
        part_a[tkey] = res_t
        m = res_t["methods"]
        print(
            f"[T5] Part A ({tkey}, n={len(yv)}, genera={len(np.unique(gv))}): "
            f"FM_ctx={m['oralfm_ctx']['oof_auroc']:.3f} | FM_static={m['oralfm_static']['oof_auroc']:.3f} | "
            f"CoocSVD={m['cooc_svd']['oof_auroc']:.3f} | Untr={m['untrained_ctx']['oof_auroc']:.3f}",
            flush=True,
        )

    # ---------------- Part B: Keystone driver localization (log2FC vs ΔContext) ----------------
    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_split = dict(zip(runs_df["run"], runs_df["split"]))

    part_b = {}
    for dk in ("perio", "oscc", "caries"):
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{dk}.tsv", sep="\t", dtype=str)
        df["split"] = df["run"].map(run_split)
        assert not (df["split"] == "lockbox").any()
        df = df[df["run"].isin(C.row_of)].copy()
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["y_int"] = df["y"].astype(int)

        ctrl_rows = df[df["y_int"] == 0]["row"].to_numpy()
        case_rows = df[df["y_int"] == 1]["row"].to_numpy()
        n_cap = min(250, len(ctrl_rows), len(case_rows))
        ctrl_pick = rng.choice(ctrl_rows, size=n_cap, replace=False)
        case_pick = rng.choice(case_rows, size=n_cap, replace=False)

        # Relative abundance mean per species in ctrl vs case
        def mean_rel_abund(rlist):
            tot = np.zeros(C.V, dtype=np.float64)
            for r in rlist:
                tok, cnt = C.run_tokens(int(r))
                d = max(float(C.runs.depth.iloc[int(r)]), 1.0)
                tot[tok] += cnt / d
            return tot / len(rlist)

        ra_ctrl = mean_rel_abund(ctrl_pick)
        ra_case = mean_rel_abund(case_pick)

        fm_c_sum, fm_c_cnt = aggregate_taxon_ctx(model, enc, C, ctrl_pick, dev)
        fm_d_sum, fm_d_cnt = aggregate_taxon_ctx(model, enc, C, case_pick, dev)
        un_c_sum, un_c_cnt = aggregate_taxon_ctx(unt, enc, C, ctrl_pick, dev)
        un_d_sum, un_d_cnt = aggregate_taxon_ctx(unt, enc, C, case_pick, dev)

        sp_rows = []
        for tid in np.where(C.is_species)[0]:
            nc, nd = int(fm_c_cnt[tid]), int(fm_d_cnt[tid])
            if nc < 15 or nd < 15:
                continue
            vc = fm_c_sum[tid] / nc
            vd = fm_d_sum[tid] / nd
            uc = un_c_sum[tid] / max(int(un_c_cnt[tid]), 1)
            ud = un_d_sum[tid] / max(int(un_d_cnt[tid]), 1)
            log2fc = float(np.log2((ra_case[tid] + 1e-5) / (ra_ctrl[tid] + 1e-5)))
            cd = cos_dist(vc, vd)
            udist = cos_dist(uc, ud)
            sp_rows.append({
                "species": str(vocab_names[tid]),
                "hmt": str(vocab_toks[tid]),
                "n_ctrl": nc,
                "n_case": nd,
                "mean_ra_ctrl": float(ra_ctrl[tid]),
                "mean_ra_case": float(ra_case[tid]),
                "log2fc": log2fc,
                "abs_log2fc": abs(log2fc),
                "ctx_cos_dist": cd,
                "ctx_l2_dist": float(np.linalg.norm(vd - vc)),
                "unt_cos_dist": udist,
            })

        sp_rows.sort(key=lambda x: -x["ctx_cos_dist"])
        abs_fcs = np.array([x["abs_log2fc"] for x in sp_rows])
        ctx_ds = np.array([x["ctx_cos_dist"] for x in sp_rows])
        unt_ds = np.array([x["unt_cos_dist"] for x in sp_rows])
        rho_fc_ctx = float(spearmanr(abs_fcs, ctx_ds).statistic) if len(sp_rows) >= 5 else 0.0

        part_b[dk] = {
            "n_ctrl": int(n_cap),
            "n_case": int(n_cap),
            "n_species_eval": int(len(sp_rows)),
            "mean_ctx_cos_dist": float(np.mean(ctx_ds)),
            "mean_unt_cos_dist": float(np.mean(unt_ds)),
            "spearman_absfc_vs_ctx": rho_fc_ctx,
            "species": sp_rows,
        }
        top5 = ", ".join(f"{x['species']} ({x['ctx_cos_dist']:.3f}, FC={x['log2fc']:+.2f})" for x in sp_rows[:5])
        print(
            f"[T5] Part B ({dk}, n_sp={len(sp_rows)}, mean_FM={np.mean(ctx_ds):.3f} vs Untr={np.mean(unt_ds):.3f}, "
            f"rho(|FC|,ctx)={rho_fc_ctx:.2f}): Top5={top5}",
            flush=True,
        )

    out = {
        "task": "T5_taxon_traits_keystone",
        "model": str(SEL),
        "part_a_traits_genus_cv": part_a,
        "part_b_keystone_shift": part_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else int(x))
    print(f"[T5] Done in {out['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
