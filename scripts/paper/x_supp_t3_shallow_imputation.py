"""Supplementary Task T3 pilot: Zero-shot imputation of real shallow-sequencing dropout species.

Takes high-depth heldout samples (>= 20,000 reads, zero lockbox), multinomially thins them to
2500 / 1000 / 500 / 250 reads, and evaluates zero-shot recovery of species that were truly present
at full depth (count >= 2) but dropped to 0 reads after thinning — including specific clinical
marker species (P. gingivalis, T. forsythia, T. denticola, S. mutans, F. nucleatum).

Compares frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt) vs:
  - k-NN (species CLR, top-10 neighbors in training split)
  - Global prevalence prior (training split)
  - Untrained control (same network, seed 0)

Usage (LAN, env fm-bench):
  python scripts/paper/x_supp_t3_shallow_imputation.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/supp/t3_shallow_imputation.json"
DEPTHS = [2500, 1000, 500, 250]

MARKERS = [
    "Porphyromonas gingivalis",
    "Tannerella forsythia",
    "Treponema denticola",
    "Streptococcus mutans",
    "Fusobacterium nucleatum",
]


def encode_with_tail_mask(enc, row, tok, cnt, depth):
    """Encode thinned sample (species-first) and append one [MASK] token at the lowest-abundance
    species slot to query which species are most likely present but missed at shallow depth.
    """
    c = enc.c
    tok = np.asarray(tok, np.int64)
    cnt = np.asarray(cnt, np.int64)
    depth = max(int(depth), 1)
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
    room = enc.max_len - len(prefix) - 1  # leave 1 slot for [MASK]
    n = min(len(tok), room)
    tok, cnt = tok[:n], cnt[:n]

    # Insert [MASK] right after the last species token (lowest-abundance species rank)
    n_sp = int(c.is_species[tok].sum()) if enc.sp_first else n
    b = enc._bins(cnt, depth) if enc.has_bin else np.zeros(n, np.int64)
    # Bin for a 1-read missing species
    mask_bin = int(enc._bins(np.array([1], np.int64), depth)[0]) if enc.has_bin else 0

    tok_m = np.insert(tok, n_sp, enc.mask_id)
    b_m = np.insert(b, n_sp, mask_bin)
    n2 = len(tok_m)
    pos = np.arange(1, n2 + 1) if enc.has_pos else np.zeros(n2, np.int64)
    P = len(prefix)
    mask_pos = P + n_sp
    return {
        "id": np.concatenate([prefix, tok_m]).astype(np.int64),
        "bin": np.concatenate([np.zeros(P, np.int64), b_m]),
        "pos": np.concatenate([np.zeros(P, np.int64), pos]),
        "is_tax": np.concatenate([np.zeros(P, bool), np.ones(n2, bool)]),
    }, mask_pos


@torch.no_grad()
def predict_tail_probs(model, enc, samples, sp_idx_t, dev, bs=64):
    xs, mpos = [], []
    for r, tok, cnt, depth in samples:
        x, mp = encode_with_tail_mask(enc, r, tok, cnt, depth)
        xs.append(x)
        mpos.append(mp)
    probs = []
    for s in range(0, len(xs), bs):
        chunk = xs[s:s + bs]
        mp = mpos[s:s + bs]
        b = {k: v.to(dev) for k, v in collate(chunk).items()}
        h = model(b)
        idx_r = torch.arange(len(chunk), device=dev)
        idx_p = torch.tensor(mp, dtype=torch.long, device=dev)
        lg = model.tok_head(h[idx_r, idx_p]).float()[:, sp_idx_t]  # [B, n_sp]
        probs.append(torch.softmax(lg, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def clr_matrix_from_rows(C, rows, sp_ids, sp_col):
    X = np.zeros((len(rows), len(sp_ids)), dtype=np.float32)
    for i, r in enumerate(rows):
        tok, cnt = C.run_tokens(int(r))
        cc = sp_col[tok]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], cnt[m])
    lg = np.log(X + 0.5)
    clr = lg - lg.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(clr, axis=1, keepdims=True)
    pres = (X > 0).astype(np.float32)
    return clr / np.maximum(nrm, 1e-12), pres


def clr_matrix_from_samples(samples, sp_ids, sp_col):
    X = np.zeros((len(samples), len(sp_ids)), dtype=np.float32)
    for i, (_, tok, cnt, _) in enumerate(samples):
        cc = sp_col[tok]
        m = cc >= 0
        if m.any():
            np.add.at(X[i], cc[m], cnt[m])
    lg = np.log(X + 0.5)
    clr = lg - lg.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(clr, axis=1, keepdims=True)
    return clr / np.maximum(nrm, 1e-12)


def main():
    t0 = time.time()
    torch.set_num_threads(20)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]

    sp_ids = np.where(C.is_species)[0]
    sp_idx_t = torch.tensor(sp_ids, dtype=torch.long, device=dev)
    sp_col = -np.ones(C.V, dtype=np.int64)
    sp_col[sp_ids] = np.arange(len(sp_ids))

    # Map marker names to species column indices (C.vocab["name"] holds species display names)
    v_names = C.vocab["name"].to_numpy(dtype=object)
    marker_cols = {}
    for mname in MARKERS:
        hits = [int(sp_col[t]) for t in sp_ids if str(v_names[t]).startswith(mname)]
        if hits:
            marker_cols[mname] = hits[0]
    print(f"[T3] Matched clinical markers: {list(marker_cols.keys())}", flush=True)

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_split = dict(zip(runs_df["run"], runs_df["split"]))

    # Build k-NN reference pool + prevalence prior from TRAIN split only (10,000 runs)
    rng = np.random.default_rng(0)
    train_rows = np.where((C.runs["split"].to_numpy(dtype=object) == "train") & (C.runs["qc"].to_numpy() == 1))[0]
    ref_rows = rng.choice(train_rows, size=min(10000, len(train_rows)), replace=False)
    ref_clr, ref_pres = clr_matrix_from_rows(C, ref_rows, sp_ids, sp_col)
    prior_prob = (ref_pres.mean(axis=0) + 1e-6).astype(np.float64)

    # Select 400 high-depth heldout samples (>= 20,000 reads, non-lockbox) across perio/oscc/caries/site
    cand_rows = []
    seen = set()
    for tname, quota in (("perio", 120), ("caries", 120), ("oscc", 100), ("site", 60)):
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["split"] = df["run"].map(run_split)
        assert not (df["split"] == "lockbox").any()
        df = df[df["run"].isin(C.row_of)].copy()
        rows_t = rng.permutation([int(C.row_of[r]) for r in df["run"].to_numpy(dtype=object)])
        added = 0
        for r in rows_t:
            if r in seen:
                continue
            tok, cnt = C.run_tokens(r)
            if int(cnt.sum()) >= 20000 and int((cnt[C.is_species[tok]] >= 2).sum()) >= 20:
                cand_rows.append(r)
                seen.add(r)
                added += 1
                if added >= quota:
                    break
    print(f"[T3] Selected {len(cand_rows)} high-depth (>=20k reads) heldout samples", flush=True)

    # Record full-depth presence (count >= 2 = truly present; count == 0 = truly absent)
    n_s = len(cand_rows)
    n_sp = len(sp_ids)
    full_cnt = np.zeros((n_s, n_sp), dtype=np.int64)
    raw_full = []
    for i, r in enumerate(cand_rows):
        tok, cnt = C.run_tokens(r)
        tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
        raw_full.append((r, tok, cnt, int(C.runs.depth.iloc[r])))
        cc = sp_col[tok]
        m = cc >= 0
        if m.any():
            np.add.at(full_cnt[i], cc[m], cnt[m])

    results = {}
    for D in DEPTHS:
        rng_d = np.random.default_rng(D)
        thinned = []
        thin_pres = np.zeros((n_s, n_sp), dtype=bool)
        for i, (r, tok, cnt, depth) in enumerate(raw_full):
            tot = int(cnt.sum())
            p = cnt / float(tot)
            k = rng_d.multinomial(D, p)
            m = k > 0
            t_k, c_k = tok[m], k[m].astype(np.int64)
            thinned.append((r, t_k, c_k, D))
            cc = sp_col[t_k]
            ms = cc >= 0
            if ms.any():
                thin_pres[i, cc[ms]] = True

        # Dropped = truly present at full depth (count >= 2) AND 0 at depth D
        dropped = (full_cnt >= 2) & (~thin_pres)
        absent = (full_cnt == 0) & (~thin_pres)

        # Predictions from all 4 methods
        p_fm = predict_tail_probs(model, enc, thinned, sp_idx_t, dev)
        p_un = predict_tail_probs(unt, enc, thinned, sp_idx_t, dev)

        q_clr = clr_matrix_from_samples(thinned, sp_ids, sp_col)
        sim = q_clr @ ref_clr.T
        top10 = np.argpartition(-sim, 10, axis=1)[:, :10]
        p_knn = np.array([ref_pres[top10[i]].mean(axis=0) for i in range(n_s)], dtype=np.float64)
        p_pri = np.broadcast_to(prior_prob[None, :], (n_s, n_sp)).copy()

        d_res = {
            "mean_dropped_species": float(dropped.sum(axis=1).mean()),
            "methods": {},
            "markers": {},
        }

        for mname, P in (("oralfm", p_fm), ("knn_clr", p_knn), ("freq_prior", p_pri), ("untrained", p_un)):
            aurocs, rec10, rec20, prec10 = [], [], [], []
            for i in range(n_s):
                dr = dropped[i]
                ab = absent[i]
                if dr.sum() == 0 or ab.sum() == 0:
                    continue
                cand = dr | ab
                y_i = dr[cand].astype(int)
                s_i = P[i, cand]
                aurocs.append(float(roc_auc_score(y_i, s_i)))
                # Rank all unobserved species (cand)
                order = np.argsort(-s_i)
                top10_hits = y_i[order[:10]].sum()
                top20_hits = y_i[order[:20]].sum()
                rec10.append(float(top10_hits / dr.sum()))
                rec20.append(float(top20_hits / dr.sum()))
                prec10.append(float(top10_hits / 10.0))
            d_res["methods"][mname] = {
                "auroc": float(np.mean(aurocs)),
                "recall_at_10": float(np.mean(rec10)),
                "recall_at_20": float(np.mean(rec20)),
                "precision_at_10": float(np.mean(prec10)),
            }

            # Per-marker dropout AUROC across samples where that marker is unobserved at depth D
            for mk, col in marker_cols.items():
                unobs = ~thin_pres[:, col]
                y_mk = (full_cnt[unobs, col] >= 2).astype(int)
                if y_mk.sum() >= 5 and (y_mk == 0).sum() >= 5:
                    s_mk = P[unobs, col]
                    d_res["markers"].setdefault(mk, {"n_dropped": int(y_mk.sum()), "n_absent": int((y_mk == 0).sum())})
                    d_res["markers"][mk][mname] = float(roc_auc_score(y_mk, s_mk))

        results[str(D)] = d_res
        fm_m = d_res["methods"]["oralfm"]
        kn_m = d_res["methods"]["knn_clr"]
        pr_m = d_res["methods"]["freq_prior"]
        print(
            f"[T3] Depth {D:4d} (avg {d_res['mean_dropped_species']:.1f} dropped): "
            f"FM AUROC={fm_m['auroc']:.3f} P@10={fm_m['precision_at_10']:.3f} | "
            f"kNN AUROC={kn_m['auroc']:.3f} P@10={kn_m['precision_at_10']:.3f} | "
            f"Prior AUROC={pr_m['auroc']:.3f} P@10={pr_m['precision_at_10']:.3f}",
            flush=True,
        )

    out = {
        "task": "T3_shallow_imputation",
        "model": str(SEL),
        "n_samples": n_s,
        "depths": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[T3] Done in {out['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
