"""Supplementary Task T2 pilot: Zero-shot out-of-context anomaly screening via masked surprisal.

Evaluates frozen OralMicro-FM (runs_paper/gs_spf/s2/d512_l12_h8, last.pt) vs Untrained control
and global frequency prior (zero fine-tuning, zero lockbox):
  Part A (3.1a): Controlled ecological anomaly detection — insert a common cross-site alien species
                 (e.g., saliva-enriched species into plaque, or plaque-enriched species into saliva)
                 or random absent species at rank 5; score all top-10 species by exact leave-one-out
                 surprisal (-log P(tok_i | context_-i)) and measure alien-vs-native AUROC & Top-1/3 hit.
  Part B (3.1b): Disease dysbiosis surprisal — compare mean leave-one-out surprisal across top-10
                 species between matched healthy controls and cases in perio, oscc, and caries,
                 and list the most surprising (out-of-context) species in disease.

Usage (LAN, env fm-bench):
  python scripts/paper/x_supp_t2_anomaly_surprisal.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
import paperlib as PL  # noqa: E402
from paperlib import ROOT, collate  # noqa: E402
from data import DEPTH_EDGES, DEPTH_NAMES  # noqa: E402

SEL = ROOT / "runs_paper/gs_spf/s2/d512_l12_h8"
OUT = ROOT / "runs_paper/supp/t2_anomaly_surprisal.json"


def encode_custom(enc, row, tok, cnt, depth):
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
def loo_surprisal_batch(model, enc, C, items, sp_mask_tensor, dev, bs=128):
    """For each (enc_dict, query_positions) in items, compute exact LOO -log P(tok_i | context_-i)
    normalized over the 810 species tokens.
    """
    flat_x = []
    flat_meta = []  # (sample_idx, pos_in_seq, true_tok_id)
    for si, (x0, qpos) in enumerate(items):
        for p in qpos:
            xm = {k: v.copy() for k, v in x0.items()}
            true_tok = int(xm["id"][p])
            xm["id"][p] = enc.mask_id
            flat_x.append(xm)
            flat_meta.append((si, int(p), true_tok))

    scores = [[] for _ in range(len(items))]
    for s in range(0, len(flat_x), bs):
        chunk = flat_x[s:s + bs]
        meta = flat_meta[s:s + bs]
        b = {k: v.to(dev) for k, v in collate(chunk).items()}
        h = model(b)
        # Extract logits only at the single masked position for each row
        idx_row = torch.arange(len(chunk), device=dev)
        idx_pos = torch.tensor([m[1] for m in meta], dtype=torch.long, device=dev)
        lg = model.tok_head(h[idx_row, idx_pos]).float()  # [B, V]
        lg = lg.masked_fill(~sp_mask_tensor, -1e9)
        logp = torch.log_softmax(lg, dim=-1)
        toks = torch.tensor([m[2] for m in meta], dtype=torch.long, device=dev)
        nll = (-logp[idx_row, toks]).cpu().numpy()
        for (si, _, tok_id), val in zip(meta, nll):
            scores[si].append((tok_id, float(val)))
    return scores


def main():
    t0 = time.time()
    torch.set_num_threads(20)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(SEL, ckpt="last", dev=dev)
    unt = PL.load(SEL, C=C, trained=False, seed=0, dev=dev)[0]
    sp_mask_t = torch.tensor(C.is_species, dtype=torch.bool, device=dev)

    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    run_split = dict(zip(runs_df["run"], runs_df["split"]))

    # Compute global species frequency prior from TRAIN split only (zero leakage)
    train_rows = np.where((C.runs["split"].to_numpy(dtype=object) == "train") & (C.runs["qc"].to_numpy() == 1))[0]
    rng = np.random.default_rng(0)
    prior_rows = rng.choice(train_rows, size=min(20000, len(train_rows)), replace=False)
    sp_freq = np.ones(C.V, dtype=np.float64)
    for r in prior_rows:
        tok, _ = C.run_tokens(int(r))
        sp_tok = tok[C.is_species[tok]]
        sp_freq[sp_tok] += 1.0
    sp_prob_prior = sp_freq / sp_freq[C.is_species].sum()
    prior_nll = -np.log(np.maximum(sp_prob_prior, 1e-12))

    # ---------------- Part A: Controlled cross-site & random alien detection ----------------
    site_df = pd.read_csv(ROOT / "data/preprocess/bench/tasks/site.tsv", sep="\t", dtype=str)
    site_df["split"] = site_df["run"].map(run_split)
    assert not (site_df["split"] == "lockbox").any()
    site_df = site_df[site_df["run"].isin(C.row_of)].copy()
    site_df["row"] = site_df["run"].map(C.row_of).astype(int)

    sal_rows = site_df[site_df["y"] == "saliva"]["row"].to_numpy()
    sub_rows = site_df[site_df["y"] == "subgingival_plaque"]["row"].to_numpy()

    # Find niche-specific common species (high prevalence in one niche, low in the other)
    def niche_prev(rows, cap=1500):
        pick = rng.choice(rows, size=min(cap, len(rows)), replace=False)
        cnt = np.zeros(C.V, dtype=np.float64)
        for r in pick:
            tok, _ = C.run_tokens(int(r))
            cnt[tok[C.is_species[tok]]] += 1.0
        return cnt / len(pick)

    prev_sal = niche_prev(sal_rows)
    prev_sub = niche_prev(sub_rows)
    sp_ids = np.where(C.is_species)[0]
    # Top 20 saliva-enriched (present >= 25% in saliva, <= 10% in subgingival)
    sal_enrich = sp_ids[(prev_sal[sp_ids] >= 0.25) & (prev_sub[sp_ids] <= 0.10)]
    if len(sal_enrich) < 10:
        sal_enrich = sp_ids[np.argsort(-(prev_sal[sp_ids] - prev_sub[sp_ids]))[:20]]
    sub_enrich = sp_ids[(prev_sub[sp_ids] >= 0.25) & (prev_sal[sp_ids] <= 0.10)]
    if len(sub_enrich) < 10:
        sub_enrich = sp_ids[np.argsort(-(prev_sub[sp_ids] - prev_sal[sp_ids]))[:20]]

    print(f"[T2] Part A: {len(sal_enrich)} saliva-enriched, {len(sub_enrich)} subgingival-enriched aliens", flush=True)

    # Sample 120 saliva + 120 subgingival runs with >= 12 species
    def pick_rich(rows, n_want=120):
        cand = rng.permutation(rows)
        out_r = []
        for r in cand:
            tok, _ = C.run_tokens(int(r))
            if C.is_species[tok].sum() >= 12:
                out_r.append(int(r))
                if len(out_r) >= n_want:
                    break
        return out_r

    eval_sal = pick_rich(sal_rows, 60)
    eval_sub = pick_rich(sub_rows, 60)

    part_a_res = {}
    for scenario in ("cross_site_alien", "random_absent_alien"):
        items = []
        alien_flags = []  # list of bool arrays (length 10 per sample, True at alien)
        for niche, rows_n, alien_pool in (("saliva", eval_sal, sub_enrich), ("subgingival", eval_sub, sal_enrich)):
            for r in rows_n:
                tok, cnt = C.run_tokens(r)
                tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
                depth = int(C.runs.depth.iloc[r])
                present_set = set(tok.tolist())
                if scenario == "cross_site_alien":
                    cands = [int(a) for a in alien_pool if int(a) not in present_set]
                else:
                    cands = [int(a) for a in sp_ids if int(a) not in present_set]
                if not cands:
                    continue
                alien_tok = int(rng.choice(cands))
                # Insert alien with count equal to 5th most abundant species in this sample
                sp_cnts = np.sort(cnt[C.is_species[tok]])[::-1]
                ins_cnt = int(sp_cnts[min(4, len(sp_cnts) - 1)])
                tok_new = np.append(tok, alien_tok)
                cnt_new = np.append(cnt, ins_cnt)
                x0 = encode_custom(enc, r, tok_new, cnt_new, depth + ins_cnt)
                # Find top-10 species positions (making sure alien is included)
                sp_pos = [p for p in range(len(x0["id"])) if x0["is_tax"][p] and C.is_species[x0["id"][p]]]
                alien_pos = [p for p in sp_pos if int(x0["id"][p]) == alien_tok]
                if not alien_pos:
                    continue
                ap = alien_pos[0]
                qpos = sp_pos[:8]
                if ap not in qpos:
                    qpos = qpos[:7] + [ap]
                items.append((x0, qpos))
                alien_flags.append([p == ap for p in qpos])

        fm_sc = loo_surprisal_batch(model, enc, C, items, sp_mask_t, dev)
        un_sc = loo_surprisal_batch(unt, enc, C, items, sp_mask_t, dev)

        sc_out = {"n_samples": len(items), "methods": {}}
        for mname, sc_list in (("oralfm", fm_sc), ("untrained", un_sc), ("freq_prior", None)):
            aurocs, top1, top3 = [], [], []
            alien_vals, native_vals = [], []
            for si, flags in enumerate(alien_flags):
                if sc_list is not None:
                    vals = np.array([v for _, v in sc_list[si]], dtype=np.float64)
                else:
                    toks = [t for t, _ in fm_sc[si]]
                    vals = np.array([prior_nll[t] for t in toks], dtype=np.float64)
                y_bin = np.array(flags, dtype=int)
                aurocs.append(float(roc_auc_score(y_bin, vals)))
                rank = int(np.argsort(-vals).tolist().index(int(np.where(y_bin == 1)[0][0])))
                top1.append(1.0 if rank == 0 else 0.0)
                top3.append(1.0 if rank < 3 else 0.0)
                alien_vals.append(float(vals[y_bin == 1][0]))
                native_vals.append(float(vals[y_bin == 0].mean()))
            sc_out["methods"][mname] = {
                "mean_auroc": float(np.mean(aurocs)),
                "top1_hit": float(np.mean(top1)),
                "top3_hit": float(np.mean(top3)),
                "mean_alien_nll": float(np.mean(alien_vals)),
                "mean_native_nll": float(np.mean(native_vals)),
            }
        part_a_res[scenario] = sc_out
        print(f"[T2] Part A ({scenario}, n={len(items)}): FM AUROC={sc_out['methods']['oralfm']['mean_auroc']:.3f} top1={sc_out['methods']['oralfm']['top1_hit']:.3f} | prior AUROC={sc_out['methods']['freq_prior']['mean_auroc']:.3f}", flush=True)

    # ---------------- Part B: Disease dysbiosis surprisal (perio, oscc, caries) ----------------
    part_b_res = {}
    for tname in ("perio", "oscc", "caries"):
        df = pd.read_csv(ROOT / f"data/preprocess/bench/tasks/{tname}.tsv", sep="\t", dtype=str)
        df["split"] = df["run"].map(run_split)
        assert not (df["split"] == "lockbox").any()
        df = df[df["run"].isin(C.row_of)].copy()
        df["row"] = df["run"].map(C.row_of).astype(int)
        df["y_int"] = df["y"].astype(int)

        # Pick up to 150 cases + 150 controls stratified across studies having both classes
        mixed_st = [s for s, g in df.groupby("study") if g["y_int"].nunique() == 2]
        df_m = df[df["study"].isin(mixed_st)].copy()
        picks = []
        for cls in (0, 1):
            sub_c = df_m[df_m["y_int"] == cls]
            # Keep runs with >= 10 species
            rows_c = [int(r) for r in rng.permutation(sub_c["row"].to_numpy()) if C.is_species[C.run_tokens(int(r))[0]].sum() >= 10]
            picks.append(rows_c[:75])
        ctrl_rows, case_rows = picks[0], picks[1]

        all_rows = ctrl_rows + case_rows
        y_all = np.array([0] * len(ctrl_rows) + [1] * len(case_rows), dtype=int)
        items = []
        for r in all_rows:
            tok, cnt = C.run_tokens(r)
            x0 = encode_custom(enc, r, tok, cnt, int(C.runs.depth.iloc[r]))
            sp_pos = [p for p in range(len(x0["id"])) if x0["is_tax"][p] and C.is_species[x0["id"][p]]][:8]
            items.append((x0, sp_pos))

        fm_sc = loo_surprisal_batch(model, enc, C, items, sp_mask_t, dev)
        un_sc = loo_surprisal_batch(unt, enc, C, items, sp_mask_t, dev)

        tres = {"n_ctrl": len(ctrl_rows), "n_case": len(case_rows), "methods": {}}
        for mname, sc_list in (("oralfm", fm_sc), ("untrained", un_sc)):
            sample_nll = np.array([np.mean([v for _, v in s]) for s in sc_list], dtype=np.float64)
            c0 = sample_nll[y_all == 0]
            c1 = sample_nll[y_all == 1]
            u_p = float(mannwhitneyu(c1, c0, alternative="two-sided").pvalue)
            auroc = float(roc_auc_score(y_all, sample_nll))
            tres["methods"][mname] = {
                "ctrl_mean_nll": float(c0.mean()),
                "case_mean_nll": float(c1.mean()),
                "delta_case_minus_ctrl": float(c1.mean() - c0.mean()),
                "mwu_p": u_p,
                "auroc_high_nll_is_case": auroc,
            }

        # Top most surprising species in cases (min n >= 10)
        v_names = C.vocab["name"].to_numpy(dtype=object)
        v_toks = C.vocab["token"].to_numpy(dtype=object)
        sp_vals = {}
        for si in range(len(ctrl_rows), len(all_rows)):
            for tok_id, val in fm_sc[si]:
                sp_vals.setdefault(tok_id, []).append(val)
        top_sp = sorted(
            [(str(v_names[t]), str(v_toks[t]), int(len(vs)), float(np.mean(vs))) for t, vs in sp_vals.items() if len(vs) >= 10],
            key=lambda z: -z[3],
        )
        tres["top_surprising_in_cases"] = [{"species": s, "hmt": h, "n": n, "mean_nll": v} for s, h, n, v in top_sp[:10]]
        tres["least_surprising_in_cases"] = [{"species": s, "hmt": h, "n": n, "mean_nll": v} for s, h, n, v in top_sp[-5:]]
        part_b_res[tname] = tres
        fm_m = tres["methods"]["oralfm"]
        print(f"[T2] Part B ({tname}): ctrl={fm_m['ctrl_mean_nll']:.3f} case={fm_m['case_mean_nll']:.3f} p={fm_m['mwu_p']:.2e} AUROC={fm_m['auroc_high_nll_is_case']:.3f}", flush=True)

    out = {
        "task": "T2_anomaly_surprisal",
        "model": str(SEL),
        "part_a_controlled_alien": part_a_res,
        "part_b_disease_surprisal": part_b_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o))
    print(f"[T2] Done in {out['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
