"""Study-cluster bootstrap 95% CIs and paired significance tests across all 9 OralMicro-Bench tasks."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
G = json.load(open(ROOT / "scripts/paper/f04_downstream_grid.json"))
PROBE = ROOT / G["probe"]
TDIR = ROOT / G["tasks_dir"]
if not TDIR.exists():
    TDIR = ROOT / "data/preprocess/bench/tasks"

models = [G["ours"], G["untrained"]] + G["reference_models"]
feats = {m["key"]: m["feat"] for m in models} | G["reference_lines"]
tasks = G["tasks"]
split = G["split"]
learner = G["learner"]


def load_oof(key, t):
    stem = f"{feats[key]}__{learner}__{t}__{split}"
    return np.load(PROBE / f"{stem}.oof.npy")


def fast_auroc(y, s):
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def compute_metric(t, y, p, n_cls=2):
    if t == "age":
        return float(spearmanr(y, p).statistic)
    if t == "site":
        pred = p.argmax(1)
        rec = [(pred[y == c] == c).mean() for c in range(n_cls) if (y == c).any()]
        return float(np.mean(rec)) if rec else np.nan
    return fast_auroc(y, p[:, 1])


def main():
    t0 = time.time()
    B = 5000
    rng = np.random.default_rng(42)
    comp_keys = ["oralfm", "clr_species", "clr_genus", "waypoint_170m", "mgm", "mgm2_xl", "susagi_large", "untrained"]
    boot_keys = ["oralfm", "clr_species", "waypoint_170m", "mgm", "untrained"]

    boot_scores = {k: {} for k in boot_keys}
    point_scores = {k: {} for k in comp_keys}
    within_study_pairs = {}
    task_out = {}

    print(f"=== PER-TASK STUDY-CLUSTER BOOTSTRAP (B={B} study resamples) ===", flush=True)
    for t in tasks:
        df = pd.read_csv(TDIR / f"{t}.tsv", sep="\t")
        groups = df["split_group"].to_numpy() if "split_group" in df.columns else df["study"].to_numpy()
        studies = df["study"].to_numpy()
        if t == "age":
            y = df["y"].to_numpy(float)
            n_cls = 0
        else:
            classes = sorted(df["y"].unique())
            y = df["y"].map({c: i for i, c in enumerate(classes)}).to_numpy(int)
            n_cls = len(classes)

        oofs = {k: load_oof(k, t) for k in comp_keys}
        for k in comp_keys:
            point_scores[k][t] = compute_metric(t, y, oofs[k], n_cls)

        ug = np.unique(groups)
        g_idx = [np.where(groups == g)[0] for g in ug]
        G_n = len(ug)
        draws = rng.integers(0, G_n, size=(B, G_n))
        for k in boot_keys:
            boot_scores[k][t] = np.empty(B, dtype=np.float64)
        for b in range(B):
            idx = np.concatenate([g_idx[g] for g in draws[b]])
            yb = y[idx]
            for k in boot_keys:
                boot_scores[k][t][b] = compute_metric(t, yb, oofs[k][idx], n_cls)

        fm_b = boot_scores["oralfm"][t]
        cl_b = boot_scores["clr_species"][t]
        wp_b = boot_scores["waypoint_170m"][t]

        d_cl = fm_b - cl_b
        d_cl = d_cl[~np.isnan(d_cl)]
        p_cl = float(2.0 * min((d_cl <= 0).mean(), (d_cl >= 0).mean()))

        d_wp = fm_b - wp_b
        d_wp = d_wp[~np.isnan(d_wp)]
        p_wp = float(2.0 * min((d_wp <= 0).mean(), (d_wp >= 0).mean()))

        pt_fm = point_scores["oralfm"][t]
        pt_cl = point_scores["clr_species"][t]
        pt_wp = point_scores["waypoint_170m"][t]
        task_out[t] = {
            "n_studies": int(G_n),
            "oralfm": {"point": pt_fm, "ci95": [float(np.nanpercentile(fm_b, 2.5)), float(np.nanpercentile(fm_b, 97.5))]},
            "clr_species": {"point": pt_cl, "ci95": [float(np.nanpercentile(cl_b, 2.5)), float(np.nanpercentile(cl_b, 97.5))]},
            "waypoint_170m": {"point": pt_wp, "ci95": [float(np.nanpercentile(wp_b, 2.5)), float(np.nanpercentile(wp_b, 97.5))]},
            "diff_fm_vs_clr": {
                "point": pt_fm - pt_cl,
                "ci95": [float(np.percentile(d_cl, 2.5)), float(np.percentile(d_cl, 97.5))],
                "p_boot": p_cl,
            },
            "diff_fm_vs_wp170m": {
                "point": pt_fm - pt_wp,
                "ci95": [float(np.percentile(d_wp, 2.5)), float(np.percentile(d_wp, 97.5))],
                "p_boot": p_wp,
            },
        }
        print(
            f"  {t:7s} (G={G_n:3d}): FM={pt_fm:.3f} [{np.nanpercentile(fm_b,2.5):.3f}-{np.nanpercentile(fm_b,97.5):.3f}] | "
            f"CLR={pt_cl:.3f} [{np.nanpercentile(cl_b,2.5):.3f}-{np.nanpercentile(cl_b,97.5):.3f}] | "
            f"d(FM-CLR)={pt_fm-pt_cl:+.3f} [{np.percentile(d_cl,2.5):+.3f},{np.percentile(d_cl,97.5):+.3f}] P={p_cl:.4f} | "
            f"d(FM-WP)={pt_fm-pt_wp:+.3f} P={p_wp:.4f}",
            flush=True,
        )

        if t in ["perio", "caries", "oscc", "ibd", "covid", "hiv"]:
            rows_ws = []
            for s in np.unique(studies):
                m = studies == s
                if len(np.unique(y[m])) == 2:
                    rows_ws.append((
                        s,
                        fast_auroc(y[m], oofs["oralfm"][m, 1]),
                        fast_auroc(y[m], oofs["clr_species"][m, 1]),
                        fast_auroc(y[m], oofs["waypoint_170m"][m, 1]),
                    ))
            within_study_pairs[t] = rows_ws

    print("\n=== AGGREGATED MEAN STUDY-CLUSTER BOOTSTRAP (independent task resamples) ===", flush=True)
    agg_out = {}
    for label, tlist in [("mean9", tasks), ("oral3", ["perio", "caries", "oscc"]), ("sys3", ["ibd", "covid", "hiv"])]:
        fm_m = np.nanmean([boot_scores["oralfm"][t] for t in tlist], axis=0)
        cl_m = np.nanmean([boot_scores["clr_species"][t] for t in tlist], axis=0)
        wp_m = np.nanmean([boot_scores["waypoint_170m"][t] for t in tlist], axis=0)
        d_cl = fm_m - cl_m
        p_cl = float(2.0 * min((d_cl <= 0).mean(), (d_cl >= 0).mean()))
        d_wp = fm_m - wp_m
        p_wp = float(2.0 * min((d_wp <= 0).mean(), (d_wp >= 0).mean()))
        pt_fm = float(np.mean([point_scores["oralfm"][t] for t in tlist]))
        pt_cl = float(np.mean([point_scores["clr_species"][t] for t in tlist]))
        pt_wp = float(np.mean([point_scores["waypoint_170m"][t] for t in tlist]))
        agg_out[label] = {
            "oralfm": {"point": pt_fm, "ci95": [float(np.percentile(fm_m, 2.5)), float(np.percentile(fm_m, 97.5))]},
            "clr_species": {"point": pt_cl, "ci95": [float(np.percentile(cl_m, 2.5)), float(np.percentile(cl_m, 97.5))]},
            "waypoint_170m": {"point": pt_wp, "ci95": [float(np.percentile(wp_m, 2.5)), float(np.percentile(wp_m, 97.5))]},
            "diff_fm_vs_clr": {
                "point": pt_fm - pt_cl,
                "ci95": [float(np.percentile(d_cl, 2.5)), float(np.percentile(d_cl, 97.5))],
                "p_boot": p_cl,
            },
            "diff_fm_vs_wp170m": {
                "point": pt_fm - pt_wp,
                "ci95": [float(np.percentile(d_wp, 2.5)), float(np.percentile(d_wp, 97.5))],
                "p_boot": p_wp,
            },
        }
        print(
            f"  {label:8s}: FM={pt_fm:.4f} [{np.percentile(fm_m,2.5):.4f}-{np.percentile(fm_m,97.5):.4f}] vs "
            f"CLR={pt_cl:.4f} [{np.percentile(cl_m,2.5):.4f}-{np.percentile(cl_m,97.5):.4f}] | "
            f"d={pt_fm-pt_cl:+.4f} [{np.percentile(d_cl,2.5):+.4f},{np.percentile(d_cl,97.5):+.4f}] P={p_cl:.4e} | "
            f"vs WP d={pt_fm-pt_wp:+.4f} [{np.percentile(d_wp,2.5):+.4f},{np.percentile(d_wp,97.5):+.4f}] P={p_wp:.4e}",
            flush=True,
        )

    print("\n=== WITHIN-STUDY PAIRED WILCOXON TESTS (INDIVIDUAL CASE-CONTROL STUDIES) ===", flush=True)
    ws_out = {}
    for label, tlist in [
        ("perio", ["perio"]),
        ("caries", ["caries"]),
        ("oscc", ["oscc"]),
        ("ibd", ["ibd"]),
        ("covid", ["covid"]),
        ("hiv", ["hiv"]),
        ("oral3_studies", ["perio", "caries", "oscc"]),
        ("sys3_studies", ["ibd", "covid", "hiv"]),
        ("all6_studies", ["perio", "caries", "oscc", "ibd", "covid", "hiv"]),
    ]:
        pts = [r for t in tlist for r in within_study_pairs[t]]
        fm_a = np.array([r[1] for r in pts])
        cl_a = np.array([r[2] for r in pts])
        wp_a = np.array([r[3] for r in pts])
        p_cl = float(wilcoxon(fm_a, cl_a).pvalue)
        p_wp = float(wilcoxon(fm_a, wp_a).pvalue)
        ws_out[label] = {
            "n_studies": int(len(pts)),
            "oralfm_mean": float(fm_a.mean()),
            "clr_species_mean": float(cl_a.mean()),
            "waypoint_170m_mean": float(wp_a.mean()),
            "diff_fm_vs_clr": float(fm_a.mean() - cl_a.mean()),
            "fm_wins_vs_clr": int((fm_a > cl_a).sum()),
            "wilcoxon_p_vs_clr": p_cl,
            "wilcoxon_p_vs_wp170m": p_wp,
        }
        print(
            f"  {label:16s} (n={len(pts):2d} st): FM={fm_a.mean():.4f} vs CLR={cl_a.mean():.4f} "
            f"(d={fm_a.mean()-cl_a.mean():+.4f}, wins={(fm_a>cl_a).sum()}/{len(pts)}, Wilcoxon P={p_cl:.3e}) | "
            f"vs WP={wp_a.mean():.4f} (P={p_wp:.3e})",
            flush=True,
        )

    out_p = ROOT / "runs_paper/f04/f04_study_bootstrap.json"
    json.dump({"B": B, "tasks": task_out, "agg": agg_out, "within_study_paired": ws_out}, open(out_p, "w"), indent=2)
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
