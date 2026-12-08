"""Summarise the W2 learning curves (probe.py --fracs results).

Reads bench/results/probe/<feat>__<learner>__<task>__grp__f<frac>s<seed>.json and writes
  results/lc_summary.tsv   one row per task x frac x feat (metric averaged over seeds)
  results/lc_summary.md    pivot tables + the FM-vs-baseline crossing point per task
  results/lc_curve.png     (if matplotlib is available)

Metric follows judge2/probe: AUROC for binary, balanced accuracy for multi-class, Spearman for age.

usage: BENCH_DIR=~/OralMicro-FM/bench python lc_report.py [--out DIR]
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
RES = f"{B}/results"
FEATS = {"clr_lr": ("clr-species-base", "lr"), "fm_lr": ("emb-fm_comb_rsd_mean", "lr"),
         "clr_rf": ("clr-species-base", "rf")}
FRACS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
METRIC = dict(age="spearman", site="bal_acc")   # everything else binary -> auroc (judge2's mm())


def metric_of(task, d):
    k = METRIC.get(task, "auroc")
    return d.get(k, d.get("auroc", d.get("bal_acc", d.get("macro_f1", d.get("spearman")))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{RES}/lc_summary")
    a = ap.parse_args()
    rows = []
    for tag, (feat, learner) in FEATS.items():
        for f in glob.glob(f"{RES}/probe/{feat}__{learner}__*__grp__f*s*.json"):
            m = re.search(r"__([a-z]+)__grp__f([0-9.]+)s(\d+)\.json$", f)
            if not m:
                continue
            task, frac, seed = m.group(1), float(m.group(2)), int(m.group(3))
            if frac not in FRACS:
                continue
            d = json.load(open(f))
            rows.append(dict(task=task, frac=frac, seed=seed, tag=tag, n=d["n"],
                             metric=metric_of(task, d)))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no learning-curve files found")
    # mean over seeds within a frac, then the n_train of one fold is ~0.8 * n * frac
    agg = (df.groupby(["task", "frac", "tag"])
             .agg(metric=("metric", "mean"), n_seeds=("seed", "nunique"), n=("n", "first"))
             .reset_index())
    agg["n_train"] = (agg.n * agg.frac * 0.8).round().astype(int)
    wide = agg.pivot_table(index=["task", "frac", "n", "n_train"], columns="tag", values="metric").reset_index()
    wide.to_csv(a.out + ".tsv", sep="\t", index=False, float_format="%.4f")

    md = ["# Learning curves (grp split, mean over seeds)", ""]
    md.append("| task | frac | n_train | clr+LR | FM+LR | Δ FM−clrLR | clr+RF | Δ FM−clrRF |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in wide.sort_values(["task", "frac"]).to_dict("records"):
        g = lambda k: r.get(k, np.nan)
        f = lambda v: "—" if pd.isna(v) else f"{v:.4f}"
        d1 = "—" if pd.isna(g("fm_lr")) or pd.isna(g("clr_lr")) else f"{g('fm_lr') - g('clr_lr'):+.4f}"
        d2 = "—" if pd.isna(g("fm_lr")) or pd.isna(g("clr_rf")) else f"{g('fm_lr') - g('clr_rf'):+.4f}"
        md.append(f"| {r['task']} | {r['frac']:.2f} | {r['n_train']:,} | {f(g('clr_lr'))} | {f(g('fm_lr'))} | {d1} | "
                  f"{f(g('clr_rf'))} | {d2} |")
    md += ["", "## FM − clr crossing point per task (first frac with a positive delta)", "",
           "| task | vs clr+LR | vs clr+RF |", "|---|---|---|"]
    for task, g in wide.groupby("task"):
        g = g.sort_values("frac")
        out = []
        for base in ("clr_lr", "clr_rf"):
            if base not in g or "fm_lr" not in g:
                out.append("pending"); continue
            ok = g[(g[base].notna()) & (g.fm_lr > g[base])]
            out.append("never" if ok.empty else f"{ok.frac.iloc[0]:.2f} ({ok.n_train.iloc[0]:,})")
        md.append(f"| {task} | {out[0]} | {out[1]} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tasks = sorted(wide.task.unique())
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for j, base in enumerate(("clr_lr", "clr_rf")):
            if base not in wide or "fm_lr" not in wide:
                continue
            for task in tasks:
                g = wide[wide.task == task].sort_values("frac")
                if g[base].isna().all():
                    continue
                ax[j].plot(g.n_train, g.fm_lr - g[base], marker="o", lw=0.8, ms=3, alpha=0.45,
                           label=f"_{task}")
            # bold mean line over tasks (unequal n per task -> equal task weight)
            m = wide.assign(d=wide.fm_lr - wide[base]).groupby("frac").d.mean().reset_index()
            m["n_train"] = (wide.groupby("frac").n_train.median().values)
            ax[j].plot(m.n_train, m.d, marker="s", lw=2.5, color="black", label="mean over tasks")
            ax[j].axhline(0, color="k", lw=0.8, ls="--")
            ax[j].set_xscale("log")
            ax[j].set_xlabel("training examples per fold")
            ax[j].set_title(f"FM+LR − {base.replace('_', '+')}")
            ax[j].legend(fontsize=6, ncol=2)
        ax[0].set_ylabel("Δ metric")
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=150)
    except ImportError:
        pass
    print("\n".join(md))


if __name__ == "__main__":
    main()
