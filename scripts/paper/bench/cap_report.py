"""W3 report: clean capacity series on the same comb_rsd objective.

Compares emb-fm_cap192_mean / emb-fm_comb_rsd_mean (d=320) / emb-fm_cap512_mean on the
9-task grp split, using judge2's per-task metric (auroc / bal_acc / spearman).

This is a DESCRIPTIVE scaling curve, not a judge2 pass/fail: judge2 thresholds are defined
for an ablation vs comb_rsd, not for a capacity sweep.

usage: BENCH_DIR=~/OralMicro-FM/bench python cap_report.py
"""
import json, os
import numpy as np

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
H = os.path.expanduser("~/OralMicro-FM")
TASKS = "age caries covid hiv ibd oscc perio sex site".split()
MODELS = [("cap192", "d=192"), ("comb_rsd", "d=320 (base)"), ("cap512", "d=512")]


def mm(d):
    for k in ("auroc", "bal_acc", "spearman"):
        if k in d:
            return d[k]


def score(name, task):
    p = f"{B}/results/probe/emb-fm_{name}_mean__lr__{task}__grp.json"
    return mm(json.load(open(p))) if os.path.exists(p) else np.nan


rows = {}
for name, label in MODELS:
    s = np.array([score(name, t) for t in TASKS])
    info = {}
    for f in (f"{H}/runs/{name}/args.json", f"{H}/runs/{name}/done.json"):
        if os.path.exists(f):
            info.update(json.load(open(f)))
    rows[name] = dict(label=label, d=info.get("d"), ff=info.get("ff"),
                      val_loss=info.get("best_val_loss"), s=s, mean=np.nanmean(s))

base = rows["comb_rsd"]
md = ["# Clean capacity series (comb_rsd objective, grp split)", "",
      "| model | d | ff | best val loss | mean over 9 tasks | Δ vs d=320 | wins |",
      "|---|---|---|---|---|---|---|"]
for name, label in MODELS:
    r = rows[name]
    d = np.nanmean(r["s"] - base["s"])
    w = int(np.nansum(r["s"] > base["s"]))
    vl = "—" if r["val_loss"] is None else f"{r['val_loss']:.4f}"
    md.append(f"| {label} | {r['d']} | {r['ff']} | {vl} | {r['mean']:.4f} | {d:+.4f} | {w}/9 |")
md += ["", "## Per task", "",
       "| task | " + " | ".join(l for _, l in MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
for i, t in enumerate(TASKS):
    md.append(f"| {t} | " + " | ".join("—" if np.isnan(rows[n]["s"][i]) else f"{rows[n]['s'][i]:.4f}"
                                       for n, _ in MODELS) + " |")
print("\n".join(md))
open(f"{B}/results/capacity_summary.md", "w").write("\n".join(md) + "\n")
