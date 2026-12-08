"""W4 report: full fine-tuning vs frozen-embedding probe, same tasks and folds.

Reads results/ft/oralfm_<run>__<task>__grp.{json,oof.npy} and the frozen-probe json for
the same run (results/probe/emb-fm_<run>_mean__lr__<task>__grp.json).
Metrics follow judge2's choice: AUROC (binary), balanced accuracy (multi-class), Spearman (age).

Not a judge2 decision: judge2 is defined on frozen embeddings.

usage: BENCH_DIR=~/OralMicro-FM/bench python ft_report.py
"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.stats import spearmanr
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
BD = bench_data(B)
TASKS_DIR = f"{BD}/tasks"
FT = f"{B}/results/ft"
TASKS = "age caries covid hiv ibd oscc perio sex site".split()


def task_metric(task, P):
    d = pd.read_csv(f"{TASKS_DIR}/{task}.tsv", sep="\t", dtype={"y": str})
    if task == "age":
        return spearmanr(d.y.astype(float).values, P)[0]
    classes = sorted(d.y.unique())
    y = d.y.map({c: i for i, c in enumerate(classes)}).values
    if len(classes) == 2:
        return roc_auc_score(y, P[:, 1])
    return balanced_accuracy_score(y, P.argmax(1))


def frozen(run, task):
    p = f"{B}/results/probe/emb-fm_{run}_mean__lr__{task}__grp.json"
    if not os.path.exists(p):
        return np.nan
    d = json.load(open(p))
    for k in ("auroc", "bal_acc", "spearman"):
        if k in d:
            return d[k]
    return np.nan


rows = []
for run in ("comb_rsd", "randinit_rsd"):
    for t in TASKS:
        p = f"{FT}/oralfm_{run}__{t}__grp"
        if not os.path.exists(p + ".json"):
            continue
        P = np.load(p + ".oof.npy")
        rows.append(dict(run=run, task=t, ft=task_metric(t, P), frozen=frozen(run, t)))
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no fine-tuning results yet")
df["delta"] = df.ft - df.frozen

md = ["# Full fine-tuning vs frozen probe (grp split)", "",
      "| run | task | frozen probe | fine-tuned | Δ |", "|---|---|---|---|---|"]
for r in df.itertuples():
    md.append(f"| {r.run} | {r.task} | {r.frozen:.4f} | {r.ft:.4f} | {r.delta:+.4f} |")
md += ["", "## Mean over tasks", "", "| run | frozen | fine-tuned | Δ | wins |", "|---|---|---|---|---|"]
for run, g in df.groupby("run"):
    md.append(f"| {run} | {g.frozen.mean():.4f} | {g.ft.mean():.4f} | {g.delta.mean():+.4f} | "
              f"{int((g.delta > 0).sum())}/{len(g)} |")
md += ["", "## Pretraining effect within each evaluation protocol", "", "| protocol | comb_rsd | randinit | Δ |", "|---|---|---|---|"]
ft = df.pivot_table(index="task", columns="run", values="ft")
fr = df.pivot_table(index="task", columns="run", values="frozen")
if {"comb_rsd", "randinit_rsd"} <= set(ft.columns):
    md.append(f"| fine-tuned | {ft.comb_rsd.mean():.4f} | {ft.randinit_rsd.mean():.4f} | "
              f"{ft.comb_rsd.mean() - ft.randinit_rsd.mean():+.4f} |")
if {"comb_rsd", "randinit_rsd"} <= set(fr.columns):
    md.append(f"| frozen probe | {fr.comb_rsd.mean():.4f} | {fr.randinit_rsd.mean():.4f} | "
              f"{fr.comb_rsd.mean() - fr.randinit_rsd.mean():+.4f} |")
print("\n".join(md))
open(f"{B}/results/ft_summary.md", "w").write("\n".join(md) + "\n")
