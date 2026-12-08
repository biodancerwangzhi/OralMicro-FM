"""Vocabulary coverage of a benchmark by the pretraining token vocabulary.

Waypoint (Table 4) reports, per benchmark dataset, how much of the data the fixed
pretraining vocabulary can represent, and evaluates "no unk" baselines on the
filtered features. This script produces the equivalent table for our benchmarks.

Reported per task (and for all runs):
  unique  = fraction of feature columns whose taxon is in the FM vocab
  total   = fraction of reads (counts) whose taxon is in the FM vocab
  runs_ok = fraction of runs whose every read falls on an in-vocab taxon

Matching is exact on the canonical name:
  species column "X sp. HMT-N"    == vocab species name
  "X (unresolved)"                == vocab genus token (vocab name is "X (unresolved)")
A synonym fallback (genus-synonym table in benchlib, if present) is NOT applied:
the FM pipeline matches names exactly, so exact matching is the honest number.

usage: BENCH_DIR=~/OralMicro-FM/bench python vocab_coverage.py [--out DIR] [--vocab PATH]
"""
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
BD = bench_data(B)
FEAT = os.environ.get("BENCH_FEAT", f"{BD}/feat")
TASKS_DIR = f"{BD}/tasks"
VOCAB = os.path.expanduser("~/OralMicro-FM/data/preprocess/corpus/16S_v1/vocab.tsv")


def load_csr(path):
    z = np.load(path)
    n, m = tuple(z["shape"])
    X = np.zeros((n, m), np.float64)
    rows = np.repeat(np.arange(n), np.diff(z["indptr"]))
    X[rows, z["indices"]] = z["data"]
    return X


def load_names(path):
    return [l.rstrip("\n") for l in open(path) if l.strip()]


def canon(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default=VOCAB)
    ap.add_argument("--out", default=f"{B}/results/vocab_coverage")
    ap.add_argument("--topk", type=int, default=8)
    a = ap.parse_args()

    v = pd.read_csv(a.vocab, sep="\t")
    v = v[v.kind.isin(["species", "genus"])]
    vocab_names = {canon(n) for n in v.name}
    # genus set: genus-token names ("X (unresolved)") and the genus of every species token
    genus_name = {int(r.id): canon(str(r.name).replace("(unresolved)", "").strip())
                  for r in v[v.kind == "genus"].itertuples()}
    vocab_genera = set(genus_name.values())

    suites = []
    # --- our oral tables (species level) ---------------------------------
    if os.path.exists(f"{FEAT}/species_names.txt"):
        suites.append(dict(
            bench="oral_16S", level="species",
            names=load_names(f"{FEAT}/species_names.txt"),
            X=load_csr(f"{FEAT}/species_counts.npz"),
            runs=load_names(f"{FEAT}/runs.txt"),
            tasks=[t for t in pd.read_csv(f"{TASKS_DIR}/summary.tsv", sep="\t")
                   .query("included == True").task],
            task_dir=TASKS_DIR,
        ))
    # --- MGnify (genus level) --------------------------------------------
    MG = f"{B}/mgnify"
    if os.path.exists(f"{MG}/data/feat/genus_names.txt"):
        suites.append(dict(
            bench="mgnify", level="genus",
            names=load_names(f"{MG}/data/feat/genus_names.txt"),
            X=load_csr(f"{MG}/data/feat/genus_counts.npz"),
            runs=load_names(f"{MG}/data/feat/runs.txt"),
            tasks=[t for t in pd.read_csv(f"{MG}/data/tasks/summary.tsv", sep="\t")
                   .query("included == True").task],
            task_dir=f"{MG}/data/tasks",
        ))

    rows = []
    for s in suites:
        names = s["names"]; X = s["X"]
        names_c = [canon(n) for n in names]
        ref = vocab_names if s["level"] == "species" else vocab_genera
        hit = np.array([n in ref for n in names_c])
        ridx = {r: i for i, r in enumerate(s["runs"])}

        def summarize(task, sel):
            Xs = X[sel]
            tot = Xs.sum(1)
            in_v = Xs[:, hit].sum(1)
            ok = (tot > 0) & (in_v >= tot - 1e-9)
            oov = Xs.sum(0) * (~hit)
            grand = max(Xs.sum(), 1)
            top = np.argsort(-oov)[:a.topk]
            top = [f"{names[j]} ({oov[j] / grand:.1%})" for j in top if oov[j] > 0]
            return dict(
                bench=s["bench"], level=s["level"], task=task,
                n_runs=int(sel.sum()), n_runs_nonempty=int((tot > 0).sum()),
                n_cols=len(names), n_vocab_cols=int(hit.sum()),
                unique_cov=hit.mean(),
                total_cov=float(in_v.sum() / tot.sum()) if tot.sum() else np.nan,
                runs_ok=float(ok.sum() / max((tot > 0).sum(), 1)),
                top_oov=", ".join(top),
            )

        rows.append(summarize("__ALL__", np.ones(len(X), bool)))
        for t in s["tasks"]:
            f = f"{s['task_dir']}/{t}.tsv"
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f, sep="\t", dtype={"y": str})
            sel = np.zeros(len(X), bool)
            idx = [ridx[r] for r in d.run if r in ridx]
            sel[idx] = True
            rows.append(summarize(t, sel))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + ".tsv", sep="\t", index=False, float_format="%.4f")

    md = ["# Vocabulary coverage of the benchmark", "",
          f"FM vocab: `{a.vocab}` ({len(vocab_names)} taxa names; species + genus fallback token).", "",
          "| bench | level | task | runs | cols | in-vocab cols | unique | total | runs_ok | top OOV taxa (share of OOV reads) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.bench} | {r.level} | {r.task} | {r.n_runs_nonempty} | {r.n_cols} | "
                  f"{r.n_vocab_cols} | {r.unique_cov:.1%} | {r.total_cov:.1%} | {r.runs_ok:.1%} | {r.top_oov} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    run()
