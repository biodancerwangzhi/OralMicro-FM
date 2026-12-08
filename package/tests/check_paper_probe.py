"""Check: ofm.eval.probe == scripts/paper/bench/probe.py on the stored bench results (site + perio, grp split).
usage: python check_paper_probe.py PROJECT_ROOT"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import oralmicro_fm as ofm

root = Path(sys.argv[1]); BD = root / "data/preprocess/bench"
runs = {r: i for i, r in enumerate(l.strip() for l in open(BD / "feat/runs.txt") if l.strip())}
z = np.load(BD / "feat/species_counts.npz"); X = np.zeros(tuple(z["shape"]))
X[np.repeat(np.arange(X.shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
feats = {"clr-species-base": ofm.baselines.clr(X), "emb-fm_spf_sel_mean": np.load(root / "bench/emb/fm_spf_sel_mean.npy")}
for task, kind, key in (("site", "mc", "bal_acc"), ("perio", "bin", "auroc")):
    d = pd.read_csv(BD / f"tasks/{task}.tsv", sep="\t", dtype={"y": str})
    for f, F in feats.items():
        r, _ = ofm.eval.probe(F[d.run.map(runs).values], d, kind, split="grp")
        p = root / f"bench/results/probe/{f}__lr__{task}__grp.json"
        ref = json.load(open(p))[key] if p.exists() else float("nan")
        print(f"{task:6s} {f:22s} {key} package {r[key]:.4f}  paper {ref:.4f}")
