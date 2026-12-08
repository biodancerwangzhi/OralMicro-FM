"""Cut a small test corpus from a full one (same vocab, so the final model still loads).

Keeps the first N qc-passing train runs and N//10 (at least 20) val runs, renumbers rows, and copies
vocab.tsv / resolvable.tsv. pairs*.tsv are not copied (contrastive training is off in tests).

usage: python corpus_subset.py --src data/preprocess/corpus/16S_subj_v1 --n 2000 \
           [--out data/preprocess/corpus/16S_subj_v1_n2000]
then:  python c02_pretrain.py --name smoke --smoke --corpus [out] --device cpu
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", default="")
a = ap.parse_args()
src = Path(a.src); out = Path(a.out or f"{src}_n{a.n}")
R = pd.read_csv(src / "runs.tsv", sep="\t", keep_default_na=False)
z = np.load(src / "tokens.npz")
ok = R.qc.astype(int) == 1
keep = np.r_[np.where(ok & (R.split == "train"))[0][:a.n], np.where(ok & (R.split == "val"))[0][:max(a.n // 10, 20)]]
keep.sort()
off = z["offsets"]
segs = [np.arange(off[r], off[r + 1]) for r in keep]
idx = np.concatenate(segs)
new_off = np.r_[0, np.cumsum([len(s) for s in segs])].astype(off.dtype)
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "tokens.npz", offsets=new_off, tok=z["tok"][idx], cnt=z["cnt"][idx])
S = R.iloc[keep].copy(); S["row"] = np.arange(len(S))
S.to_csv(out / "runs.tsv", sep="\t", index=False)
for f in ("vocab.tsv", "resolvable.tsv"):
    shutil.copy(src / f, out / f)
b = json.load(open(src / "build.json")) if (src / "build.json").exists() else {}
b["subset"] = {"src": str(src), "n_train": int((S.split == "train").sum()), "n_val": int((S.split == "val").sum())}
json.dump(b, open(out / "build.json", "w"), indent=1)
print(f"{out}: {len(S)} runs ({b['subset']['n_train']} train, {b['subset']['n_val']} val), {len(idx):,} tokens")
