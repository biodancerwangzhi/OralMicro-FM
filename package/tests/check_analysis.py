"""Consistency checks for analysis.py on a few corpus runs (CPU is fine):
  level 1  mean of final token states == embed_corpus mean pool
  level 3  mlm_scores logp == fill_mask with one masked taxon; probabilities sum to 1
  level 4  variants row 0 == the original run (same z); an empty edit list gives an identical copy
"""
import sys, numpy as np, pandas as pd
import oralmicro_fm as ofm
from oralmicro_fm.data import Corpus

corpus = sys.argv[1]
fm = ofm.load_pretrained(device=sys.argv[2] if len(sys.argv) > 2 else "auto")
C = Corpus(corpus)
rng = np.random.default_rng(0)
rows = np.sort(rng.choice(np.where((C.runs.qc == 1) & (C.runs.split == "heldout"))[0], 6, replace=False))
amp = "off"

Z = ofm.embed_corpus(fm, C, rows, amp=amp)
meta, H = ofm.token_states(fm, C, rows, layers=(-1, 0, 11), amp=amp)
Zh = np.stack([H[-1][meta.row.to_numpy() == r].mean(0) for r in rows])
print("L1 mean(token_states) vs embed  max diff", float(np.abs(Zh - Z).max()), " layers", {k: v.shape for k, v in H.items()})
print("   truncated", meta.attrs["n_truncated"])
S = ofm.static_vectors(fm); print("   static", S.shape)

a, pr = ofm.mlm_scores(fm, C, rows[:2], max_per_run=5, amp=amp)
print(pr.to_string())
_, pa = ofm.mlm_scores(fm, C, rows[:2], amp=amp); _, pj = ofm.mlm_scores(fm, C, rows[:2], mask_frac=0.15, amp=amp)
print("   pll one-at-a-time", pa.pll_mean.round(3).tolist(), " joint 15%", pj.pll_mean.round(3).tolist(), pj.n_scored.tolist())
r0 = a.iloc[0]
m, L = ofm.fill_mask(fm, C, [r0.row], [r0.token], amp=amp)
print("L3 mlm vs fill_mask logp", r0.logp, float(L[r0.token].iloc[0]), " sum p", float(np.exp(L.iloc[0]).sum()))

top = meta[meta.row == rows[0]]
sp = top[top.kind == "species"].token.tolist()
Cv = ofm.variants(C, rows[:2], [{"drop": [sp[0]], "name": "drop_top"}, {"scale": {sp[1]: 10}, "name": "x10"},
                                   {"tech": {"region": "V4"}, "name": "V4"}, {"add": {"HMT-389": 50}}, {"drop_genus": "Streptococcus", "name": "no_strep"},
                               {"drop_kind": "genus", "name": "no_genus"}, {"thin": 0.1, "name": "thin10"}, {}])
print(Cv.runs[["run", "src_row", "variant", "label", "depth", "region"]].to_string())
z0 = ofm.embed_corpus(fm, Cv, [0], amp=amp)
print("L4 variant row0 vs original max diff", float(np.abs(z0 - Z[:1]).max()))
res = ofm.response(fm, Cv, amp=amp)
print(res.to_string())
print(res.attrs["token_shift"].groupby("variant").cos.describe().to_string())
