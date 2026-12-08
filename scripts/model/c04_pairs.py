"""Find positive pairs among corpus train runs for contrastive pretraining (env fm-waypoint, GPU).
Kinds: rep  = same sample, several runs (technical replicates)
       subj = same subject, same body site, different samples
       dup  = cross-study re-uploads (Hellinger cosine > COS, depth ratio <= 1.05)
Writes <corpus>/pairs.tsv (row_a, row_b, kind)."""
import sys, numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Corpus
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
COS, DEPTH_RATIO = 0.99, 1.05

C = Corpus(ROOT / "data/preprocess/corpus/16S_v1"); R = C.runs
tr = R[(R.split == "train") & (R.qc == 1)]
md = ROOT / "data/preprocess/metadata"
rm = pd.read_csv(md / "run_metadata.tsv", sep="\t", usecols=["run_accession", "sample_accession"], dtype=str)
sm = pd.read_csv(md / "sample_metadata.tsv", sep="\t", usecols=["sample_accession", "subject_id", "body_site"],
                 dtype=str, keep_default_na=False)
t = tr.merge(rm, left_on="run", right_on="run_accession", how="left").merge(sm, on="sample_accession", how="left")
out = []

def chain(df, key, kind):
    """Within each key group, pair consecutive rows (a ring for groups > 2) so each run has <= 2 partners."""
    n = 0
    for _, g in df.groupby(key):
        r = g.row.to_numpy()
        if len(r) < 2: continue
        r = np.random.default_rng(0).permutation(r)
        for i in range(len(r) if len(r) > 2 else 1):
            out.append((r[i], r[(i + 1) % len(r)], kind)); n += 1
    return n

print("rep pairs", chain(t[t.sample_accession.notna()], "sample_accession", "rep"))
s = t[(t.subject_id.fillna("") != "") & (t.body_site.fillna("") != "")].drop_duplicates("sample_accession")
s = s.assign(k=s.study + "|" + s.subject_id + "|" + s.body_site)
print("subj pairs", chain(s, "k", "subj"), "from", s.k.nunique(), "subject-site groups")

# near-duplicates on genus Hellinger profiles, GPU cosine in chunks
rows = tr.row.to_numpy(); G = C.to_genus
X = np.zeros((len(rows), C.V), np.float32)
for i, r in enumerate(rows):
    tk, ct = C.run_tokens(r); g = G[tk]; m = g > 0
    np.add.at(X[i], g[m], ct[m])
X = np.sqrt(X / np.maximum(X.sum(1, keepdims=True), 1)); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
Xt = torch.from_numpy(X).cuda().half(); st = tr.study.to_numpy(); dp = tr.depth.to_numpy().astype(float)
n = 0
for a in range(0, len(rows), 4096):
    S = Xt[a:a + 4096] @ Xt.T
    v, j = S.float().topk(6, dim=1); v, j = v.cpu().numpy(), j.cpu().numpy()
    for ii in range(len(v)):
        i = a + ii
        for vv, jj in zip(v[ii], j[ii]):
            if jj <= i or vv < COS or st[jj] == st[i]: continue
            if max(dp[i], dp[jj]) / max(min(dp[i], dp[jj]), 1) > DEPTH_RATIO: continue
            out.append((rows[i], rows[jj], "dup")); n += 1
print("dup pairs", n)
P = pd.DataFrame(out, columns=["row_a", "row_b", "kind"]).drop_duplicates(["row_a", "row_b"])
P.to_csv(C.dir / "pairs.tsv", sep="\t", index=False)
u = np.unique(P[["row_a", "row_b"]].to_numpy())
print(P.kind.value_counts().to_dict(), f"runs with a partner {len(u):,} / {len(rows):,}", "studies", tr[tr.row.isin(u)].study.nunique())
