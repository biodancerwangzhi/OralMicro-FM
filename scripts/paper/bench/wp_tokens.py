"""Genus table -> Waypoint token sequences. Same mapping as embed_waypoint.py (kept in sync by hand)."""
import numpy as np, pandas as pd
from benchlib import FEAT, PHYLUM_OLD


def genus_tokens(vocab):
    lin = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False)
    gtok, how = [], []
    for r in lin.itertuples():
        t, h = None, "unknown"
        if r.genus != "Unassigned":
            cands = []
            if str(r.placeholder) != "True":
                cands.append(("genus", "g__" + r.genus.replace(" ", "_")))
            cands += [("family", "f__" + r.f.replace(" ", "_")), ("order", "o__" + r.o.replace(" ", "_")),
                      ("class", "c__" + r.c.replace(" ", "_")), ("phylum", "p__" + PHYLUM_OLD.get(r.p, r.p))]
            for lvl, c in cands:
                if c in vocab and len(c) > 3:
                    t, h = c, lvl; break
        gtok.append(t); how.append(h)
    return gtok, np.array(how)


def build_sequences(tk, std, X, max_len=512):
    vocab = tk.get_vocab()
    gtok, _ = genus_tokens(vocab)
    utoks = sorted({t for t in gtok if t})
    tid = np.array([vocab[t] for t in utoks])
    mu = np.array([std.loc[t, "mean"] if t in std.index else np.nan for t in utoks])
    sd = np.array([std.loc[t, "std"] if t in std.index else np.nan for t in utoks])
    M = np.zeros((X.shape[1], len(utoks)))
    for i, t in enumerate(gtok):
        if t: M[i, utoks.index(t)] = 1
    A = (X @ M) / X.sum(1, keepdims=True)
    seqs = []
    for i in range(len(A)):
        nz = np.nonzero(A[i])[0]
        z = np.nan_to_num((A[i, nz] - mu[nz]) / sd[nz], nan=0.0)
        ids = [int(x) for x in tid[nz][np.argsort(-z, kind="stable")]]
        seqs.append([tk.bos_token_id] + ids[:max_len - 2] + [tk.eos_token_id])
    return seqs
