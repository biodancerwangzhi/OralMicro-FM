"""Waypoint 6m/45m/170m embeddings. env fm-waypoint.
Each genus -> one vocab token: g__ if in vocab, else first f/o/c/p (legacy phylum names) in vocab.
Usage: embed_waypoint.py [variants...]; outputs emb/wp{size}_{variant}_{last,mean}.npy
"""
import sys, os, numpy as np, pandas as pd, torch
from transformers import AutoModel
from waypoint_bio.tokenizer import load_tokenizer
from waypoint_bio.dataset import _sort_by_zscore, try_load_token_std_means
from waypoint_bio.models import _pool
from benchlib import load_runs, load_names, load_counts, save_emb, FEAT, RES, MODELS, PHYLUM_OLD, GENUS_OLD

os.environ["HF_HUB_OFFLINE"] = "1"
runs = load_runs()
gn = load_names("genus")
lin = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False)
SIZES = ["6m", "45m", "170m"]
variants = sys.argv[1:] or ["base", "r1k", "pres"]
cov = []
for size in SIZES:
    mdir = f"{MODELS}/Waypoint_hf/Waypoint-{size}"
    tk = load_tokenizer(mdir)
    vocab = tk.get_vocab()
    std = try_load_token_std_means(mdir)
    model = AutoModel.from_pretrained(mdir, trust_remote_code=True).cuda().eval()
    def mapping(syn):
        # genus -> token, and how it was matched; syn maps renamed genera to their pre-2020 name first
        gtok, how = [], []
        for r in lin.itertuples():
            t, h = None, "unknown"
            if r.genus != "Unassigned":
                cands = []
                if str(r.placeholder) != "True":
                    g = GENUS_OLD.get(r.genus, r.genus) if syn else r.genus
                    cands.append(("genus", "g__" + g.replace(" ", "_")))
                cands += [("family", "f__" + r.f.replace(" ", "_")), ("order", "o__" + r.o.replace(" ", "_")),
                          ("class", "c__" + r.c.replace(" ", "_")),
                          ("phylum", "p__" + PHYLUM_OLD.get(r.p, r.p))]
                for lvl, c in cands:
                    if c in vocab and len(c) > 3:
                        t, h = c, lvl; break
            gtok.append(t); how.append(h)
        how = np.array(how)
        utoks = sorted({t for t in gtok if t})
        tid = np.array([vocab[t] for t in utoks])
        # vectorised equivalent of waypoint _sort_by_zscore (z=0 when token has no stats; stable ties)
        mu = np.array([std.loc[t, "mean"] if t in std.index else np.nan for t in utoks])
        sd = np.array([std.loc[t, "std"] if t in std.index else np.nan for t in utoks])
        M = np.zeros((len(gn), len(utoks)))
        for i, t in enumerate(gtok):
            if t: M[i, utoks.index(t)] = 1
        return how, tid, mu, sd, M
    how, tid, mu, sd, M = mapping(False)
    if size == SIZES[0]:
        print("genus match level:", pd.Series(how).value_counts().to_dict())
    for variant in variants:
        how, tid, mu, sd, M = mapping(variant == "syn")
        X = load_counts("genus", "base" if variant == "syn" else variant)
        tot = X.sum(1, keepdims=True)
        rec = dict(size=size, variant=variant)
        for lvl in ("genus", "family", "order", "class", "phylum", "unknown"):
            rec[f"frac_reads_{lvl}"] = float((X[:, how == lvl].sum(1) / tot[:, 0]).mean())
        A = (X @ M) / tot
        seqs, ntok = [], []
        for i in range(len(runs)):
            nz = np.nonzero(A[i])[0]
            z = np.nan_to_num((A[i, nz] - mu[nz]) / sd[nz], nan=0.0)
            ids = [int(x) for x in tid[nz][np.argsort(-z, kind="stable")]]
            if i == 0:
                assert ids == _sort_by_zscore(list(tid[nz]), list(A[i, nz]), std, tk)
            seq = [tk.bos_token_id] + ids[:510] + [tk.eos_token_id]
            seqs.append(seq); ntok.append(len(ids))
        rec["mean_tokens"] = float(np.mean(ntok)); rec["frac_truncated"] = float(np.mean(np.array(ntok) > 510))
        cov.append(rec); print(rec, flush=True)
        El = np.zeros((len(runs), model.config.hidden_size), np.float32); Em = El.copy()
        with torch.no_grad():
            for s in range(0, len(runs), 128):
                b = seqs[s:s + 128]; L = max(map(len, b))
                ids = torch.tensor([q + [tk.pad_token_id] * (L - len(q)) for q in b]).cuda()
                am = torch.tensor([[1] * len(q) + [0] * (L - len(q)) for q in b]).cuda()
                h = model(input_ids=ids, attention_mask=am).last_hidden_state
                El[s:s + len(b)] = _pool(h, am, "last_token").float().cpu().numpy()
                Em[s:s + len(b)] = _pool(h, am, "mean").float().cpu().numpy()
        save_emb(f"wp{size}_{variant}_last", El); save_emb(f"wp{size}_{variant}_mean", Em)
    del model; torch.cuda.empty_cache()
cov = pd.DataFrame(cov)
if os.path.exists(f"{RES}/coverage_waypoint.tsv"):
    old = pd.read_csv(f"{RES}/coverage_waypoint.tsv", sep="\t")
    cov = pd.concat([old[~(old["size"] + old.variant).isin(cov["size"] + cov.variant)], cov])
cov.to_csv(f"{RES}/coverage_waypoint.tsv", sep="\t", index=False)
