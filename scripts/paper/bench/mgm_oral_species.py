"""Fourth group of the MGM experiment: MGM architecture and training, input at our own taxon resolution. env mgmenv.

Tokens come straight from data/preprocess/corpus/16S_subj_v1 (810 species + 252 genus-unresolved tokens; tech tokens dropped).
MGM's input encoding is kept: relative abundance, z-score per taxon, taxa present in the run sorted by z-score
(descending), <bos> ... <eos>, truncated to 512. MGM ships mean/std for its genera only, so here mean/std are computed
on the training runs (split == train, qc == 1); taxa never seen in training are dropped.
--level genus builds the matched control (same pipeline, tokens summed per genus_id).

usage: python mgm_oral_species.py corpus <corpus dir> <out prefix> [--level species|genus]
       python mgm_oral_species.py embed  <corpus dir> <out prefix> <model dir> <emb name>
"""
import sys, json, pickle, numpy as np, pandas as pd, torch

MAXLEN = 512
mode, src, pre = sys.argv[1:4]
level = sys.argv[sys.argv.index("--level") + 1] if "--level" in sys.argv else "species"
runs = pd.read_csv(f"{src}/runs.tsv", sep="\t")
voc = pd.read_csv(f"{src}/vocab.tsv", sep="\t", keep_default_na=False)
z = np.load(f"{src}/tokens.npz")
off, tok, cnt = z["offsets"], z["tok"], z["cnt"]


def columns(level):
    """token id -> column, column names. tech / special tokens (genus_id -1) get -1."""
    taxon = voc.genus_id.values.astype(int) >= 0
    if level == "species":
        ids = voc.id.values[taxon]
        t2c = np.full(len(voc), -1); t2c[ids] = np.arange(len(ids))
        return t2c, voc.token.values[taxon].tolist()
    gid = voc.genus_id.values.astype(int)
    genera = sorted(set(gid[taxon]))
    col = {g: i for i, g in enumerate(genera)}
    gname = voc.set_index("id").token.str.split("|").str[0]
    return np.array([col.get(g, -1) for g in gid]), ["g__" + gname[g] for g in genera]


def relab(rows, t2c, n):
    X = np.zeros((len(rows), n), np.float32)
    for k, r in enumerate(rows):
        t, c = tok[off[r]:off[r + 1]], cnt[off[r]:off[r + 1]]
        m = t2c[t] >= 0
        np.add.at(X[k], t2c[t[m]], c[m])
    return X / np.maximum(X.sum(1, keepdims=True), 1)


def tokenize(X, mean, std, tid, bos, eos, pad):
    """MGM's _convert_to_token: taxa with abundance > 0, sorted by z-score, bos/eos, truncate, pad."""
    Z = (X - mean) / std
    out, trunc = np.full((len(X), MAXLEN), pad, np.int64), 0
    for k in range(len(X)):
        p = np.flatnonzero(X[k] > 0)
        s = [bos] + tid[p[np.argsort(-Z[k, p], kind="stable")]].tolist() + [eos]
        trunc += len(s) > MAXLEN
        s = s[:MAXLEN]
        out[k, :len(s)] = s
    return out, trunc


if mode == "corpus":
    from mgm.src.MicroCorpus import MicroCorpus, MicroTokenizer
    t2c, names = columns(level)
    keep = runs[(runs.split == "train") & (runs.qc == 1)]
    assert not keep.split.isin(["val", "heldout"]).any()
    X = relab(keep.row.values, t2c, len(names))
    seen = (X > 0).any(0)                                    # taxa present in training runs
    X, names, cols = X[:, seen], [n for n, s in zip(names, seen) if s], np.flatnonzero(seen)
    mean, std = X.mean(0), X.std(0)
    # MicroTokenizer.__init__ fails under transformers 4.33 (its _add_tokens returns None), so take the published
    # tokenizer object and swap in our vocabulary; the four special tokens keep the published ids 0-3.
    from mgm.CLI.CLI_utils import find_pkg_resource
    from mgm.src.utils import CustomUnpickler
    with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
        tokenizer = CustomUnpickler(f).load()
    assert tokenizer.toks[:4] == ["<pad>", "<mask>", "<bos>", "<eos>"], tokenizer.toks[:6]
    tokenizer.toks = tokenizer.toks[:4] + names
    tokenizer.vocab = {v: i for i, v in enumerate(tokenizer.toks)}
    tokenizer.ids_to_tokens = {i: v for i, v in enumerate(tokenizer.toks)}
    sp = dict(pad=tokenizer.pad_token_id, bos=tokenizer.bos_token_id, eos=tokenizer.eos_token_id)
    tid = np.array([tokenizer.vocab[n] for n in names])
    assert all(tokenizer.vocab[f"<{k}>"] == v for k, v in sp.items()), sp
    assert len(set(sp.values())) == 3 and tid.min() > max(sp.values()) and len(set(tid)) == len(names), (sp, tid[:5])
    print("len(tokenizer)", len(tokenizer), "added", dict(tokenizer.added_tokens_encoder), flush=True)
    T, trunc = tokenize(X, mean, std, tid, sp["bos"], sp["eos"], sp["pad"])
    nz = (T != sp["pad"]).sum(1)
    c = MicroCorpus.__new__(MicroCorpus)                     # same class `mgm pretrain` unpickles; __init__ not needed
    c.tokenizer, c.max_len = tokenizer, MAXLEN
    c.tokens = torch.from_numpy(T[:, :nz.max()].copy())      # drop all-padding columns
    c.data = pd.DataFrame(index=keep.run.values)
    pickle.dump(c, open(f"{pre}.pkl", "wb"))
    np.savez(f"{pre}.stats.npz", cols=cols, mean=mean, std=std, tid=tid, level=level, **{k: v for k, v in sp.items()})
    info = dict(src=src, level=level, n_runs=int(len(keep)), n_studies=int(keep.study.nunique()), taxa=len(names),
                vocab_size=int(tokenizer.vocab_size), special=sp, median_taxa_per_run=float(np.median(nz - 2)),
                max_len=int(nz.max()), runs_truncated=int(trunc))
    json.dump(info, open(f"{pre}.json", "w"), indent=1)
    print(json.dumps(info, indent=1))

elif mode == "embed":
    from transformers import GPT2LMHeadModel
    from benchlib import load_runs, save_emb
    model_dir, name = sys.argv[4:6]
    S = np.load(f"{pre}.stats.npz")
    t2c, names = columns(str(S["level"]))
    bench = load_runs()
    m = runs.set_index("run").reindex(bench)
    assert m.row.notna().all() and (m.split == "heldout").all()   # bench runs never entered MGM pretraining
    X = relab(m.row.values.astype(int), t2c, len(names))
    lost = 1 - X[:, S["cols"]].sum(1)
    X = X[:, S["cols"]]
    X = X / np.maximum(X.sum(1, keepdims=True), 1e-12)
    pad = int(S["pad"])
    T, trunc = tokenize(X, S["mean"], S["std"], S["tid"], int(S["bos"]), int(S["eos"]), pad)
    T = torch.from_numpy(T[:, :(T != pad).sum(1).max()].copy())
    print(f"bench runs {len(bench)}, reads on taxa unseen in training: mean {lost.mean():.4f}, truncated {trunc}", flush=True)
    model = GPT2LMHeadModel.from_pretrained(model_dir).cuda().eval()
    d = model.config.n_embd
    Em, El = np.zeros((len(bench), d), np.float32), np.zeros((len(bench), d), np.float32)
    with torch.no_grad():
        for s in range(0, len(bench), 64):
            ids = T[s:s + 64].cuda(); am = (ids != pad).long()
            h = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[-1]
            w = am.unsqueeze(-1).float()
            Em[s:s + 64] = ((h * w).sum(1) / w.sum(1)).cpu().numpy()
            El[s:s + 64] = h[torch.arange(len(ids)), am.sum(1) - 1].cpu().numpy()
    save_emb(f"mgm3_{name}_mean", Em); save_emb(f"mgm3_{name}_last", El)
