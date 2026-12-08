"""Model outputs at four levels, for frozen-model analysis (no training).

  1  token_states    one context vector per taxon in a sample  (+ static_vectors: the context-free control)
  2  embed_corpus    one fixed vector per sample                (pretrained.py; pool = mean / cls / last)
  3  mlm_scores      conditional prediction p(species | rest of the sample); per-sample pseudo-log-likelihood
     fill_mask       full species distribution at chosen masked positions
  4  variants        edited copies of samples (drop / add / scale / thin taxa, change tech tokens)
     response        how levels 1-3 move between each original and its edited copies

Every function takes a Corpus (from tokenize() or a corpus directory) and corpus rows, and encodes runs
exactly as embed_corpus does. Species probabilities are normalised over the species tokens only (the model
was trained to predict masked species; genus-level tokens are never masked).
"""
import numpy as np, pandas as pd, torch

from .data import Corpus
from .model import collate
from .pretrained import encoder as _make_encoder


def encoder(fm, C):
    """Encoder for corpus C, built once per (model, corpus); building scans the whole corpus (document frequency)."""
    cache = fm.__dict__.setdefault("_enc_cache", {})
    if id(C) not in cache:
        cache.clear()
        cache[id(C)] = (C, _make_encoder(fm, C))
    return cache[id(C)][1]


def _batches(fm, items, batch, amp, layers=()):
    """Yield (batch dict, final hidden, {layer: block output}) for a list of encoded items."""
    dev = fm.device
    use_amp = amp == "auto" and dev.type == "cuda"
    for s in range(0, len(items), batch):
        b = {k: v.to(dev) for k, v in collate(items[s:s + batch]).items()}
        cap = {}
        hk = [fm.model.blocks[l].register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, o)) for l in layers]
        try:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                h = fm.model(b)
        finally:
            for x in hk:
                x.remove()
        yield s, b, h, cap


def _rows(C, rows):
    return np.arange(len(C.runs)) if rows is None else np.asarray(rows, dtype=np.int64)


def _counts(C, row):
    """Read count of each token id in a run (duplicates summed, as the encoder does)."""
    t, c = C.run_tokens(row)
    d = {}
    for a, b in zip(t.tolist(), c.tolist()):
        d[a] = d.get(a, 0) + b
    return d


def _tok_ids(C, toks):
    """Token strings (HMT-389, 'Abiotrophia|unresolved') or ids -> ids."""
    out = []
    for t in toks:
        if isinstance(t, (int, np.integer)):
            out.append(int(t))
        elif t in C.id:
            out.append(C.id[t])
        else:
            raise KeyError(f"token not in vocabulary: {t}")
    return out


# ---- level 1 -------------------------------------------------------------------------------------------

def static_vectors(fm):
    """Context-free input vector of every taxon token: token embedding + its genus embedding (the same sum the
    model adds before the first block, without rank / tech context). Rows = vocab taxa."""
    m, V = fm.model, fm.vocab
    ids = torch.as_tensor(np.where(V.kind.isin(["species", "genus"]))[0], device=fm.device)
    with torch.no_grad():
        x = m.tok(ids)
        if m.gen is not None:
            g = m.genus_of[ids]
            x = x + m.gen(g) * (g > 0).unsqueeze(-1)
    return pd.DataFrame(x.float().cpu().numpy(), index=pd.Index(V.token.to_numpy()[ids.cpu().numpy()], name="token"))


@torch.no_grad()
def token_states(fm, C, rows=None, layers=(-1,), batch=64, amp="auto", dtype=None):
    """Context vector of every taxon the model sees in each run.

    layers: -1 = final output (after the last LayerNorm, the vectors that mean pooling averages);
            0..L-1 = output of that block (before the final LayerNorm).
    Returns (meta, H): meta has one row per (run, taxon) with run, row, token, name, kind, rank (1 = most
    abundant among taxa the model sees), count, rel (count / depth); H = {layer: float32 [n, d]}.
    Taxa beyond max_len are cut, as in embed; meta.attrs['n_truncated'] counts them per run.
    dtype: storage type of H (np.float16 halves memory).
    """
    enc = encoder(fm, C)
    rows = _rows(C, rows)
    items = [enc.encode(int(r)) for r in rows]
    n_tok = np.array([int(x["is_tax"].sum()) for x in items])
    L = len(fm.model.blocks)
    lay = [l if l >= 0 else -1 for l in layers]
    H = {l: np.zeros((n_tok.sum(), fm.dim), dtype or np.float32) for l in lay}
    off = np.concatenate([[0], np.cumsum(n_tok)])
    for s, b, h, cap in _batches(fm, items, batch, amp, [l for l in lay if l >= 0 and l < L]):
        t = b["is_tax"]                          # boolean index keeps (run, position) order = meta order
        a, e = off[s], off[min(s + batch, len(items))]
        for l in lay:
            H[l][a:e] = (h if l == -1 else cap[l])[t].float().cpu().numpy()
    V = C.vocab
    ids = np.concatenate([x["id"][x["is_tax"]] for x in items]) if items else np.zeros(0, np.int64)
    rowk = np.repeat(rows, n_tok)
    # read count of each shown token: look it up in the run's (token, count) list
    cnt = np.zeros(len(ids), np.int64)
    for k, r in enumerate(rows):
        d = _counts(C, int(r))
        cnt[off[k]:off[k + 1]] = [d[int(i)] for i in ids[off[k]:off[k + 1]]]
    depth = C.runs.depth.to_numpy()[rowk]
    meta = pd.DataFrame({"run": C.runs.run.to_numpy()[rowk], "row": rowk, "token": V.token.to_numpy()[ids],
                         "name": V.name.to_numpy()[ids], "kind": V.kind.to_numpy()[ids],
                         "rank": np.concatenate([np.arange(1, n + 1) for n in n_tok]) if len(rows) else [],
                         "count": cnt, "rel": cnt / np.maximum(depth, 1)})
    n_all = np.array([len(np.unique(C.run_tokens(int(r))[0])) for r in rows])
    meta.attrs["n_truncated"] = dict(zip(C.runs.run.iloc[rows], (n_all - n_tok).tolist()))
    return meta, H


# ---- level 3 -------------------------------------------------------------------------------------------

def _species_cols(C):
    sp = np.where(C.is_species)[0]
    col = -np.ones(C.V, np.int64); col[sp] = np.arange(len(sp))
    return sp, col


@torch.no_grad()
def _masked_logp(fm, items, groups, batch, amp):
    """items: encoded runs; groups: list of (item index, positions to mask jointly).
    Yields (group index, positions, log p over species [len(pos), S]) per group."""
    enc_mask = fm.vocab.id[fm.vocab.token == "[MASK]"].iloc[0]
    sp = torch.as_tensor(np.where(fm.vocab.kind.to_numpy() == "species")[0], device=fm.device)
    xs = []
    for i, pos in groups:
        x = items[i]
        y = dict(x, id=x["id"].copy()); y["id"][pos] = enc_mask
        xs.append(y)
    for s, b, h, _ in _batches(fm, xs, batch, amp):
        for j in range(len(b["id"])):
            g = s + j
            pos = groups[g][1]
            lg = fm.model.tok_head(h[j, torch.as_tensor(pos, device=fm.device)]).float()[:, sp]
            yield g, pos, lg.log_softmax(-1).cpu().numpy()


@torch.no_grad()
def _masked_stats(fm, items, groups, batch, amp):
    """Same masking as _masked_logp, but only per-slot statistics, computed on the device:
    (group index, position, true token, logp of the true species, its rank, entropy, top species column)."""
    enc_mask = int(fm.vocab.id[fm.vocab.token == "[MASK]"].iloc[0])
    kind = fm.vocab.kind.to_numpy()
    sp = torch.as_tensor(np.where(kind == "species")[0], device=fm.device)
    col = torch.full((len(kind),), -1, dtype=torch.long, device=fm.device); col[sp] = torch.arange(len(sp), device=fm.device)
    xs = []
    for i, pos in groups:
        x = items[i]
        y = dict(x, id=x["id"].copy()); y["id"][pos] = enc_mask
        xs.append(y)
    out = []
    for s, b, h, _ in _batches(fm, xs, batch, amp):
        gi = np.concatenate([np.full(len(groups[s + j][1]), s + j) for j in range(len(b["id"]))])
        pi = np.concatenate([groups[s + j][1] for j in range(len(b["id"]))])
        bj = torch.as_tensor(gi - s, device=fm.device); pj = torch.as_tensor(pi, device=fm.device)
        true = torch.as_tensor(np.array([items[groups[g][0]]["id"][p] for g, p in zip(gi, pi)]), device=fm.device)
        lp = fm.model.tok_head(h[bj, pj]).float()[:, sp].log_softmax(-1)
        lt = lp.gather(1, col[true][:, None])[:, 0]
        out.append((gi, pi, true.cpu().numpy(), lt.cpu().numpy(), ((lp > lt[:, None]).sum(1) + 1).cpu().numpy(),
                    (-(lp.exp() * lp).sum(1)).cpu().numpy(), lp.argmax(1).cpu().numpy()))
    if not out:
        return [np.zeros(0, t) for t in (np.int64, np.int64, np.int64, np.float32, np.int64, np.float32, np.int64)]
    return [np.concatenate(c) for c in zip(*out)]


def mlm_scores(fm, C, rows=None, max_per_run=None, mask_frac=None, seed=0, batch=128, amp="auto"):
    """Mask each species of a run on its own (all others visible) and score the true species.

    max_per_run: score only a random subset of that many species per run (None = all; cost = one forward pass
    per scored species).
    mask_frac: instead of one species at a time, split the run's species at random into groups of about
    mask_frac * n_species (by a hash of the token id, so edited copies of a run use the same groups) and mask
    each group jointly (every species is still scored once). 0.15 = the
    training mask rate; cost drops to ~1 / mask_frac passes per run. Joint masking scores are a bit lower
    than one-at-a-time ones (fewer visible partners), so compare runs only within one setting.
    Returns (per_taxon, per_run):
      per_taxon: run, row, token, name, rank, logp (log p of the true species over all species tokens),
                 rank_pred (1 = model's top guess), entropy (nats) of the predicted distribution,
                 top_pred (the model's top guess)
      per_run:   run, row, n_species, n_scored, pll_mean (mean logp; the sample's pseudo-log-likelihood per
                 taxon), pll_sum, top1, top10 (share of scored species recovered in the top 1 / 10)
    Low pll_mean = a community the model finds atypical given what it learned.
    """
    enc = encoder(fm, C)
    rows = _rows(C, rows)
    _, col = _species_cols(C)
    rng = np.random.default_rng(seed)
    items, groups = [], []
    for k, r in enumerate(rows):
        x = enc.encode(int(r))
        items.append(x)
        p = np.where(x["is_tax"] & C.is_species[x["id"]])[0]
        if max_per_run is not None and len(p) > max_per_run:
            p = np.sort(rng.choice(p, max_per_run, replace=False))
        if mask_frac is None or len(p) == 0:
            groups += [(k, np.array([q])) for q in p]
        else:
            ng = max(1, int(round(1 / mask_frac))) if len(p) * mask_frac >= 1 else len(p)
            # group by a hash of the token id, so a species lands in the same group in every edited copy
            lab = (x["id"][p].astype(np.uint64) * np.uint64(2654435761) % np.uint64(2 ** 32) % np.uint64(ng)).astype(np.int64)
            groups += [(k, np.sort(p[lab == j])) for j in range(ng) if (lab == j).any()]
    V = C.vocab
    gi, pi, tok, lt, rk, ent, top = _masked_stats(fm, items, groups, batch, amp)
    k = np.array([groups[g][0] for g in gi], np.int64) if len(gi) else np.zeros(0, np.int64)
    rank = np.array([items[a]["pos"][p] for a, p in zip(k, pi)], np.int64) if len(k) else np.zeros(0, np.int64)
    a = pd.DataFrame({"k": k, "tok": tok, "rank": rank, "logp": lt, "rank_pred": rk, "entropy": ent,
                      "top_pred": V.token.to_numpy()[np.where(C.is_species)[0][top]]})
    a = a.sort_values(["k", "rank"], kind="stable").reset_index(drop=True)
    a.insert(0, "run", C.runs.run.to_numpy()[rows[a.k]])
    a.insert(1, "row", rows[a.k])
    a.insert(2, "token", V.token.to_numpy()[a.tok]); a.insert(3, "name", V.name.to_numpy()[a.tok])
    n_sp = pd.Series([int((x["is_tax"] & C.is_species[x["id"]]).sum()) for x in items], index=range(len(rows)))
    s = a.groupby("k").agg(n_scored=("logp", "size"), pll_mean=("logp", "mean"), pll_sum=("logp", "sum"),
                           top1=("rank_pred", lambda v: (v <= 1).mean()), top10=("rank_pred", lambda v: (v <= 10).mean()))
    per_run = pd.DataFrame({"run": C.runs.run.to_numpy()[rows], "row": rows, "n_species": n_sp.to_numpy()})
    per_run = per_run.join(s, how="left")
    per_run["n_scored"] = per_run.n_scored.fillna(0).astype(int)
    return a.drop(columns=["k", "tok"]), per_run


def fill_mask(fm, C, rows, mask, batch=64, amp="auto"):
    """Mask several taxa of each run at once and return the model's species distribution at each masked slot.

    mask: list of tokens (same for every run) or {run: [tokens]}; tokens absent from a run (or cut by
    max_len) are skipped. Returns (meta, logP): meta = run, row, token (the hidden one), rank; logP =
    DataFrame [n_slots, n_species] of log probabilities, columns = species tokens.
    Use it for completion (several taxa hidden) and for 'missing taxa' (high p for species absent from the run).
    """
    enc = encoder(fm, C)
    rows = _rows(C, rows)
    sp, _ = _species_cols(C)
    items, groups = [], []
    for k, r in enumerate(rows):
        x = enc.encode(int(r)); items.append(x)
        want = mask.get(C.runs.run.iloc[r], []) if isinstance(mask, dict) else mask
        ids = set(_tok_ids(C, want))
        p = np.array([i for i in np.where(x["is_tax"])[0] if int(x["id"][i]) in ids and C.is_species[x["id"][i]]],
                     np.int64)
        if len(p):
            groups.append((k, p))
    meta, L = [], []
    for g, pos, lp in _masked_logp(fm, items, groups, batch, amp):
        k = groups[g][0]; x = items[k]
        for q, l in zip(pos, lp):
            meta.append((C.runs.run.iloc[rows[k]], int(rows[k]), C.vocab.token.iloc[int(x["id"][q])], int(x["pos"][q])))
            L.append(l)
    meta = pd.DataFrame(meta, columns=["run", "row", "token", "rank"])
    logP = pd.DataFrame(np.array(L).reshape(len(L), len(sp)), columns=C.vocab.token.to_numpy()[sp])
    return meta, logP




# ---- level 4 -------------------------------------------------------------------------------------------

def _apply(C, base, e, rng):
    d = dict(base)
    for t in _tok_ids(C, e.get("drop", [])):
        d.pop(t, None)
    if e.get("drop_kind"):                       # "genus": remove every genus-level (unresolved) token
        d = {t: c for t, c in d.items() if C.kind[t] != e["drop_kind"]}
    if e.get("drop_genus"):                      # genus names: remove its species and its unresolved token
        g = {C.id[f"{n}|unresolved"] for n in np.atleast_1d(e["drop_genus"])}
        d = {t: c for t, c in d.items() if C.to_genus[t] not in g}
    if e.get("drop_top"):                        # remove the n most abundant species
        sp = sorted((t for t in d if C.is_species[t]), key=lambda t: (-d[t], t))[:int(e["drop_top"])]
        for t in sp:
            d.pop(t)
    for t, v in zip(_tok_ids(C, list(e.get("add", {}))), e.get("add", {}).values()):
        d[t] = d.get(t, 0) + int(v)
    for t, v in zip(_tok_ids(C, list(e.get("add_rel", {}))), e.get("add_rel", {}).values()):
        tot = sum(c for u, c in d.items() if u != t)     # added taxon ends at share v of the edited run
        d[t] = max(1, int(round(v * tot / (1 - v))))
    for t, v in zip(_tok_ids(C, list(e.get("set", {}))), e.get("set", {}).values()):
        d[t] = int(v)
    for t, f in zip(_tok_ids(C, list(e.get("scale", {}))), e.get("scale", {}).values()):
        if t in d:
            d[t] = 0 if f == 0 else max(1, int(round(d[t] * f)))
    if "thin" in e:                              # keep a share of reads at random (binomial), like lower depth
        d = {t: int(rng.binomial(c, e["thin"])) for t, c in d.items()}
    return {t: c for t, c in d.items() if c > 0}


def variants(C, rows, edits, keep_depth=False, seed=0):
    """Edited copies of runs, as one new Corpus: for each source run, its unedited copy then one copy per edit.

    rows: one corpus row or a list. edits: list of dicts (applied to every source run), each with any of
      drop:  [tokens]             remove these taxa           drop_kind: "genus" removes all unresolved tokens
      drop_genus: name or [names] remove a whole genus        drop_top: n removes the n most abundant species
      add:   {token: count}       add taxa (or add reads)     set:   {token: count} (0 = drop)
      add_rel: {token: share}     add a taxon (or reset it) so it makes up this share of the edited run
      scale: {token: factor}      multiply read counts (rounded, min 1 unless factor == 0)
      thin:  share                keep this share of reads at random (binomial)
      tech:  {region|platform|mode: value}   change technical tokens (unknown values -> rare bucket)
      name:  label (default 'v1', 'v2', ...)
    Tokens absent from a run are ignored. Depth = total reads after the edit (as tokenize), unless keep_depth.
    Returns Corpus whose runs table has src_row, src_run, variant (0 = original) and label.
    """
    rows = np.atleast_1d(np.asarray(rows, dtype=np.int64))
    rng = np.random.default_rng(seed)
    labels = ["orig"] + [e.get("name", f"v{k + 1}") for k, e in enumerate(edits)]
    runs, toks, cnts = [], [], []
    for r in rows:
        base = _counts(C, int(r))
        R0 = C.runs.iloc[int(r)]
        for k, e in enumerate([{}] + list(edits)):
            d = _apply(C, base, e, rng)
            o = sorted(d, key=lambda t: -d[t])
            toks.append(np.array(o, np.int32)); cnts.append(np.array([d[t] for t in o], np.int32))
            x = {"run": f"{R0.run}#{labels[k]}", "row": len(runs), "src_row": int(r), "src_run": R0.run,
                 "variant": k, "label": labels[k],
                 "depth": int(R0.depth) if keep_depth else int(sum(d.values())),
                 "region": R0.region, "platform": R0.platform, "mode": R0["mode"]}
            for col, prefix, fb in (("region", "[REG:", "other"), ("platform", "[PLT:", "OTHER"),
                                    ("mode", "[MODE:", "unknown")):
                if col in e.get("tech", {}):
                    v = e["tech"][col]
                    x[col] = v if f"{prefix}{v}]" in C.id else fb
            if "modality" in C.runs.columns:
                x["modality"] = R0.modality
            runs.append(x)
    offsets = np.concatenate([[0], np.cumsum([len(t) for t in toks])]).astype(np.int64)
    rv = pd.DataFrame([(reg, C.vocab.token.iloc[i]) for reg, m in C.resolvable.items() for i in np.where(m)[0]],
                      columns=["region", "token"])
    return Corpus.from_arrays(C.vocab, pd.DataFrame(runs), offsets, np.concatenate(toks), np.concatenate(cnts), rv)


def response(fm, Cv, score=True, mask_frac=0.15, batch=64, amp="auto"):
    """Compare every edited copy in a variants() corpus with the unedited copy of the same source run.

    One row per (source run, edit):
      z_cos, z_l2        sample vector (mean pool) vs the original
      h_cos_shared       mean cosine of the final context vectors of taxa present in both copies
      n_shared, n_tax    taxa in both / taxa in the edited copy
      pll_mean, d_pll    pseudo-log-likelihood of the copy and its change (score=False skips it;
                         mask_frac as in mlm_scores, None = one species at a time)
    .attrs: 'Z' = all mean-pool vectors (rows of Cv), 'token_shift' = per (copy, taxon) cosine vs the original.
    """
    from .pretrained import embed_corpus
    R = Cv.runs
    Z = embed_corpus(fm, Cv, batch=batch, amp=amp)
    meta, H = token_states(fm, Cv, batch=batch, amp=amp)
    H = H[-1]
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    pos = {}
    for i, (r, t) in enumerate(zip(meta.row.to_numpy(), meta.token.to_numpy())):
        pos[(r, t)] = i
    orig = dict(zip(R.src_row[R.variant == 0], R.row[R.variant == 0]))
    by_row = meta.groupby("row").indices
    out, shift = [], []
    for _, x in R[R.variant > 0].iterrows():
        o = orig[x.src_row]
        idx = by_row.get(x.row, [])
        cs = [(meta.token.iat[i], float(Hn[i] @ Hn[pos[(o, meta.token.iat[i])]])) for i in idx
              if (o, meta.token.iat[i]) in pos]
        shift += [(x.src_run, x.label, t, c) for t, c in cs]
        z0, z1 = Z[o], Z[x.row]
        out.append({"src_run": x.src_run, "src_row": x.src_row, "variant": x.label, "row": x.row,
                    "z_cos": float(z0 @ z1 / max(np.linalg.norm(z0) * np.linalg.norm(z1), 1e-12)),
                    "z_l2": float(np.linalg.norm(z1 - z0)),
                    "h_cos_shared": float(np.mean([c for _, c in cs])) if cs else np.nan,
                    "n_shared": len(cs), "n_tax": len(idx)})
    res = pd.DataFrame(out)
    if score:
        _, pr = mlm_scores(fm, Cv, mask_frac=mask_frac, batch=batch, amp=amp)
        pll = pr.set_index("row").pll_mean
        res["pll_mean"] = res.row.map(pll).to_numpy()
        res["d_pll"] = res.pll_mean - res.src_row.map(dict(zip(R.src_row[R.variant == 0],
                                                               pll.loc[R.row[R.variant == 0]].to_numpy())))
    res.attrs["Z"] = Z
    res.attrs["token_shift"] = pd.DataFrame(shift, columns=["src_run", "variant", "token", "cos"])
    return res
