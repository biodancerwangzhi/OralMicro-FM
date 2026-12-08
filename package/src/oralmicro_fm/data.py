"""Corpus loading and per-run encoding (numpy only).
Copied from scripts/model/data.py (md5 39c666e8...); only change: Corpus.from_arrays for in-memory samples.

One run becomes:  [CLS] [16S] [REG:x] [PLT:x] [MODE:x] [DEPTH:x]  taxon_1 ... taxon_n
                  ([WGS] instead of [16S] for runs.tsv modality == WGS; corpora without that column are all 16S)
Per position: id (token), bin (abundance bin, 0 = none), pos (rank, 0 = none), is_tax.

Encoding options (all chosen at load time, the corpus is built once):
  tax   hybrid  : species token if resolved, else "Genus|unresolved"   (default)
        genus   : every species folded into its genus token
        species : only resolved species; unresolved reads are dropped
  enc   rank_bin: taxa sorted by count, rank embedding + abundance bin   (default)
        rank    : rank only        bin : bin only, order shuffled        presence : token only, shuffled
  bins  log     : bins on log10(count / depth), from 1e-5 to 1           (default)
        quantile: bins on the rank percentile inside the sample
  order count   : rank = count order                                      (default)
        zscore  : rank = how far above its usual level each taxon is (Waypoint): z of log10(count / depth)
                  against that token's mean / sd over all runs where it is present. The max_len kept taxa
                  are still the most abundant ones; only their order changes.
  Taxa with count == 1 always get bin 1 and are shuffled at the tail during training.
  film          : (rank or presence) also give each taxon its continuous abundance abd = log10(count / depth) + 5,
                  clipped to [0, 5] (count == 1 -> 0). The model turns it into a FiLM scale / shift of the token
                  embedding (MGM2 style); masked taxa get abd = -1 (hidden) and abd_y = the value to regress.
  imp_r         : (presence only, Susagi style) reserve room for ~imp_r * n imposter taxa; add_imposters() adds
                  them and labels residents 1 / imposters 0. Imposters have is_tax False, so pooling ignores them.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

TECH_PREFIX = ("[REG:", "[PLT:", "[MODE:", "[DEPTH:")
DEPTH_EDGES = [1000, 3000, 10000, 30000, 100000]
DEPTH_NAMES = ["<1k", "1k-3k", "3k-10k", "10k-30k", "30k-100k", ">=100k"]


class Corpus:
    def __init__(self, d):
        d = Path(d)
        z = np.load(d / "tokens.npz")
        self._setup(pd.read_csv(d / "vocab.tsv", sep="\t", keep_default_na=False),
                    pd.read_csv(d / "runs.tsv", sep="\t", keep_default_na=False),
                    z["offsets"], z["tok"], z["cnt"],
                    pd.read_csv(d / "resolvable.tsv", sep="\t", keep_default_na=False))
        self.dir = d

    @classmethod
    def from_arrays(cls, vocab, runs, offsets, tok, cnt, resolvable):
        """In-memory corpus (user samples): same fields as the files of a corpus directory."""
        c = cls.__new__(cls)
        c._setup(vocab, runs.reset_index(drop=True), offsets, tok, cnt, resolvable)
        c.dir = None
        return c

    def _setup(self, vocab, runs, offsets, tok, cnt, rv):
        self.vocab, self.runs = vocab, runs
        self.offsets, self.tok, self.cnt = offsets, tok, cnt
        self.id = dict(zip(self.vocab.token, self.vocab.id))
        self.V = len(self.vocab)
        self.kind = self.vocab.kind.to_numpy()
        self.genus_id = self.vocab.genus_id.to_numpy().astype(np.int64)
        self.is_species = self.kind == "species"
        self.is_taxon = self.is_species | (self.kind == "genus")
        # genus row of every token (genus tokens point to themselves, others to 0 = no genus)
        g = np.where(self.is_species, self.genus_id, 0)
        g[self.kind == "genus"] = np.where(self.kind == "genus")[0]
        self.to_genus = g
        self.resolvable = {}
        for r, s in rv.groupby("region"):
            m = np.zeros(self.V, bool); m[s.token.map(self.id).to_numpy()] = True
            self.resolvable[r] = m
        self.row_of = dict(zip(self.runs.run, self.runs.row))
        R = self.runs
        dname = np.array(DEPTH_NAMES, dtype=object)[np.searchsorted(DEPTH_EDGES, R.depth, side="right")]
        cols = ["[REG:" + R.region, "[PLT:" + R.platform, "[MODE:" + R["mode"], "[DEPTH:" + pd.Series(dname)]
        self.tech = np.stack([(c + "]").map(self.id).fillna(0).to_numpy().astype(np.int64) for c in cols], 1)
        # modality token per run
        self.modal = np.full(len(R), self.id["[16S]"], np.int64)
        if "modality" in R.columns:
            self.modal[(R.modality == "WGS").to_numpy()] = self.id["[WGS]"]

    def token_lra_stats(self, min_n=20):
        """Per token mean / sd of log10(count / depth) over the runs where it is present (all runs, no labels).
        Tokens seen in fewer than min_n runs are shrunk to the global mean / sd."""
        if getattr(self, "_lra", None) is None:
            n_per = np.diff(self.offsets)
            depth = np.repeat(self.runs.depth.to_numpy().astype(np.float64), n_per)
            x = np.log10(np.maximum(self.cnt, 1) / np.maximum(depth, 1))
            n = np.bincount(self.tok, minlength=self.V).astype(np.float64)
            s1 = np.bincount(self.tok, weights=x, minlength=self.V)
            s2 = np.bincount(self.tok, weights=x * x, minlength=self.V)
            g_mu, g_sd = x.mean(), x.std()
            w = n / (n + min_n)
            mu = w * s1 / np.maximum(n, 1) + (1 - w) * g_mu
            var = s2 / np.maximum(n, 1) - (s1 / np.maximum(n, 1)) ** 2
            sd = np.sqrt(w * np.maximum(var, 0) + (1 - w) * g_sd ** 2)
            self._lra = (mu, np.maximum(sd, 0.05))
        return self._lra

    def run_tokens(self, row):
        a, b = self.offsets[row], self.offsets[row + 1]
        return self.tok[a:b], self.cnt[a:b]

    def tech_ids(self, row):
        return self.tech[row]


class Encoder:
    """Turns a corpus row into (id, bin, pos, is_tax) arrays. Training randomness comes from rng."""

    def __init__(self, corpus, tax="hybrid", enc="rank_bin", bins="log", n_bins=16, max_len=512,
                 region_filter=False, degrade_p=0.0, tech_drop=0.0, tech=True, order="count", film=False,
                 mask_jitter=0.0, mask_renumber=False, bow=False, imp_r=0.0, bow_target="hellinger",
                 mask_sp=False, sp_first=False):
        assert tax in ("hybrid", "genus", "species") and enc in ("rank_bin", "rank", "bin", "presence")
        assert bins in ("log", "quantile") and order in ("count", "zscore")
        assert order == "count" or enc in ("rank_bin", "rank"), "zscore order needs a rank encoding"
        assert not film or enc in ("rank", "presence"), "film replaces the bins, use it with enc=rank or presence"
        assert imp_r == 0 or (enc == "presence" and not film), "imposters need enc=presence without film"
        self.film, self.bow, self.imp_r, self.imp_space = film, bow, imp_r, None
        assert bow_target in ("hellinger", "presence")
        self.bow_target = bow_target
        if tax != "hybrid":
            assert not region_filter and degrade_p == 0, "region_filter / degrade only make sense with tax=hybrid"
        self.c, self.tax, self.enc, self.bins, self.n_bins = corpus, tax, enc, bins, n_bins
        self.max_len, self.region_filter, self.degrade_p, self.tech_drop, self.use_tech = (
            max_len, region_filter, degrade_p, tech_drop, tech)
        self.cls, self.s16 = corpus.id["[CLS]"], corpus.id["[16S]"]
        self.mask_id = corpus.id["[MASK]"]
        self.mask_bin = n_bins + 1          # bin id shown at masked positions
        self.n_bin_ids = n_bins + 2         # 0 none, 1..n_bins, mask
        self.has_bin = enc in ("rank_bin", "bin")
        self.has_pos = enc in ("rank_bin", "rank")
        self.regions = corpus.runs.region.to_numpy()
        self.depth = corpus.runs.depth.to_numpy()
        self.order = order
        self.mask_jitter, self.mask_renumber = mask_jitter, mask_renumber
        self.mask_sp = mask_sp      # hybrid only: mask / predict species tokens only, genus tokens stay as context
        # hybrid only: species tokens ranked first (same ranks as tax=species), genus-level tokens ranked after them
        assert not sp_first or (tax == "hybrid" and order == "count"), "sp_first needs tax=hybrid and count order"
        self.sp_first = sp_first
        self.lra = corpus.token_lra_stats() if order == "zscore" else None
        # inverse-sqrt document frequency (share of runs containing the taxon), used by
        # --mask-weight invfreq.  Run-level, not occurrence-level: a taxon present in 40% of
        # runs must get a much larger weight than one present in 99%.
        df = np.zeros(corpus.V)
        for r in range(len(corpus.runs)):
            a, b = corpus.offsets[r], corpus.offsets[r + 1]
            df[np.unique(corpus.tok[a:b])] += 1.0
        self.inv_df = 1.0 / np.sqrt(df + 1.0)

    def _bins(self, cnt, depth):
        if self.bins == "log":
            x = np.log10(np.maximum(cnt, 1) / max(depth, 1))          # in [-inf, 0]
            b = 1 + np.floor((x + 5) / 5 * self.n_bins).astype(np.int64)
            b = np.clip(b, 1, self.n_bins)
        else:
            n = len(cnt)
            u, inv, k = np.unique(cnt, return_inverse=True, return_counts=True)
            r = (np.cumsum(k) - (k - 1) / 2)[inv]          # average rank, 1 = rarest
            b = 1 + np.floor((r - 0.5) / max(n, 1) * self.n_bins).astype(np.int64)
            b = np.clip(b, 1, self.n_bins)
        b[cnt <= 1] = 1
        return b

    def encode(self, row, rng=None, view=None):
        """view (contrastive augmentation, needs rng): dict(thin=(lo, hi), fold=p, tech_drop=p, bias=sigma).
        thin keeps a random share of reads (binomial), fold turns species into their genus with prob p,
        bias scales each genus by a lognormal(0, sigma) factor (like primer/region bias) before thinning."""
        c = self.c
        tok, cnt = c.run_tokens(row)
        tok, cnt = tok.astype(np.int64), cnt.astype(np.int64)
        depth = int(self.depth[row])
        depth_tok = None
        if view and rng is not None:
            f = rng.uniform(*view.get("thin", (1.0, 1.0)))
            s = view.get("bias", 0)
            if f < 1 or s > 0:
                p = np.full(len(cnt), f)
                if s > 0:
                    g, gi = np.unique(c.to_genus[tok], return_inverse=True)
                    p = p * np.exp(rng.normal(0, s, len(g)))[gi]
                    p = np.minimum(p / max(p.max(), 1e-12) * f, 1.0)    # most favoured genus keeps share f
                k = rng.binomial(cnt, p); m = k > 0
                if m.sum() >= 2:
                    depth = max(1, int(depth * k.sum() / max(cnt.sum(), 1))); tok, cnt = tok[m], k[m]
                    name = DEPTH_NAMES[int(np.searchsorted(DEPTH_EDGES, depth, side="right"))]
                    depth_tok = c.id.get(f"[DEPTH:{name}]")
            if self.tax == "hybrid" and view.get("fold", 0) > 0:
                bad = c.is_species[tok] & (rng.random(len(tok)) < view["fold"])
                tok = np.where(bad, c.to_genus[tok], tok)
        if self.tax == "genus":
            tok = c.to_genus[tok]
        elif self.tax == "species":
            keep = c.is_species[tok]; tok, cnt = tok[keep], cnt[keep]
        else:
            if self.region_filter:
                m = c.resolvable.get(self.regions[row])
                if m is not None:
                    bad = c.is_species[tok] & ~m[tok]; tok = np.where(bad, c.to_genus[tok], tok)
            if rng is not None and self.degrade_p > 0:
                bad = c.is_species[tok] & (rng.random(len(tok)) < self.degrade_p)
                tok = np.where(bad, c.to_genus[tok], tok)
        if self.tax != "species" and len(tok):
            u, inv = np.unique(tok, return_inverse=True)
            tok, cnt = u, np.bincount(inv, weights=cnt).astype(np.int64)
        # order: count desc; ties random in training, by token id in eval; count==1 shuffled at the tail
        tie = rng.random(len(tok)) if rng is not None else tok / c.V
        o = np.lexsort((tie, -cnt, ~c.is_species[tok])) if self.sp_first else np.lexsort((tie, -cnt))
        tok, cnt = tok[o], cnt[o]
        prefix = [self.cls, c.modal[row]]
        if self.use_tech:
            t = list(c.tech[row])
            if depth_tok is not None:
                t[3] = depth_tok
            td = view.get("tech_drop", self.tech_drop) if view else self.tech_drop
            if rng is not None and td > 0:
                t = [x for x in t if rng.random() >= td]
            prefix += t
        room = self.max_len - len(prefix)
        if self.imp_r > 0:                      # keep space for the imposters, same cut in train and eval
            room = int(room / (1 + self.imp_r))
        n = min(len(tok), room)
        tok, cnt = tok[:n], cnt[:n]
        if self.lra is not None and n:
            mu, sd = self.lra
            z = (np.log10(np.maximum(cnt, 1) / max(depth, 1)) - mu[tok]) / sd[tok]
            z[cnt <= 1] = -np.inf                     # singletons stay at the tail, as with count order
            t2 = rng.random(n) if rng is not None else tok / c.V
            o = np.lexsort((t2, -z)); tok, cnt = tok[o], cnt[o]
        b = self._bins(cnt, depth) if self.has_bin else np.zeros(n, np.int64)
        pos = np.arange(1, n + 1) if self.has_pos else np.zeros(n, np.int64)
        if not self.has_pos and rng is not None:
            o = rng.permutation(n); tok, b = tok[o], b[o]
            if self.film:
                cnt = cnt[o]                    # film reads cnt below, keep it aligned with tok
        P = len(prefix)
        out = {"id": np.concatenate([prefix, tok]).astype(np.int64),
               "bin": np.concatenate([np.zeros(P, np.int64), b]),
               "pos": np.concatenate([np.zeros(P, np.int64), pos]),
               "is_tax": np.concatenate([np.zeros(P, bool), np.ones(n, bool)])}
        if self.film:
            a = np.clip(np.log10(np.maximum(cnt, 1) / max(depth, 1)) + 5, 0, 5)
            a[cnt <= 1] = 0
            out["abd"] = np.concatenate([np.zeros(P), a]).astype(np.float32)   # prefix value unused (not a taxon)
        if self.bow:
            # Hellinger target over the full vocab, built from the PRE-masking tokens + counts of this view.
            # sqrt(p) already has unit L2 norm, so the head is trained with a cosine loss.
            y = np.zeros(self.c.V, np.float64)
            np.add.at(y, tok, cnt)
            t = y.sum()
            if self.bow_target == "presence":   # 0/1 per taxon, BCE: a rare taxon counts as much as a common one
                out["ybow"] = (y > 0).astype(np.float32)
            else:
                out["ybow"] = (np.sqrt(y / t) if t > 0 else y).astype(np.float32)
        return out

    def mask_mlm(self, x, rng, p=0.15, abd_p=0.0, weight="uniform", span=0):
        """BERT masking on taxon positions. Labels: tok_y (token id) and bin_y (bin - 1), -100 = no loss.
        abd_p (MGM2): another share of taxon positions keeps its token but hides its abundance: bin -> mask
        bin, rank -> 0, the other ranks renumbered 1..m so the gap does not give the rank away. Only bin_y."""
        ids, bins, pos = x["id"].copy(), x["bin"].copy(), x["pos"].copy()
        tok_y = np.full(len(ids), -100, np.int64); bin_y = np.full(len(ids), -100, np.int64)
        cand = np.where(x["is_tax"])[0]
        if self.mask_sp:
            cand = cand[self.c.is_species[x["id"][cand]]]
        if len(cand) == 0:
            extra = {"abd_y": np.full(len(ids), -1.0, np.float32)} if self.film else {}
            return dict(x, tok_y=tok_y, bin_y=bin_y, **extra)
        k = max(1, int(round(p * len(cand))))
        assert not ((weight != "uniform" or span > 0) and abd_p > 0), \
            "--mask-weight / --mask-span cannot be combined with --abd-p"
        # abd_p == 0 keeps the old rng stream, so earlier runs stay reproducible
        perm = rng.permutation(cand) if abd_p > 0 and self.has_bin else None
        if perm is not None:
            sel = perm[:k]
        elif span > 0:
            # span masking: one contiguous window in rank order, a whole ecological block at a time
            s0 = int(rng.integers(0, max(1, len(cand) - k + 1)))
            sel = cand[s0:s0 + k]
        elif weight == "invfreq":
            # inverse-sqrt document frequency: rare taxa (the 121-221 rank band) get masked more often
            w = self.inv_df[x["id"][cand]]     # index by token id, not by sequence position
            sel = rng.choice(cand, k, replace=False, p=w / w.sum())
        else:
            sel = rng.choice(cand, k, replace=False)
        tok_y[sel] = ids[sel]
        if self.has_bin:
            bin_y[sel] = bins[sel] - 1
            bins[sel] = self.mask_bin
            ka = min(int(round(abd_p * len(cand))), len(cand) - k) if perm is not None else 0
            if ka > 0:
                asel = perm[k:k + ka]
                bin_y[asel] = bins[asel] - 1
                bins[asel] = self.mask_bin
                if self.has_pos:
                    pos[asel] = 0
                    rest = np.setdiff1d(cand, asel)          # cand is in rank order, so rest stays ordered
                    pos[rest] = np.arange(1, len(rest) + 1)
        extra = {}
        if self.film:                       # hide the abundance of every selected taxon, regress it (no rng used)
            abd, abd_y = x["abd"].copy(), np.full(len(ids), -1.0, np.float32)
            abd_y[sel] = abd[sel]; abd[sel] = -1.0
            extra = {"abd": abd, "abd_y": abd_y}
        if self.has_pos and (self.mask_jitter > 0 or self.mask_renumber):
            L = len(cand)
            if self.mask_jitter > 0:
                kk = pos[sel].astype(np.float64)
                kp = (np.round(kk * rng.uniform(1 - self.mask_jitter, 1 + self.mask_jitter, len(kk)))
                      .astype(np.int64) + rng.integers(-5, 6, len(kk)))
                pos[sel] = np.clip(kp, 1, L)
            if self.mask_renumber:
                rest = np.setdiff1d(cand, sel)          # cand is in rank order, so rest stays ordered
                pos[rest] = np.arange(1, len(rest) + 1)
        r = rng.random(k)
        ids[sel[r < 0.8]] = self.mask_id
        rnd = sel[(r >= 0.8) & (r < 0.9)]
        taxa = np.where(self.c.is_species if self.mask_sp else self.c.is_taxon)[0]
        ids[rnd] = rng.choice(taxa, len(rnd))
        return dict(x, id=ids, bin=bins, pos=pos, tok_y=tok_y, bin_y=bin_y, **extra)

    def mask_mam(self, x, rng, p=0.15):
        """Masked abundance modelling (MGM2): taxa keep their token, a share p of taxon positions has its
        abundance corrupted (80 % hidden = -1, 10 % another value from the same run, 10 % unchanged).
        Labels: q_y = sample quintile of the true abundance (0..4, focal loss), abd_y = true abd only where
        q_y is one of the two highest quintiles (MSE). Needs film."""
        assert self.film, "mam needs film (the abundance channel)"
        abd = x["abd"].copy()
        q_y = np.full(len(abd), -100, np.int64); abd_y = np.full(len(abd), -1.0, np.float32)
        cand = np.where(x["is_tax"])[0]
        if len(cand) == 0:
            return dict(x, q_y=q_y, abd_y=abd_y)
        a = abd[cand]
        rk = np.empty(len(a), np.int64); rk[np.argsort(a, kind="stable")] = np.arange(len(a))
        q = rk * 5 // len(a)
        k = max(1, int(round(p * len(cand))))
        j = rng.choice(len(cand), k, replace=False); si = cand[j]
        q_y[si] = q[j]
        top = q[j] >= 3
        abd_y[si[top]] = abd[si[top]]
        r = rng.random(k)
        rnd = (r >= 0.8) & (r < 0.9)
        abd[si[r < 0.8]] = -1.0
        abd[si[rnd]] = rng.choice(a, int(rnd.sum()))
        return dict(x, abd=abd, abd_y=abd_y, q_y=q_y)

    def build_imp_space(self, rows, dim=64):
        """Taxon vectors for imposter sampling: PPMI of run-level co-occurrence over the given (training) runs,
        SVD to `dim`, unit rows. Stands in for Susagi's SSU rRNA embeddings, which this corpus does not have.
        Candidates = taxa of the kind this encoder can show, seen in at least one of the runs."""
        from scipy import sparse
        c = self.c
        rowid = np.repeat(np.arange(len(c.runs)), np.diff(c.offsets))
        m = np.isin(rowid, rows)
        tok, r = c.tok[m].astype(np.int64), rowid[m]
        if self.tax == "genus":
            tok = c.to_genus[tok]
        elif self.tax == "species":
            keep = c.is_species[tok]; tok, r = tok[keep], r[keep]
        M = sparse.csr_matrix((np.ones(len(tok)), (r, tok)), shape=(len(c.runs), c.V))
        M.data[:] = 1.0                                   # duplicates were summed; presence only
        G = (M.T @ M).toarray()
        n = np.diag(G).copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(G * len(rows) / np.outer(n, n))
        ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
        np.fill_diagonal(ppmi, 0.0)
        U, S, _ = np.linalg.svd(ppmi)
        E = U[:, :dim] * np.sqrt(S[:dim])
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        kind = {"genus": c.kind == "genus", "species": c.is_species, "hybrid": c.is_taxon}[self.tax]
        self.imp_space = (E.astype(np.float32), np.where(kind & (n > 0))[0])
        return self.imp_space

    def add_imposters(self, x, rng):
        """Susagi imposter set: add ~imp_r * n taxa that are absent from the run, drawn from the k candidates
        closest (cosine to the run's mean taxon vector) with k ~ U(2 %, 50 %) of the pool, so difficulty varies.
        Residents and imposters are shuffled together. imp_y: 1 resident, 0 imposter, -100 prefix."""
        E, cand = self.imp_space
        tax = x["is_tax"]; P = int((~tax).sum()); res = x["id"][tax]
        n = len(res)
        k = min(int(round(self.imp_r * n)), self.max_len - len(x["id"]))
        if n == 0 or k <= 0:
            return dict(x, imp_y=np.where(tax, 1, -100).astype(np.int64))
        pool = np.setdiff1d(cand, res)
        kp = min(len(pool), max(k, int(len(pool) * rng.uniform(0.02, 0.5))))
        near = pool[np.argpartition(-(E[pool] @ E[res].mean(0)), kp - 1)[:kp]]
        ids = np.concatenate([res, rng.choice(near, k, replace=False)])
        lab = np.concatenate([np.ones(n, np.int64), np.zeros(k, np.int64)])
        o = rng.permutation(n + k); ids, lab = ids[o], lab[o]
        z = np.zeros(n + k, np.int64)
        return dict(x, id=np.concatenate([x["id"][:P], ids]), bin=np.concatenate([x["bin"][:P], z]),
                    pos=np.concatenate([x["pos"][:P], z]),
                    is_tax=np.concatenate([np.zeros(P, bool), lab == 1]),
                    imp_y=np.concatenate([np.full(P, -100, np.int64), lab]))

    def label_causal(self, x):
        """Next-taxon prediction: position t predicts token (and bin) at t+1, only where t+1 is a taxon."""
        n = len(x["id"])
        tok_y = np.full(n, -100, np.int64); bin_y = np.full(n, -100, np.int64)
        nxt = np.where(x["is_tax"][1:])[0]
        tok_y[nxt] = x["id"][nxt + 1]
        if self.has_bin:
            bin_y[nxt] = x["bin"][nxt + 1] - 1
        return dict(x, tok_y=tok_y, bin_y=bin_y)
