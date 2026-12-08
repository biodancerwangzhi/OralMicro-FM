"""Transformer encoder for oral microbiome profiles (plain PyTorch, SDPA attention).
Copied unchanged from scripts/model/model.py (md5 daa39cf8...)."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, ff, drop, causal):
        super().__init__()
        self.h, self.causal, self.drop = h, causal, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.do = nn.Dropout(drop)

    def forward(self, x, keep, bias=None):   # keep: [B, T] bool, True = real token; bias: [B, T] added to the logits of each key
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = keep[:, None, None, :]
        if self.causal:
            m = m & torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if bias is not None:              # float mask: -inf = cannot be attended, log(w) = attention weight times w
            m = torch.zeros(m.shape, dtype=q.dtype, device=x.device).masked_fill(~m, float("-inf")) \
                + bias[:, None, None, :].to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=self.drop if self.training else 0.0)
        x = x + self.do(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.do(self.ff(self.ln2(x)))


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


class OralFM(nn.Module):
    """Input embedding = token + genus (if hier) + bin + rank position.
    Heads: token (all vocab), bin (n_bins), optional study adversary on the pooled vector (gradient reversal)."""

    def __init__(self, vocab_size, genus_of, n_bin_ids, d=320, layers=8, heads=8, ff=1280, max_len=512,
                 drop=0.1, hier=True, causal=False, n_study=0, film=False, bow=False, imp=False, mam=False,
                 g_attn=1.0):
        super().__init__()
        self.causal, self.hier = causal, hier
        # g_attn (fixed, not learned): every attention weight on a genus-level token is multiplied by g_attn before
        # renormalising (1 = off, 0 = genus-level tokens are never attended). [MASK]ed positions are not touched.
        self.g_bias = None if g_attn >= 1 else (math.log(g_attn) if g_attn > 0 else float("-inf"))
        # film (MGM2): continuous abundance -> scale / shift of the token embedding, plus an abundance regression head.
        # The last film layer starts at zero, so the model starts exactly like the rank-only one.
        self.register_buffer("film_freq", 2.0 ** torch.arange(4) * math.pi / 5, persistent=False)
        self.film = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, 2 * d)) if film else None
        self.film_mask = nn.Parameter(torch.zeros(2 * d)) if film else None    # (scale, shift) when abundance hidden
        self.abd_head = nn.Linear(d, 1) if film else None
        self.tok = nn.Embedding(vocab_size, d)
        self.register_buffer("genus_of", torch.as_tensor(genus_of, dtype=torch.long), persistent=False)
        self.gen = nn.Embedding(vocab_size, d) if hier else None
        self.bin = nn.Embedding(n_bin_ids, d)
        self.pos = nn.Embedding(max_len + 1, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop, causal) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.tok_head = nn.Linear(d, vocab_size)
        self.bin_head = nn.Linear(d, n_bin_ids - 2)
        # BoW reconstruction: the pooled vector z (the vector every downstream probe uses) must rebuild the
        # whole-vocab Hellinger profile. 100% of samples give this head a gradient, not just the con pairs.
        self.bow_head = nn.Linear(d, vocab_size) if bow else None
        self.study_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_study)) if n_study else None
        # obj imp (Susagi): one logit per taxon, resident vs imposter.  obj mam (MGM2): 5 sample quintiles.
        self.imp_head = nn.Linear(d, 1) if imp else None
        self.q_head = nn.Linear(d, 5) if mam else None
        self.apply(self._init)
        if self.gen is not None:
            nn.init.zeros_(self.gen.weight)
            # genus row 0 belongs to [PAD]; keep it at zero for tokens without a genus
        if self.film is not None:
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, b):
        ids, keep = b["id"], b["keep"]
        x = self.tok(ids) + self.bin(b["bin"]) + self.pos(b["pos"])
        if self.gen is not None:
            g = self.genus_of[ids]
            x = x + self.gen(g) * (g > 0).unsqueeze(-1)
        if self.film is not None:
            a = b["abd"].clamp(min=0).unsqueeze(-1)                  # [B, T, 1], 0..5
            f = a * self.film_freq
            gb = self.film(torch.cat([a / 5, f.sin(), f.cos()], -1))
            gb = torch.where((b["abd"] < 0).unsqueeze(-1), self.film_mask.to(gb.dtype), gb)
            gamma, beta = gb.chunk(2, -1)
            x = torch.where(b["is_tax"].unsqueeze(-1), x * (1 + gamma) + beta, x)
        # gradient checkpointing: recompute each block's activations in backward. Lets the wide model
        # train at the same batch as the base one at ~1.3x step time (set by c02 --ckpt).
        bias = None
        if self.g_bias is not None:       # genus-level token: its genus row is itself
            is_gen = b["is_tax"] & (self.genus_of[ids] == ids)
            bias = torch.zeros(ids.shape, device=ids.device).masked_fill(is_gen, self.g_bias)
        for blk in self.blocks:
            if getattr(self, "ckpt", False) and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, keep, bias, use_reentrant=False)
            else:
                x = blk(x, keep, bias)
        return self.ln(x)

    def pool(self, h, b):
        """mean over taxon positions, [CLS] vector, last real position (for causal models)."""
        t = b["is_tax"].unsqueeze(-1).to(h.dtype)
        mean = (h * t).sum(1) / t.sum(1).clamp(min=1)
        last = h[torch.arange(len(h), device=h.device), b["keep"].sum(1) - 1]
        return {"mean": mean, "cls": h[:, 0], "last": last}

    def study_logits(self, z, w):
        return self.study_head(GradReverse.apply(z, w))


def collate(items):
    """Pad a list of encoded runs (numpy dicts) into one batch of tensors."""
    T = max(len(x["id"]) for x in items)
    out = {}
    for k in ("id", "bin", "pos", "is_tax", "tok_y", "bin_y", "imp_y", "q_y"):
        if k not in items[0]:
            continue
        fill = -100 if k.endswith("_y") else 0
        dt = bool if k == "is_tax" else np.int64
        a = np.full((len(items), T), fill, dt)
        for i, x in enumerate(items):
            a[i, :len(x[k])] = x[k]
        out[k] = torch.from_numpy(a)
    for k in ("abd", "abd_y"):          # film only; -1 = hidden / no label
        if k in items[0]:
            a = np.full((len(items), T), -1.0, np.float32)
            for i, x in enumerate(items):
                a[i, :len(x[k])] = x[k]
            out[k] = torch.from_numpy(a)
    if "ybow" in items[0]:              # bow only: dense full-vocab target, already unit L2
        out["ybow"] = torch.from_numpy(np.stack([x["ybow"] for x in items]))
    lens = np.array([len(x["id"]) for x in items])
    out["keep"] = torch.from_numpy(np.arange(T)[None, :] < lens[:, None])
    if "study" in items[0]:
        out["study"] = torch.tensor([x["study"] for x in items])
    out["row"] = torch.tensor([x.get("row", -1) for x in items])
    return out


def effective_rank(z):
    """exp(entropy) of normalized singular values of the centered embedding matrix."""
    z = z - z.mean(0, keepdim=True)
    s = torch.linalg.svdvals(z.float())
    p = s / s.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
