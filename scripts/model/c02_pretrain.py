"""Pretrain one model on the corpus (env fm-waypoint, 1 GPU).

Every option of 1_5 is a flag, so each ablation is one command with a different --name.
Output runs/<name>/: args.json, train.log, metrics.jsonl, best.pt (lowest val loss), last.pt, done.json.
Rerunning the same --name resumes from last.pt.

usage:
  python c02_pretrain.py --name base                         # 10M model, MLM, hybrid, rank_bin
  python c02_pretrain.py --name tax_genus --tax genus        # one change per ablation
  python c02_pretrain.py --name con05 --con-w 0.5            # + contrastive views (needs c04_pairs.py first)
  python c02_pretrain.py --name con06 --con-w 0.5 --con-study 4 --con-bias 1.0   # harder: in-study negatives
  python c02_pretrain.py --name speed --bench                # 50 steps: speed + peak memory only
  python c02_pretrain.py --name smoke --smoke --device cpu   # tiny model, a few steps, checks the code
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch import
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Corpus, Encoder
from model import OralFM, collate, effective_rank, n_params

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    a = ap.add_argument
    a("--name", required=True); a("--corpus", default=str(ROOT / "data/preprocess/corpus/16S_v1"))
    a("--out", default=str(ROOT / "runs"))
    # input encoding (data.py)
    a("--tax", default="hybrid", choices=["hybrid", "genus", "species"])
    a("--enc", default="rank_bin", choices=["rank_bin", "rank", "bin", "presence"])
    a("--bins", default="log", choices=["log", "quantile"]); a("--n-bins", type=int, default=16)
    a("--order", default="count", choices=["count", "zscore"],
      help="rank order: count, or z-score against the taxon's usual level (Waypoint)")
    a("--max-len", type=int, default=512)
    a("--no-tech", action="store_true", help="no region / platform / mode / depth tokens")
    a("--tech-drop", type=float, default=0.1, help="drop each tech token with this probability (train only)")
    a("--region-filter", action="store_true", help="fold species not resolvable in this region into the genus")
    a("--degrade", type=float, default=0.0, help="randomly fold species into genus (train only)")
    # model
    a("--d", type=int, default=320); a("--layers", type=int, default=8); a("--heads", type=int, default=8)
    a("--ff", type=int, default=0, help="default 4*d"); a("--drop", type=float, default=0.1)
    a("--no-hier", action="store_true", help="no shared genus embedding")
    # objective
    a("--obj", default="mlm", choices=["mlm", "causal", "mam", "imp"],
      help="mlm: hide taxa, predict token | causal: next taxon (MGM / Waypoint) | mam: keep taxa, hide abundance, "
           "predict quintile + top-2-quintile value (MGM2, needs --film) | imp: find added imposters (Susagi, "
           "needs --enc presence)")
    a("--mask-p", type=float, default=0.15, help="share of taxa hidden (mlm) or with corrupted abundance (mam)")
    a("--imp-r", type=float, default=0.33, help="obj imp: imposters per resident taxon (Susagi: 0.33)")
    a("--focal-gamma", type=float, default=2.0); a("--focal-alpha", type=float, default=0.25)
    a("--bin-w", type=float, default=1.0, help="weight of the bin loss")
    a("--mask-jitter", type=float, default=0.0,
      help="MLM: multiply the rank of each masked position by U(1-j,1+j) plus randint(-5,5) (0 = keep exact rank)")
    a("--sp-first", action="store_true",
      help="tax=hybrid: rank species tokens first (same ranks as tax=species), genus-level tokens after them")
    a("--g-attn", type=float, default=1.0,
      help="fixed multiplier (0..1) on every attention weight that points at a genus-level token (1 = off)")
    a("--mask-sp", action="store_true",
      help="tax=hybrid: mask and predict species tokens only (genus-level tokens are context)")
    a("--mask-renumber", action="store_true",
      help="MLM: renumber the unmasked taxa 1..m so neighbours no longer reveal the masked position's rank")
    a("--mask-weight", default="uniform", choices=["uniform", "invfreq"],
      help="MLM: how the masked positions are drawn; invfreq = ~1/sqrt(document frequency), rare taxa get masked more")
    a("--mask-span", type=int, default=0,
      help="MLM: if 1, mask one contiguous rank window of --mask-p share instead of scattered positions")
    a("--abd-p", type=float, default=0.0,
      help="extra share of taxa that keep their token but hide bin and rank; predict the bin (MGM2). Needs bins")
    a("--film", action="store_true",
      help="continuous abundance as a FiLM scale / shift of the token embedding, and regress it at masked taxa "
           "(MGM2). Needs --enc rank")
    a("--film-w", type=float, default=1.0, help="weight of the abundance regression loss (MSE, log10 units)")
    a("--adv-w", type=float, default=0.0, help="study adversary weight (gradient reversal); 0 = off")
    a("--bow", action="store_true",
      help="BoW reconstruction head on the mean-pooled vector z: rebuild the whole-vocab sqrt(p) profile")
    a("--bow-w", type=float, default=1.0, help="weight of the BoW cosine loss")
    a("--bow-target", default="hellinger", choices=["hellinger", "presence"],
      help="hellinger: sqrt(p), cosine loss (abundant taxa dominate); presence: 0/1 per taxon, BCE over the vocab")
    a("--con-sim-mask", type=float, default=0.0,
      help="InfoNCE: drop non-positive pairs whose true community cosine > this (0 = off; 0.85 = false-negative mask)")
    # contrastive: two views of the same sample (real partner run from pairs.tsv, or an augmented copy) get close
    a("--con-w", type=float, default=0.0, help="contrastive (InfoNCE) weight on the mean-pooled vector; 0 = off")
    a("--con-n", type=int, default=64, help="positive pairs added to each batch")
    a("--con-tau", type=float, default=0.1); a("--pairs", default="", help="default <corpus>/pairs.tsv (c04_pairs.py)")
    a("--con-partner", type=float, default=0.5, help="use the real partner run with this prob, if the run has one")
    a("--con-thin", type=float, default=0.1, help="views keep a random share of reads in [con_thin, 1]")
    a("--con-fold", type=float, default=0.3, help="views fold each species into its genus with this prob")
    a("--con-tech-drop", type=float, default=0.5, help="views drop each tech token with this prob")
    a("--con-bias", type=float, default=0.0, help="views scale each genus by lognormal(0, sigma) before thinning")
    a("--con-study", type=int, default=0,
      help="draw the con-n anchors from this many studies (hard in-study negatives) instead of the MLM batch")
    # sampling and optimisation
    a("--alpha", type=float, default=0.5, help="study weight ~ n_runs^alpha (1 = plain, 0 = equal per study)")
    a("--frac", type=float, default=1.0, help="use this share of training runs (screening)")
    a("--batch", type=int, default=128); a("--lr", type=float, default=5e-4); a("--wd", type=float, default=0.05)
    a("--warmup", type=float, default=0.03, help="share of steps"); a("--epochs", type=float, default=20)
    a("--eval-every", type=int, default=0, help="steps; default once per epoch")
    a("--val-max", type=int, default=5000); a("--workers", type=int, default=6)
    a("--ckpt", action="store_true", help="gradient checkpointing (recompute blocks); needed for d=512 at batch 128")
    a("--save-epochs", default="", help="also save ckpt_ep<k>.pt at the end of these epochs, e.g. 2,5,10,15,20")
    a("--stop-step", type=int, default=0,
      help="stop after this many steps but keep the --epochs lr schedule (OFAT screens: same lr path as the anchor)")
    a("--seed", type=int, default=0); a("--device", default="cuda")
    a("--bench", action="store_true"); a("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.d, args.layers, args.heads, args.batch, args.val_max, args.workers = 64, 2, 2, 16, 64, 0
    args.ff = args.ff or 4 * args.d
    if args.obj == "causal":
        assert args.enc in ("rank_bin", "rank"), "causal needs a ranked order"
    assert args.abd_p == 0 or (args.obj == "mlm" and args.enc in ("rank_bin", "bin")), "--abd-p needs mlm and bins"
    assert args.mask_p + args.abd_p <= 1
    assert not args.film or (args.obj == "mlm" and args.enc == "rank") or (
        args.obj == "mam" and args.enc in ("rank", "presence")), "--film needs mlm + rank, or mam"
    assert args.obj != "mam" or args.film, "--obj mam needs --film"
    assert args.obj != "imp" or args.enc == "presence", "--obj imp needs --enc presence"
    return args


def make_encoder(corpus, args, train):
    return Encoder(corpus, tax=args.tax, enc=args.enc, bins=args.bins, n_bins=args.n_bins, max_len=args.max_len,
                   region_filter=args.region_filter, degrade_p=args.degrade if train else 0.0,
                   tech_drop=args.tech_drop if train else 0.0, tech=not args.no_tech, order=args.order,
                   film=getattr(args, "film", False),
                   mask_jitter=getattr(args, "mask_jitter", 0.0) if train else 0.0,
                   mask_renumber=getattr(args, "mask_renumber", False) if train else False,
                   mask_sp=getattr(args, "mask_sp", False), sp_first=getattr(args, "sp_first", False),
                   bow=getattr(args, "bow", False), bow_target=getattr(args, "bow_target", "hellinger"),
                   imp_r=getattr(args, "imp_r", 0.33) if getattr(args, "obj", "mlm") == "imp" else 0.0)


def model_kw(args):
    """Objective-specific heads; old checkpoints (no imp / mam) build exactly the old module set."""
    obj = getattr(args, "obj", "mlm")
    return dict(imp=obj == "imp", mam=obj == "mam", g_attn=getattr(args, "g_attn", 1.0))


class RunSet(Dataset):
    def __init__(self, enc, rows, args, train, study_idx=None, partners=None):
        self.enc, self.rows, self.args, self.train, self.study_idx = enc, rows, args, train, study_idx
        self.partners = partners or {}
        self.view = dict(thin=(args.con_thin, 1.0), fold=args.con_fold, tech_drop=args.con_tech_drop,
                         bias=args.con_bias)
        self.rng = np.random.default_rng(args.seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # i is a position, or (position, cid) from PairedBatches: cid 2k = anchor, 2k+1 = its second view
        i, cid = i if isinstance(i, tuple) else (i, -1)
        row = int(self.rows[i])
        rng = self.rng if self.train else np.random.default_rng(self.args.seed * 1_000_003 + row)
        if cid >= 0 and cid % 2 == 1:
            p = self.partners.get(row)
            if p is not None and rng.random() < self.args.con_partner:
                row = int(p[rng.integers(len(p))])
        x = self.enc.encode(row, rng if self.train else None, self.view if cid >= 0 else None)
        obj = self.args.obj
        if obj == "mlm":
            x = self.enc.mask_mlm(x, rng, self.args.mask_p, self.args.abd_p, self.args.mask_weight,
                                  self.args.mask_span)
        elif obj == "causal":
            x = self.enc.label_causal(x)
        elif obj == "mam":
            x = self.enc.mask_mam(x, rng, self.args.mask_p)
        else:
            x = self.enc.add_imposters(x, rng)
        x["row"], x["cid"] = row, cid
        if self.study_idx is not None:
            x["study"] = int(self.study_idx[row])
        return x


def collate_con(items):
    out = collate(items)
    out["cid"] = torch.tensor([x.get("cid", -1) for x in items])
    return out


class LengthGroupedBatches(Sampler):
    """Weighted draw with replacement, then sort each chunk of `group` batches by length so batches pad less."""

    def __init__(self, weights, lengths, batch, seed, group=50):
        self.p = np.asarray(weights, np.float64) / np.sum(weights)
        self.len, self.batch, self.group = np.asarray(lengths), batch, group
        self.n = len(self.p) // batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        idx = self.rng.choice(len(self.p), self.n * self.batch, p=self.p)
        out = []
        for s in range(0, len(idx), self.group * self.batch):
            c = idx[s:s + self.group * self.batch]
            c = c[np.argsort(self.len[c], kind="stable")]
            out += [c[i:i + self.batch] for i in range(0, len(c) - self.batch + 1, self.batch)]
        for j in self.rng.permutation(len(out)):
            yield out[j].tolist()


class PairedBatches(Sampler):
    """Wrap a batch sampler: pick n anchors per batch (runs with a real partner first), mark them and append
    a second view of each, so the contrastive loss has n positives and 2n-2 in-batch negatives per anchor."""

    def __init__(self, base, has_partner, n, seed):
        self.base, self.hp, self.n = base, np.asarray(has_partner, bool), n
        self.rng = np.random.default_rng(seed + 1)

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        for b in self.base:
            b = np.asarray(b)
            pos = np.flatnonzero(self.hp[b]); rest = np.flatnonzero(~self.hp[b])
            k = min(self.n, len(b))
            sel = self.rng.permutation(pos)[:k]
            if len(sel) < k:
                sel = np.concatenate([sel, self.rng.permutation(rest)[:k - len(sel)]])
            cid = np.full(len(b), -1); cid[sel] = 2 * np.arange(len(sel))
            yield [(int(p), int(c)) for p, c in zip(b, cid)] + \
                  [(int(b[s]), 2 * j + 1) for j, s in enumerate(sel)]


class StudyPairedBatches(Sampler):
    """Wrap a batch sampler: keep the MLM batch as is, then append n anchors drawn from `k` studies (n/k each,
    runs with a real partner first) plus a second view of each. Most negatives then share the anchor's study,
    so study/tech identity alone cannot find the positive."""

    def __init__(self, base, study, has_partner, n, k, seed):
        self.base, self.n, self.k = base, n, k
        self.rng = np.random.default_rng(seed + 2)
        hp = np.asarray(has_partner, bool)
        by = {}
        for i, s in enumerate(study):
            by.setdefault(s, []).append(i)
        self.groups = [(np.array([i for i in v if hp[i]]), np.array([i for i in v if not hp[i]]))
                       for v in by.values() if len(v) >= 2]
        w = np.array([len(p) for p, _ in self.groups], np.float64) + 1.0
        self.p = np.sqrt(w) / np.sqrt(w).sum()    # studies with more partnered runs drawn more, sub-linearly

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        per = max(2, self.n // self.k)
        for b in self.base:
            sel = []
            for g in self.rng.choice(len(self.groups), self.k, replace=len(self.groups) < self.k, p=self.p):
                pos, rest = self.groups[g]
                s = self.rng.permutation(pos)[:per]
                if len(s) < per:
                    s = np.concatenate([s, self.rng.permutation(rest)[:per - len(s)]])
                sel += s.astype(int).tolist()
            yield [(int(p), -1) for p in b] + [(p, 2 * j) for j, p in enumerate(sel)] + \
                  [(p, 2 * j + 1) for j, p in enumerate(sel)]


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def con_loss(proj, z, cid, tau, ybow=None, sim_mask=0.0):
    """Symmetric InfoNCE between anchors (cid 2k) and their second views (cid 2k+1).
    sim_mask > 0: mask non-positive pairs whose true Hellinger profile cosine > sim_mask (false negatives)."""
    ia = torch.nonzero((cid >= 0) & (cid % 2 == 0)).squeeze(1)
    ib = torch.nonzero((cid >= 0) & (cid % 2 == 1)).squeeze(1)    # -1 % 2 == 1 in torch
    ia, ib = ia[torch.argsort(cid[ia])], ib[torch.argsort(cid[ib])]
    q = F.normalize(proj(z.float()), dim=-1)
    a, b = q[ia], q[ib]
    lab = torch.arange(len(a), device=z.device)
    lg = a @ b.T / tau
    if ybow is not None and sim_mask > 0:
        yn = F.normalize(ybow.float(), dim=-1)
        sm = yn[ia] @ yn[ib].T
        neg = sm > sim_mask
        neg.fill_diagonal_(False)
        lg = lg.masked_fill(neg, -1e9)
    l = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
    return l, (lg.argmax(1) == lab).float().mean().detach()


def compute_loss(model, b, args, has_bin, proj=None):
    h = model(b)
    out, loss = {}, 0.0
    if args.obj in ("mlm", "causal"):
        sel = b["tok_y"] != -100
        hs = h[sel]
        lt = F.cross_entropy(model.tok_head(hs).float(), b["tok_y"][sel])
        out = {"tok": lt, "acc": (model.tok_head(hs).argmax(-1) == b["tok_y"][sel]).float().mean().detach()}
        loss = lt
    if model.q_head is not None and (b["q_y"] != -100).any():
        sq = b["q_y"] != -100            # focal loss on the 5 sample quintiles (MGM2: alpha 0.25, gamma 2)
        lp = model.q_head(h[sq]).float().log_softmax(-1).gather(1, b["q_y"][sq][:, None])[:, 0]
        lq = (-args.focal_alpha * (1 - lp.exp()) ** args.focal_gamma * lp).mean()
        out["q"] = lq; out["q_acc"] = (model.q_head(h[sq]).argmax(-1) == b["q_y"][sq]).float().mean().detach()
        loss = loss + lq
    if model.imp_head is not None:
        si = b["imp_y"] != -100          # class-balanced BCE: residents and imposters averaged separately
        lg = model.imp_head(h[si]).float().squeeze(-1); y = b["imp_y"][si].float()
        bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
        pos, neg = y > 0.5, y < 0.5
        li = 0.5 * (bce[pos].mean() + (bce[neg].mean() if neg.any() else bce[pos].mean() * 0))
        out["imp"] = li; out["imp_acc"] = ((lg > 0) == pos).float().mean().detach()
        loss = loss + li
    if has_bin and args.bin_w > 0:
        sb = b["bin_y"] != -100           # = sel, plus the abundance-only positions when --abd-p > 0
        lb = F.cross_entropy(model.bin_head(h[sb]).float(), b["bin_y"][sb])
        out["bin"] = lb; loss = loss + args.bin_w * lb
    if model.abd_head is not None and (b["abd_y"] >= 0).any():
        sa = b["abd_y"] >= 0
        la = F.mse_loss(model.abd_head(h[sa]).float().squeeze(-1), b["abd_y"][sa])
        out["abd"] = la; loss = loss + args.film_w * la
    if model.study_head is not None and (b["study"] >= 0).any():
        z = model.pool(h, b)["last" if args.obj == "causal" else "mean"]
        ls = F.cross_entropy(model.study_logits(z, args.adv_w).float(), b["study"], ignore_index=-100)
        out["adv"] = ls; loss = loss + ls     # GRL already flips and scales the encoder gradient
    if model.bow_head is not None and "ybow" in b:
        z = model.pool(h, b)["mean"]
        with torch.autocast(b["ybow"].device.type, enabled=False):
            pred = model.bow_head(z.float())
            if getattr(args, "bow_target", "hellinger") == "presence":
                lb = F.binary_cross_entropy_with_logits(pred, b["ybow"])
            else:
                lb = (1.0 - F.cosine_similarity(pred, b["ybow"], dim=-1)).mean()
        out["bow"] = lb.detach(); loss = loss + args.bow_w * lb
    if proj is not None and "cid" in b and (b["cid"] >= 0).sum() >= 4:
        lc, ca = con_loss(proj, model.pool(h, b)["mean"], b["cid"], args.con_tau,
                          ybow=b.get("ybow"), sim_mask=getattr(args, "con_sim_mask", 0.0))
        out["con"], out["con_acc"] = lc, ca; loss = loss + args.con_w * lc
    out["loss"] = loss
    return out, h


@torch.no_grad()
def evaluate(model, dl, args, has_bin, dev, amp):
    model.eval()
    s = {"tok": 0.0, "bin": 0.0, "acc": 0.0, "abd": 0.0, "bow": 0.0, "q": 0.0, "q_acc": 0.0, "imp": 0.0,
         "imp_acc": 0.0}; n = 0; Z = []
    for b in dl:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        with amp():
            o, h = compute_loss(model, b, args, has_bin)
            if len(Z) * args.batch < 2000:
                Z.append(model.pool(h, b)["last" if args.obj == "causal" else "mean"].float().cpu())
        for k in s:
            if k in o:
                s[k] += float(o[k])
        n += 1
    model.train()
    r = {f"val_{k}": v / max(n, 1) for k, v in s.items()}
    r["val_loss"] = r["val_tok"] + (args.bin_w * r["val_bin"] if has_bin else 0) + \
        (args.film_w * r["val_abd"] if args.film else 0) + r["val_q"] + r["val_imp"]
    for k in (["val_abd"] if not args.film else []) + \
            (["val_q", "val_q_acc"] if args.obj != "mam" else []) + \
            (["val_imp", "val_imp_acc"] if args.obj != "imp" else []) + \
            (["val_tok", "val_acc"] if args.obj in ("mam", "imp") else []):
        r.pop(k)
    r["eff_rank"] = effective_rank(torch.cat(Z)) if Z else 0.0
    return r


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ("bench.log" if args.bench else "train.log"), "a")

    def log(*a):
        s = time.strftime("[%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a)
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if (out / "done.json").exists() and not (args.bench or args.smoke):
        log("already done:", out / "done.json"); return
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    C = Corpus(args.corpus)
    R = C.runs
    ok = (R.qc == 1).to_numpy()
    tr = np.where(ok & (R.split == "train").to_numpy())[0]
    va = np.where(ok & (R.split == "val").to_numpy())[0]
    rng = np.random.default_rng(args.seed)
    if args.frac < 1:
        tr = np.sort(rng.choice(tr, int(len(tr) * args.frac), replace=False))
    if len(va) > args.val_max:
        va = np.sort(rng.choice(va, args.val_max, replace=False))
    if args.smoke:
        tr, va = tr[:2000], va[:args.val_max]
    study = R.study.to_numpy()
    st_list = sorted(set(study[tr]))
    st_map = {s: i for i, s in enumerate(st_list)}
    study_idx = np.array([st_map.get(s, -100) for s in study]) if args.adv_w > 0 else None

    enc_tr, enc_va = make_encoder(C, args, True), make_encoder(C, args, False)
    has_bin = enc_tr.has_bin
    dev = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = OralFM(C.V, C.to_genus, enc_tr.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
                   max_len=args.max_len, drop=args.drop, hier=not args.no_hier, causal=args.obj == "causal",
                   n_study=len(st_list) if args.adv_w > 0 else 0, film=args.film,
                   bow=getattr(args, "bow", False), **model_kw(args)).to(dev)
    model.ckpt = getattr(args, "ckpt", False)
    if args.obj == "imp":                 # built once from training runs only, before the workers fork
        E, cand = enc_tr.build_imp_space(tr)
        enc_va.imp_space = enc_tr.imp_space
        log(f"imposters: r {args.imp_r}, co-occurrence space {E.shape[1]}-d, {len(cand):,} candidate taxa")
    log(f"{args.name}: {n_params(model) / 1e6:.2f}M params, vocab {C.V}, train {len(tr):,} runs "
        f"({len(st_list) if study_idx is not None else len(set(study[tr]))} studies), val {len(va):,}, device {dev}")

    # study-balanced sampling: each run weighted n_study^(alpha-1) -> each study gets ~n^alpha
    n_st = R.iloc[tr].study.map(R.iloc[tr].study.value_counts()).to_numpy()
    w = n_st.astype(np.float64) ** (args.alpha - 1)
    sampler = LengthGroupedBatches(w, R.n_tok.to_numpy()[tr], args.batch, args.seed)
    partners, proj = {}, None
    if args.con_w > 0:
        P = pd.read_csv(args.pairs or Path(args.corpus) / "pairs.tsv", sep="\t")
        P = P[P.row_a.isin(tr) & P.row_b.isin(tr)]
        for a_, b_ in zip(np.r_[P.row_a, P.row_b], np.r_[P.row_b, P.row_a]):
            partners.setdefault(int(a_), []).append(int(b_))
        partners = {k: np.array(v) for k, v in partners.items()}
        hp = [int(r) in partners for r in tr]
        if args.con_study > 0:
            sampler = StudyPairedBatches(sampler, study[tr], hp, args.con_n, args.con_study, args.seed)
        else:
            sampler = PairedBatches(sampler, hp, args.con_n, args.seed)
        proj = torch.nn.Sequential(torch.nn.Linear(args.d, args.d), torch.nn.GELU(),
                                   torch.nn.Linear(args.d, 128)).to(dev)
        log(f"contrastive: {len(P):,} pairs, {len(partners):,} train runs with a partner, "
            f"{args.con_n} pairs/batch, w {args.con_w}, tau {args.con_tau}")
    kw = dict(collate_fn=collate_con, num_workers=args.workers, pin_memory=dev.type == "cuda",
              worker_init_fn=worker_init, persistent_workers=args.workers > 0)
    dl_tr = DataLoader(RunSet(enc_tr, tr, args, True, study_idx, partners), batch_sampler=sampler, **kw)
    dl_va = DataLoader(RunSet(enc_va, va, args, False, study_idx), batch_size=args.batch, shuffle=False, **kw)

    steps_ep = max(1, len(dl_tr))
    total = 60 if args.bench else (20 if args.smoke else int(args.epochs * steps_ep))
    warm = max(1, int(args.warmup * total))
    eval_every = args.eval_every or (10 if args.smoke else steps_ep)
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm))))))
    # T4 (Cloud Studio) says bf16 is "supported" but only emulates it; use fp16 below compute capability 8
    bf16 = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and not bf16)
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)) if dev.type == "cuda" \
        else (lambda: torch.autocast("cpu", enabled=False))

    save_at = {int(round(float(e) * steps_ep)): e for e in args.save_epochs.split(",") if e.strip()}
    stop = min(total, args.stop_step) if args.stop_step > 0 else total
    step, best = 0, float("inf")
    if (out / "last.pt").exists() and not (args.bench or args.smoke):
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        if proj is not None and "proj" in ck:
            proj.load_state_dict(ck["proj"])
        step, best = ck["step"], ck["best"]
        log(f"resumed at step {step}")
    log(f"{total:,} steps ({steps_ep:,}/epoch), warmup {warm}, batch {args.batch}, bf16 {bf16}, "
        f"ckpt {getattr(args, 'ckpt', False)}"
        + (f", stop at step {stop:,}" if stop < total else "")
        + (f", save epochs {sorted(save_at.values(), key=float)}" if save_at else ""))

    def save(path, extra):
        torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "best": best,
                    "n_study": len(st_list) if args.adv_w > 0 else 0,
                    **({"proj": proj.state_dict()} if proj is not None else {}), **extra}, path)

    mf = open(out / "metrics.jsonl", "a")
    model.train(); t0 = time.time(); seen = 0; acc = {}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while step < stop:
        for b in dl_tr:
            if step >= stop:
                break
            if args.bench and step == 10:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0, seen = time.time(), 0
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with amp():
                o, _ = compute_loss(model, b, args, has_bin, proj)
            opt.zero_grad(set_to_none=True)
            scaler.scale(o["loss"]).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sch.step(); step += 1
            seen += int(b["keep"].sum())
            for k, v in o.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            acc["n"] = acc.get("n", 0) + 1
            if step % 100 == 0 or args.smoke:
                n = acc.pop("n")
                log(f"step {step} " + " ".join(f"{k} {v / n:.4f}" for k, v in acc.items())
                    + f" lr {sch.get_last_lr()[0]:.2e}"); acc = {}
            if step in save_at and not (args.bench or args.smoke):
                save(out / f"ckpt_ep{save_at[step]}.pt", {})
            if not args.bench and (step % eval_every == 0 or step in (total, stop)):
                r = evaluate(model, dl_va, args, has_bin, dev, amp)
                r.update(step=step, epoch=round(step / steps_ep, 2), time=round(time.time() - t0))
                mf.write(json.dumps(r) + "\n"); mf.flush()
                log("eval", json.dumps(r))
                if r["val_loss"] < best:
                    best = r["val_loss"]; save(out / "best.pt", {"val": r})
                save(out / "last.pt", {"opt": opt.state_dict(), "sch": sch.state_dict()})
    if args.bench:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0; k = total - 10
        mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
        r = {"name": args.name, "params_M": round(n_params(model) / 1e6, 2), "step_s": round(dt / k, 4),
             "tokens_per_s": round(seen / dt), "epoch_min": round(dt / k * steps_ep / 60, 1),
             "peak_mem_GB": round(mem, 2), "batch": args.batch}
        log("bench", json.dumps(r)); return r
    json.dump({"step": step, "best_val_loss": best, "minutes": round((time.time() - t0) / 60, 1)},
              open(out / "done.json", "w"))
    log("done", out)


if __name__ == "__main__":
    main()
