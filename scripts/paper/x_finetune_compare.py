#!/usr/bin/env python3
"""Unified cross-study fine-tuning benchmark for OralMicro-FM and external FMs (grp 5-fold).

Supports:
  - oralfm_full   : OralMicro-FM full fine-tuning (all 12 layers + embeddings, backbone lr 5e-5)
  - oralfm_top2   : OralMicro-FM partial fine-tuning (top 2 layers + final LN only, lr 1e-4)
  - oralfm_lora   : OralMicro-FM LoRA (r=8, alpha=16 on qkv/proj in all 12 layers, lr 3e-4)
  - mgm           : MGM (GPT2Model) full fine-tuning (native SILVA or bench genus table)
  - wp170m        : Waypoint-170M full fine-tuning (accum=4 on 16GB GPU)
  - mgm2xl        : MGM2-XL full fine-tuning on 99% OTU + NTv3 input (otu99.pkl)
  - susagi_large  : Susagi-L full fine-tuning on 97% OTU + ProkBERT input

Identical training & early-stopping recipe across all models (matching bench/finetune.py):
  - AdamW (weight_decay=0.01), effective batch=32, <=10 epochs, 5% linear warmup + linear decay
  - Early stopping on validation loss (patience=2), val = 15% of training split_groups (whole studies)
  - Head: Dropout(0.1) + Linear(hidden, n_out), head_lr=1e-3
  - Auto precision: bf16 on Ampere+ (cc >= 8), fp16 + GradScaler on T4/Volta (cc < 8)
  - Outputs: <out>/<model>__<task>__grp.json + .oof.npy (with all metrics precomputed)

Usage:
  python x_finetune_compare.py --model oralfm_full --tasks perio,caries,oscc,ibd,covid,hiv,site,sex,age \
      --ckpt /root/OralMicro-FM/models/oralmicro_fm/best.pt --out /root/OralMicro-FM/runs_ft
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ALL_TASKS = ["perio", "caries", "oscc", "ibd", "covid", "hiv", "site", "sex", "age"]
DISEASE = {"perio", "caries", "oscc", "ibd", "covid", "hiv"}


def kind_of(task):
    return "reg" if task == "age" else ("bin" if task in DISEASE or task == "sex" else "mc")


def _rankdata(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s = a[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _roc_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(y_score)
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _spearman(x, y):
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def compute_metrics(kind, y, P, studies):
    r = {}
    y = np.asarray(y)
    if kind == "reg":
        err = y - P
        ss_res = float((err * err).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r.update(
            mae=float(np.abs(err).mean()),
            spearman=_spearman(y, P),
            r2=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
        )
        r["main"] = r["spearman"]
    elif kind == "bin":
        r["auroc"] = _roc_auc(y, P[:, 1])
        per = [
            _roc_auc(y[studies == s], P[studies == s, 1])
            for s in np.unique(studies)
            if len(np.unique(y[studies == s])) == 2
        ]
        r["auroc_within_study_mean"] = float(np.mean(per)) if per else float("nan")
        r["n_study_auroc"] = int(len(per))
        r["main"] = r["auroc"]
    else:
        pred = P.argmax(1)
        classes = np.unique(y)
        recalls, f1s, aucs = [], [], []
        for c in classes:
            yt = (y == c)
            yp = (pred == c)
            tp = int((yt & yp).sum())
            fp = int((~yt & yp).sum())
            fn = int((yt & ~yp).sum())
            recalls.append(tp / max(1, tp + fn))
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
            aucs.append(_roc_auc(yt.astype(int), P[:, int(c)]))
        r.update(
            macro_f1=float(np.mean(f1s)),
            bal_acc=float(np.mean(recalls)),
            auroc_ovr=float(np.mean(aucs)),
        )
        r["main"] = r["bal_acc"]
    return r


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, drop: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(drop)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


class Adapter:
    pass


def build_oralfm_adapter(mode, ckpt_path, corpus_dir, model_scripts_dir):
    sys.path.insert(0, str(model_scripts_dir))
    from c02_pretrain import get_args, make_encoder, model_kw
    from data import Corpus
    from model import OralFM, collate as ofm_collate

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = get_args(["--name", "oralfm_ft"])
    vars(args).update(ck["args"])
    args.corpus = str(corpus_dir)
    C = Corpus(args.corpus)
    enc = make_encoder(C, args, train=False)
    drop = 0.1 if mode == "oralfm_full" else 0.1
    backbone = OralFM(
        C.V,
        C.to_genus,
        enc.n_bin_ids,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ff=args.ff,
        max_len=args.max_len,
        drop=drop,
        hier=not args.no_hier,
        causal=args.obj == "causal",
        n_study=ck.get("n_study", 0),
        film=args.film,
        bow=getattr(args, "bow", False),
        **model_kw(args),
    )
    backbone.load_state_dict(ck["model"])

    if mode == "oralfm_top2":
        for p in backbone.parameters():
            p.requires_grad_(False)
        for blk in backbone.blocks[-2:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in backbone.ln.parameters():
            p.requires_grad_(True)
        bb_lr = 1e-4
    elif mode == "oralfm_lora":
        for p in backbone.parameters():
            p.requires_grad_(False)
        for blk in backbone.blocks:
            blk.qkv = LoRALinear(blk.qkv, r=8, alpha=16.0, drop=0.1)
            blk.proj = LoRALinear(blk.proj, r=8, alpha=16.0, drop=0.1)
        bb_lr = 3e-4
    else:
        for p in backbone.parameters():
            p.requires_grad_(True)
        bb_lr = 5e-5

    a = Adapter()
    a.backbone = backbone
    a.hidden = args.d
    a.bb_lr = bb_lr
    a.accum = 1
    a.present = set(C.row_of)
    a.items = lambda runs: [enc.encode(int(C.row_of[r])) for r in runs]
    a.collate = ofm_collate
    a.encode = lambda bt: a.backbone.pool(a.backbone(bt), bt)["mean"]
    return a


def _load_counts_npz(feat_dir, kind="genus"):
    feat_dir = Path(feat_dir)
    runs = [l.strip() for l in open(feat_dir / "runs.txt") if l.strip()]
    names = np.array([l.rstrip("\n") for l in open(feat_dir / f"{kind}_names.txt") if l.strip()])
    z = np.load(feat_dir / f"{kind}_counts.npz")
    shape = tuple(z["shape"])
    X = np.zeros(shape, dtype=np.float64)
    rows = np.repeat(np.arange(shape[0]), np.diff(z["indptr"]))
    X[rows, z["indices"]] = z["data"]
    return runs, names, X


def build_mgm_adapter(feat_dir, mgm_model_dir=None):
    from transformers import GPT2Model
    from mgm.CLI.CLI_utils import find_pkg_resource
    from mgm.src.MicroCorpus import MicroCorpus
    from mgm.src.utils import CustomUnpickler

    runs, gn, X = _load_counts_npz(feat_dir, "genus")
    run2i = {r: i for i, r in enumerate(runs)}
    lin_p = Path(feat_dir) / "genus_lineage.tsv"
    tok = pd.Series(["g__" + g.replace(" ", "_") for g in gn])
    if lin_p.exists():
        lin = pd.read_csv(lin_p, sep="\t", keep_default_na=False)
        ok = (
            ~lin.placeholder.astype(str).eq("True").values
            & (gn != "Unassigned")
            & tok.str.fullmatch(r"g__[A-Za-z0-9_]+").values
        )
    else:
        ok = (gn != "Unassigned") & tok.str.fullmatch(r"g__[A-Za-z0-9_]+").values
    with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
        tk = CustomUnpickler(f).load()
    abu = pd.DataFrame(X[:, ok], index=runs, columns=tok[ok].values)
    corpus = MicroCorpus(tokenizer=tk, abu=abu, max_len=512, preprocess=True)
    pos = {r: i for i, r in enumerate(corpus.data.index)}
    T, pad = corpus.tokens, tk.pad_token_id

    a = Adapter()
    a.hidden = 256
    a.bb_lr = 5e-5
    a.accum = 1
    mdir = mgm_model_dir or find_pkg_resource("resources/general_model")
    a.backbone = GPT2Model.from_pretrained(mdir)
    a.present = set(pos.keys())
    a.items = lambda rlist: [T[pos[r]][T[pos[r]] != pad] for r in rlist]

    def collate(b):
        L = max(len(x) for x in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        am = torch.zeros((len(b), L), dtype=torch.long)
        for i, x in enumerate(b):
            ids[i, : len(x)] = x
            am[i, : len(x)] = 1
        return {"input_ids": ids, "attention_mask": am}

    a.collate = collate

    def encode(bt):
        h = a.backbone(**bt).last_hidden_state
        m = bt["attention_mask"].unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    a.encode = encode
    return a


PHYLUM_OLD = {
    "Actinomycetota": "Actinobacteria", "Bacillota": "Firmicutes", "Bacteroidota": "Bacteroidetes",
    "Chlamydiota": "Chlamydiae", "Chlorobiota": "Chlorobi", "Chloroflexota": "Chloroflexi",
    "Cyanobacteriota": "Cyanobacteria", "Fusobacteriota": "Fusobacteria",
    "Methanobacteriota": "Euryarchaeota", "Mycoplasmatota": "Tenericutes",
    "Patescibacteria": "Candidatus_Saccharibacteria", "Pseudomonadota": "Proteobacteria",
    "Spirochaetota": "Spirochaetes", "Synergistota": "Synergistetes",
    "Verrucomicrobiota": "Verrucomicrobia",
}


def _build_wp_sequences(feat_dir, tk, std, X, max_len=512):
    vocab = tk.get_vocab()
    lin = pd.read_csv(Path(feat_dir) / "genus_lineage.tsv", sep="\t", keep_default_na=False)
    gtok = []
    for r in lin.itertuples():
        t = None
        if r.genus != "Unassigned":
            cands = []
            if str(r.placeholder) != "True":
                cands.append("g__" + r.genus.replace(" ", "_"))
            cands += [
                "f__" + r.f.replace(" ", "_"),
                "o__" + r.o.replace(" ", "_"),
                "c__" + r.c.replace(" ", "_"),
                "p__" + PHYLUM_OLD.get(r.p, r.p),
            ]
            for c in cands:
                if c in vocab and len(c) > 3:
                    t = c
                    break
        gtok.append(t)
    utoks = sorted({t for t in gtok if t})
    tid = np.array([vocab[t] for t in utoks])
    mu = np.array([std.loc[t, "mean"] if t in std.index else np.nan for t in utoks])
    sd = np.array([std.loc[t, "std"] if t in std.index else np.nan for t in utoks])
    M = np.zeros((X.shape[1], len(utoks)))
    for i, t in enumerate(gtok):
        if t:
            M[i, utoks.index(t)] = 1
    A = (X @ M) / np.maximum(X.sum(1, keepdims=True), 1e-12)
    seqs = []
    for i in range(len(A)):
        nz = np.nonzero(A[i])[0]
        z = np.nan_to_num((A[i, nz] - mu[nz]) / sd[nz], nan=0.0)
        ids = [int(x) for x in tid[nz][np.argsort(-z, kind="stable")]]
        seqs.append([tk.bos_token_id] + ids[: max_len - 2] + [tk.eos_token_id])
    return seqs


def build_wp_adapter(feat_dir, wp_dir, bench_scripts_dir=""):
    from transformers import AutoModel
    from waypoint_bio.dataset import try_load_token_std_means
    from waypoint_bio.models import _pool
    from waypoint_bio.tokenizer import load_tokenizer

    runs, _, X = _load_counts_npz(feat_dir, "genus")
    run2i = {r: i for i, r in enumerate(runs)}
    tk = load_tokenizer(str(wp_dir))
    csv_p = Path(wp_dir) / "token_std_means.csv"
    std = pd.read_csv(csv_p, index_col=0) if csv_p.exists() else try_load_token_std_means(str(wp_dir))
    seqs = _build_wp_sequences(feat_dir, tk, std, X)

    a = Adapter()
    a.backbone = AutoModel.from_pretrained(str(wp_dir), trust_remote_code=True)
    a.hidden = a.backbone.config.hidden_size
    a.bb_lr = 5e-5
    a.accum = 4
    a.force_fp32_on_turing = True
    a.present = set(run2i.keys())
    a.items = lambda rlist: [torch.tensor(seqs[run2i[r]], dtype=torch.long) for r in rlist]

    def collate(b):
        L = max(len(x) for x in b)
        ids = torch.full((len(b), L), tk.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(b), L), dtype=torch.long)
        for i, x in enumerate(b):
            ids[i, : len(x)] = x
            am[i, : len(x)] = 1
        return {"input_ids": ids, "attention_mask": am}

    a.collate = collate
    a.encode = lambda bt: _pool(a.backbone(**bt).last_hidden_state, bt["attention_mask"], "mean")
    return a


def build_mgm2_adapter(mgm2_repo, mgm2_model_dir, pkl_path, ntv3_h5=None):
    sys.path.insert(0, str(mgm2_repo))
    sys.path.insert(0, str(Path(mgm2_repo) / "scripts"))
    import extract_community_embeddings as ece
    from src.configs.Config import MGM2Config
    from src.data.utils import load_preprocessed_data

    mdir = Path(mgm2_model_dir)
    config = MGM2Config.load(str(mdir / "config.json"))
    data = load_preprocessed_data(str(pkl_path))
    ntv3 = Path(ntv3_h5) if ntv3_h5 else ece._resolve_embedding_path(data, Path(pkl_path), None)
    loader = ece.build_inference_loader(config, data, ntv3, 1, 0, False)
    ds, coll = loader.dataset, loader.collate_fn
    pos = {str(s): i for i, s in enumerate(data["samples"])}
    ckpt = next(
        p for p in (mdir / "last.ckpt", mdir / "model.ckpt", mdir / "checkpoints/last.ckpt") if p.exists()
    )
    module = ece.load_model(ckpt, config, torch.device("cpu"))
    a = Adapter()
    a.backbone = module.model
    for p in a.backbone.parameters():
        p.requires_grad_(True)
    a.hidden = config.model.hidden_size
    a.bb_lr = 5e-5
    a.accum = 2
    a.present = set(pos.keys())
    a.items = lambda rlist: [ds[pos[r]] for r in rlist]
    keys = ("input_ids", "embeddings", "abundance_values", "attention_mask")
    a.collate = lambda b: {k: v for k, v in coll(b).items() if k in keys}

    def encode(bt):
        out = a.backbone(**bt)
        if "mean_pool" in out:
            return out["mean_pool"]
        h = out.get("hidden_states", out.get("last_hidden_state"))
        if h is not None and "attention_mask" in bt:
            m = bt["attention_mask"].unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        return out["cls_hidden"]

    a.encode = encode
    return a


def build_susagi_adapter(susagi_dir, otu97_tsv):
    import h5py

    S = Path(susagi_dir)
    sys.path.insert(0, str(S / "code/scripts"))
    import utils as U

    U.D_MODEL, U.NUM_LAYERS, U.DIM_FF = (100, 5, 400)
    pb_path = str(S / "data/model/prokbert_embeddings.h5")
    ckpt_path = str(S / "data/model/checkpoint_epoch_0_final_newblack_2epoch_notextabl.pt")
    rmap = U.load_otu_rename_map(str(S / "data/microbeatlas/otus.rename.map1"))

    d = pd.read_csv(otu97_tsv, sep="\t")
    micro = {r: sorted(g) for r, g in d.groupby("run")["otu"]}
    resolver = U.build_otu_key_resolver(micro, rmap, prokbert_path=pb_path, prefer="B")

    # Preload needed ProkBERT OTU vectors into RAM (float16) for fast GPU fine-tuning
    needed_keys = sorted(set(resolver.values()))
    otu_vecs = {}
    with h5py.File(pb_path, "r") as hf:
        grp = hf["embeddings"] if "embeddings" in hf else hf
        for k in needed_keys:
            if k in grp:
                otu_vecs[k] = grp[k][:].astype(np.float16)
    pb_dim = next(iter(otu_vecs.values())).shape[-1]
    print(f"[susagi] preloaded {len(otu_vecs)} ProkBERT OTU vectors (dim={pb_dim})", flush=True)

    model, _ = U.load_microbiome_model(ckpt_path)
    model = model.cpu()
    for p in model.parameters():
        p.requires_grad_(True)

    a = Adapter()
    a.backbone = model
    a.hidden = U.D_MODEL
    a.bb_lr = 5e-5
    a.accum = 1
    a.present = {r for r, otus in micro.items() if any(o in resolver and resolver[o] in otu_vecs for o in otus)}

    def get_items(rlist):
        out = []
        for r in rlist:
            vecs = [otu_vecs[resolver[o]] for o in micro[r] if o in resolver and resolver[o] in otu_vecs]
            arr = np.stack(vecs[:512], axis=0) if vecs else np.zeros((1, pb_dim), np.float16)
            out.append(arr)
        return out

    def collate(b):
        L = max(len(x) for x in b)
        x = torch.zeros((len(b), L, pb_dim), dtype=torch.float32)
        mask = torch.ones((len(b), L), dtype=torch.bool)  # True = padding for PyTorch TransformerEncoder
        for i, arr in enumerate(b):
            n = len(arr)
            x[i, :n] = torch.from_numpy(arr.astype(np.float32))
            mask[i, :n] = False
        return {"x": x, "pad_mask": mask}

    def encode(bt):
        h = a.backbone.input_projection_type1(bt["x"])
        h = a.backbone.transformer(h, src_key_padding_mask=bt["pad_mask"])
        keep = (~bt["pad_mask"]).unsqueeze(-1).to(h.dtype)
        return (h * keep).sum(1) / keep.sum(1).clamp(min=1)

    a.items = get_items
    a.collate = collate
    a.encode = encode
    return a


class Net(nn.Module):
    def __init__(self, a, nout):
        super().__init__()
        self.a = a
        self.backbone = a.backbone
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(a.hidden, nout))

    def forward(self, bt):
        return self.head(self.a.encode(bt).float())


def batches(items, y, idx, bs, a, shuffle, rng, dev):
    idx = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(idx), bs):
        j = idx[s : s + bs]
        bt = {k: v.to(dev, non_blocking=True) for k, v in a.collate([items[i] for i in j]).items()}
        yield j, bt, torch.as_tensor(y[j], device=dev)


def train_fold(a, init, items, y, kind, nout, tr, va, te, seed, log, dev, use_bf16):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a.backbone.load_state_dict(init)
    net = Net(a, nout).to(dev)

    bb_params = [p for p in net.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": a.bb_lr},
            {"params": net.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    E, bs, accum = 10, 32, a.accum
    mb = math.ceil(bs / accum)
    steps = E * math.ceil(len(tr) / bs)
    warm = max(1, int(0.05 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps))
    )
    lossf = nn.MSELoss() if kind == "reg" else nn.CrossEntropyLoss()
    force_fp32 = (not use_bf16) and getattr(a, "force_fp32_on_turing", False)
    if force_fp32 and hasattr(net.backbone, "gradient_checkpointing_enable"):
        net.backbone.gradient_checkpointing_enable()
    amp_enabled = not force_fp32
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(amp_enabled and not use_bf16))

    best, bad, hist = 1e9, 0, []
    best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}

    def evaluate(idx):
        net.eval()
        outs, L = [], 0.0
        eval_bs = max(16, 128 // accum)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            for j, bt, yy in batches(items, y, idx, eval_bs, a, False, rng, dev):
                o = net(bt).float()
                o = o[:, 0] if kind == "reg" else o
                L += lossf(o, yy).item() * len(j)
                outs.append(o.cpu())
        o = torch.cat(outs)
        return L / len(idx), (o.numpy() if kind == "reg" else torch.softmax(o, 1).numpy())

    for ep in range(E):
        net.train()
        t0 = time.time()
        for j, bt, yy in batches(items, y, tr, bs, a, True, rng, dev):
            opt.zero_grad(set_to_none=True)
            for s in range(0, len(j), mb):
                sub = {k: v[s : s + mb] for k, v in bt.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    o = net(sub).float()
                    loss = lossf(o[:, 0] if kind == "reg" else o, yy[s : s + mb]) * len(o) / len(j)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        vl, _ = evaluate(va)
        hist.append(float(vl))
        log(f"  ep{ep} val_loss {vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break

    net.load_state_dict(best_state)
    _, P = evaluate(te)
    del net, opt, scaler
    torch.cuda.empty_cache()
    return P, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[
        "oralfm_full", "oralfm_top2", "oralfm_lora", "mgm", "wp170m", "mgm2xl", "susagi_large"
    ])
    ap.add_argument("--tasks", default=",".join(ALL_TASKS))
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Model-specific paths
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--model-scripts", default="")
    ap.add_argument("--feat-dir", default="")
    ap.add_argument("--mgm-model-dir", default="")
    ap.add_argument("--wp-dir", default="")
    ap.add_argument("--bench-scripts", default="")
    ap.add_argument("--mgm2-repo", default="")
    ap.add_argument("--mgm2-model-dir", default="")
    ap.add_argument("--mgm2-pkl", default="")
    ap.add_argument("--mgm2-ntv3", default="")
    ap.add_argument("--susagi-dir", default="")
    ap.add_argument("--susagi-otu97", default="")
    a_cli = ap.parse_args()

    out_dir = Path(a_cli.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in a_cli.tasks.split(",") if t.strip()]
    if all((out_dir / f"{a_cli.model}__{t}__grp.json").exists() for t in tasks):
        print(f"skip {a_cli.model}: all requested tasks already done", flush=True)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    print(f"[{a_cli.model}] device={dev} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} amp={'bf16' if use_bf16 else 'fp16'}", flush=True)

    if a_cli.model.startswith("oralfm_"):
        adapter = build_oralfm_adapter(a_cli.model, a_cli.ckpt, a_cli.corpus, a_cli.model_scripts)
    elif a_cli.model == "mgm":
        adapter = build_mgm_adapter(a_cli.feat_dir, a_cli.mgm_model_dir or None)
    elif a_cli.model == "wp170m":
        adapter = build_wp_adapter(a_cli.feat_dir, a_cli.wp_dir, a_cli.bench_scripts)
    elif a_cli.model == "mgm2xl":
        adapter = build_mgm2_adapter(a_cli.mgm2_repo, a_cli.mgm2_model_dir, a_cli.mgm2_pkl, a_cli.mgm2_ntv3 or None)
    elif a_cli.model == "susagi_large":
        adapter = build_susagi_adapter(a_cli.susagi_dir, a_cli.susagi_otu97)

    init = {k: v.detach().clone() for k, v in adapter.backbone.state_dict().items()}
    n_total = sum(p.numel() for p in adapter.backbone.parameters())
    n_train = sum(p.numel() for p in adapter.backbone.parameters() if p.requires_grad)
    print(f"[{a_cli.model}] backbone params total={n_total:,}, trainable={n_train:,} ({100*n_train/n_total:.2f}%)", flush=True)

    for task in tasks:
        tag = f"{a_cli.model}__{task}__grp"
        json_p = out_dir / f"{tag}.json"
        if json_p.exists():
            print(f"skip {tag} (already exists)", flush=True)
            continue

        lf = open(out_dir / f"{tag}.log", "w")
        log = lambda s: (lf.write(s + "\n"), lf.flush(), print(s, flush=True))

        d = pd.read_csv(Path(a_cli.tasks_dir) / f"{task}.tsv", sep="\t", dtype={"y": str})
        present = getattr(adapter, "present", None)
        if present is not None and not d.run.isin(present).all():
            keep = d.run.isin(present).values
            log(f"drop {int((~keep).sum())}/{len(d)} runs absent from model input")
            d = d[keep].reset_index(drop=True)

        kind = kind_of(task)
        if kind == "reg":
            yraw = d.y.astype(float).values
            mu, sd = float(yraw.mean()), float(yraw.std())
            y = ((yraw - mu) / sd).astype(np.float32)
            classes, nout = None, 1
        else:
            classes = sorted(d.y.unique())
            y = d.y.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)
            yraw = y
            mu, sd = 0.0, 1.0
            nout = len(classes)

        items = adapter.items(d.run.tolist())
        folds = d["fold_grp"].values
        g = (d["split_group"] if "split_group" in d else d["study"]).values
        P = np.zeros(len(d), dtype=np.float64) if kind == "reg" else np.zeros((len(d), nout), dtype=np.float64)
        hists, t0 = [], time.time()
        rng = np.random.default_rng(a_cli.seed)

        for k in np.unique(folds):
            tr_all, te = np.where(folds != k)[0], np.where(folds == k)[0]
            st = np.unique(g[tr_all])
            if len(st) >= 5:
                vs = rng.choice(st, max(1, int(round(0.15 * len(st)))), replace=False)
                va = tr_all[np.isin(g[tr_all], vs)]
            else:
                va = rng.choice(tr_all, max(1, int(0.15 * len(tr_all))), replace=False)
            tr = np.setdiff1d(tr_all, va)
            log(f"{tag} fold{k} train={len(tr)} val={len(va)} test={len(te)}")
            p, h = train_fold(adapter, init, items, y, kind, nout, tr, va, te, a_cli.seed + int(k), log, dev, use_bf16)
            P[te] = p * sd + mu if kind == "reg" else p
            hists.append(h)

        m = compute_metrics(kind, yraw, P, d["study"].values)
        np.save(out_dir / f"{tag}.oof.npy", P.astype(np.float32))
        rec = dict(
            model=a_cli.model,
            task=task,
            split="grp",
            n=int(len(d)),
            n_total=int(n_total),
            n_train=int(n_train),
            classes=classes,
            accum=int(adapter.accum),
            bb_lr=float(adapter.bb_lr),
            val_hist=hists,
            minutes=round((time.time() - t0) / 60.0, 2),
            **m,
        )
        json.dump(rec, open(json_p, "w"), indent=2)
        log(f"{tag} DONE in {rec['minutes']:.1f} min | main={rec['main']:.4f} | {m}")
        lf.close()


if __name__ == "__main__":
    main()
