"""A3 full finetuning, identical recipe for all models (run in the model's own env).

usage: finetune.py --model mgm|wp6m|wp45m|wp170m|mgm2small|... --tasks perio,caries --split grp
Recipe: backbone lr 5e-5, head lr 1e-3, AdamW wd 0.01, 5% warmup + linear decay, bf16 autocast,
batch 32, <=10 epochs, early stop on val loss (patience 2), val = 15% of training studies
(random 15% if <5 training studies). Head: dropout 0.1 + linear on the model's native pooling.
Models in ACCUM run each batch of 32 as ACCUM micro-batches (same effective batch, fits 16 GB GPU).
Output: results/ft/<model>__<task>__<split>.oof.npy + .json (metrics computed later by summarize.py)
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch import
import argparse, json, sys, time, math, numpy as np, pandas as pd, torch, torch.nn as nn
from benchlib import load_runs, load_counts, load_names, FEAT, RES, B, BD, MODELS, PHYLUM_OLD, TASKS_DIR, kind_of, fold_col

OUT = f"{RES}/ft"; os.makedirs(OUT, exist_ok=True)
RUNS = {r: i for i, r in enumerate(load_runs())}
DEV = "cuda"
ACCUM = {"wp170m": 4}  # gradient accumulation steps; wp170m OOMs on site at micro-batch 16 (len 512)


# ---------------------------------------------------------------- model adapters
class Adapter:
    """inputs(rows) -> list of per-sample dicts; collate(list) -> batch; encode(batch) -> pooled (B,H)."""


def mgm_adapter():
    from transformers import GPT2Model
    from mgm.CLI.CLI_utils import find_pkg_resource
    from mgm.src.utils import CustomUnpickler
    from mgm.src.MicroCorpus import MicroCorpus
    gn = load_names("genus")
    lin = pd.read_csv(f"{FEAT}/genus_lineage.tsv", sep="\t", keep_default_na=False)
    tok = pd.Series(["g__" + g.replace(" ", "_") for g in gn])
    ok = (~lin.placeholder.astype(str).eq("True").values & (gn != "Unassigned")
          & tok.str.fullmatch(r"g__[A-Za-z0-9_]+").values)
    with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
        tk = CustomUnpickler(f).load()
    X = load_counts("genus")
    abu = pd.DataFrame(X[:, ok], index=list(RUNS), columns=tok[ok].values)
    corpus = MicroCorpus(tokenizer=tk, abu=abu, max_len=512, preprocess=True)
    pos = {r: i for i, r in enumerate(corpus.data.index)}
    T, pad = corpus.tokens, tk.pad_token_id
    a = Adapter()
    a.hidden = 256
    a.backbone = GPT2Model.from_pretrained(find_pkg_resource("resources/general_model"))
    a.items = lambda runs: [T[pos[r]][T[pos[r]] != pad] for r in runs]

    def collate(b):
        L = max(len(x) for x in b)
        ids = torch.full((len(b), L), pad); am = torch.zeros((len(b), L), dtype=torch.long)
        for i, x in enumerate(b): ids[i, :len(x)] = x; am[i, :len(x)] = 1
        return {"input_ids": ids, "attention_mask": am}
    a.collate = collate

    def encode(bt):
        h = a.backbone(**bt).last_hidden_state
        return h[torch.arange(len(h)), bt["attention_mask"].sum(1) - 1]  # last token (as GPT2ForSeqCls)
    a.encode = encode
    return a


def wp_adapter(size):
    from transformers import AutoModel
    from waypoint_bio.tokenizer import load_tokenizer
    from waypoint_bio.dataset import try_load_token_std_means
    from waypoint_bio.models import _pool
    from wp_tokens import build_sequences
    mdir = f"{MODELS}/Waypoint_hf/Waypoint-{size}"
    tk = load_tokenizer(mdir)
    seqs = build_sequences(tk, try_load_token_std_means(mdir), load_counts("genus"))
    a = Adapter()
    a.backbone = AutoModel.from_pretrained(mdir, trust_remote_code=True)
    a.hidden = a.backbone.config.hidden_size
    a.items = lambda runs: [torch.tensor(seqs[RUNS[r]]) for r in runs]

    def collate(b):
        L = max(len(x) for x in b)
        ids = torch.full((len(b), L), tk.pad_token_id); am = torch.zeros((len(b), L), dtype=torch.long)
        for i, x in enumerate(b): ids[i, :len(x)] = x; am[i, :len(x)] = 1
        return {"input_ids": ids, "attention_mask": am}
    a.collate = collate
    a.encode = lambda bt: _pool(a.backbone(**bt).last_hidden_state, bt["attention_mask"], "last_token")
    return a


def mgm2_adapter(size):
    M = f"{MODELS}/MGM2"; sys.path.insert(0, M); sys.path.insert(0, f"{M}/scripts")
    import extract_community_embeddings as ece
    from src.configs.Config import MGM2Config
    from src.data.utils import load_preprocessed_data
    mdir = f"{MODELS}/MGM2_hf/models/{size}"
    config = MGM2Config.load(f"{mdir}/config.json")
    data = load_preprocessed_data(f"{BD}/mgm2/base.pkl")
    ntv3 = ece._resolve_embedding_path(data, __import__("pathlib").Path(f"{BD}/mgm2/base.pkl"), None)
    loader = ece.build_inference_loader(config, data, ntv3, 1, 0, False)
    ds, coll = loader.dataset, loader.collate_fn
    pos = {str(s): i for i, s in enumerate(data["samples"])}
    ckpt = next(p for p in (f"{mdir}/last.ckpt", f"{mdir}/model.ckpt", f"{mdir}/checkpoints/last.ckpt")
                if os.path.exists(p))
    module = ece.load_model(__import__("pathlib").Path(ckpt), config, torch.device("cpu"))
    a = Adapter()
    a.backbone = module.model
    for p in a.backbone.parameters(): p.requires_grad_(True)
    a.hidden = config.model.hidden_size
    a.items = lambda runs: [ds[pos[r]] for r in runs]
    keys = ("input_ids", "embeddings", "abundance_values", "attention_mask")
    a.collate = lambda b: {k: v for k, v in coll(b).items() if k in keys}
    a.encode = lambda bt: a.backbone(**bt)["cls_hidden"]
    return a


def oralfm_adapter(runname):
    """Our OralMicro-FM (scripts/model; c_model_pretraining was merged into it 11-28). Name: oralfm_<run>, e.g. oralfm_comb_rsd.

    Inputs are the corpus token view (same as c03_embed.py, deterministic: no masking/degrade),
    pooled with mean over taxa. Runs absent from the corpus are dropped (see run()).
    """
    HERE = os.path.expanduser("~/OralMicro-FM")
    sys.path.insert(0, f"{HERE}/scripts/model")
    from model import OralFM, collate as ofm_collate
    from data import Corpus
    from c02_pretrain import get_args, make_encoder
    ck = torch.load(f"{HERE}/runs/{runname}/best.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", runname]); vars(args).update(ck["args"])
    if not os.path.isdir(args.corpus):  # checkpoint from another machine: use this machine's corpus
        args.corpus = f"{HERE}/data/preprocess/corpus/{os.path.basename(args.corpus)}"
    C = Corpus(args.corpus)
    enc = make_encoder(C, args, train=False)
    backbone = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads,
                      ff=args.ff, max_len=args.max_len, drop=0.0, hier=not args.no_hier,
                      causal=args.obj == "causal", n_study=ck.get("n_study", 0), film=args.film,
                      bow=getattr(args, "bow", False))
    backbone.load_state_dict(ck["model"])
    a = Adapter()
    a.backbone = backbone
    a.hidden = args.d
    a.present = set(C.row_of)
    a.items = lambda runs: [enc.encode(int(C.row_of[r])) for r in runs]
    a.collate = ofm_collate
    a.encode = lambda bt: a.backbone.pool(a.backbone(bt), bt)["mean"]
    return a


def get_adapter(name):
    if name == "mgm": return mgm_adapter()
    if name.startswith("wp"): return wp_adapter(name[2:])
    if name.startswith("mgm2"): return mgm2_adapter(name[4:])
    if name.startswith("oralfm_"): return oralfm_adapter(name[len("oralfm_"):])
    raise ValueError(name)


# ---------------------------------------------------------------- training
class Net(nn.Module):
    def __init__(self, a, nout):
        super().__init__()
        self.a = a; self.backbone = a.backbone
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(a.hidden, nout))

    def forward(self, bt):
        return self.head(self.a.encode(bt).float())


def batches(items, y, idx, bs, a, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        bt = {k: v.to(DEV) for k, v in a.collate([items[i] for i in j]).items()}
        yield j, bt, torch.as_tensor(y[j]).to(DEV)


def train_fold(a, init, items, y, kind, nout, tr, va, te, seed, log, accum=1):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    a.backbone.load_state_dict(init)
    net = Net(a, nout).to(DEV)
    opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": 5e-5},
                             {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    E, bs = 10, 32
    mb = math.ceil(bs / accum)
    steps = E * math.ceil(len(tr) / bs); warm = max(1, int(0.05 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    lossf = nn.MSELoss() if kind == "reg" else nn.CrossEntropyLoss()
    best, bad, best_state, hist = 1e9, 0, None, []

    def evaluate(idx):
        net.eval(); outs, L = [], 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j, bt, yy in batches(items, y, idx, 128 // accum, a, False, rng):
                o = net(bt).float(); o = o[:, 0] if kind == "reg" else o
                L += lossf(o, yy).item() * len(j); outs.append(o.cpu())
        o = torch.cat(outs)
        return L / len(idx), (o.numpy() if kind == "reg" else torch.softmax(o, 1).numpy())

    for ep in range(E):
        net.train(); t0 = time.time()
        for j, bt, yy in batches(items, y, tr, bs, a, True, rng):
            opt.zero_grad()
            for s in range(0, len(j), mb):  # one pass when accum == 1
                sub = {k: v[s:s + mb] for k, v in bt.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(sub).float()
                # weight by micro-batch size so the summed gradient equals the full-batch mean loss
                loss = lossf(o[:, 0] if kind == "reg" else o, yy[s:s + mb]) * len(o) / len(j)
                loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        vl, _ = evaluate(va); hist.append(vl)
        log(f"  ep{ep} val_loss {vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}  # keep off GPU
        else:
            bad += 1
            if bad >= 2: break
    net.load_state_dict(best_state)
    _, P = evaluate(te)
    del net, opt; torch.cuda.empty_cache()
    return P, hist


def run(model, tasks, split, seed=0):
    if all(os.path.exists(f"{OUT}/{model}__{t}__{split}.json") for t in tasks):
        print("skip", model, "(all tasks done)"); return   # before get_adapter: loading a model can take minutes
    a = get_adapter(model)
    init = {k: v.detach().clone() for k, v in a.backbone.state_dict().items()}
    nparam = sum(p.numel() for p in a.backbone.parameters())
    for task in tasks:
        tag = f"{model}__{task}__{split}"
        if os.path.exists(f"{OUT}/{tag}.json"):
            print("skip", tag); continue
        lf = open(f"{OUT}/{tag}.log", "w")
        log = lambda s: (lf.write(s + "\n"), lf.flush(), print(s, flush=True))
        d = pd.read_csv(f"{TASKS_DIR}/{task}.tsv", sep="\t", dtype={"y": str})
        present = getattr(a, "present", None)
        if present is not None and not d.run.isin(present).all():
            keep = d.run.isin(present).values
            log(f"drop {int((~keep).sum())}/{len(d)} runs not in the pretraining corpus")
            d = d[keep].reset_index(drop=True)
        kind = kind_of(task)
        if kind == "reg":
            yraw = d.y.astype(float).values; mu, sd = yraw.mean(), yraw.std()
            y = ((yraw - mu) / sd).astype(np.float32); classes = None; nout = 1
        else:
            classes = sorted(d.y.unique()); y = d.y.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)
            nout = len(classes)
        items = a.items(d.run.tolist())
        folds = d[fold_col(split)].values
        g = (d.split_group if "split_group" in d else d.study).values  # validation studies: whole groups
        P = np.zeros(len(d)) if kind == "reg" else np.zeros((len(d), nout))
        hists, t0 = [], time.time()
        rng = np.random.default_rng(seed)
        for k in np.unique(folds):
            tr_all, te = np.where(folds != k)[0], np.where(folds == k)[0]
            st = np.unique(g[tr_all])
            if split.startswith("grp") and len(st) >= 5:
                vs = rng.choice(st, max(1, int(round(0.15 * len(st)))), replace=False)
                va = tr_all[np.isin(g[tr_all], vs)]
            else:
                va = rng.choice(tr_all, int(0.15 * len(tr_all)), replace=False)
            tr = np.setdiff1d(tr_all, va)
            log(f"{tag} fold{k} train {len(tr)} val {len(va)} test {len(te)}")
            p, h = train_fold(a, init, items, y, kind, nout, tr, va, te, seed + int(k), log, ACCUM.get(model, 1))
            P[te] = p * sd + mu if kind == "reg" else p; hists.append(h)
        np.save(f"{OUT}/{tag}.oof.npy", P.astype(np.float32))
        json.dump(dict(model=model, task=task, split=split, n=len(d), nparam=nparam, classes=classes, accum=ACCUM.get(model, 1),
                       val_hist=hists, minutes=(time.time() - t0) / 60), open(f"{OUT}/{tag}.json", "w"))
        log(f"{tag} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", default="grp")
    a = ap.parse_args()
    run(a.model, a.tasks.split(","), a.split)
