"""Write embeddings of a pretrained model for a benchmark, then evaluate with scripts/paper/bench/probe.py.

Reads BENCH_DIR/data/feat/runs.txt (same rule as benchlib: BENCH_DIR unset -> ~/OralMicro-FM/bench) and writes
BENCH_DIR/emb/<tag>_<pool>.npy (row-aligned to runs.txt) for pool = mean, cls (+ last for causal models).
Runs missing from the corpus get a zero row and are listed in <tag>_missing.txt.
Encoding is deterministic (no masking, no random degrade / tech drop); the region filter follows training.

usage: python c03_embed.py --name base [--ckpt best] [--tag fm_base]
       BENCH_DIR=~/OralMicro-FM/bench/mgnify python c03_embed.py --name base
then:  cd ../paper/bench && python probe.py --feats emb:fm_base_mean --splits grp,grp1,grp2,grp3,grp4

--add-clr appends a clr side-branch to the pooled embedding (E8 formalisation). With tag T it writes
  T_mean.npy      = mean pooling || clr   <- the candidate (judge2-compatible name)
  T_mean_fm.npy   = mean pooling only     <- control A
  T_clr.npy       = clr only              <- control B
  Counts always come from BENCH_FEAT/<kind>_counts.npz (the corpus token view is region-truncated).
  --clr-source corpus (default): prevalence mask from the pretraining corpus (name-matched, all its runs).
  --clr-source bench: prevalence mask from the bench runs; reproduces prereg/make_feats.py (MGnify).
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Corpus
from model import OralFM, collate
from c02_pretrain import ROOT, get_args, make_encoder, model_kw
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
BD = bench_data(B)
FEAT = os.environ.get("BENCH_FEAT", f"{BD}/feat")
EMB = os.environ.get("BENCH_EMB", f"{B}/emb")


def build_clr(C, runs, rows, feat_dir, kind, source, prev):
    """clr (log(x+0.5) minus the row mean) of the bench runs, columns = feat_dir/<kind>_names.txt.
    Counts always come from feat_dir/<kind>_counts.npz (the full, region-agnostic table): the corpus
    tokens.npz view folds species into "Genus (unresolved)" outside their resolvable region and truncates
    each run to max_len taxa, so it is NOT a faithful composition.
    source=corpus: the prevalence mask is computed over ALL corpus runs (name-matched tokens), so no test
    fold enters the feature-selection statistics.
    source=bench : mask over the bench rows (used when the taxonomy has no corpus names, e.g. MGnify);
    this reproduces bench/scripts/prereg/make_feats.py (archived) exactly."""
    names = [l.rstrip("\n") for l in open(f"{feat_dir}/{kind}_names.txt") if l.strip()]
    n, ncol = len(runs), len(names)
    z = np.load(f"{feat_dir}/{kind}_counts.npz")
    shape = tuple(z["shape"])
    assert shape[0] == n, f"{kind}_counts rows {shape[0]} != runs {n}"
    X = np.zeros(shape, np.float64)  # bench counts are row-aligned to runs.txt
    X[np.repeat(np.arange(shape[0]), np.diff(z["indptr"])), z["indices"]] = z["data"]
    if source == "corpus":
        cid = dict(zip(C.vocab.name, C.vocab.id))
        ids = np.array([cid.get(x, -1) for x in names], np.int64)
        miss = int((ids < 0).sum())
        if miss:
            print(f"add-clr: {miss}/{ncol} {kind} names absent from the corpus vocab (bench mask for them)",
                  flush=True)
        present = np.bincount(C.tok[C.cnt > 0], minlength=C.V).astype(np.float64) / len(C.runs)
        pres = (X > 0).mean(0)
        pres[ids >= 0] = present[ids[ids >= 0]]
    else:
        pres = (X > 0).mean(0)
    keep = pres >= prev
    L = np.log(X + 0.5)                       # mean over ALL columns (same convention as make_feats.py)
    return (L - L.mean(1, keepdims=True))[:, keep].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--ckpt", default="best", choices=["best", "last"]); ap.add_argument("--tag", default="")
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--device", default="cuda")
    ap.add_argument("--add-clr", action="store_true")
    ap.add_argument("--clr-kind", default="auto", choices=["auto", "species", "genus"])
    ap.add_argument("--clr-source", default="corpus", choices=["corpus", "bench"])
    ap.add_argument("--clr-prev", type=float, default=0.001)
    a = ap.parse_args()
    ck = torch.load(Path(a.out) / a.name / f"{a.ckpt}.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", a.name])
    vars(args).update(ck["args"])
    if not os.path.isdir(args.corpus):  # trained on another machine (e.g. Cloud Studio /root): use this one's corpus
        args.corpus = str(ROOT / "data/preprocess/corpus" / Path(args.corpus).name)
    C = Corpus(args.corpus)
    enc = make_encoder(C, args, train=False)
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
                   max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal",
                   n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False),
                   **model_kw(args))
    model.load_state_dict(ck["model"]); model.to(dev).eval()

    runs = [l.strip() for l in open(f"{FEAT}/runs.txt") if l.strip()]
    rows = np.array([C.row_of.get(r, -1) for r in runs])
    have = np.where(rows >= 0)[0]
    pools = ["mean", "cls"] + (["last"] if args.obj == "causal" else [])
    E = {p: np.zeros((len(runs), args.d), np.float32) for p in pools}
    with torch.no_grad():
        for s in range(0, len(have), a.batch):
            idx = have[s:s + a.batch]
            b = collate([enc.encode(int(rows[i])) for i in idx])
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = model.pool(model(b), b)
            for p in pools:
                E[p][idx] = z[p].float().cpu().numpy()
    tag = a.tag or f"fm_{a.name}"
    os.makedirs(EMB, exist_ok=True)
    if a.add_clr:
        kind = a.clr_kind
        if kind == "auto":
            kind = "species" if os.path.exists(f"{FEAT}/species_names.txt") else "genus"
        clr = build_clr(C, runs, rows, FEAT, kind, a.clr_source, a.clr_prev)
        np.save(f"{EMB}/{tag}_clr.npy", clr)
        for p in pools:
            np.save(f"{EMB}/{tag}_{p}.npy", E[p])
        np.save(f"{EMB}/{tag}_mean_fm.npy", E["mean"])
        np.save(f"{EMB}/{tag}_mean.npy", np.hstack([E["mean"], clr]).astype(np.float32))
        print(f"{tag}: clr {clr.shape[1]} dims from {a.clr_source}/{kind} -> "
              f"{EMB}/{tag}_mean.npy = mean pooling || clr", flush=True)
    for p in pools:
        if not a.add_clr:
            np.save(f"{EMB}/{tag}_{p}.npy", E[p])
    miss = [runs[i] for i in np.where(rows < 0)[0]]
    if miss:
        open(f"{EMB}/{tag}_missing.txt", "w").write("\n".join(miss) + "\n")
    print(f"{tag}: {len(have):,}/{len(runs):,} runs embedded, {len(miss)} missing (zero rows) -> "
          + ", ".join(f"{EMB}/{tag}_{p}.npy" for p in pools), flush=True)


if __name__ == "__main__":
    main()
