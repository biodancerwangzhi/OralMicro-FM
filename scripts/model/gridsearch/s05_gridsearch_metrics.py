"""Table S5 metrics: label-free selection metrics of one checkpoint, on the pretraining validation runs only.

usage: python s05_gridsearch_metrics.py --run RUN_DIR [--ckpt last] [--mask-p 0.15] [--no-r2] --json OUT.json

  val_loss / val_acc : masked-taxon loss and top-1 accuracy with --mask-p for every model (the mask of a run is
                       fixed by its row, as in c02_pretrain.evaluate), so models trained with different mask
                       ratios are compared under one protocol.
  r2_species_val     : 5-fold ridge R2 of the species clr profile from the frozen mean-pooled embedding
                       (no masking; recipe of goal_judge.r2_species, but on the validation runs and corpus counts).
No benchmark file is read.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import Corpus  # noqa: E402
from model import OralFM, collate, n_params  # noqa: E402
from c02_pretrain import ROOT, RunSet, collate_con, evaluate, get_args, make_encoder, model_kw  # noqa: E402


def r2_species_val(C, E, rows, prev=0.001, seed=0):
    sp = np.where(C.is_species)[0]
    col = np.full(C.V, -1); col[sp] = np.arange(len(sp))
    present = np.bincount(C.tok[C.cnt > 0], minlength=C.V).astype(np.float64) / len(C.runs)
    X = np.zeros((len(rows), len(sp)), np.float64)
    for i, r in enumerate(rows):
        t, c = C.run_tokens(int(r)); m = C.is_species[t]
        np.add.at(X[i], col[t[m]], c[m])
    L = np.log(X + 0.5); Y = (L - L.mean(1, keepdims=True))[:, present[sp] >= prev]
    best = -np.inf
    for al in (1, 10, 100, 1000):
        P = np.zeros_like(Y)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(E):
            sc = StandardScaler().fit(E[tr])
            P[te] = Ridge(alpha=al).fit(sc.transform(E[tr]), Y[tr]).predict(sc.transform(E[te]))
        res = ((Y - P) ** 2).sum(0); tot = ((Y - Y.mean(0)) ** 2).sum(0)
        best = max(best, float((tot - res).sum() / tot.sum()))
    return best, int(Y.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="last", choices=["best", "last"])
    ap.add_argument("--mask-p", type=float, default=0.15); ap.add_argument("--no-r2", action="store_true")
    ap.add_argument("--json", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ck = torch.load(Path(a.run) / f"{a.ckpt}.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", Path(a.run).name])
    vars(args).update(ck["args"])
    if not os.path.isdir(args.corpus):
        args.corpus = str(ROOT / "data/preprocess/corpus" / Path(args.corpus).name)
    assert args.obj == "mlm", "the fixed protocol is defined for masked-taxon models"
    trained_mask = args.mask_p
    args.mask_p = a.mask_p
    C = Corpus(args.corpus)
    R = C.runs
    va = np.where((R.qc == 1).to_numpy() & (R.split == "val").to_numpy())[0]
    assert len(va) <= args.val_max, "validation subsampling is not reproduced here"
    enc = make_encoder(C, args, train=False)
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
                   max_len=args.max_len, drop=args.drop, hier=not args.no_hier,
                   n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False),  # extra heads (same as c03_embed)
                   **model_kw(args))
    model.load_state_dict(ck["model"]); model.to(dev).eval()
    bf16 = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)) if dev.type == "cuda" \
        else (lambda: torch.autocast("cpu", enabled=False))
    dl = DataLoader(RunSet(enc, va, args, False), batch_size=args.batch, shuffle=False, collate_fn=collate_con)
    v = evaluate(model, dl, args, enc.has_bin, dev, amp)
    model.eval()
    r = {"run": str(a.run), "ckpt": a.ckpt, "step": ck["step"], "n_val": int(len(va)),
         "params_M": round(n_params(model) / 1e6, 2), "mask_p_trained": trained_mask, "mask_p_protocol": a.mask_p,
         "val_loss": v["val_tok"], "val_acc": v["val_acc"], "eff_rank": v["eff_rank"]}
    if not a.no_r2:
        E = np.zeros((len(va), args.d), np.float32)
        with torch.no_grad():
            for s in range(0, len(va), 64):
                b = collate([enc.encode(int(i)) for i in va[s:s + 64]])
                b = {k: x.to(dev) for k, x in b.items()}
                with amp():
                    E[s:s + 64] = model.pool(model(b), b)["mean"].float().cpu().numpy()
        r["r2_species_val"], r["r2_n_species"] = r2_species_val(C, E, va)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(a.json, "w"), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
