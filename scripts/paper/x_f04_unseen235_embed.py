"""Step 1: Extract frozen OralMicro-FM embeddings for all 14,869 runs in the 235 completely unseen BioProjects."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/mnt/e/OralMicro-FM")
sys.path.insert(0, str(ROOT / "scripts/model"))
from c02_pretrain import get_args, make_encoder, model_kw  # noqa: E402
from data import Corpus  # noqa: E402
from model import OralFM, collate  # noqa: E402

TASKS = ["perio", "caries", "oscc", "ibd", "covid", "hiv", "site", "sex", "age"]


def main():
    t0 = time.time()
    torch.set_num_threads(20)
    runs_df = pd.read_csv(ROOT / "data/preprocess/corpus/16S_subj_v1/runs.tsv", sep="\t", dtype=str)
    qc = runs_df[runs_df["qc"] == "1"]
    pre_studies = set(qc[qc["split"].isin(["train", "val"])]["study"].unique())
    ho_studies = set(qc[qc["split"] == "heldout"]["study"].unique())
    unseen_studies = ho_studies - pre_studies

    tdir = ROOT / "data/preprocess/bench/tasks"
    unseen_runs = set()
    for t in TASKS:
        df = pd.read_csv(tdir / f"{t}.tsv", sep="\t", dtype=str)
        unseen_runs.update(df[df["study"].isin(unseen_studies)]["run"].tolist())
    unseen_runs = sorted(unseen_runs)

    ck = torch.load(ROOT / "models/oralmicro_fm/best.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", "d512_l12_h8"])
    vars(args).update(ck["args"])
    C = Corpus(str(ROOT / "data/preprocess/corpus/16S_subj_v1"))
    enc = make_encoder(C, args, train=False)

    model = OralFM(
        C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
        max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal",
        n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False), **model_kw(args),
    )
    model.load_state_dict(ck["model"])
    model.eval()

    rows = [C.row_of[r] for r in unseen_runs]
    # Encode all samples and sort by length to avoid padding waste on CPU
    items = [enc.encode(int(r)) for r in rows]
    lens = np.array([len(x["id"]) for x in items])
    order = np.argsort(lens)

    E = np.zeros((len(rows), args.d), dtype=np.float32)
    bs = 64
    with torch.no_grad():
        for k in range(0, len(order), bs):
            idx = order[k : k + bs]
            b = collate([items[i] for i in idx])
            z = model.pool(model(b), b)["mean"]
            E[idx] = z.float().numpy()
            if (k // bs) % 40 == 0:
                print(f"  embedded {min(k + bs, len(order))}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)

    out_dir = ROOT / "runs_paper/f04"
    np.save(out_dir / "unseen235_oralfm_emb.npy", E)
    (out_dir / "unseen235_runs.txt").write_text("\n".join(unseen_runs) + "\n")
    print(f"DONE embedding {len(unseen_runs)} runs in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
