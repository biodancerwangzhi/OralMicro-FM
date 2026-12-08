"""oralmicro-fm fetch | embed"""
import argparse, sys

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="oralmicro-fm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the model into the local cache (or copy it from --source)")
    f.add_argument("--model", default=None); f.add_argument("--source", default=None)
    f.add_argument("--verify", action="store_true")
    e = sub.add_parser("embed", help="species count table (run, hmt, species, count) -> embeddings")
    e.add_argument("table"); e.add_argument("-o", "--out", required=True, help=".parquet / .tsv / .npy")
    e.add_argument("--runs", help="run metadata tsv (run, region, platform, mode)")
    e.add_argument("--model", default=None); e.add_argument("--device", default="auto")
    e.add_argument("--batch", type=int, default=128)
    a = ap.parse_args(argv)

    from . import hub
    name = a.model or hub.DEFAULT
    if a.cmd == "fetch":
        print(hub.model_path(name, source=a.source, verify=a.verify))
        return
    from .pretrained import load_pretrained, embed
    t = pd.read_csv(a.table, sep="\t", keep_default_na=False, dtype={"hmt": str})
    runs = pd.read_csv(a.runs, sep="\t", keep_default_na=False) if a.runs else None
    E, rep = embed(t, runs, model=load_pretrained(name, device=a.device), batch=a.batch, return_report=True)
    print(rep, file=sys.stderr)
    if a.out.endswith(".npy"):
        import numpy as np
        np.save(a.out, E.to_numpy())
        open(a.out[:-4] + ".runs.txt", "w").write("\n".join(E.index) + "\n")
    elif a.out.endswith(".parquet"):
        E.columns = E.columns.astype(str); E.to_parquet(a.out)
    else:
        E.to_csv(a.out, sep="\t")


if __name__ == "__main__":
    main()
