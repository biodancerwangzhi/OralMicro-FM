"""把预训练没见过的样本（16S 留出 qc=1，59,530 条；WGS_985_test qc=1，5,769 条）的四层模型输出一次算完存盘。不训练。

每条 run 存：
  层 2  样本向量（mean / cls 池化）                                         z_mean.npy, z_cls.npy, runs.parquet
  层 1  每个分类单元的上下文向量（最后一层，fp16）+ 每行元数据                  H_final.f16.npy, tokens.parquet
  层 3  每个种单独遮住、其余可见时真种的 log p、名次、熵、模型首猜              mlm.parquet（每种一行）
        以及每条 run 的伪对数似然（pll_mean，"典型性"）                       runs.parquet 里的 pll_mean/top1/top10
  层 1 对照  上下文无关向量（token + 属 embedding）                          static.parquet
层 4（手动改样本）要先挑样本和改法，不在这里算。

usage (LAN, env fm-bench):
  python scripts/paper/x_heldout_dump.py --out /mnt/data/oralfm/interp/heldout_v1 [--set s16|wgs|s16q0|all] [--chunk 2000]
  s16q0 = 1,273 heldout runs with qc=0 (low depth), control set for typicality; not part of "all"
断点续跑：每个 chunk 写成 parts/<set>_<k>.npz/.parquet，已存在就跳过；最后 merge 成上面的文件。
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CORPUS  # noqa: E402
import oralmicro_fm as ofm  # noqa: E402
from oralmicro_fm import analysis as A  # noqa: E402
from oralmicro_fm.data import Corpus  # noqa: E402

SETS = {"s16": (CORPUS / "16S_subj_v1", "heldout", 1), "wgs": (CORPUS / "WGS_985_test", "test", 1),
        "s16q0": (CORPUS / "16S_subj_v1", "heldout", 0)}   # s16q0 = heldout runs that failed qc (low depth), control set


def dump_set(fm, name, out, chunk):
    cdir, split, qc = SETS[name]
    C = Corpus(cdir)
    R = C.runs
    rows = np.where(((R.qc == qc) & (R.split == split)).to_numpy())[0]
    A.encoder(fm, C)
    parts = out / "parts"; parts.mkdir(parents=True, exist_ok=True)
    n_chunk = (len(rows) + chunk - 1) // chunk
    print(f"[{name}] {len(rows)} runs, {n_chunk} chunks", flush=True)
    for k in range(n_chunk):
        p = parts / f"{name}_{k:03d}"
        if (p.with_suffix(".done")).exists():
            continue
        t0 = time.time()
        r = rows[k * chunk:(k + 1) * chunk]
        zm = ofm.embed_corpus(fm, C, r, pool="mean")
        zc = ofm.embed_corpus(fm, C, r, pool="cls")
        meta, H = A.token_states(fm, C, r, dtype=np.float16)
        tr = meta.attrs["n_truncated"]
        per_tax, per_run = A.mlm_scores(fm, C, r)
        np.savez(p.with_suffix(".npz"), rows=r, z_mean=zm, z_cls=zc, H=H[-1])
        meta.to_parquet(p.with_suffix(".tok.parquet"))
        per_tax.to_parquet(p.with_suffix(".mlm.parquet"))
        per_run["n_truncated"] = per_run.run.map(tr).fillna(0).astype(int)
        per_run.to_parquet(p.with_suffix(".run.parquet"))
        p.with_suffix(".done").touch()
        print(f"[{name}] chunk {k + 1}/{n_chunk} {len(r)} runs {len(meta)} tokens {time.time() - t0:.0f}s", flush=True)
    merge(name, out, n_chunk, R)


def merge(name, out, n_chunk, R):
    parts = out / "parts"
    d = out / name; d.mkdir(exist_ok=True)
    P = [parts / f"{name}_{k:03d}" for k in range(n_chunk)]
    zs = [np.load(p.with_suffix(".npz")) for p in P]
    np.save(d / "z_mean.npy", np.concatenate([z["z_mean"] for z in zs]))
    np.save(d / "z_cls.npy", np.concatenate([z["z_cls"] for z in zs]))
    n = sum(len(z["H"]) for z in zs)
    H = np.lib.format.open_memmap(d / "H_final.f16.npy", "w+", np.float16, (n, zs[0]["H"].shape[1]))
    o = 0
    for z in zs:
        H[o:o + len(z["H"])] = z["H"]; o += len(z["H"])
    H.flush(); del H
    rows = np.concatenate([z["rows"] for z in zs])
    run = pd.concat([pd.read_parquet(p.with_suffix(".run.parquet")) for p in P], ignore_index=True)
    assert (run.row.to_numpy() == rows).all()
    run = run.merge(R[["run", "study", "depth", "n_tok", "region", "platform", "mode"]], on="run", how="left")
    run.to_parquet(d / "runs.parquet")
    pd.concat([pd.read_parquet(p.with_suffix(".tok.parquet")) for p in P], ignore_index=True).to_parquet(d / "tokens.parquet")
    pd.concat([pd.read_parquet(p.with_suffix(".mlm.parquet")) for p in P], ignore_index=True).to_parquet(d / "mlm.parquet")
    print(f"[{name}] merged: {len(run)} runs, {n} token rows -> {d}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="all", choices=["all", *SETS])
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fm = ofm.load_pretrained()
    A.static_vectors(fm).to_parquet(out / "static.parquet")
    json.dump({"model": "oralmicro_fm-v1", "args": {k: v for k, v in fm.args.items() if isinstance(v, (int, float, str, bool))},
               "amp": "bf16 autocast", "mlm": "one species masked at a time, all others visible"},
              open(out / "info.json", "w"), indent=1)
    for s in (["s16", "wgs"] if a.set == "all" else [a.set]):
        dump_set(fm, s, out, a.chunk)


if __name__ == "__main__":
    main()
