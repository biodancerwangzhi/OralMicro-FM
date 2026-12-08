"""探索性诊断（11-18）：hybrid 选定格为什么在 9 任务探针上低于种级选定格。不是正式结果，不改任何官方设定。

1. 池化稀释：同一次前向，分别只平均种级 token、只平均属级（Genus|unresolved）token。
   写 BENCH_DIR/emb/<tag>_spmean.npy、<tag>_gnmean.npy（<tag>_mean 已有，不重写）。
2. 截断：每个 bench run 编码后的 taxon 位置数、是否被 max_len 截掉、属级 token 占的读数比例；
   hybrid 和种级两种编码各算一遍，写 <out>/x_hybrid_pool_diag_<tag>.tsv 和汇总 json。
事先写定的读法（看分数之前）：spmean 的 9 任务 grp 均值如果追到种级选定格 0.6793 的 0.005 以内，
就说稀释能解释大部分差距；如果仍和 hybrid mean（0.6596）相差不到 0.005，稀释不是主因。

usage (LAN): python x_hybrid_pool_diag.py --out runs_paper/gs_hybrid/s2 --name d512_l8_h8_lr0.0005_m0.3 --tag fm_hyb_sel
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOTP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOTP / "scripts/model"))
from data import Corpus  # noqa: E402
from model import OralFM, collate  # noqa: E402
from c02_pretrain import ROOT, get_args, make_encoder, model_kw  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
BD = bench_data(B)


def load(out, name, ckpt):
    ck = torch.load(ROOT / out / name / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    args = get_args(["--name", name]); vars(args).update(ck["args"])
    if not os.path.isdir(args.corpus):
        args.corpus = str(ROOT / "data/preprocess/corpus" / Path(args.corpus).name)
    return ck, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="last"); ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    ck, args = load(a.out, a.name, a.ckpt)
    C = Corpus(args.corpus)
    enc = make_encoder(C, args, train=False)
    model = OralFM(C.V, C.to_genus, enc.n_bin_ids, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
                   max_len=args.max_len, drop=0.0, hier=not args.no_hier, causal=args.obj == "causal",
                   n_study=ck.get("n_study", 0), film=args.film, bow=getattr(args, "bow", False), **model_kw(args))
    model.load_state_dict(ck["model"]); dev = torch.device("cuda"); model.to(dev).eval()
    assert args.tax == "hybrid", args.tax
    sp_args = get_args(["--name", a.name]); vars(sp_args).update(ck["args"]); sp_args.tax = "species"
    sp_args.corpus = args.corpus
    enc_sp = make_encoder(C, sp_args, train=False)
    is_sp = torch.from_numpy(C.is_species).to(dev); is_gn = torch.from_numpy(C.kind == "genus").to(dev)

    runs = [l.strip() for l in open(f"{BD}/feat/runs.txt") if l.strip()]
    rows = np.array([C.row_of.get(r, -1) for r in runs]); have = np.where(rows >= 0)[0]
    E = {p: np.zeros((len(runs), args.d), np.float32) for p in ("spmean", "gnmean")}
    st = []
    with torch.no_grad():
        for s in range(0, len(have), a.batch):
            idx = have[s:s + a.batch]
            items = [enc.encode(int(rows[i])) for i in idx]
            b = {k: v.to(dev) for k, v in collate(items).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(b)
            h = h.float(); tax = b["is_tax"]
            for p, m in (("spmean", is_sp), ("gnmean", is_gn)):
                w = (tax & m[b["id"]]).unsqueeze(-1).float()
                E[p][idx] = ((h * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()
            for i, it in zip(idx, items):
                r = int(rows[i]); lo, hi = C.offsets[r], C.offsets[r + 1]
                tok, cnt = C.tok[lo:hi], C.cnt[lo:hi]
                ids = it["id"][it["is_tax"]]
                n_sp_tok = int(enc_sp.encode(r)["is_tax"].sum())
                st.append(dict(run=runs[i], n_tax_hyb=len(ids), n_sp_in_hyb=int(C.is_species[ids].sum()),
                               n_gn_in_hyb=int((C.kind[ids] == "genus").sum()), n_tax_sp=n_sp_tok,
                               n_species_raw=int(C.is_species[tok].sum()),
                               genus_read_share=float(cnt[C.kind[tok] == "genus"].sum() / max(cnt.sum(), 1))))
    os.makedirs(f"{B}/emb", exist_ok=True)
    for p in E:
        np.save(f"{B}/emb/{a.tag}_{p}.npy", E[p])
    S = pd.DataFrame(st)
    room = args.max_len - (len(items[0]["id"]) - int(items[0]["is_tax"].sum()))  # 非 taxon 前缀长度
    S["trunc_hyb"] = S.n_tax_hyb >= room; S["trunc_sp"] = S.n_tax_sp >= room
    od = ROOT / "runs_paper/x_hybrid_diag"; od.mkdir(parents=True, exist_ok=True)
    S.to_csv(od / f"x_hybrid_pool_diag_{a.tag}.tsv", sep="\t", index=False)
    summ = dict(model=f"{a.out}/{a.name}/{a.ckpt}", runs=len(S), taxon_room=int(room),
                trunc_share_hybrid=float(S.trunc_hyb.mean()), trunc_share_species=float(S.trunc_sp.mean()),
                median_tax_hybrid=float(S.n_tax_hyb.median()), median_tax_species=float(S.n_tax_sp.median()),
                median_genus_tokens=float(S.n_gn_in_hyb.median()),
                median_genus_token_share=float((S.n_gn_in_hyb / S.n_tax_hyb.clip(lower=1)).median()),
                median_genus_read_share=float(S.genus_read_share.median()))
    json.dump(summ, open(od / f"x_hybrid_pool_diag_{a.tag}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
