"""E4（重建任务）：线性探针在 16S 任务上训练，在宏基因组任务上测试（部位、性别、年龄）。

规则和 scripts/paper/x_wgs_rehearsal.py 的 panel_d（图 5 d）完全一样：16S 训练集去掉在宏基因组任务里也出现的研究；
部位只留唾液和龈下菌斑；探针是 scripts/paper/bench/probe.py 的 fit_predict（lr）。16S 一侧读 c03_embed.py 写好的 bench/emb/<tag>_mean.npy。宏基因组一侧不能用 c03_embed.py（它只认模型自己的语料，
宏基因组 run 不在里面），所以在这里用宏基因组语料 WGS_985_test 的编码器现算（和 panel_d 一样），存到 bench/wgs/emb/<tag>_mean.npy。
--models 写 tag=模型目录[=best|last]（默认 best，和 benchmark 一样）；--feats 写 clr_species、clr_genus 这两个基线。

usage (LAN, env fm-bench):
  python scripts/paper/rebuild/e4_wgs.py --models rb_old=runs_paper/gs_hybrid/s2/... --json OUT.json
  python scripts/paper/rebuild/e4_wgs.py --models fm_hyb_untrained=runs_paper/f03/untrained=last --feats clr_species,clr_genus --json OUT.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); sys.path.insert(0, str(HERE.parent))
import x_wgs_rehearsal as W  # noqa: E402  （load_feat、runs_of、clr、score、probe 原样复用）
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B16, BW = W.B16, W.BW


def feats(name):
    if name.startswith("clr_"):
        kind = name[4:]                                 # 两边的表按名字对齐到并集；过滤只看 16S 一侧（训练侧）
        A, na = W.load_feat(B16, kind); Bm, nb = W.load_feat(BW, kind)
        names = sorted(set(na) | set(nb)); ix = {n: i for i, n in enumerate(names)}
        UA = np.zeros((len(A), len(names))); UA[:, [ix[n] for n in na]] = A
        UB = np.zeros((len(Bm), len(names))); UB[:, [ix[n] for n in nb]] = Bm
        keep = (UA > 0).mean(0) >= 0.001
        return W.clr(UA, keep), W.clr(UB, keep)
    raise SystemExit(f"unknown feature {name}")


def model_feats(tag, run, ckpt, dev):
    m, _, args, C16, _ = W.PL.load(run, ckpt=ckpt, dev=dev)
    Cw = W.Corpus(str(W.WGS))
    assert Cw.vocab.token.tolist() == C16.vocab.token.tolist()
    encw = W.PL.make_encoder(Cw, args, train=False)
    Xw = W.embed(m, encw, np.array([Cw.row_of[r] for r in W.runs_of(BW)]), dev)
    np.save(BW / f"emb/{tag}_mean.npy", Xw)
    return np.load(B16 / f"emb/{tag}_mean.npy").astype(np.float64), Xw.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=""); ap.add_argument("--feats", default="")
    ap.add_argument("--json", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    X = {}
    for spec in filter(None, a.models.split(",")):
        tag, run, *ck = spec.split("=")
        X[tag] = model_feats(tag, run, ck[0] if ck else "best", dev)
    X.update({k: feats(k) for k in filter(None, a.feats.split(","))})
    names = list(X)
    r16, rw = W.runs_of(B16), W.runs_of(BW)
    i16, iw = {r: i for i, r in enumerate(r16)}, {r: i for i, r in enumerate(rw)}
    out = {"rule": "probe trained on the 16S task (studies that also appear in the WGS task removed), tested on all WGS task runs",
           "tasks": {}}
    for t in ("site", "sex", "age"):
        s = pd.read_csv(bench_data(B16) / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        w = pd.read_csv(bench_data(BW) / f"tasks/{t}.tsv", sep="\t", dtype={"y": str})
        if t == "site":
            s = s[s.y.isin(["saliva", "subgingival_plaque"])]
        s = s[~s.study.isin(set(w.study))].reset_index(drop=True)
        kind = "reg" if t == "age" else "bin"
        if kind == "reg":
            ya, yw = s.y.astype(float).to_numpy(), w.y.astype(float).to_numpy()
        else:
            cls = sorted(set(s.y)); assert set(w.y) <= set(cls), (cls, set(w.y))
            ya, yw = s.y.map(cls.index).to_numpy(), w.y.map(cls.index).to_numpy()
        ra, rwi = s.run.map(i16).to_numpy(), w.run.map(iw).to_numpy()
        g = np.concatenate([s.split_group.to_numpy(), w.split_group.to_numpy()])
        tr, te = np.arange(len(s)), len(s) + np.arange(len(w))
        y = np.concatenate([ya, yw])
        key = "spearman" if kind == "reg" else "auroc"
        T = dict(n_train_16s=int(len(s)), n_test_wgs=int(len(w)), metric=key, res={})
        for k in names:
            p, C_ = W.probe.fit_predict(np.vstack([X[k][0][ra], X[k][1][rwi]]), y, g, tr, te, "lr", kind, 2)
            T["res"][k] = dict(W.score(kind, yw, p), C=C_)
            print(f"E4 {t:5s} {k:20s} 16S->WGS {key} {T['res'][k][key]:.3f}", flush=True)
        out["tasks"][t] = T
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print("DONE_E4", flush=True)


if __name__ == "__main__":
    main()
