"""诊断（不训练）：旧模型换几种池化，样本向量里能不能读回稀有菌。只用预训练验证集，不读任何标签。

做法和内部指标 r2_species_val（s05_gridsearch_metrics.py）一样：5 折 ridge，从冻结的样本向量读回种级 CLR，alpha 取 (1,10,100,1000) 里总 R² 最高的。
这里把 R² 按菌在语料里的出现率分三档：稀有 <5%，中等 5–30%，常见 ≥30%；另外报"在不在"的读回（同一个 ridge 去回归 0/1，逐菌算 AUROC，
只算验证集里出现和不出现都 ≥20 个样本的菌）。
池化（都在菌位置上）：mean（现用）、cls、max、mean‖max、mean‖std、按相对丰度加权、按 log 读数加权、
  tier3 = 相对丰度 ≥1% / 0.1–1% / <0.1% 三档各自取平均再拼接、low = 只取 <0.1% 的菌平均。
对照：未训练网络的 mean 和 tier3（拼接后维数变大，本身就会抬高 R²）；input = 模型输入的排序视图（每个种的排序百分位，不在 = 0），是上限。
--quick：只算现用的平均池化，这是重建任务的固定内部指标"分档读回 R²"（eval_all.sh 每个模型都跑，11-19 负责人定）。
usage (LAN, env fm-bench): python scripts/paper/rebuild/x_pool_readout.py --json bench/results/rebuild/old/pool_readout.json
                           python scripts/paper/rebuild/x_pool_readout.py --run RUN_DIR --quick --json OUT.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); sys.path.insert(0, str(HERE.parent))
import x_wgs_rehearsal as W  # noqa: E402
from model import collate  # noqa: E402

TIERS = (("rare", 0, 0.05), ("mid", 0.05, 0.30), ("common", 0.30, 1.01))


def pools(model, enc, C, rows, dev, batch=64):
    out = {}
    for s in range(0, len(rows), batch):
        rr = rows[s:s + batch]
        b = collate([enc.encode(int(r)) for r in rr])
        rel = np.zeros(b["id"].shape, np.float32); cn = np.zeros(b["id"].shape, np.float32)
        for i, r in enumerate(rr):                       # 每个位置的读数：token -> 这个样本里的读数（hybrid 下同 token 合并）
            t, c = C.run_tokens(int(r)); cc = np.bincount(t, weights=c, minlength=C.V)
            m = b["is_tax"][i].numpy()
            cn[i, m] = cc[b["id"][i].numpy()[m]]; rel[i] = cn[i] / max(c.sum(), 1)
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = model(b)
        h = h.float(); t = b["is_tax"].unsqueeze(-1).float()
        rel_t, cn_t = torch.from_numpy(rel).to(dev).unsqueeze(-1), torch.from_numpy(cn).to(dev).unsqueeze(-1)
        wm = lambda w: (h * w).sum(1) / w.sum(1).clamp(min=1e-9)
        mean = wm(t)
        mx = h.masked_fill(t == 0, -1e9).max(1).values
        std = ((((h - mean.unsqueeze(1)) ** 2) * t).sum(1) / t.sum(1).clamp(min=1)).sqrt()
        hi, mid, lo = t * (rel_t >= 1e-2), t * (rel_t >= 1e-3) * (rel_t < 1e-2), t * (rel_t < 1e-3)
        P = {"mean": mean, "cls": h[:, 0], "max": mx, "mean|max": torch.cat([mean, mx], 1), "mean|std": torch.cat([mean, std], 1),
             "w_rel": wm(t * rel_t), "w_log": wm(t * torch.log1p(cn_t)),
             "tier3": torch.cat([wm(hi), wm(mid), wm(lo)], 1), "low": wm(lo)}
        for k, v in P.items():
            out.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


def targets(C, rows):
    sp = np.where(C.is_species)[0]
    col = np.full(C.V, -1); col[sp] = np.arange(len(sp))
    prev = (np.bincount(C.tok[C.cnt > 0], minlength=C.V).astype(np.float64) / len(C.runs))[sp]
    X = np.zeros((len(rows), len(sp)))
    for i, r in enumerate(rows):
        t, c = C.run_tokens(int(r)); m = C.is_species[t]
        np.add.at(X[i], col[t[m]], c[m])
    L = np.log(X + 0.5); keep = prev >= 0.001
    rk = np.zeros_like(X)                                # 输入的排序视图：排序百分位（最多 = 1），不在 = 0
    for i in range(len(X)):
        nz = np.where(X[i] > 0)[0]
        if len(nz):
            o = np.argsort(-X[i, nz]); rk[i, nz[o]] = 1 - np.arange(len(nz)) / len(nz)
    return (L - L.mean(1, keepdims=True))[:, keep], (X > 0)[:, keep].astype(np.float64), prev[keep], rk[:, keep]


def readout(E, Y, Pz, prev, seed=0):
    best = None
    for al in (1, 10, 100, 1000):
        P = np.zeros_like(Y); Q = np.zeros_like(Pz)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(E):
            sc = StandardScaler().fit(E[tr]); m = Ridge(alpha=al).fit(sc.transform(E[tr]), np.hstack([Y[tr], Pz[tr]]))
            p = m.predict(sc.transform(E[te])); P[te], Q[te] = p[:, :Y.shape[1]], p[:, Y.shape[1]:]
        res = ((Y - P) ** 2).sum(0); tot = ((Y - Y.mean(0)) ** 2).sum(0)
        r = {"alpha": al, "r2": float((tot - res).sum() / tot.sum())}
        ok = (Pz.sum(0) >= 20) & ((1 - Pz).sum(0) >= 20)
        au = np.array([roc_auc_score(Pz[:, j], Q[:, j]) if ok[j] else np.nan for j in range(Pz.shape[1])])
        for n, lo, hi in TIERS:
            m = (prev >= lo) & (prev < hi)
            r[f"r2_{n}"] = float((tot[m] - res[m]).sum() / tot[m].sum()); r[f"n_{n}"] = int(m.sum())
            r[f"auc_{n}"] = float(np.nanmean(au[m])); r[f"n_auc_{n}"] = int((m & ok).sum())
        if best is None or r["r2"] > best["r2"]:
            best = r
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--run", default=str(W.SEL)); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = W.PL.load(Path(a.run).resolve(), ckpt="last", dev=dev)
    R = C.runs
    va = np.where((R.qc == 1).to_numpy() & (R.split == "val").to_numpy())[0]
    Y, Pz, prev, rk = targets(C, va)
    F = pools(model, enc, C, va, dev)
    if a.quick:
        F = {"mean": F["mean"]}
    else:
        U = pools(W.PL.load(W.UNT, C=C, ckpt="last", dev=dev)[0], enc, C, va, dev)
        F.update({"untrained mean": U["mean"], "untrained tier3": U["tier3"], "input": rk})
    out = {"run": str(a.run), "ckpt": "last", "n_val": int(len(va)), "n_species": int(Y.shape[1]), "res": {}}
    for k, E in F.items():
        out["res"][k] = dict(readout(E, Y, Pz, prev), dim=int(E.shape[1]))
        print(k, json.dumps({q: (round(v, 3) if isinstance(v, float) else v) for q, v in out["res"][k].items()}), flush=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print("DONE_POOL_READOUT", flush=True)


if __name__ == "__main__":
    main()
