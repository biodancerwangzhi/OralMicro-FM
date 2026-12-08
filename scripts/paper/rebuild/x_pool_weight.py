"""诊断（不训练，11-20）：汇总成样本向量时给属级 token 降权，下游任务会不会变好。

同一个混合输入模型（best 权重，和 benchmark 一样），每个 bench 样本算 6 个向量：
  g100 / g50 / g25 / g10 / g0   输入不变；平均时属级 token 的权重是 1 / 0.5 / 0.25 / 0.1 / 0（g100 就是原来的 mean，g0 = 只平均种级 token）
  dropin                        测试时把属级 token 从输入里去掉，再对种级 token 取平均
没有种级 token 的样本：g0 和 dropin 退回原来的 mean（个数打印出来）。
写 bench/emb/pw_<tag>_<名>.npy，之后用 probe.py 做 9 个任务的全量探针（E5 口径）。
事先写定的读法：和 g100 相比，三个种子方向一致且均值差 > 0.005 才算有效果。

usage (LAN, env fm-bench): python scripts/paper/rebuild/x_pool_weight.py --run RUN_DIR --tag old
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import paperlib as PL  # noqa: E402
from paperlib import collate  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
from paths import bench_data  # noqa: E402

B = os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench"))
BD = bench_data(B)
W = {"g100": 1.0, "g50": 0.5, "g25": 0.25, "g10": 0.1, "g0": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, enc, args, C, _ = PL.load(a.run, ckpt="best", dev=dev)
    assert args.tax == "hybrid"
    is_sp = torch.from_numpy(C.is_species).to(dev)
    runs = [l.strip() for l in open(f"{BD}/feat/runs.txt") if l.strip()]
    rows = np.array([C.row_of.get(r, -1) for r in runs])
    have = np.where(rows >= 0)[0]
    E = {k: np.zeros((len(runs), args.d), np.float32) for k in [*W, "dropin"]}
    orig, cur = C.run_tokens, [False]

    def run_tokens(row):                                  # dropin：只把种级 token 交给编码器
        tok, cnt = orig(row)
        if cur[0]:
            m = C.is_species[tok]
            if m.any():
                return tok[m], cnt[m]
        return tok, cnt
    C.run_tokens = run_tokens

    @torch.no_grad()
    def fwd(idx):
        b = {k: v.to(dev) for k, v in collate([enc.encode(int(rows[i])) for i in idx]).items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = model(b).float()
        return h, b

    n_nosp = 0
    for s in range(0, len(have), a.batch):
        idx = have[s:s + a.batch]
        cur[0] = False
        h, b = fwd(idx)
        tax = b["is_tax"]; sp = tax & is_sp[b["id"]]; gn = tax & ~sp
        nosp = sp.sum(1) == 0
        n_nosp += int(nosp.sum())
        for k, w in W.items():
            t = (sp.float() + w * gn.float())
            t = torch.where(nosp[:, None], tax.float(), t).unsqueeze(-1)
            E[k][idx] = ((h * t).sum(1) / t.sum(1).clamp(min=1e-6)).cpu().numpy()
        cur[0] = True
        h, b = fwd(idx)
        t = b["is_tax"].float().unsqueeze(-1)
        E["dropin"][idx] = ((h * t).sum(1) / t.sum(1).clamp(min=1)).cpu().numpy()
    ref = np.load(f"{B}/emb/rb_{a.tag}_mean.npy")
    print(f"{a.tag}: {len(have):,} runs, {n_nosp} without species tokens; max |g100 - rb_{a.tag}_mean| = "
          f"{np.abs(E['g100'] - ref).max():.4f} (mean |x| {np.abs(ref).mean():.3f})", flush=True)
    for k, v in E.items():
        np.save(f"{B}/emb/pw_{a.tag}_{k}.npy", v)
    print("DONE_POOL_WEIGHT", a.tag, flush=True)


if __name__ == "__main__":
    main()
