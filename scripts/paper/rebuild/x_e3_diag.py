"""E3 的诊断（不训练）：混合输入模型在 E3 上低于种级，是测试时属级 token 造成的，还是模型学到的种间关系本身弱。

三种测试方式（模型、样本、插入的菌、已知菌名单都和 e3_perturb.py 一样）：
  orig       和 E3 原样一样：属级 token 在输入里，也会被遮住，分布在全部菌 token 上归一化
  spmask     属级 token 留在输入里当上下文，但只遮种级 token，分布只在种级 token 上归一化
  dropgenus  测试时把属级 token 从输入里去掉（样本池和出现率仍按原来的算），只在种级 token 上归一化
种级输入模型：spmask 和 dropgenus 是同一件事（输入里本来就没有属级 token），只是换了归一化范围。

usage (LAN, env fm-bench): python scripts/paper/rebuild/x_e3_diag.py --run RUN_DIR --mode spmask --json OUT.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); sys.path.insert(0, str(HERE.parent))
import x_interp_rehearsal as R  # noqa: E402
from x_interp_rehearsal import collate  # noqa: E402

RED = ["Porphyromonas gingivalis", "Tannerella forsythia", "Treponema denticola"]


@torch.no_grad()
def masked_mean_dist_sp(cx, model, xs, protect, seeds, chunk=64):
    """R.masked_mean_dist 的拷贝，改两处：只遮种级 token；只在种级 token 上归一化。"""
    dev, V, C = cx.dev, cx.C.V, cx.C
    not_sp = torch.as_tensor(~C.is_species[cx.taxa], device=dev)
    out = np.zeros((len(xs), len(cx.taxa)), np.float32)
    for s in range(0, len(xs), chunk):
        items, owner, pos = [], [], []
        for k in range(s, min(s + chunk, len(xs))):
            x = xs[k]
            g = np.random.default_rng(int(seeds[k])).integers(0, R.G_ROT, V)
            tp = np.where(x["is_tax"])[0]
            tp = tp[C.is_species[x["id"][tp]]]
            ids = x["id"][tp]
            for gg in range(R.G_ROT):
                sel = tp[(g[ids] == gg) & (ids != protect[k])]
                if len(sel) == 0 or len(sel) == len(tp):
                    continue
                y = dict(x, id=x["id"].copy()); y["id"][sel] = cx.enc.mask_id
                owner += [k - s] * len(sel); pos += [(len(items), int(p)) for p in sel]
                items.append(y)
        if not items:
            continue
        b = {k_: v.to(dev) for k_, v in collate(items).items()}
        lg = model.tok_head(model(b)).float()
        bi, ti = (torch.as_tensor(a, device=dev) for a in zip(*pos))
        p = lg[bi, ti][:, cx.taxa_t].masked_fill(not_sp, -1e9).softmax(-1)
        ow = torch.as_tensor(owner, device=dev)
        acc = torch.zeros((min(chunk, len(xs) - s), len(cx.taxa)), device=dev).index_add_(0, ow, p)
        n = torch.zeros(acc.shape[0], device=dev).index_add_(0, ow, torch.ones(len(ow), device=dev))
        out[s:s + acc.shape[0]] = (acc / n.clamp(min=1)[:, None]).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--mode", required=True, choices=["orig", "spmask", "dropgenus"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    out = Path(a.json).resolve()
    R.SEL = Path(a.run).resolve()
    R.OUT = out.parent / (out.stem + "_detail")
    R.OUT.mkdir(parents=True, exist_ok=True)
    cx = R.Ctx(dev)
    if a.mode != "orig":
        R.masked_mean_dist = masked_mean_dist_sp
    if a.mode == "dropgenus":
        enc0, sp = cx.encode, cx.C.is_species
        cx.encode = lambda row, d: enc0(row, {t: c for t, c in d.items() if sp[t]})
    R.panel_b(cx)
    b = json.load(open(R.OUT / "b.json"))
    per = {s: dict(fm=b["seeds"][s]["oralfm"]["auc_pathogen_vs_rest"], untrained=b["seeds"][s]["untrained"]["auc_pathogen_vs_rest"],
                   fm_vs_health=b["seeds"][s]["oralfm"]["auc_pathogen_vs_health"], n_samples=b["seeds"][s]["oralfm"]["n_samples"])
           for s in R.SEEDS_B}
    res = {"run": str(R.SEL), "mode": a.mode, "n_healthy": b["n_healthy"], "n_taxa_scored": b["n_taxa_scored"], "per_seed": per}
    for k in ("fm", "untrained"):
        res[f"mean_red_{k}"] = float(np.mean([per[s][k] for s in RED]))
    json.dump(res, open(out, "w"), indent=1)
    print(f"mode {a.mode}  mean red fm {res['mean_red_fm']:.4f}  untrained {res['mean_red_untrained']:.4f}\nDONE_E3_DIAG", flush=True)


if __name__ == "__main__":
    main()
