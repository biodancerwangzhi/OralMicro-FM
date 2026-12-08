"""E3（重建任务）：往健康菌斑样本里加入一个红色复合体菌，模型预测升高的菌里已知致病菌排不排在前面。

算法就是 scripts/paper/x_interp_rehearsal.py 的 panel_b（图 6 b），这里只把模型目录和输出目录换掉，再汇总成一个数：
3 个红色复合体菌的"已知致病菌 vs 其余菌"AUROC 的均值。对照：同结构未训练网络、训练语料里的简单共现。
已知菌名单 scripts/paper/x_interp_markers.tsv 不在这里改。

usage (LAN, env fm-bench): python scripts/paper/rebuild/e3_perturb.py --run RUN_DIR --json OUT.json [--device cuda]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); sys.path.insert(0, str(HERE.parent))
import x_interp_rehearsal as R  # noqa: E402

RED = ["Porphyromonas gingivalis", "Tannerella forsythia", "Treponema denticola"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    out = Path(a.json).resolve()
    R.SEL = Path(a.run).resolve()
    R.OUT = out.parent / (out.stem + "_detail")
    R.OUT.mkdir(parents=True, exist_ok=True)
    R.panel_b(R.Ctx(dev))
    b = json.load(open(R.OUT / "b.json"))
    per = {}
    for s in R.SEEDS_B:
        d = b["seeds"][s]
        per[s] = dict(fm=d["oralfm"]["auc_pathogen_vs_rest"], untrained=d["untrained"]["auc_pathogen_vs_rest"],
                      cooc=d["oralfm"]["cooc_corpus_auc_pathogen_vs_rest"], fm_vs_health=d["oralfm"]["auc_pathogen_vs_health"],
                      n_samples=d["oralfm"]["n_samples"])
    res = {"run": str(R.SEL), "markers_md5": hashlib.md5(open(R.HERE / "x_interp_markers.tsv", "rb").read()).hexdigest(),
           "n_healthy": b["n_healthy"], "n_taxa_scored": b["n_taxa_scored"], "per_seed": per}
    for k in ("fm", "untrained", "cooc"):
        res[f"mean_red_{k}"] = float(np.mean([per[s][k] for s in RED]))
    json.dump(res, open(out, "w"), indent=1)
    print("E3 mean of 3 red seeds: " + "  ".join(f"{k} {res['mean_red_' + k]:.3f}" for k in ("fm", "untrained", "cooc")))
    print("DONE_E3", flush=True)


if __name__ == "__main__":
    main()
