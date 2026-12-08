"""把一个模型（或一个基线特征）的全部评测结果汇成一个 json 和一行表。

读：bench/results/probe/<feat>__lr__<task>__grp.json（E5）和 ...__grp__f<比例>s<种子>.json（E1），
    以及 bench/results/rebuild/<name>/{e2,e3,e4,internal,readout_tiers}.json（有就读）。
指标口径和 lc_report.py 一样：二分类 AUROC，部位 balanced accuracy，年龄 Spearman。9 个任务取均值。
E1 = 1%、5%、10%、25% 四档的均值（每档先对 3 个种子平均，再对 9 个任务平均）。

usage: python scripts/paper/rebuild/collect.py --name old --feat emb-rb_old_mean [--e4-key rb_old]
       python scripts/paper/rebuild/collect.py --name clr_species --feat clr-species-base --e4-key clr_species
"""
import argparse, glob, json, os, re
from pathlib import Path
import numpy as np

B = Path(os.path.expanduser(os.environ.get("BENCH_DIR", "~/OralMicro-FM/bench")))
TASKS = ["age", "caries", "covid", "hiv", "ibd", "oscc", "perio", "sex", "site"]
METRIC = dict(age="spearman", site="bal_acc")
FRACS = ["0.01", "0.05", "0.1", "0.25", "0.5", "1.0"]


def metric(task, f):
    return json.load(open(f))[METRIC.get(task, "auroc")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--feat", required=True)
    ap.add_argument("--e4-key", default="")
    a = ap.parse_args()
    P, D = B / "results/probe", B / "results/rebuild" / a.name
    D.mkdir(parents=True, exist_ok=True)
    res = {"name": a.name, "feat": a.feat}
    full = {t: metric(t, f) for t in TASKS if os.path.exists(f := P / f"{a.feat}__lr__{t}__grp.json")}
    if len(full) == len(TASKS):
        res["E5"] = float(np.mean(list(full.values()))); res["E5_tasks"] = full
    lc = {}
    for fr in FRACS:
        per = {}
        for t in TASKS:
            v = [metric(t, f) for f in glob.glob(str(P / f"{a.feat}__lr__{t}__grp__f{fr}s*.json"))]
            if len(v) == 3:
                per[t] = float(np.mean(v))
        if len(per) == len(TASKS):
            lc[fr] = float(np.mean(list(per.values())))
    if lc:
        res["lc"] = lc
    if all(f in lc for f in FRACS[:4]):
        res["E1"] = float(np.mean([lc[f] for f in FRACS[:4]]))
    for k in ("e2", "e3", "internal", "readout_tiers"):
        if (D / f"{k}.json").exists():
            res[k] = json.load(open(D / f"{k}.json"))
    e4 = B / "results/rebuild" / (a.name if (D / "e4.json").exists() else "baselines") / "e4.json"
    key = a.e4_key or re.sub(r"^emb-|_mean$", "", a.feat)
    if e4.exists():
        d = json.load(open(e4))["tasks"]
        if all(key in d[t]["res"] for t in d):
            res["E4"] = {t: d[t]["res"][key][d[t]["metric"]] for t in d}
    json.dump(res, open(D / "result.json", "w"), indent=1)
    f = lambda v: "—" if v is None else f"{v:.3f}"
    e2, e3 = res.get("e2", {}), res.get("e3", {})
    print(f"{a.name}: E1 {f(res.get('E1'))} [" + " ".join(f"{k} {v:.3f}" for k, v in lc.items()) + f"]  E5 {f(res.get('E5'))}")
    if e2:
        print(f"  E2 col fm {e2['col_fm']:.3f}  best kNN {e2['col_best_knn']:.3f} ({e2['col_best_knn_name']})  "
              f"studyprev {e2['col_studyprev']:.3f}  untrained {e2['col_untrained']:.3f}  ({e2['n_pairs']} pairs, {e2['n_studies']} studies)")
    if e3:
        print(f"  E3 fm {e3['mean_red_fm']:.3f}  cooc {e3['mean_red_cooc']:.3f}  untrained {e3['mean_red_untrained']:.3f}")
    if "E4" in res:
        print("  E4 " + "  ".join(f"{t} {v:.3f}" for t, v in res["E4"].items()))
    if "internal" in res:
        print("  internal " + json.dumps({k: round(v, 4) for k, v in res["internal"].items() if isinstance(v, float)}))
    if "readout_tiers" in res:
        t = res["readout_tiers"]["res"]["mean"]
        print(f"  readout R2 by prevalence: rare {t['r2_rare']:.3f}  mid {t['r2_mid']:.3f}  common {t['r2_common']:.3f}  (all {t['r2']:.3f})")
    print("wrote", D / "result.json")


if __name__ == "__main__":
    main()
