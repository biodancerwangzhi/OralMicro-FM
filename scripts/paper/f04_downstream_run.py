"""图 4（下游任务评测）的汇总脚本：只收集已有的探针结果，不训练、不重跑探针。

usage (LAN, env fm-bench):
  python scripts/paper/f04_downstream_run.py
写 runs_paper/f04/f04_downstream_results.json（全部数字）、f04_downstream_roc.npz（e 格牙周炎/OSCC 的 ROC 曲线）
和 f04_downstream_age.npz（补充材料年龄散点的真实年龄和折外预测）。
然后把这三个文件拷到本机同一路径，跑 python3 scripts/paper/f04_downstream_plot.py。
"""
import hashlib, json, re, struct, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = HERE / "f04_downstream_grid.json"
G = json.load(open(GRID))
OUT = ROOT / G["out"]
PROBE = ROOT / G["probe"]
TDIR = ROOT / G["tasks_dir"]
if not TDIR.exists():
    TDIR = ROOT / "data/preprocess/bench/tasks"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metric(t):
    return G["metric"].get(t, G["metric"]["default"])


def score(feat, t, split):
    # 没有这个结果就返回 None（留一研究只有疾病任务有）
    p = PROBE / f"{feat}__{G['learner']}__{t}__{split}.json"
    return json.load(open(p))[metric(t)] if p.exists() else None


def n_weights(p):
    """权重文件里浮点参数的个数；整数缓冲区（位置编号之类）不算。"""
    p = Path(p)
    if p.suffix == ".safetensors":                      # 文件头是一段 json，记着每个张量的类型和形状
        with open(p, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        return int(sum(np.prod(v["shape"], dtype=np.int64) for k, v in head.items()
                       if k != "__metadata__" and v["dtype"].startswith("F")))
    import torch
    sd = torch.load(p, map_location="cpu", weights_only=False)
    for k in ("state_dict", "model_state_dict", "model"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
            break
    return int(sum(v.numel() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point()))


def main():
    models = [G["ours"], G["untrained"]] + G["reference_models"]
    feats = {m["key"]: m["feat"] for m in models} | G["reference_lines"]
    splits = [G["split"]] + G["splits_c"] + G["splits_supp"]
    scores = {k: {s: {t: score(f, t, s) for t in G["tasks"]} for s in splits} for k, f in feats.items()}
    for k in feats:                                     # 主划分下 9 个任务必须齐
        miss = [t for t in G["tasks"] if scores[k][G["split"]][t] is None]
        assert not miss, f"{k}: no {G['split']} result for {miss}"

    # a 格：学习曲线，lc[模型][比例][任务] = 各次随机抽样的分数
    lc = {}
    for k, f in feats.items():
        lc[k] = {}
        for fr in G["lc"]["fracs"]:
            lc[k][str(fr)] = {t: [score(f, t, f"{G['split']}__f{fr}s{sd}") for sd in range(G["lc"]["seeds"])]
                              for t in G["tasks"]}
            miss = [t for t, v in lc[k][str(fr)].items() if None in v]
            assert not miss, f"{k}: no learning-curve result at {fr} for {miss}"

    summ = pd.read_csv(TDIR / "summary.tsv", sep="\t").set_index("task")
    tasks = {t: dict(n=int(summ.n[t]), studies=int(summ.studies[t]), metric=metric(t)) for t in G["tasks"]}

    # b 格：研究内 AUROC（auroc_within_study_mean），6 个疾病任务
    within_study = {}
    for k, f in feats.items():
        within_study[k] = {}
        for t in G["within_study"]["tasks"]:
            p = PROBE / f"{f}__{G['learner']}__{t}__{G['split']}.json"
            j = json.load(open(p))
            within_study[k][t] = dict(mean=float(j["auroc_within_study_mean"]),
                                      n_studies=int(j["n_study_auroc"]))

    # e 格：牙周炎和 OSCC 的 ROC 曲线（从已有 .oof.npy 计算并核对 AUROC）
    roc_meta, roc_arrays = {}, {}
    for t in G["roc"]["tasks"]:
        df = pd.read_csv(TDIR / f"{t}.tsv", sep="\t")
        classes = sorted(df.y.unique())
        y = df.y.map({c: i for i, c in enumerate(classes)}).to_numpy()
        roc_meta[t] = {}
        for k in G["roc"]["show"]:
            stem = f"{feats[k]}__{G['learner']}__{t}__{G['split']}"
            j = json.load(open(PROBE / f"{stem}.json"))
            p = np.load(PROBE / f"{stem}.oof.npy")
            assert len(p) == len(y) == j["n"]
            auc = float(roc_auc_score(y, p[:, 1]))
            assert abs(auc - j["auroc"]) < 1e-4, f"{k} {t}: oof auc {auc} != json {j['auroc']}"
            fpr, tpr, _ = roc_curve(y, p[:, 1])
            roc_arrays[f"{t}__{k}__fpr"] = fpr.astype(np.float32)
            roc_arrays[f"{t}__{k}__tpr"] = tpr.astype(np.float32)
            roc_meta[t][k] = dict(auroc=auc, n=int(j["n"]))

    log = (ROOT / G["ours"]["run"] / "train.log").read_text()
    params = {G["ours"]["key"]: float(re.search(r"([\d.]+)M params", log).group(1)) * 1e6}
    for m in G["reference_models"]:
        wp = ROOT / m["weights"]
        if not wp.exists():
            wp = ROOT / m["weights"].replace("refs/models/", "models/external/", 1)
        params[m["key"]] = n_weights(wp)

    # 补充材料：年龄的折外预测；顺序就是任务表的行顺序（probe.py 按任务表读）
    t = pd.read_csv(TDIR / "age.tsv", sep="\t")
    y = t.y.to_numpy(float)
    age, oof = {}, {"y": y.astype(np.float32)}
    for k in (G["ours"]["key"], "clr_species"):
        stem = f"{feats[k]}__{G['learner']}__age__{G['split']}"
        j = json.load(open(PROBE / f"{stem}.json"))
        p = np.load(PROBE / f"{stem}.oof.npy")
        assert len(p) == len(y) == j["n"]
        mae = float(np.abs(p - y).mean())
        assert abs(mae - j["mae"]) < 1e-3, f"{k}: oof order does not match the task table ({mae} vs {j['mae']})"
        age[k] = dict(spearman=j["spearman"], mae=j["mae"], r2=j["r2"], n=j["n"])
        oof[k] = p.astype(np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "f04_downstream_age.npz", **oof)
    np.savez_compressed(OUT / "f04_downstream_roc.npz", **roc_arrays)
    R = dict(figure=G["figure"], made=time.strftime("%Y-%m-%d %H:%M"), grid_md5=md5(GRID),
             tasks_md5={t: md5(TDIR / f"{t}.tsv") for t in G["tasks"]},
             tasks=tasks, feats=feats, scores=scores, within_study=within_study,
             lc=lc, roc=roc_meta, params=params, age=age)
    json.dump(R, open(OUT / "f04_downstream_results.json", "w"), indent=1)
    print("wrote", OUT / "f04_downstream_results.json")
    for k in feats:
        v = [scores[k][G["split"]][t] for t in G["tasks"]]
        print(f"{k:14s} mean {np.mean(v):.4f}  params {params.get(k, float('nan')) / 1e6:8.2f} M")


if __name__ == "__main__":
    main()
