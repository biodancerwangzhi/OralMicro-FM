"""表 S5 的运行脚本：按 s05_gridsearch_grid.json 做两阶段网格搜索，训练代码用 scripts/model/ 里冻结的那一份。

在 LAN 上运行（环境 fm-bench），在哪个目录下执行都可以：
  python s05_gridsearch_run.py list      # 列出目前已知的每个格子，以及它跑到哪一步
  python s05_gridsearch_run.py run       # 第一阶段网格 A -> 定结构 -> 第一阶段网格 B -> 晋级 -> 第二阶段 -> 选定
  python s05_gridsearch_run.py collect   # 写出 OUT/s05_gridsearch_results.json 和 OUT/s05_gridsearch_table.tsv

每一步都会跳过已经存在的结果，所以崩溃后直接重新执行 `run` 就能接着跑。
三个决定（structure.json、promoted.json、selected.json）只写一次，之后不再重算。
网格文件是唯一的依据；只要有一个代码文件的 md5 和网格文件里记的不一样，脚本就拒绝启动。
筛选只读预训练的验证集（s05_gridsearch_metrics.py），不碰任何 benchmark 文件。
"""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]                               # scripts/
CORE = SCRIPTS / "model"                                # 冻结的训练代码
ROOT = SCRIPTS.parent                                   # 项目根目录
GRID = HERE / os.environ.get("GS_GRID", "s05_gridsearch_grid.json")  # 网格文件；hybrid 版用 GS_GRID=s05_gridsearch_grid_hybrid.json
G = json.load(open(GRID))                               # 锁定的网格设计
OUT = ROOT / G["out"]                                   # 输出目录 runs_paper/gs
PY = os.environ.get("PY", sys.executable)
A, B, REUSE = G["grid_a"], G["grid_b"], G["reuse"]["runs"]      # 网格 A、网格 B、直接复用的已有训练
S1, S2 = G["stage1"]["stop_step"], G["stage2"]["stop_step"]     # 两个阶段各自停在第几步
METRICS = HERE / "s05_gridsearch_metrics.py"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def check_md5():
    # 核对模型代码的三个文件（路径相对 scripts/）和指标脚本，任何一个被改过就退出
    bad = [f for f, h in G["code"]["md5"].items() if md5(SCRIPTS / f) != h]
    if md5(METRICS) != G["code"]["metrics_md5"]:
        bad.append(METRICS.name)
    if bad:
        sys.exit(f"code differs from the locked grid: {bad}")


def cells_a():
    # 网格 A：宽度 × 层数 × 头数的全部组合，学习率和掩码比例用默认值
    for d in A["d"]:
        for L in A["layers"]:
            for h in A["heads"]:
                yield {"name": f"d{d}_l{L}_h{h}", "grid": "A", "d": d, "layers": L, "heads": h,
                       "lr": A["lr"], "mask-p": A["mask-p"]}


def cells_b(s):
    # 网格 B：在选定的结构 s 上，学习率 × 掩码比例的全部组合
    for lr in B["lr"]:
        for m in B["mask-p"]:
            if (lr, m) != (A["lr"], A["mask-p"]):       # 这一格就是网格 A 里的那一格，不重复跑
                yield dict(s, name=f"{s['name']}_lr{lr:g}_m{m:g}", grid="B", lr=lr, **{"mask-p": m})


def sh(cmd, **kw):
    # 打印并执行一条命令，失败就抛错
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def train(c, out, stop):
    # 训练一个格子：固定参数 + 这一格的五个搜索参数；前馈层宽度恒为 4 × 宽度；训练到 stop 步停下
    fl = dict(G["fixed"]) | {k: c[k] for k in ("d", "layers", "heads", "lr", "mask-p")} | \
        {"ff": 4 * c["d"], "stop-step": stop}
    cmd = [PY, CORE / "c02_pretrain.py", "--name", c["name"], "--out", out]
    for k, v in fl.items():
        if k in ("corpus", "pairs"):                    # 路径参数补成绝对路径
            v = str(ROOT / v)
        if v is True:                                   # 开关型参数
            cmd.append(f"--{k}")
        elif v is not False:
            cmd += [f"--{k}", str(v)]
    sh(cmd, cwd=CORE)


def metrics(run, dst, r2):
    # 用统一口径（15% 掩码）算验证指标；结果文件已存在就直接读。r2=False 时不算验证 R²
    if not dst.exists():
        sh([PY, METRICS, "--run", run, "--ckpt", "last", "--mask-p", G["metrics"]["mask_p_protocol"],
            "--json", dst] + ([] if r2 else ["--no-r2"]))
    return json.load(open(dst))


def params_M(run):
    # 从训练日志里读参数量（单位：百万）
    m = re.search(r"([\d.]+)M params", (Path(run) / "train.log").read_text())
    return float(m.group(1)) if m else None


def stage1(c):
    # 第一阶段：短跑到 S1 步，返回验证损失等指标
    p = OUT / "results/s1" / f"{c['name']}.json"
    if c["name"] in REUSE:
        # 复用的格子已经完整训练过，直接取它训练日志里第 S1 步的验证记录
        if not p.exists():
            run = ROOT / REUSE[c["name"]]
            row = next(x for x in map(json.loads, open(run / "metrics.jsonl")) if x.get("step") == S1)
            p.parent.mkdir(parents=True, exist_ok=True)
            json.dump({"run": str(run), "step": S1, "params_M": params_M(run), "val_loss": row["val_tok"],
                       "val_acc": row["val_acc"], "eff_rank": row["eff_rank"],
                       "source": "metrics.jsonl of the reused full run"}, open(p, "w"), indent=1)
        return json.load(open(p))
    run = OUT / "s1" / c["name"]
    if not (run / "done.json").exists():
        train(c, OUT / "s1", S1)
    return metrics(run, p, r2=False)


def stage2(c):
    # 第二阶段：训练到 S2 步，算验证损失和验证 R²
    if c["name"] in REUSE:
        run = ROOT / REUSE[c["name"]]
    else:
        run = OUT / "s2" / c["name"]                    # 从第 0 步一口气完整重跑，和复用的格子做法一致
        if not (run / "done.json").exists():
            train(c, OUT / "s2", S2)
    return metrics(run, OUT / "results/s2" / f"{c['name']}.json", r2=True)


def once(name, make):
    # 决定只写一次：文件已存在就读回，不重算
    p = OUT / name
    if not p.exists():
        json.dump(make(), open(p, "w"), indent=1); print("wrote", p, flush=True)
    return json.load(open(p))


def run():
    a = [(c, stage1(c)) for c in cells_a()]
    # 结构：网格 A 里第一阶段验证损失最低的那一格
    s = once("structure.json", lambda: min(a, key=lambda x: x[1]["val_loss"])[0])
    b = [(c, stage1(c)) for c in cells_b(s)]
    # 晋级：网格 A 和 B 合在一起，第一阶段验证损失最低的前 3 格
    pro = once("promoted.json", lambda: [c for c, _ in sorted(a + b, key=lambda x: x[1]["val_loss"])
                                         [:G["stage2"]["promote"]]])
    f = [(c, stage2(c)) for c in pro]

    def select():
        # 选定：验证损失名次与验证 R² 名次相加，最小的胜出；并列时取验证损失更低的
        rl = {c["name"]: i for i, (c, _) in enumerate(sorted(f, key=lambda x: x[1]["val_loss"]))}
        rr = {c["name"]: i for i, (c, _) in enumerate(sorted(f, key=lambda x: -x[1]["r2_species_val"]))}
        c, r = min(f, key=lambda x: (rl[x[0]["name"]] + rr[x[0]["name"]], x[1]["val_loss"]))
        return dict(c, **{k: r[k] for k in ("val_loss", "val_acc", "r2_species_val", "params_M", "run")})
    sel = once("selected.json", select)
    print("selected", json.dumps(sel), flush=True)


def known():
    """目前已知的全部格子：网格 A；结构定下来之后再加上网格 B。"""
    cs = list(cells_a())
    if (OUT / "structure.json").exists():
        cs += list(cells_b(json.load(open(OUT / "structure.json"))))
    return cs


def load(p):
    return json.load(open(p)) if p.exists() else None


def collect():
    # 汇总成表 S5：每个格子一行，没跑到的阶段留空
    pro = {c["name"] for c in load(OUT / "promoted.json") or []}
    sel = (load(OUT / "selected.json") or {}).get("name")
    rows = []
    for c in known():
        r1, r2 = load(OUT / "results/s1" / f"{c['name']}.json") or {}, load(OUT / "results/s2" / f"{c['name']}.json") or {}
        rows.append({"grid": c["grid"], "name": c["name"], "d": c["d"], "layers": c["layers"], "heads": c["heads"],
                     "lr": c["lr"], "mask_p": c["mask-p"], "params_M": r1.get("params_M"),
                     "s1_val_loss": r1.get("val_loss"), "s1_val_acc": r1.get("val_acc"),
                     "promoted": c["name"] in pro, "s2_val_loss": r2.get("val_loss"), "s2_val_acc": r2.get("val_acc"),
                     "s2_r2_species_val": r2.get("r2_species_val"), "selected": c["name"] == sel,
                     "reused": c["name"] in REUSE})
    json.dump({"grid": G, "structure": load(OUT / "structure.json"), "rows": rows},
              open(OUT / "s05_gridsearch_results.json", "w"), indent=1)
    cols = list(rows[0])
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) and abs(v) >= 0.01 else str(v))
    open(OUT / "s05_gridsearch_table.tsv", "w").write(
        "\t".join(cols) + "\n" + "".join("\t".join(fmt(r[k]) for k in cols) + "\n" for r in rows))
    print("wrote", OUT / "s05_gridsearch_table.tsv", f"({len(rows)} cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "collect"])
    a = ap.parse_args()
    check_md5(); OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "list":
        # 状态：s2 = 第二阶段已有结果，s1 = 第一阶段已有结果，pending = 还没跑
        for c in known():
            st = "s2" if (OUT / "results/s2" / f"{c['name']}.json").exists() else \
                "s1" if (OUT / "results/s1" / f"{c['name']}.json").exists() else "pending"
            print(f"{st:8s} {c['grid']} {c['name']:28s} lr {c['lr']:g} mask {c['mask-p']:g}"
                  + ("  (reused)" if c["name"] in REUSE else ""))
    elif a.cmd == "run":
        run()
    else:
        collect()


if __name__ == "__main__":
    main()
