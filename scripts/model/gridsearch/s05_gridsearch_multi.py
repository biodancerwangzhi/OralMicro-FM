"""表 S5（hybrid 版）的多机执行：同一个网格、同一套两阶段规则，只是把格子分到三台 Cloud Studio 上训练。
搜索规则和三个决定都由 s05_gridsearch_run.py 决定，本脚本只负责分配和检查。网格文件由环境变量 GS_GRID 指定。

  LAN（协调）：
    GS_GRID=s05_gridsearch_grid_hybrid.json python s05_gridsearch_multi.py plan a     # 网格 A 的分配，写 OUT/plan_a.json
    GS_GRID=... python s05_gridsearch_multi.py plan b       # 网格 A 结果齐了以后：写 structure.json，再分配网格 B
    GS_GRID=... python s05_gridsearch_multi.py plan s2      # 网格 A、B 结果齐了以后：写 promoted.json，再分配第二阶段
    GS_GRID=... python s05_gridsearch_multi.py decide       # 第二阶段结果齐了以后：写 selected.json 和表 S5
    GS_GRID=... python s05_gridsearch_multi.py status       # 每个格子在哪台机器上、跑到哪一步
  Cloud Studio（训练）：
    GS_GRID=... python s05_gridsearch_multi.py work a oralfm-cs2   # 按 plan_a.json 跑分给这台机器的格子（训练 + 指标）

每台机器只把结果 json 和训练目录里的小文件（args.json、train.log、metrics.jsonl、done.json）传回 LAN，不传 .pt。
plan / decide 只在需要的结果全部齐了时才写决定，缺一个就退出，不会在 LAN 上开始训练。
"""
import json, sys
from pathlib import Path

import s05_gridsearch_run as R

G, OUT = R.G, R.OUT
HOSTS = G["machines"]["hosts"]
SPECIES_GS = R.ROOT / "runs_paper/gs"      # 上次 species 版在 LAN 上的用时，只用来估算每格多长、做分配
T4 = {768: 1.53}                            # T4 hybrid / LAN species 的每步用时之比（11-17 实测 d512 1.39、d768 1.53）


def minutes_lan(c, stage):
    """上次 species 版这一格在 LAN 上的分钟数；没有的（复用格、新结构）按同深度的相邻格估。"""
    p = SPECIES_GS / stage / c["name"] / "done.json"
    if p.exists():
        return json.load(open(p))["minutes"]
    if stage == "s2":
        return 2.9 * minutes_lan(c, "s1")                      # 11,110 / 3,820 步
    if c["grid"] == "B":                                       # 网格 B：同结构网格 A 那一格的用时 × 1.2（上次 B/A 的比）
        return 1.2 * minutes_lan(dict(c, grid="A", name=f"d{c['d']}_l{c['layers']}_h{c['heads']}"), "s1")
    other = f"d{c['d']}_l{c['layers']}_h{4 if c['heads'] == 8 else 8}"   # 复用格：另一种头数的那一格 × 1.03
    return 1.03 * json.load(open(SPECIES_GS / "s1" / other / "done.json"))["minutes"]


def est(c, stage):
    return round(minutes_lan(c, stage) * T4.get(c["d"], 1.39))


def assign(cells, stage):
    # 最长的格子先放，每次放到当前总时长最短的机器上
    load = {h: 0 for h in HOSTS}
    out = {h: [] for h in HOSTS}
    for c in sorted(cells, key=lambda c: -est(c, stage)):
        h = min(HOSTS, key=lambda h: load[h])
        out[h].append(dict(c, est_min=est(c, stage)))
        load[h] += est(c, stage)
    return {"stage": stage, "hosts": out, "est_min": load}


def res(stage, c):
    return OUT / "results" / stage / f"{c['name']}.json"


def need(stage, cells):
    miss = [c["name"] for c in cells if not res(stage, c).exists() or not (OUT / stage / c["name"] / "done.json").exists()]
    if miss:
        sys.exit(f"{len(miss)} {stage} results missing: {', '.join(miss)}")
    return [(c, json.load(open(res(stage, c)))) for c in cells]


def plan(wave):
    a = list(R.cells_a())
    if wave == "a":
        P = assign(a, "s1")
    elif wave == "b":
        ra = need("s1", a)
        s = R.once("structure.json", lambda: min(ra, key=lambda x: x[1]["val_loss"])[0])
        P = assign(list(R.cells_b(s)), "s1")
    else:
        s = json.load(open(OUT / "structure.json"))
        rab = need("s1", a + list(R.cells_b(s)))
        pro = R.once("promoted.json", lambda: [c for c, _ in sorted(rab, key=lambda x: x[1]["val_loss"])
                                               [:G["stage2"]["promote"]]])
        P = assign(pro, "s2")
    p = OUT / f"plan_{wave}.json"
    if p.exists() and json.load(open(p))["hosts"] != P["hosts"]:
        sys.exit(f"{p} already exists with a different assignment; not overwritten")
    json.dump(P, open(p, "w"), indent=1)
    for h, cs in P["hosts"].items():
        print(f"{h:12s} {P['est_min'][h] / 60:5.1f} h  " + ", ".join(f"{c['name']} ({c['est_min']})" for c in cs))
    print("wrote", p)


def work(wave, host):
    P = json.load(open(OUT / f"plan_{wave}.json"))
    for c in P["hosts"][host]:
        c = {k: v for k, v in c.items() if k != "est_min"}
        r = R.stage2(c) if P["stage"] == "s2" else R.stage1(c)
        print("done", c["name"], json.dumps({k: r.get(k) for k in ("val_loss", "val_acc", "r2_species_val")}), flush=True)


def decide():
    pro = json.load(open(OUT / "promoted.json"))
    need("s2", pro)
    R.run()            # 所有结果都已存在：只读结果，写 selected.json
    R.collect()


def status():
    for w in ("a", "b", "s2"):
        p = OUT / f"plan_{w}.json"
        if not p.exists():
            continue
        P = json.load(open(p))
        for h, cs in P["hosts"].items():
            for c in cs:
                st = "done" if res(P["stage"], c).exists() else "pending"
                print(f"{w:3s} {h:12s} {st:8s} {c['name']:30s} est {c['est_min']} min")


if __name__ == "__main__":
    R.check_md5(); OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "plan":
        plan(sys.argv[2])
    elif cmd == "work":
        work(sys.argv[2], sys.argv[3])
    elif cmd == "decide":
        decide()
    else:
        status()
