#!/usr/bin/env bash
# 网格搜索进度：每台 Cloud Studio 本波已完成几格、正在跑哪一格、跑到第几步。在本机（WSL）运行。
#   bash scripts/model/gridsearch/gs_progress.sh        # 默认看网格 A；看网格 B / 第二阶段：加参数 b / s2
W=${1:-a}
O=/root/OralMicro-FM/runs_paper/gs_spf
for h in oralfm-cs oralfm-cs2 oralfm-cs3 oralfm-cs4 oralfm-cs5 oralfm-cs6 oralfm-cs7 oralfm-cs8; do
  timeout 30 ssh -o ConnectTimeout=15 $h "/root/fmenv/bin/python - $h $W" <<EOF 2>/dev/null || echo "$h  连接失败"
import json, re, sys, pathlib
h, w = sys.argv[1], sys.argv[2]
O = pathlib.Path("$O")
P = json.load(open(O / f"plan_{w}.json"))
st = P["stage"]; cells = [c["name"] for c in P["hosts"][h]]
done = [c for c in cells if (O / "results" / st / f"{c}.json").exists()]
stop = 3820 if st == "s1" else 11110
cur = next((c for c in cells if c not in done), None)
msg = "本波全部完成"
if cur:
    log = O / st / cur / "train.log"
    s = re.findall(r"step (\d+)", log.read_text()) if log.exists() else []
    msg = f"当前 {cur}  第 {s[-1] if s else 0} / {stop} 步"
print(f"{h:11s} 已完成 {len(done)}/{len(cells)} 格  {msg}")
EOF
done
