#!/bin/bash
# 网格 B 自动收尾（在本机跑，做 LAN↔CS 中转）：
# 每 5 分钟查一遍 8 台 CS，哪台的格子出了结果就拉到 LAN，并在 gs_b_pulled.txt 记一行“可以关机”；
# 8 个结果在 LAN 上齐了以后，在 LAN 的 tmux gs2 里跑 s05_gridsearch_run.py run（写 promoted.json → 第二阶段 3 格 → selected.json）。
cd /mnt/e/OralMicro-FM/scripts/model/gridsearch
export GS_GRID=s05_gridsearch_grid_spf.json GS_OUT=runs_paper/gs_spf
LOG=/mnt/e/OralMicro-FM/runs_paper/gs_b_pulled.txt
mkdir -p "$(dirname $LOG)"; touch $LOG
CELLS=$(ssh oralfm-lan "cd ~/OralMicro-FM && python3 -c \"import json;p=json.load(open('runs_paper/gs_spf/plan_b.json'));[print(h,c['name']) for h,v in p['hosts'].items() for c in v]\"")
while true; do
  while read -r h c; do
    grep -q "^$h " $LOG && continue
    [ "$h" = oralfm-cs5 ] && continue          # cs5 那一格改在 LAN 上跑（amendment_2026-11-22）
    if timeout 60 ssh -o ConnectTimeout=20 -o BatchMode=yes $h "test -f ~/OralMicro-FM/runs_paper/gs_spf/results/s1/$c.json && test -f ~/OralMicro-FM/runs_paper/gs_spf/s1/$c/done.json" 2>/dev/null; then
      HOSTS_OVERRIDE=$h timeout 600 bash s05_gridsearch_sync.sh pull >/dev/null 2>&1
      if ssh oralfm-lan "test -f ~/OralMicro-FM/runs_paper/gs_spf/results/s1/$c.json && test -f ~/OralMicro-FM/runs_paper/gs_spf/s1/$c/done.json"; then
        echo "$h $c pulled $(date '+%m-%d %H:%M') 可以关机" >> $LOG
        echo "$h pulled"
      fi
    fi
  done <<< "$CELLS"
  # 8 个网格 B 结果（含 LAN 上重跑的 cs5 那一格）都在 LAN 上齐了才开始第二阶段
  n=$(ssh oralfm-lan "cd ~/OralMicro-FM/runs_paper/gs_spf && for c in \$(python3 -c \"import json;p=json.load(open('plan_b.json'));[print(c['name']) for v in p['hosts'].values() for c in v]\"); do test -f results/s1/\$c.json && test -f s1/\$c/done.json && echo \$c; done | wc -l")
  if [ "$n" -ge 8 ]; then
    ssh oralfm-lan "cd ~/OralMicro-FM/scripts/model/gridsearch && tmux new -d -s gs2 'GS_GRID=s05_gridsearch_grid_spf.json PYTHONPATH=. ~/miniconda3/envs/fm-bench/bin/python s05_gridsearch_run.py run 2>&1 | tee -a ../../../runs_paper/gs_spf/gs_s2_lan.log'"
    echo "ALL 8 PULLED; stage 2 started on LAN tmux gs2 $(date '+%m-%d %H:%M')" | tee -a $LOG
    exit 0
  fi
  sleep 300
done
