#!/usr/bin/env bash
# 表 S5（hybrid 版）多机同步，在本机（WSL）运行；三台 Cloud Studio 和 LAN 之间不直连，都经过本机中转。
#   bash s05_gridsearch_sync.sh push           # LAN 上的代码、网格、plan_*.json、三个决定 -> 每台 Cloud Studio
#   bash s05_gridsearch_sync.sh pull           # 每台 Cloud Studio 的结果 json 和训练目录里的小文件 -> LAN（不传 .pt）
#   bash s05_gridsearch_sync.sh start a        # 在每台 Cloud Studio 的 tmux 会话 gs 里跑 `multi.py work a <host>`
#   bash s05_gridsearch_sync.sh tail           # 每台机器的最后几行日志和 GPU 占用
set -euo pipefail
HOSTS=(${HOSTS_OVERRIDE:-oralfm-cs oralfm-cs2 oralfm-cs3 oralfm-cs4 oralfm-cs5 oralfm-cs6 oralfm-cs7 oralfm-cs8})
LAN=oralfm-lan
GRID=${GS_GRID:-s05_gridsearch_grid_hybrid.json}
OUT=${GS_OUT:-runs_paper/gs_hybrid}
CSPY=/root/fmenv/bin/python
P=scripts/model/gridsearch

push() {
  for h in "${HOSTS[@]}"; do
    ssh "$LAN" "cd ~/OralMicro-FM && tar czf - --exclude=__pycache__ scripts/paths.py scripts/model/*.py $P/s05_gridsearch_* \
        \$(cd ~/OralMicro-FM && ls $OUT/plan_*.json $OUT/structure.json $OUT/promoted.json 2>/dev/null)" \
      | ssh "$h" "mkdir -p ~/OralMicro-FM && cd ~/OralMicro-FM && tar xzf -"
    echo "pushed -> $h"
  done
}

pull() {
  for h in "${HOSTS[@]}"; do
    ssh "$h" "cd ~/OralMicro-FM && [ -d $OUT ] && find $OUT \( -path '$OUT/results/*' -name '*.json' \) -o \
        \( -path '$OUT/s*/*' \( -name args.json -o -name train.log -o -name metrics.jsonl -o -name done.json \) \) \
        -o -name 'gs_*.log' | tar czf - -T -" \
      | ssh "$LAN" "cd ~/OralMicro-FM && tar xzf -"
    echo "pulled <- $h"
  done
}

start() {
  for h in "${HOSTS[@]}"; do
    ssh "$h" "tmux has-session -t gs 2>/dev/null && { echo '$h: session gs already running'; exit 0; }; \
      mkdir -p ~/OralMicro-FM/$OUT && cd ~/OralMicro-FM/$P && \
      tmux new -d -s gs 'export GS_GRID=$GRID PY=$CSPY PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
        $CSPY s05_gridsearch_multi.py work $1 $h >> ~/OralMicro-FM/$OUT/gs_$1_$h.log 2>&1' && echo '$h: started wave $1'"
  done
}

tail_() {
  for h in "${HOSTS[@]}"; do
    echo "== $h"
    ssh "$h" "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
      tail -n 3 ~/OralMicro-FM/$OUT/gs_*_$h.log 2>/dev/null | cut -c1-200" || true
  done
}

case "${1:-}" in
  push) push ;; pull) pull ;; start) start "$2" ;; tail) tail_ ;;
  *) echo "usage: $0 push | pull | start <a|b|s2> | tail"; exit 1 ;;
esac
