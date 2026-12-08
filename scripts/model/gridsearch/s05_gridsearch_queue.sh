#!/usr/bin/env bash
# 表 S5 的队列（在 LAN 上跑）：先跑完整个网格搜索，再汇总成表。
# 可以重复启动：已经跑完的格子会自动跳过。
# 日志写在 runs_paper/gs/queue.log。
set -euo pipefail
cd "$(dirname "$0")"
export PY=${PY:-$HOME/miniconda3/envs/fm-bench/bin/python}    # 默认用 fm-bench 环境的 python
LOG=../../../runs_paper/gs/queue.log; mkdir -p "$(dirname "$LOG")"
{ echo "[$(date '+%m-%d %H:%M')] start"
  "$PY" s05_gridsearch_run.py run        # 两阶段搜索，直到选定模型
  "$PY" s05_gridsearch_run.py collect    # 写出结果 json 和表格 tsv
  echo "[$(date '+%m-%d %H:%M')] end"; } 2>&1 | tee -a "$LOG"
