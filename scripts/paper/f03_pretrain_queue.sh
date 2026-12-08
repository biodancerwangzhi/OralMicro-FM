#!/usr/bin/env bash
# 图 3 的队列（在 LAN 上跑）：算出全部数字，再汇总成一个结果文件。
# 正式用法（网格搜索选定模型之后）：  bash f03_pretrain_queue.sh
# 试跑用法（选定之前，用 CPU）：      bash f03_pretrain_queue.sh --standin 模型目录 --device cpu --threads 8
# 可以重复启动：已经算完的步骤会自动跳过。
set -euo pipefail
cd "$(dirname "$0")"
export PY=${PY:-$HOME/miniconda3/envs/fm-bench/bin/python}    # 默认用 fm-bench 环境的 python
{ echo "[$(date '+%m-%d %H:%M')] start $*"
  "$PY" f03_pretrain_run.py run "$@"         # 损失曲线、遮盖恢复、嵌入、部位聚类、丰度读出
  "$PY" f03_pretrain_run.py collect "$@"     # 写出 f03_pretrain_results.json
  echo "[$(date '+%m-%d %H:%M')] end"; } 2>&1 | tee -a "../../runs_paper/f03_queue.log"
