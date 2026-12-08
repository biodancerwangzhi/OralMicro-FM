#!/usr/bin/env bash
# 夜间接力（本机 WSL 上运行）：等三台 Cloud Studio 的网格 A 跑完、把结果拉回 LAN，
# 然后在 LAN 上用单机流程 `s05_gridsearch_run.py run` 接着跑（网格 B -> 晋级 -> 第二阶段 -> 选定）。
# 到 DEADLINE 还没跑完的机器不再等：它没完成的网格 A 格子由 LAN 的 run 自己补训。
#   bash s05_gridsearch_night_lan.sh [截止时刻，默认 03:30]
# 停止：kill 本脚本；LAN 上已启动的训练用 `pkill -f s05_gridsearch_run.py` 和 `pkill -f c02_pretrain.py`（在 LAN 上执行）
set -uo pipefail
cd "$(dirname "$0")"
LAN=oralfm-lan
OUT=runs_paper/gs_hybrid
LOG=/tmp/s05_night_lan.log
DL=${1:-03:30}
DEADLINE=$(date -d "today $DL" +%s); [ "$DEADLINE" -lt "$(date +%s)" ] && DEADLINE=$(date -d "tomorrow $DL" +%s)
declare -A CELLS=(
  [oralfm-cs]="d768_l12_h8 d512_l12_h8 d512_l8_h8 d320_l12_h4 d192_l12_h8 d512_l4_h4 d320_l4_h4 d192_l4_h4"
  [oralfm-cs2]="d768_l12_h4 d512_l12_h4 d768_l4_h4 d320_l12_h8 d320_l8_h4 d192_l12_h4 d192_l8_h8 d192_l4_h8"
  [oralfm-cs3]="d768_l8_h8 d768_l8_h4 d768_l4_h8 d512_l8_h4 d320_l8_h8 d512_l4_h8 d192_l8_h4 d320_l4_h8")
declare -A DONE=()
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

host_done() {   # 这台机器分到的格子都有结果 json 和 done.json
  local h=$1 q=""
  for c in ${CELLS[$h]}; do q+=" [ -f $OUT/results/s1/$c.json ] && [ -f $OUT/s1/$c/done.json ] &&"; done
  timeout 60 ssh -o ConnectTimeout=15 "$h" "cd ~/OralMicro-FM &&$q true" 2>/dev/null
}
pull() { HOSTS_OVERRIDE=$1 timeout 300 bash s05_gridsearch_sync.sh pull >/dev/null 2>&1 && log "pulled <- $1" || log "pull failed: $1"; }

log "start; deadline $(date -d @$DEADLINE '+%m-%d %H:%M')"
while :; do
  for h in "${!CELLS[@]}"; do
    [ -n "${DONE[$h]:-}" ] && continue
    if host_done "$h"; then pull "$h" && DONE[$h]=1 && log "$h: grid A finished"; else pull "$h"; fi
  done
  [ ${#DONE[@]} -eq 3 ] && { log "all three finished"; break; }
  [ "$(date +%s)" -ge "$DEADLINE" ] && { log "deadline reached; not finished: $(for h in "${!CELLS[@]}"; do [ -z "${DONE[$h]:-}" ] && echo -n "$h "; done)"; break; }
  sleep 600
done

# LAN：等探究实验占用的 GPU 空出来；没跑完的网格 A 目录（只有拉回的日志、没有 done.json）挪开，免得 LAN 补训时日志接在后面
ssh "$LAN" "cd ~/OralMicro-FM && while pgrep -f x_oralcheck_run.py >/dev/null; do sleep 30; done; \
  for d in $OUT/s1/*/; do [ -f \$d/done.json ] || mv \$d \${d%/}.partial_cs; done; \
  cd scripts/model/gridsearch && GS_GRID=s05_gridsearch_grid_hybrid.json setsid nohup ~/miniconda3/envs/fm-bench/bin/python \
  s05_gridsearch_run.py run >> ~/OralMicro-FM/$OUT/gs_lan_run.log 2>&1 < /dev/null & echo started" | tee -a "$LOG"
log "LAN run launched; log $OUT/gs_lan_run.log on LAN"
