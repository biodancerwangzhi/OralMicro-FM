#!/bin/bash
# R2 评测工人（LAN）。可以同时开几个：每个工人从 runs_paper/rebuild/r2/ 里找一个"有 done.json、没评测、没人在评"的模型，
# 跑完整的 eval_all.sh，结果名 = 目录名（i1_s0 …）。抢占用 mkdir logs/r2_eval/lock/<名>。没有可做的就退出。
# usage: for k in 1 2 3; do tmux new -d -s r2e$k 'bash scripts/paper/rebuild/r2_eval.sh'; done
ROOT=~/OralMicro-FM; L=$ROOT/logs/r2_eval; mkdir -p $L/lock; cd $ROOT
while true; do
  n=""
  for d in runs_paper/rebuild/r2/*/; do
    m=$(basename $d)
    [[ -f $d/done.json && ! -f bench/results/rebuild/$m/result.json ]] || continue
    mkdir $L/lock/$m 2>/dev/null || continue
    n=$m; break
  done
  [[ -z "$n" ]] && break
  echo "EVAL_START $n $(date +%F_%T)" >> $L/queue.log
  if bash scripts/paper/rebuild/eval_all.sh runs_paper/rebuild/r2/$n $n > $L/$n.log 2>&1; then
    echo "EVAL_END $n $(date +%F_%T)" >> $L/queue.log
  else echo "EVAL_FAIL $n $(date +%F_%T)" >> $L/queue.log; fi
done
