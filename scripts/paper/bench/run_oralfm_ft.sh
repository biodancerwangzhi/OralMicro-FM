#!/bin/bash
# W4: full fine-tuning of our OralMicro-FM vs its random-init control, identical recipe to finetune.py.
# Waits for the W3 capacity chain to release the GPU.
cd ~/OralMicro-FM/scripts/paper/bench
PY=~/miniconda3/envs/fm-bench/bin/python
TASKS=perio,caries,oscc,ibd,covid,hiv,site,sex,age
while pgrep -f run_capacity.sh >/dev/null; do sleep 60; done
echo "[$(date "+%F %T")] GPU released, starting finetune"
for M in oralfm_comb_rsd oralfm_randinit_rsd; do
  echo "[$(date "+%F %T")] $M"
  $PY finetune.py --model $M --tasks $TASKS --split grp
done
echo "[$(date "+%F %T")] DONE_FT"
