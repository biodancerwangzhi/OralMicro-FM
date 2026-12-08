#!/bin/bash
# 图 1：Susagi 按论文原本的输入重跑（MicrobeAtlas 97% OTU 名单 + 官方 ProkBERT 向量 + 不带文本的权重，大、小两个模型）。在 LAN 上跑。
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
export ORALFM_HOME=~/OralMicro-FM PYTHONWARNINGS=ignore
W=/mnt/data/oralfm/susagi; P=$ORALFM_HOME/scripts/paper/eval_pending
mkdir -p $W/logs
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $W/logs/queue.log; }
conda activate fm-mgm2
for s in large small; do
  step "embed $s"; python $P/f01_whyoral_susagi_run.py $s > $W/logs/embed_$s.log 2>&1 || { step "embed $s FAILED"; exit 1; }
done
conda activate fm-bench
cd $ORALFM_HOME/scripts/paper/bench
step probe; python probe.py --feats emb:susagi_large_mean,emb:susagi_small_mean --learner lr --splits grp --jobs 16 > $W/logs/probe.log 2>&1 || step "probe FAILED"
step DONE
