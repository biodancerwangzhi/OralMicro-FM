#!/bin/bash
# 图 1：分辨率判定实验。属 / 种 / 97% OTU / 99% OTU / zOTU 的 CLR + 线性探针（lr，grp 划分，9 个任务），不带任何模型。在 LAN 上跑，只用 CPU。
# 两路同时跑，每路每次只跑一种特征、6 个进程（每个进程要装下整张特征表，进程多了内存不够）。可以重复启动，做完的会跳过。
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
export ORALFM_HOME=~/OralMicro-FM PYTHONWARNINGS=ignore
W=/mnt/data/oralfm/resolution; P=$ORALFM_HOME/scripts/paper/eval_pending
mkdir -p $W/logs
step() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $W/logs/queue.log; }
conda activate fm-mgm2
[ -f /mnt/data/oralfm/mapref_otu/otu97.biom ] || { step otu; (cd /mnt/data/oralfm/mapref_otu && python $P/f01_whyoral_maprefotu_prep.py > prep.log 2>&1) || { step "otu FAILED"; exit 1; }; }
[ -f $ORALFM_HOME/bench/emb/res_zotu_p01.npy ] || { step prep; python $P/f01_whyoral_resolution_prep.py > $W/logs/prep.log 2>&1 || { step "prep FAILED"; exit 1; }; }
conda activate fm-bench
cd $ORALFM_HOME/scripts/paper/bench
stream() { for f in "$@"; do step "probe $f"; python probe.py --feats emb:res_$f --learner lr --splits grp --jobs 6 > $W/logs/probe_$f.log 2>&1 || step "probe $f FAILED"; step "probe $f end"; done; }
stream otu97_p001 genus_p01 species_p01 otu97_p01 &
stream otu99_p001 otu99_p01 zotu_p01 &
wait
step DONE
