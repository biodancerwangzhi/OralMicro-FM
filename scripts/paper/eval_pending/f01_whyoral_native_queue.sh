#!/bin/bash
# Figure 1, native-input route for the general models: the bench runs annotated the MGnify way
# (MAPseq 2.1.1 + SILVA SSU build 20200130, genus table) -> MGM and Waypoint embeddings -> the same linear probe.
# Same runs, labels and folds as the main bench (data/preprocess/bench/tasks); only the feature directory differs.
# Steps before this one (CPU, /mnt/data/oralfm/native_silva): extract.py, full.sh, to_tax_long.py, build_mgnify_feat.py.
# MGM2 is not run here: it waits for the NTv3 sequence embeddings.
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
act() { set +u; conda activate "$1"; set -u; }
export ORALFM_HOME=~/OralMicro-FM PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
N=$ORALFM_HOME/bench/native_silva
export BENCH_FEAT=$N/feat BENCH_EMB=$N/emb BENCH_RES=$N/results
mkdir -p $N/emb $N/results $N/logs
cd $ORALFM_HOME/scripts/paper/bench
step() { echo "[$(date "+%m-%d %T")] $*" | tee -a $N/logs/queue.log; }
step "embed mgm";      act fm-mgm;      python embed_mgm.py base      > $N/logs/embed_mgm.log 2>&1      || step "mgm FAILED"
step "embed waypoint"; act fm-waypoint; python embed_waypoint.py base > $N/logs/embed_waypoint.log 2>&1 || step "waypoint FAILED"
act fm-bench; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
F=$(ls $N/emb | grep -E "_base_(last|mean)\.npy$" | sed "s/\.npy$//; s/^/emb:/" | paste -sd,)
step "probe clr:genus:base,$F"
python probe.py --feats clr:genus:base,$F --learner lr --splits grp --jobs 16 > $N/logs/probe.log 2>&1 || step "probe FAILED"
step "end"
