#!/bin/bash
# 11-18: hybrid 选定格（fm_hyb_sel）和未训练对照（fm_hyb_untrained）的探针评测，口径和 fm_gs_selected 一样。
cd ~/OralMicro-FM/scripts/paper/bench
PY=~/miniconda3/envs/fm-bench/bin/python
set -x
$PY probe.py --feats emb:fm_hyb_sel_mean,emb:fm_hyb_untrained_mean --learner lr --splits grp,grp1,grp2,grp3,grp4,rand,loso --jobs 20
$PY probe.py --feats emb:fm_hyb_sel_mean,emb:fm_hyb_sel_cls --learner lr --splits grp --jobs 20
$PY probe.py --feats emb:fm_hyb_sel_mean --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
BENCH_DIR=~/OralMicro-FM/bench/mgnify $PY probe.py --feats emb:fm_hyb_sel_mean --learner lr --splits grp,grp1,grp2,grp3,grp4,rand --jobs 20
BENCH_DIR=~/OralMicro-FM/bench/wgs $PY probe.py --feats emb:fm_hyb_sel_mean,clr:species:base,clr:genus:base --learner lr --splits grp,rand --jobs 20
echo DONE_HYB_EVAL
