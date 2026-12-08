#!/bin/bash
# 11-22 图 4：最终输入选定格（fm_spf_sel）和同结构未训练对照（fm_spf_untrained）的线性探针，口径和 hyb_eval_queue.sh、lc_f04_1118.sh 一样。
# 嵌入是 f03_pretrain_run.py 用 last.pt 写的 runs_paper/f03/emb/f03_{selected,untrained}_mean.npy（先拷到 bench/emb）。只跑探针，不训练模型。
set -e
H=~/OralMicro-FM
cp $H/runs_paper/f03/emb/f03_selected_mean.npy $H/bench/emb/fm_spf_sel_mean.npy
cp $H/runs_paper/f03/emb/f03_untrained_mean.npy $H/bench/emb/fm_spf_untrained_mean.npy
cd $H/scripts/paper/bench
PY=~/miniconda3/envs/fm-bench/bin/python
$PY probe.py --feats emb:fm_spf_sel_mean,emb:fm_spf_untrained_mean --learner lr --splits grp,grp1,grp2,grp3,grp4,rand,loso --jobs 20
$PY probe.py --feats emb:fm_spf_sel_mean,emb:fm_spf_untrained_mean --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
echo DONE_SPF_F04
