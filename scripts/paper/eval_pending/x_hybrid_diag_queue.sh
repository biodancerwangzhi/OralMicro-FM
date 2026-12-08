#!/bin/bash
# 11-18 hybrid 诊断第 1 步：池化稀释+截断；hybrid 另外两个第二阶段格子编码+探针。探索性，不是正式结果。
R=~/OralMicro-FM; PY=$R/../miniconda3/envs/fm-bench/bin/python; PY=~/miniconda3/envs/fm-bench/bin/python
set -x
cd $R/scripts/paper/eval_pending
$PY x_hybrid_pool_diag.py --out runs_paper/gs_hybrid/s2 --name d512_l8_h8_lr0.0005_m0.3 --tag fm_hyb_sel
cd $R/scripts/model
$PY c03_embed.py --out $R/runs_paper/gs_hybrid/s2 --name d512_l8_h8_lr0.00025_m0.3 --ckpt last --tag fm_hyb_lr25m30
$PY c03_embed.py --out $R/runs_paper/gs_hybrid/s2 --name d512_l8_h8_lr0.0005_m0.45 --ckpt last --tag fm_hyb_lr5m45
cd $R/scripts/paper/bench
$PY probe.py --feats emb:fm_hyb_sel_spmean,emb:fm_hyb_sel_gnmean,emb:fm_hyb_lr25m30_mean,emb:fm_hyb_lr5m45_mean --learner lr --splits grp,loso --jobs 20
echo DONE_HYB_DIAG
