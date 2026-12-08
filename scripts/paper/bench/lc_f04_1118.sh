#!/bin/bash
# 图 4 a 格：其他基础模型和未训练网络的学习曲线（只跑线性探针，不训练模型）；已有的结果会跳过。
cd ~/OralMicro-FM/scripts/paper/bench
PY=~/miniconda3/envs/fm-bench/bin/python
$PY probe.py --feats emb:fm_hyb_untrained_mean,emb:wp170m_base_mean,emb:wp45m_base_mean,emb:wp6m_base_mean,emb:mgm_base_mean,emb:mgm2_xlarge_base_mean_pool,emb:mgm2_large_base_mean_pool,emb:mgm2_medium_base_mean_pool,emb:mgm2_small_base_mean_pool,emb:susagi_large_mean,emb:susagi_small_mean \
  --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
echo DONE_LC_F04
