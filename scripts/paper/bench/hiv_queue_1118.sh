#!/bin/bash
# 11-18：hiv 任务改版后（552/5 研究 → 600/6 研究）重跑探针；旧结果在 results/probe_hiv_frozen_1117/
cd ~/OralMicro-FM/scripts/paper/bench; PY=~/miniconda3/envs/fm-bench/bin/python; set -x
F=emb:fm_hyb_sel_mean,emb:fm_hyb_sel_cls,emb:fm_hyb_untrained_mean,emb:fm_hyb_lr25m30_mean,emb:fm_gs_selected_mean,emb:fm_gs_selected_cls,emb:fm_gs_untrained_mean,clr:species:base,clr:genus:base,emb:mgm_base_mean,emb:mgm2_small_base_mean_pool,emb:mgm2_medium_base_mean_pool,emb:mgm2_large_base_mean_pool,emb:mgm2_xlarge_base_mean_pool,emb:wp6m_base_mean,emb:wp45m_base_mean,emb:wp170m_base_mean
$PY probe.py --feats $F --tasks hiv --learner lr --splits grp,grp1,grp2,grp3,grp4,rand,loso --jobs 20
$PY probe.py --feats emb:fm_hyb_sel_mean,emb:fm_gs_selected_mean,clr:species:base,clr:genus:base --tasks hiv --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
echo DONE_HIV
