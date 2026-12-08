#!/bin/bash
# 重建任务 R0：不需要训练的基线，只跑一次（LAN）。种级 CLR、属级 CLR、同结构未训练网络。
# 共现、近邻这两个基线不单独跑：E2 的近邻和 E3 的共现在 e2_temporal.py / e3_perturb.py 里和模型一起算。
set -e
ROOT=~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python
S=$ROOT/scripts; D=$ROOT/bench/results/rebuild/baselines
mkdir -p $D; cd $ROOT
set -x
(cd scripts/paper/bench && for f in clr:species:base clr:genus:base emb:fm_hyb_untrained_mean; do
  $PY probe.py --feats $f --learner lr --splits grp --jobs 20
  $PY probe.py --feats $f --learner lr --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
done)
$PY $S/paper/rebuild/e4_wgs.py --models fm_hyb_untrained=runs_paper/f03/untrained=last --feats clr_species,clr_genus --json $D/e4.json
$PY $S/paper/rebuild/collect.py --name clr_species --feat clr-species-base --e4-key clr_species
$PY $S/paper/rebuild/collect.py --name clr_genus --feat clr-genus-base --e4-key clr_genus
$PY $S/paper/rebuild/collect.py --name untrained --feat emb-fm_hyb_untrained_mean --e4-key fm_hyb_untrained
echo DONE_BASELINES
