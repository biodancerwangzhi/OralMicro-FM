#!/bin/bash
# W2 learning curves: LR on clr-species + FM comb_rsd, then RF on clr-species.
cd ~/OralMicro-FM/scripts/paper/bench
PY=~/miniconda3/envs/fm-bench/bin/python
set -x
$PY probe.py --feats clr:species:base,emb:fm_comb_rsd_mean --learner lr \
  --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 3 --jobs 20
$PY probe.py --feats clr:species:base --learner rf \
  --splits grp --fracs 0.01,0.05,0.1,0.25,0.5,1.0 --seeds 1 --jobs 16
echo DONE_LC
