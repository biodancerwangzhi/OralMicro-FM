#!/bin/bash
# 选中模型（gs_spf d512_l12_h8）补"只看种级"的 E2 和 E3 的 spmask / dropgenus，和 final_spf_ga10.sh 第 16–18 行相同
cd ~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python
N=gsspf_m015; R=runs_paper/gs_spf/s2/d512_l12_h8; D=bench/results/rebuild/$N
$PY scripts/paper/rebuild/e2_temporal.py --run $R --json $D/e2_sp.json --sp-only > logs/final/$N.e2sp.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode spmask --json $D/e3_spmask.json > logs/final/$N.e3sm.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode dropgenus --json $D/e3_dropgenus.json > logs/final/$N.e3dg.log 2>&1
echo DONE_EXTRA > logs/final/$N.extra.done
