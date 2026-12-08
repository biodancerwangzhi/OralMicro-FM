#!/bin/bash
# 11-22：网格 gs_spf 第二阶段第 2 名（d512_l12_h8_lr0.0005_m0.3）按选中模型的同一套评测算一遍，只为对照，不改选择结果。
# = eval_all.sh + final_gsspf_m015_extra.sh 的三条，命令完全相同，只换模型目录和名字。
cd ~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=gsspf_m03; R=runs_paper/gs_spf/s2/d512_l12_h8_lr0.0005_m0.3; D=bench/results/rebuild/$N
bash scripts/paper/rebuild/eval_all.sh $R $N > logs/final/$N.eval.log 2>&1 || { echo FAIL_EVAL > logs/final/$N.extra.done; exit 1; }
$PY scripts/paper/rebuild/e2_temporal.py --run $R --json $D/e2_sp.json --sp-only > logs/final/$N.e2sp.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode spmask --json $D/e3_spmask.json > logs/final/$N.e3sm.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode dropgenus --json $D/e3_dropgenus.json > logs/final/$N.e3dg.log 2>&1
echo DONE_EXTRA > logs/final/$N.extra.done
