#!/bin/bash
# 11-21：用户选 1。种级先排 + 只遮种级 + 不折叠 + 属级注意力权重 0.1（第七批小数据候选），混合网格选中格超参（d512 l8 h8 lr 5e-4 mask 0.3，11,110 步，种子 0），全量训练后做全部评测。
# 对照：种级 12 层 sp_l12、混合 8 层 old / old_s1 / old_s2、CLR（结果都已有）。tmux spfull，日志 logs/final/spf_ga10_l8_s0.*
ROOT=~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python; cd $ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=spf_ga10_l8_s0; R=runs_paper/rebuild/final/$N
[ -f $R/done.json ] || $PY scripts/model/c02_pretrain.py --name $N --out $ROOT/runs_paper/rebuild/final \
  --corpus $ROOT/data/preprocess/corpus/16S_subj_v1 --pairs $ROOT/data/preprocess/corpus/16S_subj_v1/pairs_duprep.tsv --tax hybrid --enc rank --bins log --n-bins 16 \
  --max-len 512 --tech-drop 0.1 --drop 0.1 --obj mlm --mask-weight invfreq --con-w 0.2 --con-n 64 --con-tau 0.1 --con-study 4 --con-partner 0.8 \
  --con-thin 0.05 --con-fold 0 --con-tech-drop 0.8 --con-bias 1.0 --alpha 0.5 --batch 128 --wd 0.05 --warmup 0.03 --epochs 23.27 --seed 0 \
  --workers 6 --ckpt --d 512 --layers 8 --sp-first --mask-sp --g-attn 0.1 --heads 8 --lr 0.0005 --mask-p 0.3 --stop-step 11110 --ff 2048 > logs/final/$N.train.log 2>&1
[ -f $R/done.json ] || { echo FINAL_TRAIN_FAIL; exit 1; }
echo FINAL_TRAIN_DONE
bash scripts/paper/rebuild/eval_all.sh $R $N > logs/final/$N.eval.log 2>&1
D=bench/results/rebuild/$N
$PY scripts/paper/rebuild/e2_temporal.py --run $R --json $D/e2_sp.json --sp-only > logs/final/$N.e2sp.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode spmask --json $D/e3_spmask.json > logs/final/$N.e3sm.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode dropgenus --json $D/e3_dropgenus.json > logs/final/$N.e3dg.log 2>&1
echo FINAL_ALL_DONE
