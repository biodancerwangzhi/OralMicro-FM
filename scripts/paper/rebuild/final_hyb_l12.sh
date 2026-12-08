#!/bin/bash
# 11-20：原混合输入 + 种级网格搜索选中格的超参（d512 l12 h8 lr 5e-4 mask 0.3，11,110 步，种子 0），全量训练后做全部评测。
# 对照：种级选中格 runs_paper/gs/s2/d512_l12_h8_lr0.0005_m0.3（评测名 sp_l12，另一条命令并行跑）、CLR（baselines 里已有）。
ROOT=~/OralMicro-FM; PY=~/miniconda3/envs/fm-bench/bin/python; cd $ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=hyb_l12_s0; R=runs_paper/rebuild/final/$N
[ -f $R/done.json ] || $PY scripts/model/c02_pretrain.py --name $N --out $ROOT/runs_paper/rebuild/final \
  --corpus $ROOT/data/preprocess/corpus/16S_subj_v1 --pairs $ROOT/data/preprocess/corpus/16S_subj_v1/pairs_duprep.tsv --tax hybrid --enc rank --bins log --n-bins 16 \
  --max-len 512 --tech-drop 0.1 --drop 0.1 --obj mlm --mask-weight invfreq --con-w 0.2 --con-n 64 --con-tau 0.1 --con-study 4 --con-partner 0.8 \
  --con-thin 0.05 --con-fold 0.5 --con-tech-drop 0.8 --con-bias 1.0 --alpha 0.5 --batch 128 --wd 0.05 --warmup 0.03 --epochs 23.27 --seed 0 \
  --workers 6 --ckpt --d 512 --layers 12 --heads 8 --lr 0.0005 --mask-p 0.3 --stop-step 11110 --ff 2048 > logs/final/$N.train.log 2>&1
[ -f $R/done.json ] || { echo FINAL_TRAIN_FAIL; exit 1; }
echo FINAL_TRAIN_DONE
bash scripts/paper/rebuild/eval_all.sh $R $N > logs/final/$N.eval.log 2>&1
D=bench/results/rebuild/$N
$PY scripts/paper/rebuild/e2_temporal.py --run $R --json $D/e2_sp.json --sp-only > logs/final/$N.e2sp.log 2>&1
$PY scripts/paper/rebuild/x_e3_diag.py --run $R --mode dropgenus --json $D/e3_dropgenus.json > logs/final/$N.e3dg.log 2>&1
echo FINAL_ALL_DONE
