#!/bin/bash
# 11-22：用最终输入的选定格（runs_paper/gs_spf/s2/d512_l12_h8）重算图 3、补充图 S14、图 6、图 4。只评测，不训练。
# 旧的 hybrid 结果先挪到 *_hybrid_* 目录留底。日志 runs_paper/figs_spf_1122.log。
cd ~/OralMicro-FM/scripts/paper
PY=~/miniconda3/envs/fm-bench/bin/python
R=../../runs_paper
{ set -ex
  date
  [ -d $R/f03_hybrid_1118 ] || mv $R/f03 $R/f03_hybrid_1118
  [ -d $R/s14_hybrid_1118 ] || mv $R/s14 $R/s14_hybrid_1118
  [ -d $R/f06_hybrid_1119 ] || mv $R/f06 $R/f06_hybrid_1119
  [ -d $R/f04_hybrid_1118 ] || mv $R/f04 $R/f04_hybrid_1118
  bash f03_pretrain_queue.sh
  $PY s14_tokenspace_run.py run
  mkdir -p $R/f06; $PY f06_interp_run.py 2>&1 | tee $R/f06/run.log
  bash bench/spf_f04_1122.sh
  $PY f04_downstream_run.py
  date; echo DONE_FIGS_SPF; } 2>&1 | tee -a $R/figs_spf_1122.log
