#!/bin/bash
# Snapshot the 4 benchmark envs and the model versions -> notebooks/env/ (read by 02_embed_finetune.ipynb)
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
O=$(cd "$(dirname "$0")" && pwd)/env; M=${ORALFM_HOME:-~/OralMicro-FM}/models/external
mkdir -p $O
for e in fm-bench fm-mgm fm-waypoint fm-mgm2; do
  conda env export -n $e --no-builds | grep -v "^prefix:" > $O/$e.lock.yml
done
{
  printf "model\tsource\tversion\tfile\tmd5\n"
  for d in MGM MGM2 waypoint; do
    printf "%s\tgit %s\t%s\t-\t-\n" $d "$(git -C $M/$d remote get-url origin)" "$(git -C $M/$d rev-parse HEAD)"
  done
  for w in $(cd $M/pypi && ls *.whl); do printf "%s\tpypi wheel\t-\t%s\t%s\n" ${w%%-*} $w "$(md5sum $M/pypi/$w | cut -c1-32)"; done
  for f in MGM/mgm/resources/general_model/pytorch_model.bin \
           Waypoint_hf/Waypoint-6m/model.safetensors Waypoint_hf/Waypoint-45m/model.safetensors \
           Waypoint_hf/Waypoint-170m/model.safetensors \
           MGM2_hf/models/{small,medium,large,xlarge}/model.ckpt; do
    printf "%s\tweights\t-\t%s\t%s\n" "$(dirname $f)" "$f" "$(md5sum $M/$f | cut -c1-32)"
  done
} > $O/models.tsv
cat $O/models.tsv
