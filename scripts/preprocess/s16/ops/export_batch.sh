#!/usr/bin/env bash
# 服务器端：导出下一批 derep（排除之前所有批次），切成 1G 分块供本地拉取。
# 由本地 scripts/preprocess/s16/ops/pull_batches.py 通过 ssh 调用；状态写到 /data/export/derep_bNN.status：
#   READY = 分块已就绪   SKIP = 新完成的 run 不足一批   FAIL = 导出失败
# 用法: bash export_batch.sh NN [N]
set -u
NN=$1; N=${2:-20000}
E=/data/export; B=derep_b$NN
cd $E || exit 1
if [ -f $B.status ] && grep -q READY $B.status; then echo "$B already READY"; exit 0; fi
echo RUNNING > $B.status
EX=(); for f in *.runs.tsv; do [ "$f" = "$B.zip.runs.tsv" ] || EX+=(--exclude "$f"); done
python3 ~/OralMicro-FM/scripts/preprocess/s16/ops/export_derep.py --n "$N" --full "${EX[@]}" --out $E/$B.zip > $B.log 2>&1
rc=$?
if [ $rc = 3 ]; then echo SKIP > $B.status; exit 0; fi
if [ $rc != 0 ]; then rm -f $B.zip $B.zip.part $B.zip.runs.tsv; echo FAIL > $B.status; exit 1; fi
P=parts_$B
mkdir -p $P && rm -f $P/$B.zip.part??
if split -b 1G -d -a 2 $B.zip $P/$B.zip.part && md5sum $B.zip | cut -c1-32 > $P/$B.zip.md5 \
   && cp $B.zip.runs.tsv $P/; then
  rm -f $B.zip          # 分块就是副本，原 zip 不再需要
  echo READY > $B.status
else
  echo FAIL > $B.status; exit 1
fi
