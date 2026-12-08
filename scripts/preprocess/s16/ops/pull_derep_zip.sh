#!/usr/bin/env bash
# 经本地代理并发拉取服务器上切好的 derep_b01.zip 分块，下完拼接并校验 md5
# 用法: nohup bash scripts/preprocess/s16/ops/pull_derep_zip.sh > data/server/pull_derep.log 2>&1 &
set -u
DST=/mnt/e/OralMicro-FM/data/server/derep_b01_parts
OUT=/mnt/e/OralMicro-FM/data/server/derep_b01.zip
SRC=/data/export/parts
JOBS=${JOBS:-12}
SSH='ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 -o ProxyCommand="nc -X connect -x 127.0.0.1:7890 %h %p"'
mkdir -p "$DST"

list=$(eval "$SSH oralfm 'ls $SRC'") || { echo "list failed"; exit 1; }

# 每个文件失败重试，最多 20 次（--partial 断点续传）
pull() {
  f=$1
  for i in $(seq 20); do
    rsync -a --partial --timeout=120 -e "$SSH" "oralfm:$SRC/$f" "$DST/" && { echo "$(date +%T) ok $f"; return 0; }
    echo "$(date +%T) retry $i $f"; sleep 10
  done
  echo "$(date +%T) FAILED $f"; return 1
}
export -f pull; export DST SRC SSH

echo "$(date +%T) start, $(echo "$list" | wc -l) files, $JOBS jobs"
echo "$list" | xargs -P "$JOBS" -I{} bash -c 'pull {}' || { echo "some parts failed, rerun script"; exit 1; }

echo "$(date +%T) concat"
cat "$DST"/derep_b01.zip.part?? > "$OUT.tmp"
want=$(awk '{print $1}' "$DST/derep_b01.zip.md5")
got=$(md5sum "$OUT.tmp" | awk '{print $1}')
if [ "$want" = "$got" ]; then
  mv "$OUT.tmp" "$OUT"; cp "$DST/derep_b01.zip.runs.tsv" "$OUT.runs.tsv"
  rm -f "$DST"/derep_b01.zip.part??
  echo "$(date +%T) DONE md5 ok $got"
else
  echo "$(date +%T) MD5 MISMATCH want=$want got=$got (parts kept)"; exit 1
fi
