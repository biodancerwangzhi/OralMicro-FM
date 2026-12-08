#!/usr/bin/env bash
# 定期把服务器上的结果拉回本地（只增不删，服务器端文件保留）
# 用法: nohup bash scripts/preprocess/s16/ops/sync_from_server.sh > data/server/sync.log 2>&1 &
#       INTERVAL=7200 DEST=/mnt/e/OralMicro-FM/data/server bash scripts/preprocess/s16/ops/sync_from_server.sh
set -u
HOST=${HOST:-biodancer@13.210.66.111}
KEY=${KEY:-$HOME/.ssh/LightsailDefaultKey-ap-southeast-2.pem}
DEST=${DEST:-/mnt/e/OralMicro-FM/data/server}
INTERVAL=${INTERVAL:-7200}      # 秒
MIN_FREE_GB=${MIN_FREE_GB:-20}  # 本地剩余空间低于此值就停止
SSH="ssh -i $KEY -o IdentitiesOnly=yes -o ServerAliveInterval=30"

while true; do
  free=$(df -BG --output=avail "$DEST" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "$(date '+%F %T') local free ${free}G < ${MIN_FREE_GB}G, stopping sync"; exit 1
  fi
  for d in w16 wgs; do
    $SSH "$HOST" "test -d /data/$d" 2>/dev/null || continue
    mkdir -p "$DEST/$d"
    # 运行中的 sqlite 不能直接拷，先在服务器上做一致性快照
    $SSH "$HOST" "sqlite3 /data/$d/state.sqlite '.backup /data/$d/state.snapshot.sqlite'" \
      && rsync -a --partial -e "$SSH" "$HOST:/data/$d/state.snapshot.sqlite" "$DEST/$d/state.sqlite"
    # 只拉已写完的产物（管道先写临时文件再改名，*.tmp 排除）
    rsync -a --partial --exclude='*.tmp' --exclude='*.part' -e "$SSH" \
      "$HOST:/data/$d/" "$DEST/$d/" --exclude='state*.sqlite*' \
      && echo "$(date '+%F %T') $d synced: $(find "$DEST/$d" -name '*.gz' | wc -l) files, $(du -sh "$DEST/$d" | cut -f1)"
  done
  sleep "$INTERVAL"
done
