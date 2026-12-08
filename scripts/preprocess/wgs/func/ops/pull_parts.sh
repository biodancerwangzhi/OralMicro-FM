#!/bin/bash
# 从 Lightsail 并行拉分块文件（本地到 Lightsail 单连接只有 ~40 KB/s）。
# 用法：bash scripts/preprocess/wgs/func/ops/pull_parts.sh <远端分块目录> <本地目录> [并行数]
# 断了重跑即可：已拉完且大小一致的分块会跳过。
R=$1; L=$2; N=${3:-16}
mkdir -p "$L"
ssh -o BatchMode=yes oralfm "cd $R && stat -c '%n %s' *" > "$L/.sizes"
pull() {
  n=$1; s=$2
  for t in 1 2 3 4 5; do
    [ -f "$L/$n" ] && [ "$(stat -c %s "$L/$n")" = "$s" ] && return 0
    timeout 1800 rsync -a --partial -e "ssh -o BatchMode=yes" "oralfm:$R/$n" "$L/$n" 2>/dev/null
  done
  echo "FAIL $n"
}
export -f pull; export R L
xargs -P "$N" -n 2 bash -c 'pull "$0" "$1"' < "$L/.sizes"
bad=0
while read -r n s; do [ "$(stat -c %s "$L/$n" 2>/dev/null)" = "$s" ] || { echo "MISSING $n"; bad=1; }; done < "$L/.sizes"
[ $bad = 0 ] && echo PULL_DONE
