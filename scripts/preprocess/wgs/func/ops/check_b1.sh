#!/bin/bash
# 查 Lightsail 上阶段 B1（只跑 MetaPhlAn，共 290 个 run）的进度。在本机运行，只读，不改服务器上任何东西。
# 用法：bash scripts/preprocess/wgs/func/ops/check_b1.sh
ssh -o ConnectTimeout=20 oralfm 'bash -s' <<'EOF'
L=/data/func/log/fix_b1.log
total=$(grep -m1 -o "^[0-9]* runs to do" $L | cut -d" " -f1); total=${total:-290}
done_n=$(grep -c " mpa_done " $L)
other=$(grep -E "^\[[0-9]+/[0-9]+\]" $L | grep -vc " mpa_done ")
echo "Time (server UTC): $(date -u '+%m-%d %H:%M')"
echo "B1 progress: $done_n / $total done; status not mpa_done: $other"
echo "Last 3:"; grep -E "^\[[0-9]+/[0-9]+\]" $L | tail -3 | cut -c1-90
if grep -q "FIX_B1_EXIT" $L /data/func/log/*.log 2>/dev/null; then
  echo "Exit marker: $(grep -h 'FIX_B1_EXIT' $L /data/func/log/*.log | tail -1)"
fi
cur=$(pgrep -af "bin/metaphlan " | grep -o "/work/func/[A-Z0-9]*" | head -1 | xargs -r basename)
if [ -n "$cur" ]; then
  # 用最近 10 个 run 的 MetaPhlAn 分钟数估算剩余时间（每个 run 另加约 2 分钟下载和去宿主）
  avg=$(grep " mpa_done " $L | tail -10 | sed -E 's/.*metaphlan ([0-9.]+) humann.*/\1/' | awk '{s+=$1} END {printf "%.1f", s/NR+2}')
  left=$((total - done_n))
  echo "Running: $cur; recent avg $avg min each; $left left, about $(awk -v a=$avg -v n=$left 'BEGIN {printf "%.1f", a*n/60}') h"
elif [ "$done_n" -ge "$total" ]; then
  echo "B1 all done; no MetaPhlAn process running."
else
  echo "Note: no MetaPhlAn process running but not finished (downloading, host removal, or stopped). Check again in 5 min; if unchanged, tell Claude."
fi
echo "Disk: $(df -h /data | tail -1 | awk '{print $4" free"}'); memory available: $(free -g | awk 'NR==2 {print $7" GB"}')"
EOF
