#!/bin/bash
# 查 Lightsail 上阶段 B2（B1 那 290 个 run 的 HUMAnN，8 个并行）的进度。在本机运行，只读。
# 用法：bash scripts/preprocess/wgs/func/ops/check_b2.sh
ssh -o ConnectTimeout=20 oralfm 'bash -s' <<'EOF'
L=/data/func/log/fix_b2.log
echo "Time (server UTC): $(date -u +%m-%d\ %H:%M)"
n=$(grep -c '^\[' $L); f=$(grep '^\[' $L | grep -vc ' done ')
echo "B2 progress: $n / 290 done; failed: $f"
grep '^\[' $L | tail -3 | cut -c1-110
echo "Running: $(ls /work/func 2>/dev/null | tr '\n' ' ')"
grep -q FIX_B2_EXIT $L && echo "Exit marker: $(grep FIX_B2_EXIT $L)"
echo "Disk free: $(df -h /data | awk 'NR==2{print $4}'); memory available: $(free -g | awk 'NR==2{print $7}') GB"
grep -iE 'killed|memoryerror|out of memory' $L | tail -2
EOF
