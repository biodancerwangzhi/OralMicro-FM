#!/usr/bin/env bash
# AWS 实例开机脚本：挂载结果盘(/data, EBS) 和缓冲盘(/nvme, 本地 NVMe)，在 tmux 里启动/续跑管线。
# 首次格式化结果盘见 1_3aws部署.md 第 8 步；Spot 中断恢复后由 crontab @reboot 自动调用。
# 用法: bash scripts/preprocess/s16/ops/aws_start.sh        （可用环境变量 SRC16=ena 等覆盖下载来源）
#       bash scripts/preprocess/s16/ops/aws_start.sh mount  （只挂盘，不启动任务）
set -uo pipefail
ME=$(id -un)
REPO=$HOME/OralMicro-FM
BIN=$HOME/micromamba/root/envs/oralstream/bin
SRC16=${SRC16:-auto}      # 若测试发现 S3 数据质量值被简化（SRA Lite），改成 ena
SRCWGS=${SRCWGS:-auto}

# 1) EBS 结果盘（首次已用 mkfs.ext4 -L oraldata 格式化），关机/中断后数据仍在
sudo mkdir -p /data /nvme
mountpoint -q /data || sudo mount LABEL=oraldata /data || { echo "Failed to mount result disk"; exit 1; }

# 2) 本地 NVMe 实例存储：每次开机都是空盘，需要重新格式化
if ! mountpoint -q /nvme; then
  DEV=$(lsblk -dn -o NAME,MODEL | awk '/Instance Storage/{print "/dev/"$1; exit}')
  [ -n "$DEV" ] || { echo "Instance store disk not found"; exit 1; }
  sudo mkfs.ext4 -F -q "$DEV" && sudo mount "$DEV" /nvme
fi
sudo chown "$ME" /data /nvme
mkdir -p /nvme/tmp16 /nvme/tmpwgs /data/w16 /data/wgs
[ "${1:-}" = "mount" ] && { echo "Mounted /data and /nvme"; exit 0; }   # 只挂盘，不启动任务

IDX=$(ls /data/idx/*.idx 2>/dev/null | head -1)
[ -n "$IDX" ] || echo "[warn] no deacon index under /data/idx; WGS will exit"

# 3) tmux 两个窗口：16S、WGS 各用独立任务库，参数可分别调整
P="python3 $REPO/scripts/preprocess/s16/s01_stream_pipeline.py run --bin $BIN"
if ! tmux has-session -t oral 2>/dev/null; then
  tmux new-session -d -s oral -n 16S \
    "$P --out /data/w16 --work /nvme/tmp16 --source $SRC16 --dl-workers 32 --proc-workers 8 --threads 1 --buffer-gb 200 2>&1 | tee -a /data/w16/run.log; bash"
  tmux new-window -t oral -n WGS \
    "$P --out /data/wgs --work /nvme/tmpwgs --source $SRCWGS --dl-workers 8 --proc-workers 6 --threads 4 --buffer-gb 1200 --deacon-index $IDX 2>&1 | tee -a /data/wgs/run.log; bash"
fi
echo "Started; view with: tmux attach -t oral"
