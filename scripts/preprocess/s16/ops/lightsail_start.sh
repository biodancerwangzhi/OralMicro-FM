#!/usr/bin/env bash
# Lightsail 单盘服务器（8 vCPU 突发型、32 GB、640 GB SSD）启动脚本：在 tmux 里启动/续跑管线。
# 与 aws_start.sh 的区别：只有一块盘，结果放 /data，临时文件放 /work；并发按 8 核、突发 CPU 调小。
# 用法: bash scripts/preprocess/s16/ops/lightsail_start.sh 16S      （默认只跑 16S）
#       bash scripts/preprocess/s16/ops/lightsail_start.sh WGS      （16S 跑完后再跑 WGS）
#       SRC=ena bash scripts/preprocess/s16/ops/lightsail_start.sh 16S   （覆盖下载来源，默认 auto）
#       DL_WORKERS=48 bash scripts/preprocess/s16/ops/lightsail_start.sh 16S   （16S 下载并发，默认 40；悉尼到 EBI 单连接约 0.4 MB/s）
#       PROC_WORKERS=4 BUFFER_GB=50 SKIP_BASES=1e9 bash scripts/preprocess/s16/ops/lightsail_start.sh 16S
#         （计算并发、下载缓冲、超大样本阈值；磁盘吞吐只有约 85 MB/s，大样本扎堆时会卡住，默认值按此调低）
#       bash scripts/preprocess/s16/ops/lightsail_start.sh tables   （增量生成 16S 丰度表）
#       WGS_STOP=host_filter MAX_OUT_GB=100 MAX_STUDY_GB=200 bash scripts/preprocess/s16/ops/lightsail_start.sh WGS
#         （WGS 只去宿主，压缩 fastq 留在 /data/wgs/WGS_clean 供下载；攒满 100 GB 暂停；跳过总量 >200 Gb 的 study）
#       bash scripts/preprocess/s16/ops/lightsail_start.sh WGS   （默认 WGS_STOP=s16：全量下载 16 并发 -> deacon -> bbduk+vsearch/HOMD，
#         结果在 /data/wgs/WGS16S/，reads 算完即删；计算 2×4 线程；剩余空间 <100 GB 暂停下载）
#         启动前先关掉旧的 WGS 窗口：tmux kill-window -t oral:WGS
set -uo pipefail
REPO=$HOME/OralMicro-FM
BIN=$HOME/micromamba/root/envs/oralstream/bin
TYPE=${1:-16S}
SRC=${SRC:-auto}
P="python3 $REPO/scripts/preprocess/s16/s01_stream_pipeline.py run --bin $BIN"
META=$REPO/data/preprocess/metadata/run_metadata.tsv
mkdir -p /work/tmp16 /work/tmpwgs /data/w16 /data/wgs

if tmux has-session -t oral 2>/dev/null && tmux list-windows -t oral -F '#W' | grep -qx "$TYPE"; then
  echo "$TYPE already running: tmux attach -t oral"; exit 0
fi
tmux has-session -t oral 2>/dev/null || tmux new-session -d -s oral -n shell

case $TYPE in
  16S)
    tmux new-window -t oral -n 16S \
      "$P --out /data/w16 --work /work/tmp16 --source $SRC --order-by-study $META --dl-workers ${DL_WORKERS:-40} --proc-workers ${PROC_WORKERS:-4} --threads 1 --buffer-gb ${BUFFER_GB:-50} --skip-bases ${SKIP_BASES:-1e9} 2>&1 | tee -a /data/w16/run.log; bash" ;;
  tables)
    # 16S 丰度表：每 30 分钟检查一次凑齐的 study，增量去噪 + eHOMD 注释，低优先级运行
    tmux new-window -t oral -n tables \
      "python3 $REPO/scripts/preprocess/s16/s02_build_tables.py build --out /data/w16 --work /work/tmp_tables --bin $BIN --run-meta $META --workers 1 --threads 2 --watch 1800 --merge 2>&1 | tee -a /data/w16/tables.log; bash" ;;
  WGS)
    IDX=$(ls /data/idx/*.idx 2>/dev/null | head -1)
    [ -n "$IDX" ] || { echo "No deacon index under /data/idx"; exit 1; }
    tmux new-window -t oral -n WGS \
      "$P --out /data/wgs --work /work/tmpwgs --source $SRC --order-by-study $META --dl-workers ${DL_WORKERS:-16} --proc-workers ${PROC_WORKERS:-2} --threads ${THREADS:-4} --buffer-gb ${BUFFER_GB:-150} --min-free-gb ${MIN_FREE_GB:-100} --skip-bases ${SKIP_BASES:-0} --deacon-index $IDX --wgs-stop ${WGS_STOP:-s16} --max-out-gb ${MAX_OUT_GB:-0} --max-study-gb ${MAX_STUDY_GB:-0} 2>&1 | tee -a /data/wgs/run.log; bash" ;;
  *) echo "Usage: $0 16S|WGS|tables"; exit 1 ;;
esac
echo "Started $TYPE: tmux attach -t oral"
