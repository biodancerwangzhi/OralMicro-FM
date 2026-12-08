#!/usr/bin/env bash
# 停止 build_tables（tmux 窗口和后台进程）并清理其临时目录
tmux kill-window -t oral:tables 2>/dev/null
for p in $(pgrep -u "$USER" -f 'build_tables\.py build'); do
  [ "$p" != "$$" ] && kill "$p" 2>/dev/null
done
sleep 2
for p in $(pgrep -u "$USER" -x vsearch); do
  grep -q tmp_tables "/proc/$p/cmdline" 2>/dev/null && kill "$p"
done
sleep 1
rm -rf /work/tmp_tables/bt_*
echo stopped
