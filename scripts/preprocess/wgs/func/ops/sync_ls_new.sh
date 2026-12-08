#!/bin/bash
# Lightsail B2 结束后，把本地 out_tables_20261124 快照之后新完成的样本结果拉到本地（不含 sylsp）。
# 用法：bash scripts/preprocess/wgs/func/ops/sync_ls_new.sh
L=/mnt/e/OralMicro-FM/data/func/out_tables_20261124
cd "$L" || exit 1
# 本地已是 done 的跳过；其余在 Lightsail 上是 done 的就拉
python3 - > /tmp/local_done.txt <<'EOF'
import json,glob
for f in glob.glob("*/meta.json"):
    if json.load(open(f)).get("status")=="done": print(f.split("/")[0])
EOF
ssh -o BatchMode=yes oralfm 'cd /data/func/out && python3 -c "
import json,glob
for f in glob.glob(\"*/meta.json\"):
    if json.load(open(f)).get(\"status\")==\"done\": print(f.split(\"/\")[0])"' > /tmp/ls_done.txt
grep -vxFf /tmp/local_done.txt /tmp/ls_done.txt > /tmp/new_runs.txt
echo "local done $(wc -l < /tmp/local_done.txt), Lightsail done $(wc -l < /tmp/ls_done.txt), new $(wc -l < /tmp/new_runs.txt)"
[ -s /tmp/new_runs.txt ] || { echo SYNC_NEW_DONE 0; exit 0; }
scp -q -o BatchMode=yes /tmp/new_runs.txt oralfm:/tmp/new_runs.txt
ssh -o BatchMode=yes oralfm 'cd /data/func/out && tar -czf /tmp/new_runs.tgz --exclude="*.sylsp" $(cat /tmp/new_runs.txt) && md5sum /tmp/new_runs.tgz | cut -d" " -f1' > /tmp/new_runs.md5
timeout 3600 rsync -a --partial -e "ssh -o BatchMode=yes" oralfm:/tmp/new_runs.tgz /tmp/new_runs.tgz || exit 1
[ "$(md5sum /tmp/new_runs.tgz | cut -d' ' -f1)" = "$(cat /tmp/new_runs.md5)" ] || { echo MD5_MISMATCH; exit 1; }
tar -xzf /tmp/new_runs.tgz -C "$L"
n=0; for r in $(cat /tmp/new_runs.txt); do [ -f "$r/genefamilies.tsv.gz" ] && n=$((n+1)); done
echo "SYNC_NEW_DONE $(wc -l < /tmp/new_runs.txt) runs, $n with genefamilies"
