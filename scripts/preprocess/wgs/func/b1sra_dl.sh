#!/bin/bash
# B1 SRA re-download on CS (11-27): S3 → /root/b1sra/sra, vdb-validate, pack ~5 GB tars into pack/.
# Packs the user moved to /workspace still count (numbering + already-packed). Run in tmux: bash dl.sh ; stop: touch /root/b1sra/STOP
D=/root/b1sra; cd $D; VDB=/root/micromamba/envs/oralstream/bin/vdb-validate
URL=https://sra-pub-run-odp.s3.amazonaws.com/sra/%s/%s
PAR=3; LIMIT=$((5*1000**3)); P=cs2224_b1
get() {
  r=$1; [ -e sra/$r.ok ] && return
  for t in 1 2 3; do
    aria2c -x16 -s16 -k1M -c -m10 --retry-wait 5 --file-allocation=none --summary-interval=0 -q \
      -d sra -o $r.sra $(printf $URL $r $r) && $VDB sra/$r.sra >/dev/null 2>&1 && { touch sra/$r.ok; echo "OK $r $(stat -c %s sra/$r.sra)"; return; }
    rm -f sra/$r.sra sra/$r.sra.aria2; sleep 10
  done
  echo "FAIL $r"
}
export -f get; export URL VDB
pack() {  # pack validated, unpacked .sra files into ~5 GB tars; $1=force pack remainder
  ls sra/*.ok 2>/dev/null | sed 's#sra/##;s#\.ok##' | grep -vxF -f <(cat pack/*.list /workspace/cs2224_b1_*.list 2>/dev/null) > /tmp/b1_todo.txt
  sz=0; : > /tmp/b1_batch.txt
  while read r; do
    s=$(stat -c %s sra/$r.sra); sz=$((sz+s)); echo $r >> /tmp/b1_batch.txt
    if [ $sz -ge $LIMIT ]; then mk; sz=0; : > /tmp/b1_batch.txt; fi
  done < /tmp/b1_todo.txt
  [ "$1" = force ] && [ -s /tmp/b1_batch.txt ] && mk
}
mk() {
  n=$(( $(ls pack/*.list /workspace/cs2224_b1_*.list 2>/dev/null | sed 's#.*/##' | sort -u | wc -l) + 1 )); b=$(printf "pack/${P}_batch_%03d" $n)
  sed 's/$/.sra/' /tmp/b1_batch.txt | tar cf $b.tar.tmp -C sra -T - && mv $b.tar.tmp $b.tar || { echo "PACK_ERROR $b"; exit 1; }
  cp /tmp/b1_batch.txt $b.list; (cd pack && md5sum $(basename $b).tar > $(basename $b).tar.md5)
  echo "PACK $b $(wc -l < $b.list) runs $(stat -c %s $b.tar)"
  while read r; do rm -f sra/$r.sra; done < $b.list   # keep .ok markers
}
grep -vxF -f <(ls sra/*.ok 2>/dev/null | sed 's#sra/##;s#\.ok##') runs.txt > /tmp/b1_left.txt
( xargs -P $PAR -I{} bash -c '[ -e /root/b1sra/STOP ] || get {}' < /tmp/b1_left.txt; echo DL_FINISHED ) &
DP=$!
while kill -0 $DP 2>/dev/null; do sleep 60; pack; done
pack force
echo "B1SRA_EXIT ok=$(ls sra/*.ok | wc -l) fail=$(grep -c FAIL log/dl.log) tars=$(ls pack/*.tar | wc -l)"
