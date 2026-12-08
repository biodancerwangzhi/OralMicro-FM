# all 1,330,851 zOTUs of the bench runs against the SILVA SSU build that MGnify pipeline 5.0 uses, with MAPseq 2.1.1.
# -tophits 80 -topotus 40 are the settings of the MGnify pipeline; 16 threads (CPU only, the grid search keeps the GPU).
cd /mnt/data/oralfm/native_silva
D=silva_ssu-20200130
date "+%m-%d %T start" > full.time
./mapseq-2.1.1-linux/mapseq -nthreads 16 -tophits 80 -topotus 40 bench_zotus.fa $D/SSU.fasta $D/slv_ssu_filtered2.txt > full.mseq 2> full.log
echo "$(date "+%m-%d %T") end exit $?" >> full.time
