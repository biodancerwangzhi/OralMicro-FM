#!/bin/bash
# Step 1 diagnostics: learner ceiling (rf/xgb) and learning curves (lr fracs), grp split, after dup-group fix.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate fm-bench
cd ~/OralMicro-FM/scripts/paper/bench
F=clr:species:base,clr:genus:base,emb:fm_base_mean,emb:fm_tax_species_mean
for L in xgb rf; do python probe.py --feats $F --learner $L --splits grp --jobs 24; done
python probe.py --feats $F --learner lr --splits grp --fracs 0.05,0.1,0.25,0.5 --seeds 3 --jobs 16
echo STEP1_DONE
