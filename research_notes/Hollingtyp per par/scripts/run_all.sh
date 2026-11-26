#!/bin/bash
D=/tmp/claude-1001/-home-simon-eco-evo/338e7094-4eb9-42e4-be48-4c6eb8626f26/scratchpad/threshold_check
C=/tmp/claude-1001/-home-simon-eco-evo/338e7094-4eb9-42e4-be48-4c6eb8626f26/scratchpad/fix110_frozen
P=zooplankton:phytoplankton
S=zooplankton:subsurface_phytoplankton
M=zooplankton:microzooplankton
cd $D
run() { nice -n 10 python3 a17_threshold.py $D/$1.json $C $D/$2 "$3" > $D/$1.log 2>&1; echo "$1 exit $?" >> $D/done.txt; }
(cd /home/simon/eco-evo && nice -n 10 python3 tools/probes/a17_score.py run $C --library $D/lib_base.yaml --out $D/A_base.json > $D/A_base.log 2>&1; echo "A_base exit $?" >> $D/done.txt) &
run B_identity  lib_base.yaml none &
run C_sub3      lib_sub3.yaml none &
run D_b046      lib_thr.yaml "$P=0.46,$S=0.46" &
run E_b106      lib_thr.yaml "$P=1.06,$S=1.06" &
run F_b168      lib_thr.yaml "$P=1.68,$S=1.68" &
run G_b72       lib_thr.yaml "$P=7.2,$S=7.2" &
run H_b106_mz   lib_thr_micro.yaml "$P=1.06,$S=1.06,$M=1.15" &
wait
