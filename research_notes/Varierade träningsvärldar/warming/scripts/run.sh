#!/bin/bash
# The three trainings' warming runs (~35 min each on a free GPU).
set -eu
cd "$(dirname "$0")/.."
C=../control_test/data
for s in fix132_u1653 fix131_u1260 fix130_u1133; do
  [ -f "data/${s}_10y.npz" ] || python3 scripts/warming.py "$s" "$C/$s" data
done
