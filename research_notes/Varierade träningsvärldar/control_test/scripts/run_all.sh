#!/bin/bash
# The whole test of CRITERION.md, once fix133 has stopped at update 550:
#   run_all.sh            (~45 min on a free GPU; finished files are kept)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); TOP=$(dirname "$HERE"); REPO=$(cd "$TOP/../../.." && pwd)
DATA=$TOP/data; V=$TOP/../temperature_test/data/fix132_u550; C=$DATA/fix133_u550
cd "$REPO"
grep -q "^$(sha256sum < "$TOP/CRITERION.md" | cut -d' ' -f1) " "$TOP/HASHES.txt" \
  || { echo "CRITERION.md is not a version recorded in HASHES.txt"; exit 1; }
if pgrep -x -f "python3 train_gpu.py .*" > /dev/null; then echo "a training is running: wait for it"; exit 1; fi
if [ ! -d "$C" ]; then
  python3 - <<'P'
import json, torch
last = json.loads(open("results/fix133/training.jsonl").read().splitlines()[-1])["updates"]
t = torch.load("results/fix133/trainer.pth", map_location="cpu", weights_only=False)["trainer"]
assert last == 550, f"fix133 is at update {last}, the criterion says 550"
assert t["climate"]["climate_share"] == 0 and t["climate"]["outside_share"] == 0, t["climate"]
P
  mkdir -p "$C"; cp -p results/fix133/policy_*.pth results/fix133/gpu_run.json "$C/"
fi
git diff --quiet HEAD -- fgconfig/fg_library.yaml mareld2.yaml lib/environments lib/gpu lib/world \
  || echo "NOTE: the library, the manifest or the engine has uncommitted changes"
run() { # name policies years [extra args]
  [ -f "$DATA/$1_$3y.npz" ] || python3 "$HERE/climate_reward.py" "$1" "$2" "$DATA" --years "$3" "${@:4}"; }
run fix132_u550 "$V" 1;                   run fix133_u550 "$C" 1
run fix131_u1260 "$DATA/fix131_u1260" 1;  run fix130_u1133 "$DATA/fix130_u1133" 1
python3 "$HERE/verdict.py" "$DATA" | tee "$TOP/verdict.txt"
run fix132_u550 "$V" 3 --days 306;        run fix133_u550 "$C" 3 --days 306
