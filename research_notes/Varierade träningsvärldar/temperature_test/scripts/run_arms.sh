#!/bin/bash
# Arms of the temperature tests (resume 404). Usage, from anywhere:
#   [JOBS=1] run_arms.sh RAW_DIR [ARM...]   (no ARM = all, JOBS at a time, default 2)
# Each arm is one 3-year headless GPU rollout (~2 min with two running) and
# writes RAW_DIR/pl_<arm>.npz (~75 MB); then place_tables.py reduce RAW_DIR.
# fix132_u550 is frozen in ../data; fix131 (u1260) is results/fix131, trained
# before the temperature slot, so it runs on a manifest copy without it.
set -u
LENGTH=${LENGTH:---years 3}   # e.g. LENGTH="--ticks 200" for a check
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../../.." && pwd)
RAW=$(mkdir -p "$1" && cd "$1" && pwd); shift
F2=$HERE/../data/fix132_u550; F1=$REPO/results/fix131
FISH=planktivorous_fish,benthivorous_fish,whiting,predatory_fish,mackerel
cd "$REPO" || exit 1
# Manifest copies: absolute map paths, temperature observation on / off.
python3 - "$REPO" "$RAW" <<'P'
import re, sys
repo, raw = sys.argv[1:]
text = open(f"{repo}/mareld2.yaml").read()
text = re.sub(r"^(\s+\w+: )((?:maps/)?\w+\.npz)$", rf"\g<1>{repo}/\g<2>", text, flags=re.M)
off, n = re.subn(r"(temperature_observation:\s*\n\s+enabled: )true", r"\g<1>false", text)
assert n == 1
open(f"{raw}/obs_on.yaml", "w").write(text)
open(f"{raw}/obs_off.yaml", "w").write(off)
P
# name: run, physics shift, observation shift (- = follows the physics), seed,
# groups whose observation is held (- = every group with the slot)
ARMS="f132_p0_o0_s12:132:0:-:12:-   f132_p0_o0_s13:132:0:-:13:-
f132_p4_o4_s12:132:4:-:12:-   f132_pm4_om4_s12:132:-4:-:12:-
f132_p4_o0_s12:132:4:0:12:-   f132_pm4_o0_s12:132:-4:0:12:-
f132_p0_o4_s12:132:0:4:12:-   f132_p0_om4_s12:132:0:-4:12:-
f131_p0_s12:131:0:-:12:-      f131_p0_s13:131:0:-:13:-
f131_p4_s12:131:4:-:12:-      f131_pm4_s12:131:-4:-:12:-
fish_o4:132:0:4:12:$FISH      fish_om4:132:0:-4:12:$FISH
zoo_o4:132:0:4:12:zooplankton zoo_o0_p4:132:4:0:12:zooplankton"
one() {
  IFS=: read -r name run phys obs seed groups <<< "$1"
  if [ "$run" = 132 ]; then ck=$F2; man=obs_on; else ck=$F1; man=obs_off; fi
  [ "$obs" = - ] || export OBS_SHIFT=$obs
  [ "$groups" = - ] || export OBS_GROUPS=$groups
  PLACE_OUT=$RAW/pl_$name.npz python3 "$HERE/infer_place.py" --project "$RAW/$man.yaml" \
    --checkpoints "$ck" --engine gpu $LENGTH --quiet --seed "$seed" \
    --temperature-shift "$phys" > "$RAW/pl_$name.log" 2>&1 && echo "done $name" || echo "FAILED $name"
}
for arm in $ARMS; do
  [ $# -eq 0 ] || [[ " $* " == *" ${arm%%:*} "* ]] || continue
  while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-2}" ]; do wait -n; done
  one "$arm" &
done
wait
