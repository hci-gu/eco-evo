#!/bin/bash
# Fetch DAPSTOM (Cefas fish stomach records) metadata and CSV downloads for the benthivore members.
# Usage: bash dapstom_fetch.sh <out_dir>
# Step 1 (this script, mode meta): years and areas per species. Step 2 (mode csv): one CSV per species
# over all years and the North Sea (IV*), Skagerrak/Kattegat (III*) and subdivision 21 (Kattegat)
# divisions listed in areas_<SP>.json.
set -u
OUT="$1"; MODE="${2:-meta}"
BASE="https://www.cefas.co.uk/umbraco/CefasPlugins/DapstomSurface"
SPP="COD HAD PLE DAB PLA WIT LEM"
cd "$OUT" || exit 1
if [ "$MODE" = meta ]; then
  for sp in $SPP; do
    curl -s -m 60 "$BASE/Years?species=$sp&searchType=predator" -o "years_$sp.json"
    ys=$(python3 -I -c 'import json,sys; print("&".join("years=%d"%r["year"] for r in json.load(open(sys.argv[1]))))' "years_$sp.json")
    curl -s -m 120 "$BASE/Areas?searchType=predator&species=$sp&$ys" -o "areas_$sp.json"
    echo "$sp $(wc -c < years_$sp.json) $(wc -c < areas_$sp.json)"
  done
else
  for sp in $SPP; do
    ys=$(python3 -I -c 'import json,sys; print("&".join("years=%d"%r["year"] for r in json.load(open(sys.argv[1]))))' "years_$sp.json")
    as=$(python3 -I -c 'import json,sys
d=json.load(open(sys.argv[1]))
from urllib.parse import quote
keep=[r["Division"] for r in d if r["Division"].upper().startswith(("IV","III")) or r["Division"].strip()=="21"]
print("&".join("areas="+quote(a) for a in dict.fromkeys(keep)))' "areas_$sp.json")
    [ -z "$as" ] && { echo "$sp: no North Sea / IIIa areas"; continue; }
    curl -s -m 600 "$BASE/Download?searchType=predator&species=$sp&$ys&$as&minlength=0&maxlength=1000&nullLengths=true" -o "dapstom_$sp.csv"
    echo "$sp $(wc -l < dapstom_$sp.csv) lines"
  done
fi
