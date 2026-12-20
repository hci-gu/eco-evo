#!/bin/bash
# The follow-up runs of AFTER.md (~20 min on a free GPU)
set -eu
cd "$(dirname "$0")/.."
V=../temperature_test/data/fix132_u550; C=data/fix133_u550; O=data/after; K="--conditions today T-3 T+3 T+5"
python3 scripts/blind_shift.py C_blind $C $O $K
python3 scripts/climate_reward.py C_whitingV $C $O $K --swap whiting=$V
python3 scripts/climate_reward.py C_zooV $C $O $K --swap zooplankton=$V
python3 scripts/blind_shift.py V_blind $V $O $K
