"""Sensitivity libraries for "Mättnad året runt" (2026-11-29): every fish group's pair handling times
divided by k, so each group's intake ceiling (and, where pairs saturate, its potential ration) falls
by k. k = 1 / (potential / field Q/B) from budget_gate's section 298 block: 'need_mean' = the annual
ratio, 'need_min' = the poorest month's. A sensitivity test of "potential = need", NOT a calibration.
Run from the repo root: python3 "research_notes/Mättnad året runt/model/make_scaled_libraries.py" OUTDIR
Then: python3 "research_notes/Svältgräns och startreserv/model/mammal_books.py" CKPT --group ... --years 3
--library OUTDIR/lib_need_min.yaml (fix114 frozen copy, 60x60, seed 123, fished)."""
import copy
import sys

import yaml

SETS = {'need_mean': {'benthivorous_fish': 1 / 1.89, 'whiting': 1 / 1.78, 'predatory_fish': 1 / 1.41,
                      'planktivorous_fish': 1 / 3.18, 'mackerel': 1 / 4.76},
        'need_min': {'benthivorous_fish': 1 / 1.81, 'whiting': 1 / 1.55, 'predatory_fish': 1 / 1.10,
                     'planktivorous_fish': 1 / 2.08, 'mackerel': 1 / 3.07}}
out = sys.argv[1]
lib = yaml.safe_load(open('fgconfig/fg_library.yaml'))
for name, k in SETS.items():
    L = copy.deepcopy(lib)
    for iid, d in L['interaction_definitions'].items():
        for g, kk in k.items():
            if iid.startswith(g + '_preys_on_') and d.get('preys_on') and float(d.get('handling_time', 0) or 0) > 0:
                d['handling_time'] = float(d['handling_time']) / kk
    yaml.safe_dump(L, open(f'{out}/lib_{name}.yaml', 'w'), sort_keys=False, allow_unicode=True)
