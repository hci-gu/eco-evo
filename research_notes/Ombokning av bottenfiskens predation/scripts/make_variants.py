"""Section 353 candidate libraries (user: "Ja, visa effekten forst"): re-book whiting -> benthivores and the
porpoise diet from independent field sources, on COPIES of fgconfig/fg_library.yaml. Only predation_mortality
changes here; calibrate_perpair.py then sets the a's (copy P). Usage: python3 make_variants.py OUT_DIR"""
import os, sys, yaml
ROOT = '/home/simon/eco-evo'
OUT = os.path.abspath(sys.argv[1])
L = yaml.safe_load(open(os.path.join(ROOT, 'fgconfig/fg_library.yaml')))
man = yaml.safe_load(open(os.path.join(ROOT, 'mareld2.yaml'), encoding='utf-8-sig'))
meta = man['project_metadata']; area = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
B = {}
for v in man.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                B[e['group_id']] = float(e['inference_initial_biomass']) / area
I = L['interaction_definitions']
# Porpoise diet: the offshore encounter diet of "Daggdjurens attackrater" 7.3 (planktivores 0.94, benthivores
# 0.03, whiting 0.03) on the 0.98 of the booked flow outside the water column (whose 0.020 share is kept);
# the total booked flow is kept [D/J].
P_PAIRS = ['planktivorous_fish', 'benthivorous_fish', 'whiting', 'predatory_fish']
flow = {p: float(I[f'porpoises_preys_on_{p}']['predation_mortality']) * B[p] for p in P_PAIRS}
tot = sum(flow.values()); wc = flow['predatory_fish'] / tot
new_share = {'planktivorous_fish': 0.94 * (1 - wc), 'benthivorous_fish': 0.03 * (1 - wc),
             'whiting': 0.03 * (1 - wc), 'predatory_fish': wc}
P_M2 = {p: new_share[p] * tot / B[p] for p in P_PAIRS}
variants = {
    'base': ({}, False),
    'W_lo': ({'whiting_preys_on_benthivorous_fish': 0.011}, False),
    'W_hi': ({'whiting_preys_on_benthivorous_fish': 0.024}, False),
    'WP_hi': ({'whiting_preys_on_benthivorous_fish': 0.024}, True),
}
for name, (m2, porp) in variants.items():
    L2 = yaml.safe_load(open(os.path.join(ROOT, 'fgconfig/fg_library.yaml')))
    for k, v in m2.items():
        L2['interaction_definitions'][k]['predation_mortality'] = v
    if porp:
        for p, v in P_M2.items():
            L2['interaction_definitions'][f'porpoises_preys_on_{p}']['predation_mortality'] = float(f'{v:.5g}')
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    yaml.safe_dump(L2, open(os.path.join(OUT, name, 'lib_in.yaml'), 'w'), sort_keys=False, allow_unicode=True)
    print(name, m2, {p: round(v, 5) for p, v in P_M2.items()} if porp else '')
print('porpoise booked shares now', {p: round(f / tot, 3) for p, f in flow.items()})
