"""Predation on the planktivores' juveniles: realised (stage_budget.py output) against the booked M2 and against
the M2 that copy P builds into each predator's a (2026-12-06).

Copy P (calibrate_perpair.py) sets each pair's T = 1 potential at the design densities to the predator's field
ration x the pair's BOOKED diet share, the shares from M2_j x the manifest start of prey j. So at the design
densities a pair on the planktivores takes, per tonne of planktivore,
    M2_cal = M2_booked x (start density / design density) / coverage,
coverage = the predator's booked flow / (field ration x B), printed by calibrate_perpair.py (its log). On J the
pair's stage access splits it: x f_J / (f_J s + f_A (1 - s)), s the design J/B. The realised M2 is compared with
M2_cal x (realised predator biomass / design biomass).

Usage: python3 j_predation.py STAGE_JSON CALIBRATE_LOG [START_DOY]
"""
import json, re, sys
sys.path.insert(0, '/home/simon/eco-evo')
import numpy as np, yaml
from lib.diagnostics.field_diet import design_density

rec = json.load(open(sys.argv[1]))['days']
log = open(sys.argv[2]).read()
L = yaml.safe_load(open('/home/simon/eco-evo/fgconfig/fg_library.yaml'))
IT, SP = L['interaction_definitions'], L['species_definitions']
man = yaml.safe_load(open('/home/simon/eco-evo/mareld2.yaml', encoding='utf-8-sig'))
start = {}
for v in man.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                start[e['group_id']] = float(e['inference_initial_biomass']) / 3600.0
cov = {m.group(1): float(m.group(2)) for m in re.finditer(r'^(\w+)\s+target.*booked flow / \(ration x B\) ([0-9.]+)', log, re.M)}
FID = 'planktivorous_fish'
pl = SP[FID]
s = float(np.mean(pl['juvenile_stage']['start_share']))
des_pl = design_density(pl, start[FID])
print(f'planktivores: start {start[FID]:.3f} t/km2, design mean {des_pl:.3f} (x{start[FID] / des_pl:.3f}), design J/B {s:.3f}')
years = len(rec) // 365
rows = []
for k, d in IT.items():
    if not (k.endswith('_preys_on_' + FID) and d.get('preys_on')):
        continue
    p = k.split('_preys_on_')[0]
    if p not in cov:
        continue
    m2 = float(d['predation_mortality'])
    fj, fa = (float(v) for v in d.get('stage_access', [1.0, 1.0]))
    jsh, ash = fj / (fj * s + fa * (1 - s)), fa / (fj * s + fa * (1 - s))
    cal = m2 * (start[FID] / des_pl) / cov[p]
    bdes = design_density(SP[p], start.get(p, 0.0)) * 3600.0
    rows.append((p, m2, cal, jsh, ash, bdes))
print(f"{'predator':18s} {'cov':>5s} {'M2 J booked':>11s} {'M2 J cal':>9s} | per year: B/Bdes  realised J  (/cal x B)  "
      f"realised A (/cal x B)  overlap J  overlap A")
tot = {y: [0, 0, 0] for y in range(years)}
for p, m2, cal, jsh, ash, bdes in rows:
    line = f'{p:18s} {cov[p]:5.3f} {m2 * jsh:11.3f} {cal * jsh:9.3f} |'
    for y in range(years):
        D = rec[y * 365:(y + 1) * 365]
        J = np.mean([x['J'] for x in D]); A = np.mean([x['A'] for x in D])
        ej = sum(x['pred'].get(p, [0, 0])[0] for x in D); ea = sum(x['pred'].get(p, [0, 0])[1] for x in D)
        bp = np.mean([x['predB'][p] for x in D]) / bdes
        oj = np.mean([x['ovJ'].get(p, np.nan) for x in D]); oa = np.mean([x['ovA'].get(p, np.nan) for x in D])
        line += (f'  y{y + 1} {bp:4.2f} {ej / J:5.3f} ({ej / J / (cal * jsh * bp):4.2f}) {ea / A:5.3f} '
                 f'({ea / A / (cal * ash * bp):4.2f}) {oj:4.2f} {oa:4.2f}')
        tot[y][0] += ej / J; tot[y][1] += m2 * jsh; tot[y][2] += cal * jsh
    print(line)
for y in range(years):
    print(f'year {y + 1}: M2 on J realised {tot[y][0]:.3f}, booked {tot[y][1]:.3f}, copy-P design {tot[y][2]:.3f}')
