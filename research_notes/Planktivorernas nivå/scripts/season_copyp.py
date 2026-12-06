"""Option A of section 361 (user: "Testa", 2026-12-06): copy P for the planktivores on the growth window.

One common factor k on both planktivore pairs (zooplankton, krill), so copy P's booked diet split is kept, chosen
so the T = 1 potential (budget_gate's 298 block per tick at the design densities, as calibrate_perpair.py reads it)
over the growth window (15 Apr - 30 Aug: April at half weight) carries the assimilated energy the field fill cycle
needs there at the engine's costs (tables/fill_field_implied.txt: the window mean of the implied intake). Energy per
tonne eaten: prey energy x the month's energy season x net assimilation 0.69 (0.8 - SDA 0.11). a = min(chain a,
k x copy P a). Writes seasonA/lib_A.yaml (a copy; fgconfig/ is not touched) and seasonA/season_copyp.json.

Usage: python3 season_copyp.py
"""
import json, math, os, subprocess, sys
import numpy as np, yaml
ROOT = '/home/simon/eco-evo'
N = os.path.join(ROOT, 'research_notes/Planktivorernas nivå')
CAL = os.path.join(ROOT, 'research_notes/Mötestakt ur magar/scripts/calibrate_perpair.py')
CHAIN = os.path.join(ROOT, 'research_notes/Mötestakt ur magar/rule348/chain_lib.yaml')
BASE = os.path.join(ROOT, 'fgconfig/fg_library.yaml')
OUT = os.path.join(N, 'seasonA'); os.makedirs(OUT, exist_ok=True)
G = 'planktivorous_fish'
PAIRS = [f'{G}_preys_on_zooplankton', f'{G}_preys_on_krill']
L0 = yaml.safe_load(open(BASE)); SP = L0['species_definitions']; IT = L0['interaction_definitions']
CH = yaml.safe_load(open(CHAIN))['interaction_definitions']
NET = 0.8 - float(SP[G]['sda_fraction'])
def e_month(prey, m):
    s = SP[prey]; season = s.get('energy_season')
    return float(s['energy_content']) * (float(season[m]) if season else 1.0) * NET
W = np.array([0, 0, 0, 0.5, 1, 1, 1, 1, 0, 0, 0, 0])
IMPLIED = np.array([4523, 6409, 8760, 20210, 43087, 49008, 37524, 32387, 16610, 14667, 10561, 7352.])
NEED = float((IMPLIED * W).sum() / W.sum())

def potential(path):
    r = subprocess.run([sys.executable, CAL, '--potential', path], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith('JSON ')]
    if not line:
        raise RuntimeError(r.stderr[-3000:])
    months = json.loads(line[0][5:])[G][-12:]
    t = {p: np.array([mm[p] for mm in months]) for p in months[0]}
    e = sum(t[p] * np.array([e_month(p, m) for m in range(12)]) for p in t)
    return t, e

def write(k):
    L = yaml.safe_load(open(BASE)); capped = {}
    for key in PAIRS:
        a = min(float(CH[key]['max_intake_rate']), k * float(IT[key]['max_intake_rate']))
        capped[key] = a >= float(CH[key]['max_intake_rate'])
        L['interaction_definitions'][key]['max_intake_rate'] = float(f'{a:.6g}')
    path = os.path.join(OUT, 'lib_A.yaml'); yaml.safe_dump(L, open(path, 'w'), sort_keys=False, allow_unicode=True)
    return path, capped

k = 1.0; hist = []
for it in range(12):
    path, capped = write(k); t, e = potential(path)
    win = float((e * W).sum() / W.sum()); hist.append(dict(k=k, window=win, year=float(e.mean()), capped=capped))
    print(f'iter {it}: k {k:.4f} window potential {win:.0f} / need {NEED:.0f} MJ/t/yr; year {e.mean():.0f}; '
          f'capped {capped}', flush=True)
    if abs(math.log(win / NEED)) < 0.005:
        break
    k *= math.exp(max(-math.log(3), min(math.log(3), 1.3 * math.log(NEED / win))))
res = dict(need_window=NEED, k=k, hist=hist, monthly_MJ=e.tolist(),
           monthly_t={p: v.tolist() for p, v in t.items()}, implied=IMPLIED.tolist(),
           a={key: yaml.safe_load(open(path))['interaction_definitions'][key]['max_intake_rate'] for key in PAIRS})
json.dump(res, open(os.path.join(OUT, 'season_copyp.json'), 'w'), indent=1)
print('month  potential MJ/t/yr  implied  ratio')
for m in range(12):
    print(f'{m + 1:4d} {e[m]:10.0f} {IMPLIED[m]:9.0f} {e[m] / IMPLIED[m]:6.2f}')
print('a:', res['a'])
