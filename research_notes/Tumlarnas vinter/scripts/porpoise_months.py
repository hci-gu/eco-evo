"""Section 352 (2026-12-04, user: "Ta dig an tumlarna nu"). Where does the porpoises' spring deficit come from?
Policy-free, budget_gate 298 machinery at DESIGN densities (mammals at equal cells, T = 1, per tick), as
month_buffer_check.py: per month and prey the potential in tonnes, the prey's design density, its energy per tonne
(static quality x energy_season x its field monthly fill when the reserve is eaten), and the ME taken (x the pair's
assimilation net of SDA). Need = the model cost at T = 1 (60 x 1.5 x 1460 MJ/t/yr, flat) + growth P at the field fill.
Also the reserve walk's implied swing against the reserve (ME 2800, u 0.089) and the field's seasonal swing.
Diagnostic only; nothing is set from it. Usage (repo root): python3 ".../porpoise_months.py" """
import contextlib, inspect, io, os, runpy, sys
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
import lib.diagnostics.field_diet as fd
fd.USE_DESIGN_DENSITY = True
fd.FIELD_QB.setdefault('porpoises', (1.0, 'p')); fd.FIELD_QB.setdefault('seals', (1.0, 'p'))
LIB = yaml.safe_load(open('fgconfig/fg_library.yaml')); SP = LIB['species_definitions']
MAN = yaml.safe_load(open('mareld2.yaml', encoding='utf-8-sig'))
AREA = float(MAN['project_metadata']['reference_grid_width']) * float(MAN['project_metadata']['reference_grid_height'])
START = {e['group_id']: float(e['inference_initial_biomass']) / AREA for v in MAN.values() if isinstance(v, list)
         for e in v if isinstance(e, dict) and e.get('inference_initial_biomass') is not None}

def quality(p):
    s = SP[p]; e = float(s.get('energy_content', 0) or 0)
    if s.get('prey_includes_reserve'):
        e += float(s.get('max_energy_reserve', 0) or 0) * float(s.get('reserve_reference_fill', 0.5) or 0.5)
    return e

def ES(p, m):
    s = SP[p]; f = float((s.get('energy_season') or [1.0] * 12)[m])
    if s.get('prey_includes_reserve'):
        fills = s.get('start_fill') or s.get('outside_fill')
        if fills:
            f *= (float(s['energy_content']) + float(s['max_energy_reserve']) * float(fills[m])) / quality(p)
    return f

orig = fd.potential_ration; REC = {}
def wrapped(*a, **kw):
    out = orig(*a, **kw)
    loc = inspect.currentframe().f_back.f_locals
    REC.setdefault(loc.get('pid'), []).append({r[0]: float(t) for t, r in zip(out[1], loc.get('rows'))})
    return out
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
env = G['env']
g = 'porpoises'; i = env.dm_ids.index(g); P = env.fgs[g].params
recs = REC[g][-12:]
prey = list(recs[0])
M = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()
cost = float(P['resting_metabolism']) * float(P['feeding_cost']) * 1460
Pg = float(P.get('somatic_production', 0) or 0)
growth = Pg * (float(P['energy_content']) + 0.7 * float(P['max_energy_reserve']))
need = cost + growth
print(f'porpoises: cost {cost:.0f} + growth {growth:.0f} = need {need:.0f} MJ ME/t/yr ({need / 12:.0f} per month)')
print('\nper prey: design density t/km2 by month (start density if none)')
for p in prey:
    d = [fd.design_density(SP[p], START.get(p, 0.0), m) for m in range(12)]
    print(f'  {p:20s} ' + ' '.join(f'{x:5.2f}' for x in d))
print('\nper prey: energy per tonne factor (energy season x field fill) by month')
for p in prey:
    print(f'  {p:20s} ' + ' '.join(f'{ES(p, m):5.2f}' for m in range(12)) + f'   static {quality(p):.0f} MJ/t')
print('\nper prey: ME income by month as share of the monthly need')
tot = np.zeros(12)
for p in prey:
    a = float(env.assimilation_mat[i, env.global_fg_order.index(p)])
    me = np.array([recs[m][p] * quality(p) * ES(p, m) * a for m in range(12)])
    tot += me
    print(f'  {p:20s} ' + ' '.join(f'{x:5.2f}' for x in me / need))
print(f'  {"TOTAL income/need":20s} ' + ' '.join(f'{x:5.2f}' for x in tot / need))
print('        ' + ' ' * 13 + ' '.join(f'{m:>5s}' for m in M))
Rmax, u = float(P['max_energy_reserve']), float(P['maintenance_level'])
bal = (tot - need) / 12
print(f'\nmonthly balance MJ/t: ' + ' '.join(f'{x:6.0f}' for x in bal))
c = np.cumsum(np.concatenate([bal, bal]))
swing = max(c[a] - c[b] for a in range(24) for b in range(a, 24))   # largest peak-to-trough draw-down
deficit = -bal[bal < 0].sum()
print(f'sum of monthly deficits {deficit:.0f} MJ/t; largest draw-down (peak to trough) {swing:.0f} MJ/t; '
      f'usable reserve (1 - u) ME = {(1 - u) * Rmax:.0f} MJ/t (ratio {swing / ((1 - u) * Rmax):.2f})')
print(f'annual income/need {tot.sum() / need / 12:.3f}')
