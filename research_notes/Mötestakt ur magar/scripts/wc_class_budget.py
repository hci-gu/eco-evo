"""Where does the water column (predatory_fish) gain and lose tonnes, by bed-depth class? (2026-12-04, user:
"Gör mätningen" - fix123's WC drifts shallower under the descend-only mask; is it the import or deaths by class?)

Frozen checkpoint on the tensor engine, wc_placement.py's set-up. Each engine stage is wrapped and the WC's per-cell
biomass change it makes is accumulated (in place, so the CUDA graph replays it):
  impact      impact_mortality (fishing)
  predation   predation (eaten by seals / porpoises)
  growth      income_growth (material-law new tonnes, at the source cell)
  relocation  movement minus growth (moves between cells; the mask allows only deeper or level)
  advection   advect (currents; zero for a DM)
  import      _migrate's per-cell arrivals (outside_entry_depth_table)
  export      _migrate minus import (emigration pro rata)
  starvation  population's starve_loss
  M1 / rest   population minus migrate minus starvation (natural M1, sweep)
Per year and bed class (< 100 / 100-150 / 150-250 / >= 250 m): tonnes per year and the rate on the class's mean
biomass; the class share at start / end; the closure (sum of stages vs the class's actual change); the mean fill
R / (B ME) by class; and what each class's biomass share would be at equilibrium with the year's rates
(the share drift the per-class balance implies).
Usage (repo root): python3 ".../wc_class_budget.py" CKPT [--years 3] [--library LIB] [--currents on]"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo')

ap = argparse.ArgumentParser()
ap.add_argument('checkpoints')
ap.add_argument('--project', default='mareld2.yaml')
ap.add_argument('--grid', default='60x60')
ap.add_argument('--years', type=int, default=3)
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--device', default='auto')
ap.add_argument('--library', default=None)
ap.add_argument('--group', default='predatory_fish')
ap.add_argument('--json', default=None)
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()

import torch, yaml, inference
from lib.gpu import ecosystem as _eco, orientation
from lib.gpu.ecosystem import TensorEcosystem
from lib.gpu.inference import build_runner
from lib.runners.warmup import settle, warmup_ticks
from lib.world.tick_time import LIBRARY_TICK_HOURS
from lib.world import habitat
from lib.diagnostics.field_diet import bed_class
from tools.probes.wall_probe import parse_scales

H, W = (int(x) for x in args.grid.lower().replace('x', '*').split('*'))
th = LIBRARY_TICK_HOURS
env = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False, apply_natural_mortality=True,
                          migration=True, mass_balance=True, tick_hours=th, currents=current_options(args),
                          library_path=args.library)
policies, mean, var = inference.load_policies_and_stats(env, args.checkpoints, verbose=False)
base = {i: np.array(env.grid.get_map(i), copy=True) for i in inference._load_inference_map_paths(args.project)
        if env.grid.get_map(i) is not None}
scales = parse_scales(args.impact_scale)
inference.apply_impact_scales(env, base, scales)
warm = inference.run_warmup_days(args.checkpoints)
probe = TensorEcosystem(env, args.device)
pol, m, v = orientation.transform_policies(policies, mean, var, probe, 0)
del probe

STAGES = ['impact', 'predation', 'growth', 'movement', 'advection', 'import', 'migrate', 'starvation', 'population']
ACC = {}          # filled after the runner is built (the warm-up model is not tracked)
IDX = {}


def _add(key, delta):
    a = ACC.get(key)
    if a is not None:
        a += delta.double()


def wrap(name, fn):
    def inner(self, *a, **kw):
        out = fn(self, *a, **kw)
        if ACC:
            g, d = IDX['g'], IDX['d']
            if name == 'impact':
                _add('impact', out[0][0, g] - a[0][0, g])
            elif name == 'predation':
                _add('predation', out[0][0, g] - a[0][0, g])
            elif name == 'growth':
                stay_b = a[7] if len(a) > 7 else kw['stay_b']
                _add('growth', out[0][0, d] - stay_b[0, d])
            elif name == 'movement':
                _add('movement', out[0][0, g] - a[0][0, g])
            elif name == 'advection':
                _add('advection', out[0][0, g] - a[0][0, g])
            elif name == 'migrate':
                _add('migrate', out[0][0, g] - a[0][0, g])
                _add('import', out[2][0, g])
            elif name == 'population':
                _add('population', out[0][0, g] - a[0][0, g])
                _add('starvation', -out[2][0, g])
        return out
    return inner


for name, meth in [('impact', 'impact_mortality'), ('predation', 'predation'), ('growth', 'income_growth'),
                   ('movement', 'movement'), ('advection', 'advect'), ('migrate', '_migrate'),
                   ('population', 'population')]:
    setattr(_eco.TensorEcosystem, meth, wrap(name, getattr(_eco.TensorEcosystem, meth)))

settle(env, warmup_ticks(warm, th), seed=args.seed, policies=pol, obs=(m, v), engine='gpu', device=args.device)
per_day = int(round(24 / th))
model, runner = build_runner(env, pol, m, v, args.years * 365 * per_day, device=args.device, diagnostics=True)
ids = list(model.ids)
g = ids.index(args.group)
d = list(model.dm_positions).index(g)
IDX.update(g=g, d=d)
zero = torch.zeros_like(runner.biomass[0, g], dtype=torch.float64)
for k in STAGES:
    ACC[k] = zero.clone()

man = yaml.safe_load(open(args.project, encoding='utf-8-sig'))
depth = np.asarray(habitat.load_depth_map(man, args.project, (H, W)), dtype=float)
cls = bed_class(depth).ravel(); NC = 4
me = float(env.fgs[args.group].max_energy_reserve)


def by_class(x):
    x = np.asarray(x, dtype=float).ravel()
    return np.array([x[cls == k].sum() for k in range(NC)])


def snap():
    b = runner.biomass[0, g].double().flatten().cpu().numpy()
    r = runner.reserve[0, g].double().flatten().cpu().numpy()
    return b, r


years = []
for y in range(args.years):
    for k in STAGES:
        ACC[k].zero_()
    b0, _ = snap()
    bsum = np.zeros(NC); rsum = np.zeros(NC); n = 0
    for day in range(365):
        runner.run(per_day)
        b, r = snap()
        bsum += by_class(b); rsum += by_class(r); n += 1
    b1, _ = snap()
    acc = {k: by_class(ACC[k].cpu().numpy()) for k in STAGES}
    row = dict(impact=acc['impact'], predation=acc['predation'], growth=acc['growth'],
               relocation=acc['movement'] - acc['growth'], advection=acc['advection'],
               imp=acc['import'], export=acc['migrate'] - acc['import'], starvation=acc['starvation'],
               m1_rest=acc['population'] - acc['migrate'] - acc['starvation'])
    row = {k: v.tolist() for k, v in row.items()}
    row.update(start=by_class(b0).tolist(), end=by_class(b1).tolist(), mean=(bsum / n).tolist(),
               fill=(rsum / np.maximum(bsum * me, 1e-30)).tolist())
    years.append(row)
    print(f'year {y + 1} done', flush=True)

print(f'\nwc_class_budget: {args.group} {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} '
      f'library {args.library}')
print('classes: < 100 / 100-150 / 150-250 / >= 250 m; cell share '
      + ' '.join(f'{(cls == k).mean():.3f}' for k in range(NC)))
KEYS = ['imp', 'export', 'relocation', 'growth', 'starvation', 'm1_rest', 'impact', 'predation', 'advection']
for i, yr in enumerate(years):
    mb = np.array(yr['mean']); tot = mb.sum()
    print(f'\nyear {i + 1}: mean B {tot:.0f} t, share ' + ' '.join(f'{x / tot:.3f}' for x in mb)
          + '  | start share ' + ' '.join(f'{x / sum(yr["start"]):.3f}' for x in yr['start'])
          + '  end share ' + ' '.join(f'{x / sum(yr["end"]):.3f}' for x in yr['end']))
    print('  fill by class ' + ' '.join(f'{x:.2f}' for x in yr['fill']))
    print(f'  {"stage":11s} ' + ' '.join(f'{c:>16s}' for c in ['<100', '100-150', '150-250', '>=250'])
          + '       total   (tonnes/yr | rate on the class mean B /yr)')
    for k in KEYS:
        t = np.array(yr[k])
        print(f'  {k:11s} ' + ' '.join(f'{x:8.0f} {x / max(b, 1e-9):+6.2f} ' for x, b in zip(t, mb))
              + f' {t.sum():9.0f} {t.sum() / tot:+6.2f}')
    s = sum(np.array(yr[k]) for k in KEYS)
    act = np.array(yr['end']) - np.array(yr['start'])
    print(f'  {"sum":11s} ' + ' '.join(f'{x:8.0f}        ' for x in s) + f' {s.sum():9.0f}')
    print(f'  {"actual dB":11s} ' + ' '.join(f'{x:8.0f}        ' for x in act) + f' {act.sum():9.0f}')
    # share each class holds if every class ran at its own year's per-tonne loss rate and received its gains
    gain = np.array(yr['imp']) + np.clip(np.array(yr['relocation']), 0, None)
    loss_rate = -(np.array(yr['export']) + np.array(yr['starvation']) + np.array(yr['m1_rest'])
                  + np.array(yr['impact']) + np.array(yr['predation'])
                  + np.clip(np.array(yr['relocation']), None, 0) + np.array(yr['growth'])) / np.maximum(mb, 1e-9)
    print('  turnover: (gains import + inflow) / mean B per class ' + ' '.join(f'{x:.2f}' for x in gain / np.maximum(mb, 1e-9))
          + ' ; net loss rate (incl. outflow, minus growth) ' + ' '.join(f'{x:.2f}' for x in loss_rate))
if args.json:
    json.dump(dict(years=years), open(args.json, 'w'), indent=1)
