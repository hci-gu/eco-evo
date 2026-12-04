"""Where does the water column (predatory_fish) stand and eat? (2026-12-04, user: "mät var vattenpelaren står och
äter"). Frozen checkpoint on the tensor engine, kgrowth.py's set-up (inference maps = today's fishing unless
--impact-scale, warm-up, diagnostics), no library change.

Daily, per cell: the WC biomass and its prey (benthivore J and adults, whiting, planktivore J and adults). Over the
whole run (one 3-yr mean, and per year):
  1. bed-class shares of each group's biomass, model vs the field shares (field_diet: GOV saithe for the WC, GOV
     whiting, benthivore adults GOV and J the recruit depth table, planktivores their field shape);
  2. the overlap X = sum_c (B_wc(c) / sum B_wc) x prey(c) / mean prey: the mean prey density a WC tonne sits on,
     relative to the box mean (1 = random). Model at cell level, model with each map replaced by its bed-class
     mean (depth placement only), and the field (WC field weights x the prey's field shape). cell / class =
     aggregation inside the classes (pursuit); class / field = depth placement;
  3. what the WC ate (tonnes, the engine's per-cell `actual` of the predation step) per prey by bed class.
Usage (repo root): python3 ".../wc_placement.py" CKPT [--years 3] [--library LIB] [--impact-scale K=0 ...]"""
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
from lib.diagnostics.field_diet import (bed_class, field_cell_weights, field_prey_shape, field_stage_shapes,
                                        FIELD_BED_SHARES)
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

# --- per-cell intake of the WC, accumulated inside the (graph-captured) predation step ---
EAT = {}
_orig_pred = _eco.TensorEcosystem.predation
def _pred(self, *a, **kw):
    out = _orig_pred(self, *a, **kw)
    acc = EAT.get(id(self))
    if acc is not None:
        acc['eat'] += out[4][0, acc['d']].double()
    return out
_eco.TensorEcosystem.predation = _pred

settle(env, warmup_ticks(warm, th), seed=args.seed, policies=pol, obs=(m, v), engine='gpu', device=args.device)
per_day = int(round(24 / th))
model, runner = build_runner(env, pol, m, v, args.years * 365 * per_day, device=args.device, diagnostics=True)
ids = list(model.ids)
gw = ids.index('predatory_fish'); d_wc = list(model.dm_positions).index(gw)
EAT[id(model)] = dict(d=d_wc, eat=None)
shape_bc = runner.biomass[0, gw].shape
EAT[id(model)]['eat'] = torch.zeros((len(ids),) + tuple(shape_bc), dtype=torch.float64, device=runner.biomass.device)
# The runner may hold its own model object; register it too.
for obj in {id(getattr(runner, 'model', model)): getattr(runner, 'model', model)}.values():
    EAT[id(obj)] = EAT[id(model)]

man = yaml.safe_load(open(args.project, encoding='utf-8-sig'))
depth = np.asarray(habitat.load_depth_map(man, args.project, (H, W)), dtype=float)
cls = bed_class(depth).ravel(); NC = 4
cell_n = np.array([(cls == k).sum() for k in range(NC)], dtype=float)
assert cls.size == int(np.prod(shape_bc)), (cls.size, shape_bc)

# field shapes (mean 1 over cells) and the WC's field weights (sum 1)
w_wc_field = field_cell_weights(depth, FIELD_BED_SHARES['predatory_fish'][0]).ravel()
st = field_stage_shapes('benthivorous_fish', env.fgs['benthivorous_fish'], depth)
FIELD = {'benth_J': st[0].ravel(), 'benth_A': st[1].ravel(),
         'whiting': field_prey_shape('whiting', env.fgs['whiting'], depth).ravel(),
         'plankt_J': field_prey_shape('planktivorous_fish', env.fgs['planktivorous_fish'], depth).ravel(),
         'plankt_A': field_prey_shape('planktivorous_fish', env.fgs['planktivorous_fish'], depth).ravel()}

def maps():
    b = lambda n: runner.biomass[0, ids.index(n)].double().flatten().cpu().numpy()
    j = lambda n: np.minimum(np.clip(runner.juvenile[0, ids.index(n)].double().flatten().cpu().numpy(), 0, None), b(n))
    out = {'wc': b('predatory_fish')}
    jb, bb = j('benthivorous_fish'), b('benthivorous_fish'); out['benth_J'] = jb; out['benth_A'] = bb - jb
    out['whiting'] = b('whiting')
    jp, bp = j('planktivorous_fish'), b('planktivorous_fish'); out['plankt_J'] = jp; out['plankt_A'] = bp - jp
    return out

def class_mean(x):
    cm = np.array([x[cls == k].mean() if cell_n[k] else 0.0 for k in range(NC)])
    return cm[cls]

PREY = ['benth_J', 'benth_A', 'whiting', 'plankt_J', 'plankt_A']
years = []
for y in range(args.years):
    num = {p: 0.0 for p in PREY}; numc = {p: 0.0 for p in PREY}; den = {p: 0.0 for p in PREY}
    shares = {k: np.zeros(NC) for k in ['wc'] + PREY}
    for day in range(365):
        runner.run(per_day)
        M = maps(); wc = M['wc']; swc = wc.sum()
        if swc <= 0:
            continue
        wcc = class_mean(wc)
        for p in PREY:
            x = M[p]; mx = x.mean()
            if mx <= 0:
                continue
            num[p] += (wc * x).sum() / mx            # sum_c B_wc x / mean x
            numc[p] += (wcc * class_mean(x)).sum() / mx
            den[p] += swc
        for k, x in M.items():
            shares[k] += np.array([x[cls == c].sum() for c in range(NC)])
    yr = dict(overlap_cell={p: num[p] / den[p] for p in PREY if den[p]},
              overlap_class={p: numc[p] / den[p] for p in PREY if den[p]},
              shares={k: (v / v.sum()).tolist() for k, v in shares.items() if v.sum() > 0})
    years.append(yr)
    print(f'year {y + 1} done', flush=True)

field_shares = {'wc': list(FIELD_BED_SHARES['predatory_fish'][0])}
for p, sh in FIELD.items():
    field_shares[p] = [float(sh[cls == k].sum() / sh.sum()) for k in range(NC)]
field_overlap = {p: float((w_wc_field * FIELD[p]).sum()) for p in PREY}
eat = EAT[id(model)]['eat'].cpu().numpy().reshape(len(ids), -1)

print(f'\nwc_placement: {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} library {args.library}')
print('cell share by bed class (<100 / 100-150 / 150-250 / >=250 m): ' + ' '.join(f'{x:.3f}' for x in cell_n / cell_n.sum()))
print('\n1. biomass share by bed class: model years 1..n | field')
for k in ['wc'] + PREY:
    print(f'  {k:9s} ' + ' | '.join(' '.join(f'{x:.2f}' for x in yr['shares'][k]) for yr in years if k in yr['shares'])
          + '  || field ' + ' '.join(f'{x:.2f}' for x in field_shares[k]))
print('\n2. overlap X (mean prey density under a WC tonne / box mean): model cell, model class-level, field;'
      ' last year; ratios cell/class (aggregation) and class/field (depth placement), cell/field (total)')
last = years[-1]
for p in PREY:
    c, k, f = last['overlap_cell'][p], last['overlap_class'][p], field_overlap[p]
    print(f'  {p:9s} cell {c:5.2f}  class {k:5.2f}  field {f:5.2f}  | aggregation x{c / k:4.2f}  depth x{k / f:4.2f}  total x{c / f:4.2f}'
          + '   (by year cell: ' + ' '.join(f"{yr['overlap_cell'][p]:.2f}" for yr in years) + ')')
print('\n3. what the WC ate, share by bed class (all years; tonnes total)')
for p in ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'krill', 'mackerel', 'zooplankton']:
    e = eat[ids.index(p)]
    tot = e.sum()
    if tot > 0:
        print(f'  {p:20s} ' + ' '.join(f'{e[cls == k].sum() / tot:.2f}' for k in range(NC)) + f'   {tot:9.0f} t')
if args.json:
    json.dump(dict(years=years, field_shares=field_shares, field_overlap=field_overlap,
                   eat_by_class={p: [float(eat[ids.index(p)][cls == k].sum()) for k in range(NC)] for p in ids}),
              open(args.json, 'w'), indent=1)
