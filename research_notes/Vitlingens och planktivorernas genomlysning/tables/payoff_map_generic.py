"""Payoff map of the benthivores by bed-depth class (and distance to the grid edge).

A frozen checkpoint on the tensor engine (eager), the inference world after the run's warm-up.
Every tick, per cell: benthivore B, reserve fill, assimilated gains, the tonnes each predator ate
of them (`intake` [E, D, G, C]), fishing loss (B x impact rate), the action mix, and the prey and
predator densities. Aggregated over the run per bed class (< 100 / 100-150 / 150-250 / >= 250 m),
and per edge band (0-2, 3-5, >= 6 cells from the edge).
Rates are per tonne of benthivore biomass in the class: tonnes eaten per tonne-year, MJ per
tonne-day.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo')

ap = argparse.ArgumentParser()
ap.add_argument('checkpoints')
ap.add_argument('--project', default='mareld2.yaml')
ap.add_argument('--grid', default='60x60')
ap.add_argument('--years', type=float, default=3.0)
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--device', default='auto')
ap.add_argument('--group', default='benthivorous_fish')
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()

import torch, inference
from lib.gpu import orientation
from lib.gpu import ecosystem as ge
from lib.gpu.inference import build_runner
from lib.runners.warmup import settle, warmup_ticks
from lib.world.tick_time import LIBRARY_TICK_HOURS
from lib.world.habitat import load_depth_map
from lib.config.config_loader import load_config
from lib.diagnostics.field_diet import bed_class
from tools.probes.wall_probe import parse_scales

H, W = (int(x) for x in args.grid.lower().replace('x', '*').split('*'))
th = LIBRARY_TICK_HOURS
env = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False,
                          apply_natural_mortality=True, migration=True, mass_balance=True,
                          tick_hours=th, currents=current_options(args))
policies, mean, var = inference.load_policies_and_stats(env, args.checkpoints, verbose=False)
base = {i: np.array(env.grid.get_map(i), copy=True) for i in inference._load_inference_map_paths(args.project)
        if env.grid.get_map(i) is not None}
scales = parse_scales(args.impact_scale)
inference.apply_impact_scales(env, base, scales)
warm = inference.run_warmup_days(args.checkpoints)
depth = load_depth_map(load_config(args.project), args.project, (H, W))
cls = bed_class(depth).reshape(-1)
rr, cc = np.mgrid[0:H, 0:W]
edge = np.minimum(np.minimum(rr, H - 1 - rr), np.minimum(cc, W - 1 - cc)).reshape(-1)
band = np.where(edge <= 2, 0, np.where(edge <= 5, 1, 2))

probe = ge.TensorEcosystem(env, args.device)
pol, m, v = orientation.transform_policies(policies, mean, var, probe, 0)
del probe
settle(env, warmup_ticks(warm, th), seed=args.seed, policies=pol, obs=(m, v), engine='gpu', device=args.device)

PREDS = [p for p in ('seals', 'predatory_fish', 'whiting', 'porpoises', 'benthivorous_fish', 'mackerel') if p != args.group]
import yaml
_I = yaml.safe_load(open('/home/simon/eco-evo/fgconfig/fg_library.yaml'))['interaction_definitions']
_sa = _I.get(f'predatory_fish_preys_on_{args.group}', {}).get('stage_access') or [1.0, 1.0]
ACC = {}
ON = {'on': False}
ids = None
_orig = ge.TensorEcosystem.step


def acc(k, x):
    x = x.detach().double()
    ACC[k] = ACC[k] + x if k in ACC else x.clone()


def step(self, biomass, reserve, actions, tick, seed_multiplier, *a, **kw):
    if not ON['on']:
        return _orig(self, biomass, reserve, actions, tick, seed_multiplier, *a, **kw)
    rec = {} if kw.get('record') is None else kw['record']
    kw['record'] = rec
    impacts = kw.get('impacts')
    g = self.ids.index(args.group)
    d = list(self.dm_ids).index(args.group)
    b0 = biomass[0, g]
    acc('B', b0)
    jv = kw.get('juvenile')
    if jv is not None:
        acc('J', torch.minimum(jv[0, g].clamp_min(0), b0))
    cap = b0 * self.max_reserve[0, g, 0]
    acc('R', reserve[0, g])
    acc('cap', cap)
    if impacts is not None:
        acc('F', torch.minimum(b0 * impacts[0][0, g], b0))
    act = actions[0, d]                       # [A, C]
    acc('move', act[:4].sum(0) * b0)
    acc('eat', act[5:].sum(0) * b0)
    for name in ('benthic_infauna', 'mobile_epifauna', 'norway_lobster', 'krill', 'seals', 'predatory_fish',
                 'whiting', 'porpoises', 'planktivorous_fish'):
        acc('dens_' + name, biomass[0, self.ids.index(name)])
    acc('infauna_A', torch.minimum(reserve[0, self.ids.index('benthic_infauna')].clamp_min(0),
                                   biomass[0, self.ids.index('benthic_infauna')]))
    out = _orig(self, biomass, reserve, actions, tick, seed_multiplier, *a, **kw)
    intake = out[3]                           # [E, D, G, C]
    for pred in PREDS:
        acc('eaten_' + pred, intake[0, list(self.dm_ids).index(pred), g])
    # assimilated gains: reserve gain is not exposed; use the benthivores' own intake energy
    eaten_by_b = intake[0, d]                 # [G, C] prey tonnes
    e = self.energy_content.reshape(-1)
    acc('food_MJ', (eaten_by_b * e[:, None]).sum(0))
    ACC['ticks'] = ACC.get('ticks', 0) + 1
    return out


ge.TensorEcosystem.step = step
per_day = int(round(24 / th))
n = int(round(args.years * 365 * per_day))
model, runner = build_runner(env, pol, m, v, n, device=args.device, execution='eager', diagnostics=True)
ON['on'] = True
runner.run(n)
runner.close()

T = ACC['ticks']
A = {k: (v.cpu().numpy() if hasattr(v, 'cpu') else v) for k, v in ACC.items()}
B = A['B']
print(f"payoff map: {args.checkpoints} {H}x{W} seed {args.seed} {args.years:g} yr scales {scales or 'none'}; ticks {T}")


fJ, fA = _sa   # water column -> group stage_access (library)


def table(groups, labels, title):
    print(f"\n{title}")
    print(" class        area  B-share  B t/km2 | fill  food MJ/t/d | M2/yr " + ' '.join(p[:5] for p in PREDS) + " |  F/yr | move  eat"
          " | infA  epif  neph  krill t/km2 | seal  WC t/km2 |  J/B  WC M2 per access-t")
    for k, lab in enumerate(labels):
        c = groups == k
        if c.sum() == 0:
            continue
        bsum = B[c].sum()
        yr = 1460.0
        m2 = {p: A['eaten_' + p][c].sum() / bsum * yr for p in PREDS}
        F = A['F'][c].sum() / bsum * yr if 'F' in A else 0.0
        dens = lambda nme: A['dens_' + nme][c].sum() / T / c.sum()
        print(f" {lab:11s} {c.mean():.3f}  {bsum / B.sum():.3f}  {bsum / T / c.sum():6.2f} | {A['R'][c].sum() / A['cap'][c].sum():.2f}"
              f"  {A['food_MJ'][c].sum() / bsum * per_day:7.1f}    | " + ' '.join(f'{m2[p]:.3f}' for p in PREDS) + ""
              f" | {F:.3f} | {A['move'][c].sum() / bsum:.2f} {A['eat'][c].sum() / bsum:.2f}"
              f" | {A['infauna_A'][c].sum() / T / c.sum():5.1f} {dens('mobile_epifauna'):5.2f} {dens('norway_lobster'):5.2f} {dens('krill'):5.2f}"
              f" | {dens('seals') * 1000:5.2f}kg {dens('predatory_fish'):.3f}"
              f" | {A['J'][c].sum() / bsum:.2f}  {A['eaten_predatory_fish'][c].sum() / (fJ * A['J'][c].sum() + fA * (bsum - A['J'][c].sum())) * 1460:.2f}")


labs = ['<100 m', '100-150 m', '150-250 m', '>=250 m']
table(cls, labs, 'by bed class (all cells)')
for bnd, bl in enumerate(['edge 0-2 cells', 'edge 3-5 cells', 'interior >= 6 cells']):
    sel = band == bnd
    g2 = np.where(sel, cls, -1)
    table(g2, labs, f'by bed class, {bl} (area = share of all cells)')
