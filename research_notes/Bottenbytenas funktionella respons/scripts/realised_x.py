"""Realised saturation of the bed pairs in a frozen run (B2, 2026-12-01).

Runs a frozen checkpoint on the tensor engine (same setup as the section 327/328 books scripts) and,
every 5 days, computes each bed pair's x = a h A per cell (A the accessible prey: the infauna's exposed
part in its reserve slot, epifauna x 0.62, Nephrops x 0.02 for the benthivores; epifauna x 0.29 for
whiting), then the predator-biomass-weighted mean of x and of X_bed over the cells, and the share of
the predator's biomass in cells with X_bed < 1, < 3, < 10. x is season-free (ingestion q10 scales a and
1/h together). Run from the repo root:
  python3 "research_notes/Bottenbytenas funktionella respons/scripts/realised_x.py" CKPT [--years 3]
      [--impact-scale bottom_trawling=0 --impact-scale pelagic_trawling=0] --currents on
"""
import argparse, sys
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
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()

import torch, inference
from lib.gpu import orientation
from lib.gpu.ecosystem import TensorEcosystem
from lib.gpu.inference import build_runner
from lib.runners.warmup import settle, warmup_ticks
from lib.world.tick_time import LIBRARY_TICK_HOURS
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
probe = TensorEcosystem(env, args.device)
pol, m, v = orientation.transform_policies(policies, mean, var, probe, 0)
del probe
settle(env, warmup_ticks(warm, th), seed=args.seed, policies=pol, obs=(m, v), engine='gpu', device=args.device)
per_day = int(round(24 / th)); per_year = 365 * per_day
model, runner = build_runner(env, pol, m, v, args.years * per_year, device=args.device, diagnostics=False)
ids = list(model.ids)

import yaml
L = yaml.safe_load(open('fgconfig/fg_library.yaml'))['interaction_definitions']
PAIRS = {
    'benthivorous_fish': ['benthic_infauna', 'mobile_epifauna', 'norway_lobster'],
    'whiting': ['mobile_epifauna'],
}


def access(prey):
    b = runner.biomass[0, ids.index(prey)].double()
    if prey == 'benthic_infauna':
        return runner.reserve[0, ids.index(prey)].double()   # refuge: exposed part A in the reserve slot
    return b


print(f'realised x: {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} warm-up {warm:g} d')
for y in range(args.years):
    acc = {p: [] for p in PAIRS}
    for k in range(73):
        runner.run(5 * per_day)
        for pred, preys in PAIRS.items():
            P = runner.biomass[0, ids.index(pred)].double()
            w = P / P.sum().clamp_min(1e-12)
            xs = []
            for prey in preys:
                d = L[f'{pred}_preys_on_{prey}']
                A = access(prey) * d.get('accessible_fraction', 1.0)
                xs.append(d['max_intake_rate'] * d['handling_time'] * A)
            X = sum(xs)
            acc[pred].append([float((w * x).sum()) for x in xs] + [float((w * X).sum()),
                              float(w[X < 1].sum()), float(w[X < 3].sum()), float(w[X < 10].sum()),
                              float(P.sum())])
    for pred, preys in PAIRS.items():
        a = np.array(acc[pred])
        mean_ = a.mean(0); lo = a.min(0)
        print(f'yr {y+1} {pred}: ' + ' '.join(f'x[{p[:6]}] {mean_[i]:.2f}' for i, p in enumerate(preys))
              + f' | X_bed mean {mean_[len(preys)]:.2f} (5-d min {lo[len(preys)]:.2f})'
              + f' | biomass share X<1 {mean_[-4]:.3f}, X<3 {mean_[-3]:.3f}, X<10 {mean_[-2]:.3f}', flush=True)
tot = {n: float(runner.biomass[0, ids.index(n)].sum()) for n in ('benthic_infauna', 'mobile_epifauna', 'norway_lobster')}
print('end totals t: ' + ', '.join(f'{k} {v:.0f}' for k, v in tot.items())
      + f"; infauna exposed {float(runner.reserve[0, ids.index('benthic_infauna')].sum()):.0f}")
runner.close()
