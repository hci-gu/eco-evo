"""Benthivore flow books on a frozen checkpoint (tensor engine, diagnostics on).

Per probe year: mean B, mean J share, start/end B, and the engine's books as
rates on the year's mean biomass (/yr): starvation, predation by predator,
impact (fishing), natural M1, exchange export (emigration), import (recruits);
gross growth = the residual dB + losses - import. Mean fill R/(B E_max).
"""
import argparse, sys
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo')

ap = argparse.ArgumentParser()
ap.add_argument('checkpoints')
ap.add_argument('--project', default='mareld2.yaml')
ap.add_argument('--grid', default='60x60')
ap.add_argument('--years', type=int, default=10)
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--group', default='benthivorous_fish')
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--device', default='auto')
ap.add_argument('--stage-p', action='store_true')
ap.add_argument('--stage-m1', action='store_true')
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()
if args.stage_p:
    sys.path.insert(0, '/tmp/claude-1001/-home-simon-eco-evo/9ed64e0a-ee32-4fb9-be64-f5028e245c70/scratchpad/tools'); import stagep  # noqa
if args.stage_m1:
    sys.path.insert(0, '/tmp/claude-1001/-home-simon-eco-evo/9ed64e0a-ee32-4fb9-be64-f5028e245c70/scratchpad/tools'); import stagem1  # noqa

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
model, runner = build_runner(env, pol, m, v, args.years * per_year, device=args.device, diagnostics=True)
ids = list(model.ids); g = ids.index(args.group)
emax = float(env.fgs[args.group].max_energy_reserve) if hasattr(env.fgs[args.group], 'max_energy_reserve') else np.nan
order = runner.LOSS_ORDER

def snap():
    b = runner.biomass[0, g].double()
    j = runner.juvenile[0, g].double() if hasattr(runner, 'juvenile') else torch.zeros_like(b)
    r = runner.reserve[0, g].double()
    return float(b.sum()), float(torch.minimum(j.clamp_min(0), b).sum()), float(r.sum())

def books():
    return (runner.loss_book[0, :, g].double().cpu().numpy().copy(),
            float(runner.import_book[0, g]),
            runner.diet_book[0, :, g].double().cpu().numpy().copy())

print(f'books: {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} warm-up {warm:g} d group {args.group}')
preds = None
b0 = snap()[0]
prev = books()
rows = []
tot0 = runner.biomass[0].double().sum(-1).cpu().numpy()
allr = []
for y in range(args.years):
    bs, js, rs = [], [], []
    start = snap()[0]
    for _ in range(73):
        runner.run(5 * per_day)
        b, j, r = snap(); bs.append(b); js.append(j); rs.append(r)
    cur = books()
    loss = cur[0] - prev[0]; imp = cur[1] - prev[1]; diet = cur[2] - prev[2]
    prev = cur
    end = bs[-1]; Bm = float(np.mean(bs)); Jm = float(np.mean(js))
    growth = (end - start) + loss.sum() - imp
    rows.append(dict(year=y + 1, start=start, end=end, Bm=Bm, J=Jm / Bm,
                     fill=float(np.mean(np.array(rs) / (np.array(bs) * emax))),
                     **{k: loss[i] / Bm for i, k in enumerate(order)}, imp=imp / Bm, growth=growth / Bm,
                     diet={ids[p]: diet[p] / Bm for p in range(len(ids)) if diet[p] > 0}))
    allr.append(runner.biomass[0].double().sum(-1).cpu().numpy() / tot0)
    print(f'  year {y+1} done', flush=True)

print(f'\nstart B {b0:.0f} t; rates per mean B per year (end/start = year end / year start)')
print(' yr  end/b0  yrRatio  J/B  fill | growth  import | starv  pred  impact  M1   emig | net')
for r in rows:
    net = r['growth'] + r['imp'] - (r['starvation'] + r['predation'] + r['impact'] + r['natural'] + r['exchange'])
    print(f"{r['year']:3d}  {r['end']/b0:6.2f}  {r['end']/r['start']:6.3f}  {r['J']:.3f} {r['fill']:.2f} | "
          f"{r['growth']:6.3f}  {r['imp']:6.3f} | {r['starvation']:5.3f} {r['predation']:5.3f}  {r['impact']:5.3f} "
          f"{r['natural']:5.3f} {r['exchange']:5.3f} | {net:+.3f}")
print('\npredation by predator (/yr on mean B)')
names = sorted({k for r in rows for k in r['diet']})
print(' yr ' + ' '.join(f'{n[:10]:>10}' for n in names))
for r in rows:
    print(f"{r['year']:3d} " + ' '.join(f"{r['diet'].get(n, 0):10.4f}" for n in names))
show = ['benthivorous_fish','whiting','planktivorous_fish','predatory_fish','porpoises','seals','mobile_epifauna','norway_lobster','benthic_infauna']
print('\nall groups end-of-year / start')
print(' yr ' + ' '.join(f'{n[:7]:>7}' for n in show))
for y, r in enumerate(allr):
    print(f'{y+1:3d} ' + ' '.join(f'{r[ids.index(n)]:7.2f}' for n in show))
runner.close()
