"""Flow books of one or more DMs on a frozen checkpoint (tensor engine, diagnostics on).

Section 323 copy of research_notes/"Stadieberoende tillvaxt"/scripts/books2.py with --library and
several groups (--group porpoises,seals) and the 5-day fill range. Run from the repo root:
  python3 "research_notes/Svältgräns och startreserv/model/mammal_books.py" CKPT --group porpoises,seals \
      [--library LIB] [--impact-scale bottom_trawling=0 --impact-scale pelagic_trawling=0]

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
ap.add_argument('--library', default=None)
ap.add_argument('--fill-a', default='', help='option A sandbox: g=fill,... growth budget pays P at this fill')
ap.add_argument('--json', default=None)
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()

import json as _json
import lib.world.growth_budget as _gb
_FA = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in args.fill_a.split(',') if kv}
if _FA:
    _orig = _gb._ideal_gate
    def _gate_a(budget, prey_id, *a, **kw):
        _orig(budget, prey_id, *a, **kw)
        if prey_id in _FA and not budget.error:
            u = budget.maintenance
            target = budget.reference_fill if budget.reference_fill is not None else 1.0
            budget.gate = budget.gate * (_FA[prey_id] - u) / (target - u)
            budget.reference_fill = _FA[prey_id]
    _gb._ideal_gate = _gate_a
import torch, inference
import os as _os
PORP_A_SCALE = float(_os.environ.get('PORP_A_SCALE', '1'))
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
                          tick_hours=th, currents=current_options(args), library_path=args.library)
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
ids = list(model.ids)
# Calendar month of each 5-day sample: settle() has moved light_start past the warm-up.
_day0 = float(getattr(env, 'light_start', 0) or 0) / per_day
CAL = [int(((_day0 + 5 * k + 2.5) % 365.0) / 365.0 * 12) for k in range(73)]
GROUPS = args.group.split(',')
order = runner.LOSS_ORDER

def snap(g):
    b = runner.biomass[0, g].double()
    j = runner.juvenile[0, g].double() if hasattr(runner, 'juvenile') else torch.zeros_like(b)
    r = runner.reserve[0, g].double()
    return float(b.sum()), float(torch.minimum(j.clamp_min(0), b).sum()), float(r.sum())

def books(g):
    return (runner.loss_book[0, :, g].double().cpu().numpy().copy(),
            float(runner.import_book[0, g]),
            runner.diet_book[0, :, g].double().cpu().numpy().copy())

print(f'books: {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} warm-up {warm:g} d library {args.library} groups {GROUPS}')
G = {n: ids.index(n) for n in GROUPS}
for n in GROUPS:
    fg = env.fgs[n]
    print(f'  {n}: growth_rate {getattr(fg, "growth_rate", float("nan")):.6g} /tick, resting_metabolism {fg.params.get("resting_metabolism") if hasattr(fg, "params") else "?"}')
EM = {n: float(env.fgs[n].max_energy_reserve) for n in GROUPS}
b0 = {n: snap(G[n])[0] for n in GROUPS}
prev = {n: books(G[n]) for n in GROUPS}
rows = {n: [] for n in GROUPS}
tot0 = runner.biomass[0].double().sum(-1).cpu().numpy()
allr = []
diet_prev = runner.diet_book[0].double().cpu().numpy().copy()   # [predator, prey] tonnes eaten
pred_rows = []
for y in range(args.years):
    ball = []
    acc = {n: ([], [], []) for n in GROUPS}
    start = {n: snap(G[n])[0] for n in GROUPS}
    PST = []
    for _ in range(73):
        runner.run(5 * per_day)
        _ip, _iq = ids.index('porpoises'), ids.index('planktivorous_fish')
        _b = runner.biomass[0, _ip].double().flatten(); _r = runner.reserve[0, _ip].double().flatten()
        _q = runner.biomass[0, _iq].double().flatten()
        _me = float(env.fgs['porpoises'].max_energy_reserve)
        _occ = _b > 1e-9
        _fill = torch.where(_occ, _r / (_b * _me).clamp_min(1e-12), torch.zeros_like(_b))
        _B = float(_b.sum()) or 1e-12
        _qm = float(_q.mean())
        _X = 0.0227173 * 28.6 * _q * PORP_A_SCALE
        _low = _occ & (_fill < 0.15)
        PST.append(dict(
            share_low=float(_b[_low].sum()) / _B, share_lt30=float(_b[_occ & (_fill < 0.3)].sum()) / _B,
            q_at_porp=float((_b * _q).sum()) / _B / max(_qm, 1e-12),
            q_at_low=(float((_b[_low] * _q[_low]).sum()) / max(float(_b[_low].sum()), 1e-12) / max(_qm, 1e-12)) if _low.any() else float('nan'),
            sat_porp=float((_b * _X / (1 + _X)).sum()) / _B,
            occ=int(_occ.sum()), units=_B / 0.05 / max(int(_occ.sum()), 1),
            low_units=float(_b[_low].sum()) / 0.05))
        for n in GROUPS:
            b, j, r = snap(G[n]); acc[n][0].append(b); acc[n][1].append(j); acc[n][2].append(r)
        ball.append(runner.biomass[0].double().sum(-1).cpu().numpy())
    for n in GROUPS:
        bs, js, rs = acc[n]
        cur = books(G[n])
        loss = cur[0] - prev[n][0]; imp = cur[1] - prev[n][1]; diet = cur[2] - prev[n][2]
        prev[n] = cur
        end = bs[-1]; Bm = max(float(np.mean(bs)), 1e-9); Jm = float(np.mean(js))
        growth = (end - start[n]) + loss.sum() - imp
        fills = np.nan_to_num(np.array(rs) / np.maximum(np.array(bs) * EM[n], 1e-12))
        rows[n].append(dict(year=y + 1, start=start[n], end=end, Bm=Bm, J=Jm / Bm,
                         fill=float(np.mean(fills)), fmin=float(fills.min()), fmax=float(fills.max()),
                         monthly=[float(np.mean(fills[[k for k in range(73) if CAL[k] == m]] if any(CAL[k] == m for k in range(73)) else np.nan))
                                  for m in range(12)],
                         **{k: loss[i] / Bm for i, k in enumerate(order)}, imp=imp / Bm, growth=growth / Bm))
    allr.append(runner.biomass[0].double().sum(-1).cpu().numpy() / tot0)
    diet_now = runner.diet_book[0].double().cpu().numpy().copy()
    eaten = diet_now - diet_prev; diet_prev = diet_now
    pred_rows.append((eaten, np.mean(np.array(ball), axis=0)))
    import math as _m
    def _mean(k): 
        v=[p[k] for p in PST if not (isinstance(p[k], float) and _m.isnan(p[k]))]; return sum(v)/len(v) if v else float('nan')
    print(f'  PORP yr {y+1}: biomass share fill<0.15 {_mean("share_low"):.3f}, <0.30 {_mean("share_lt30"):.3f}; planktivores at porpoises / box mean {_mean("q_at_porp"):.2f} (at the fill<0.15 animals {_mean("q_at_low"):.2f}); '
          f'X/(1+X) at porpoises {_mean("sat_porp"):.2f}; occupied cells {_mean("occ"):.0f}, animals per occupied cell {_mean("units"):.1f}, animals at fill<0.15 {_mean("low_units"):.1f}', flush=True)
    print(f'  year {y+1} done', flush=True)

for n in GROUPS:
    print(f'\n== {n}: start B {b0[n]:.0f} t; rates per mean B per year')
    print(' yr  end/b0  yrRatio  fill (min-max 5d) | growth | starv  pred  impact  M1 | net')
    for r in rows[n]:
        net = r['growth'] + r['imp'] - (r['starvation'] + r['predation'] + r['impact'] + r['natural'] + r['exchange'])
        print(f"{r['year']:3d}  {r['end']/max(b0[n],1e-9):6.2f}  {r['end']/max(r['start'],1e-9):6.3f}  {r['fill']:.2f} ({r['fmin']:.2f}-{r['fmax']:.2f}) | "
              f"{r['growth']:6.3f} | {r['starvation']:5.3f} {r['predation']:5.3f}  {r['impact']:5.3f} {r['natural']:5.3f} | {net:+.3f}")
print('\nmonthly mean fill, calendar Jan..Dec (5-day samples; start day %.0f)' % (_day0 % 365))
for n in GROUPS:
    for r in rows[n]:
        print(f"{n[:12]:>12} yr {r['year']:2d}: " + ' '.join(f'{x:.2f}' for x in r['monthly']))
print('\nas predators: ration (t prey / t / yr) and M2 they cause on each prey (/yr on the prey mean B)')
for n in GROUPS:
    p = G[n]
    prey = sorted({ids[q] for eaten, _ in pred_rows for q in range(len(ids)) if eaten[p, q] > 0})
    print(f'== {n}: yr  ration | ' + ' '.join(f'{x[:10]:>10}' for x in prey))
    for y, (eaten, bm) in enumerate(pred_rows):
        print(f'{y+1:3d} {eaten[p].sum() / max(bm[p], 1e-9):7.2f} | ' + ' '.join(
            f'{eaten[p, ids.index(x)] / bm[ids.index(x)]:10.4f}' for x in prey))
show = ['benthivorous_fish','whiting','planktivorous_fish','predatory_fish','mackerel','porpoises','seals','zooplankton','krill','mobile_epifauna','norway_lobster','benthic_infauna']
print('\nall groups end-of-year / start')
print(' yr ' + ' '.join(f'{n[:7]:>7}' for n in show))
for y, r in enumerate(allr):
    print(f'{y+1:3d} ' + ' '.join(f'{r[ids.index(n)]:7.2f}' for n in show))
if args.json:
    out = {n: dict(fill=[r['fill'] for r in rows[n]], monthly=[r['monthly'] for r in rows[n]],
                   end=[r['end'] / max(b0[n], 1e-9) for r in rows[n]]) for n in GROUPS}
    out['_ration'] = {n: [float(e[G[n]].sum() / max(bm[G[n]], 1e-9)) for e, bm in pred_rows] for n in GROUPS}
    out['_all'] = {n: [float(r[ids.index(n)]) for r in allr] for n in show}
    _json.dump(out, open(args.json, 'w'))
runner.close()
