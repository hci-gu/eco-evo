"""Model side of the diel-feeding comparison (research_notes/"Mättnad året runt" diel_feeding.md).

Frozen checkpoint on the CPU engine after the run's warm-up (+ --skip-days on the tensor engine),
DAYS days. Each tick: every DM's REALISED intake per prey (tonnes, after the reserve-room and harvest
caps: env._tick_dm_intake) and the tick's dark share f (sun below the horizon, -0.833 deg, at the
manifest latitude; 10-min substeps; tick k of the year starts at hour 6k after 1 January, solar time).

Per group and main prey:
  night share of intake  = sum(I f) / sum(I)
  night share of time    = sum(f) / n
  night / day rate       = N / D from the least-squares fit I_t = D (1 - f_t) + N f_t.
Run from the repo root:
  python3 "research_notes/Mättnad året runt/model/diel_intake.py" CKPT [--days 20] [--skip-days K]
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, '/home/simon/eco-evo')
ap = argparse.ArgumentParser()
ap.add_argument('checkpoints')
ap.add_argument('--project', default='mareld2.yaml')
ap.add_argument('--grid', default='60x60')
ap.add_argument('--days', type=int, default=20)
ap.add_argument('--skip-days', type=int, default=0)
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--library', default=None)
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--groups', default='planktivorous_fish,benthivorous_fish,whiting,predatory_fish,mackerel')
ap.add_argument('--elevation', type=float, default=-0.833, help='sun elevation (deg) below which a substep is dark')
args = ap.parse_args()

import inference  # noqa: E402
from lib.environments.ecosystem_env import interactions  # noqa: E402
from lib.runners.warmup import settle, warmup_ticks  # noqa: E402
from lib.world import daylight  # noqa: E402
from lib.world.tick_time import LIBRARY_TICK_HOURS  # noqa: E402
from tools.probes.wall_probe import parse_scales  # noqa: E402

H, W = (int(x) for x in args.grid.lower().replace('x', '*').split('*'))
th = LIBRARY_TICK_HOURS
env = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False,
                          apply_natural_mortality=True, migration=True, mass_balance=True,
                          tick_hours=th, library_path=args.library)
policies, mean, var = inference.load_policies_and_stats(env, args.checkpoints, verbose=False)
base = {i: np.array(env.grid.get_map(i), copy=True) for i in inference._load_inference_map_paths(args.project)
        if env.grid.get_map(i) is not None}
inference.apply_impact_scales(env, base, parse_scales(args.impact_scale))
warm = inference.run_warmup_days(args.checkpoints)
per_day = int(round(24 / th))
settle(env, warmup_ticks(warm, th) + args.skip_days * per_day, seed=args.seed,
       policies=policies, obs=(mean, var), engine='gpu')
env.policies = dict(policies)
env.obs_mean, env.obs_var = mean, var
env.rebuild_batched_weights()

lat = float(env.daylight['latitude_deg'])
SUB = 36
offsets = (np.arange(SUB) + 0.5) * (th / SUB)


def dark_share(year_tick):
    elev = daylight.solar_elevation_deg(lat, year_tick * th + offsets)
    return float(np.mean(elev < args.elevation))


groups = [g for g in args.groups.split(',') if g in env.dm_ids]
rows = []                 # (f, {group: intake per prey array})
day0 = None
for t in range(args.days * per_day):
    yt = interactions.light_index(env)
    if day0 is None:
        day0 = yt * th / 24.0
    f = dark_share(yt)
    obs = env.get_observation()
    env.step(env.policy_controller.forward(obs))
    I = np.asarray(env._tick_dm_intake, dtype=np.float64)
    B = {g: float(np.asarray(env.fgs[g].biomass).sum()) for g in groups}
    rows.append((f, {g: I[env.dm_ids.index(g)] / max(B[g], 1e-30) for g in groups}))

prey_ids = list(env.global_fg_order)
F = np.array([r[0] for r in rows])
X = np.stack([1 - F, F], axis=1)
print(f'diel_intake: {args.checkpoints} {H}x{W} seed {args.seed}; {args.days} d from day of year {day0:.0f}'
      f' (warm-up {warm:g} d + {args.skip_days} d); dark = sun < {args.elevation} deg at {lat} N;'
      f' night share of time {F.mean():.3f}; library {args.library}')
for g in groups:
    M = np.stack([r[1][g] for r in rows])          # per tick, intake per tonne per prey
    tot = M.sum(axis=1)
    if tot.sum() <= 0:
        continue
    order = np.argsort(-M.sum(axis=0))
    print(f'\n== {g}  (intake t/t per tick, mean {tot.mean():.5f})')
    print('  prey                     diet share  night share of intake  night/day rate')
    for name, series in [('ALL', tot)] + [(prey_ids[j], M[:, j]) for j in order[:4] if M[:, j].sum() > 0.02 * tot.sum()]:
        share = series.sum() / tot.sum()
        ns = float((series * F).sum() / series.sum())
        coef, *_ = np.linalg.lstsq(X, series, rcond=None)
        ratio = coef[1] / coef[0] if coef[0] > 0 else float('nan')
        print(f'  {name:24s} {share:6.3f}      {ns:6.3f}                  {ratio:6.3f}')
