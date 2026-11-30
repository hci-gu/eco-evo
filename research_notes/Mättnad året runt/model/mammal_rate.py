"""Model side of the tag comparison (research_notes/"Mättnad året runt" tags_vs_model.md).

Frozen checkpoint on the CPU engine after the run's warm-up (tensor engine), DAYS days.
Per group (--groups, default the mammals) and quarter of the day (tick of day; 0 = 00-06 h solar time), biomass-weighted over cells:
  eat      - the policy's eat share (the model's foraging time T);
  pot_f    - potential assimilated energy per tonne per FORAGING tick, before the
             reserve-room cap (demand energy / (B T)), MJ/t/tick;
  ceil     - the same at a saturated response (1/h on the tick's diet), MJ/t/tick; library h only,
             so NOT valid for a group with ingestion_q10 or a prey energy season (the fish):
             read only the mammals' column;
  room     - share of the potential the reserve-room cap removes;
  cost     - the tonne's cost per tick at its action mix (RM x feeding etc., + ashore), MJ/t/tick;
  fill     - R / (B ME).
Run from the repo root:
  python3 "research_notes/Mättnad året runt/model/mammal_rate.py" CKPT [--days 20] [--library LIB]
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
ap.add_argument('--skip-days', type=int, default=0, help='extra days on the tensor engine first')
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--library', default=None)
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--groups', default='porpoises,seals', help='DMs to book (any decision makers)')
args = ap.parse_args()

import inference  # noqa: E402
from lib.environments.ecosystem_env import decisions, movement, predation  # noqa: E402
from lib.runners.warmup import settle, warmup_ticks  # noqa: E402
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

MAM = [m for m in args.groups.split(',') if m in env.dm_ids]
DI = {m: env.dm_ids.index(m) for m in MAM}
acc = {m: {q: dict(B=0.0, BT=0.0, pot=0.0, cap=0.0, ceil=0.0, cost=0.0, fill=0.0, n=0)
           for q in range(per_day)} for m in MAM}
state = {}

_orig_diag = decisions.update_action_diagnostics


def diag(env_, probs):
    state['probs'] = probs
    return _orig_diag(env_, probs)


decisions.update_action_diagnostics = diag
_orig_cap = predation._reserve_room_cap


def cap(env_, demand, predator_biomass, reserve_offset):
    out = _orig_cap(env_, demand, predator_biomass, reserve_offset)
    E = predation.energy_gain_matrix(env_)[:, :, None, None]
    pot = (demand * E).sum(axis=1)
    got = (out * E).sum(axis=1)
    if reserve_offset is not None:
        A = env_.assimilation_mat[:, :, None, None]
        pot = pot + (demand * A * reserve_offset[None]).sum(axis=1)
        got = got + (out * A * reserve_offset[None]).sum(axis=1)
    state['pot'], state['got'] = pot, got
    # Ceiling on the tick's diet, in tonnes: sum_j share_j / h_j (the saturated
    # response); in energy at the tick's realised energy per tonne eaten.
    h = env_.handling_time_mat[:, :, None, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_h = np.where(h > 0, 1.0 / h, 0.0)
        mass = demand.sum(axis=1)
        share = demand / np.maximum(mass[:, None], 1e-30)
    state['ceil_mass'] = (share * inv_h).sum(axis=1)
    state['pot_mass'] = mass
    return out


predation._reserve_room_cap = cap
q0 = None
for t in range(args.days * per_day):
    obs = env.get_observation()
    actions = env.policy_controller.forward(obs)
    q = (int(getattr(env, 'light_start', 0)) + int(env.tick_count)) % per_day
    env.step(actions)
    probs = state.get('probs')
    for m in MAM:
        i = DI[m]
        fg = env.fgs[m]
        B = np.asarray(fg.biomass, dtype=np.float64)
        if B.sum() <= 0 or probs is None or 'pot' not in state:
            continue
        T = probs[i, decisions.EAT_START:decisions.EAT_START + env.N_all].sum(axis=0)
        a = acc[m][q]
        a['B'] += B.sum()
        a['BT'] += float((B * T).sum())
        a['pot'] += float(state['pot'][i].sum())
        a['cap'] += float(state['got'][i].sum())
        e_t = state['pot'][i] / np.maximum(state['pot_mass'][i], 1e-30)
        a['ceil'] += float((state['ceil_mass'][i] * e_t * B * T).sum())
        a['fill'] += float(fg.energy_reserve.sum() / (B.sum() * fg.max_energy_reserve))
        a['n'] += 1
    if (t + 1) % per_day == 0:
        print(f'  day {(t + 1) // per_day} done', flush=True)

RM = {m: float(env.dm_resting_metabolism[DI[m]]) for m in MAM}
print(f'\nmammal_rate: {args.checkpoints} {H}x{W} seed {args.seed} days {args.days} after warm-up {warm:g} d'
      f' + {args.skip_days} d; library {args.library}; light_start {getattr(env, "light_start", 0)}')
for m in MAM:
    i = DI[m]
    fc = float(env.dm_cost_eat[i]) if hasattr(env, 'dm_cost_eat') else float('nan')
    ash = float(env.dm_ashore[i]) if getattr(env, '_has_ashore', False) else 0.0
    print(f'\n== {m}: RM {RM[m]:.1f} MJ/t/tick (temperature-scaled base), feeding x{fc:.2f}, ashore +{ash:.2f} x RM')
    print(' q(tick of day)   eat T   pot/foraging tick   ceiling   pot/ceil   room cut   pot x T / eat cost   fill')
    tot = dict(B=0.0, BT=0.0, pot=0.0, cap=0.0, ceil=0.0)
    for q in range(per_day):
        a = acc[m][q]
        if a['n'] == 0:
            continue
        T = a['BT'] / a['B']
        potf = a['pot'] / a['BT']
        ceil = a['ceil'] / a['BT']
        cut = 1 - a['cap'] / a['pot'] if a['pot'] > 0 else 0.0
        eatcost = RM[m] * (fc + ash)
        print(f'  {q}              {T:5.3f}   {potf:8.1f}            {ceil:7.1f}   {potf / ceil:6.3f}    {cut:6.3f}'
              f'     {potf * T / eatcost:6.2f}               {a["fill"] / a["n"]:.3f}')
        for k in tot:
            tot[k] += a[k]
    T = tot['BT'] / tot['B']
    potf = tot['pot'] / tot['BT']
    print(f'  all            {T:5.3f}   {potf:8.1f}            {tot["ceil"] / tot["BT"]:7.1f}   '
          f'{potf / (tot["ceil"] / tot["BT"]):6.3f}    {1 - tot["cap"] / tot["pot"]:6.3f}'
          f'     {potf * T / (RM[m] * (fc + ash)):6.2f}')
