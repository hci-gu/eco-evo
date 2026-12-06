"""The planktivores' reserve fill: which term of the tick moves it, month by month (2026-12-06).

Frozen policies in the training tool's long-run probe world (as stage_budget.py). Every tick each phase is wrapped
and the group's totals R (reserve, MJ) and B (t) are read before and after it. A phase's effect on the fill
s = R / (B ME) is s_after - s_before (sequential, so the effects add up to the fill's change). The energy-cost
step is split inside: the assimilated intake landed this tick (temp_energy_gains, after the reserve-room cap and
SDA), the gametes shed, the growth paid (movement.income_growth: energy out of the reserve and new tonnes in),
and the action costs as the rest (including any cost a starving cell could not pay). Flows per tonne per year
(MJ/t/yr) are kept too. The 'movement' row is the step's net (the energy step returns a settlement that
apply_movement writes), so it repeats the intake / gametes / costs / growth split and is not added to it. Also the biomass-weighted fill quantiles across cells and the set point s_T.

Usage: python3 fill_budget.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import (environment as envmod, predation, movement, population_change,
                                            open_pool, stages, interactions)
from inference import load_policies_and_stats

ckpt, cfg_path, library, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library)
seed = int(config['seed']); torch.set_num_threads(4)
FID = 'planktivorous_fish'
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights()
    env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    fg = env.fgs[FID]; ME = float(fg.max_energy_reserve); di = env.dm_ids.index(FID)

    def rb():
        return float(fg.energy_reserve.astype(np.float64).sum()), float(fg.biomass.astype(np.float64).sum())

    acc = {}   # key -> [d fill, energy MJ, tonnes]
    def add(key, ds, e=0.0, t=0.0):
        a = acc.setdefault(key, [0.0, 0.0, 0.0]); a[0] += ds; a[1] += e; a[2] += t

    def fill(r, b):
        return r / (b * ME) if b > 0 else 0.0

    def wrap(mod, name, key):
        orig = getattr(mod, name)
        def f(*a, **k):
            r0, b0 = rb(); res = orig(*a, **k); r1, b1 = rb()
            add(key, fill(r1, b1) - fill(r0, b0), r1 - r0, b1 - b0); return res
        setattr(mod, name, f)
    wrap(envmod.impact_module, 'apply_impact_mortality', 'impacts')
    wrap(predation, 'apply_predation', 'predation (eaten)')
    wrap(movement, 'apply_movement', 'movement')
    wrap(envmod.current_module, 'apply_currents', 'currents')
    wrap(open_pool, 'migrate', 'migration')
    wrap(stages, 'exchange', 'stage exchange')
    wrap(population_change, 'apply_extinction_threshold', 'extinction')
    orig_pop = population_change.apply_population_change
    def pop(*a, **k):
        r0, b0 = rb()
        snap = {k2: v[:] for k2, v in acc.items()}
        res = orig_pop(*a, **k)
        r1, b1 = rb()
        inner = [sum(acc.get(k2, [0, 0, 0])[i] - snap.get(k2, [0, 0, 0])[i] for k2 in ('migration', 'stage exchange'))
                 for i in range(3)]
        add('population (M1, starvation)', fill(r1, b1) - fill(r0, b0) - inner[0], r1 - r0 - inner[1], b1 - b0 - inner[2])
        return res
    population_change.apply_population_change = pop

    grow = {}
    orig_ig = movement.income_growth
    def ig(env_, biomass, reserve, gains, cost, sb, sr, juvenile=None):
        nb, nr = orig_ig(env_, biomass, reserve, gains, cost, sb, sr, juvenile=juvenile)
        grow['paid'] = float((sr[di].astype(np.float64) - nr[di]).sum())
        grow['tonnes'] = float((nb[di].astype(np.float64) - sb[di]).sum())
        grow['nominal_cost'] = float(cost[di].astype(np.float64).sum())
        return nb, nr
    movement.income_growth = ig
    orig_ec = movement.apply_energy_costs
    def ec(env_, actions):
        r0, b0 = rb()
        gains = float(fg.temp_energy_gains.astype(np.float64).sum())
        shed0 = float(env_.__dict__.get('gamete_energy_shed', {}).get(FID, 0.0))
        grow.clear()
        st = orig_ec(env_, actions)
        shed = float(env_.__dict__.get('gamete_energy_shed', {}).get(FID, 0.0)) - shed0
        r1 = float(st.stationary_reserve[di].astype(np.float64).sum() + st.moving_reserve[di].astype(np.float64).sum())
        b1 = float(st.stationary_biomass[di].astype(np.float64).sum() + st.moving_biomass[di].astype(np.float64).sum())
        paid, tonnes = grow.get('paid', 0.0), grow.get('tonnes', 0.0)
        cost = gains - shed - paid - (r1 - r0)
        # Sequential split of the step's fill change: intake, gametes, costs, then growth (energy out, tonnes in).
        r, b = r0, b0
        for key, de, dt in (('intake', gains, 0.0), ('gametes', -shed, 0.0), ('costs', -cost, 0.0),
                            ('growth', -paid, tonnes)):
            s0 = fill(r, b); r += de; b += dt; add(key, fill(r, b) - s0, de, dt)
        add('step rest (tonnes)', fill(r1, b1) - fill(r, b), r1 - r, b1 - b)
        acc.setdefault('_nominal_cost', [0.0, 0.0, 0.0])[1] += grow.get('nominal_cost', 0.0)
        return st
    movement.apply_energy_costs = ec

    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    days = []
    for t in range(years * 365 * tpd):
        env.step()
        if (t + 1) % tpd == 0:
            r, b = rb()
            c = fg.biomass.astype(np.float64).ravel(); s = (fg.energy_reserve.astype(np.float64).ravel()
                                                            / np.maximum(c * ME, 1e-12))
            o = np.argsort(s); cw = np.cumsum(c[o]) / max(c.sum(), 1e-12)
            q = [float(s[o][min(np.searchsorted(cw, p), len(o) - 1)]) for p in (0.1, 0.5, 0.9)]
            sp = getattr(env, 'set_point_table', None)
            sT = float(sp[interactions.light_index(env)][di]) if sp is not None else float('nan')
            prey = {g: float(env.fgs[g].biomass.astype(np.float64).sum()) for g in ('zooplankton', 'krill')}
            days.append(dict(day=len(days), R=r, B=b, fill=fill(r, b), q=q, sT=sT, prey=prey,
                             terms={k: v[:] for k, v in acc.items()}))
            acc.clear()
        if (t + 1) % (365 * tpd) == 0:
            json.dump(dict(ME=ME, start_doy=float(fg.params['daylight']['start_tick']) / tpd + 1, days=days),
                      open(out, 'w'))
            print('year', (t + 1) // (365 * tpd), flush=True)
