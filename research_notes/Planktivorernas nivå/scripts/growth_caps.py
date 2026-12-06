"""Which of the material law's four terms sets the planktivores' growth, by month (2026-12-06).

movement.income_growth pays G = min(ceiling B g (s - u) p x window gate, material kappa_m I p / ec, the store above
maintenance, the tick's surplus I - C) per cell. Wrapped here: per cell the four terms are recomputed for the
planktivores (c = 0, price = ec), the binding one is the argmin, and the growth paid in the cells where each term
binds is summed, with each term's own total. Set-up as fill_budget.py.

Usage: python3 growth_caps.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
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
    fg = env.fgs[FID]; di = env.dm_ids.index(FID)
    from lib.world import energy_balance
    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    KEYS = ('ceiling', 'material', 'above', 'surplus')
    acc = {'paid': 0.0, 'B': 0.0, 'n': 0, **{k: 0.0 for k in KEYS}, **{'pot_' + k: 0.0 for k in KEYS}}
    orig_ig = movement.income_growth
    def ig(env_, biomass, reserve, gains, cost, sb, sr, juvenile=None):
        nb, nr = orig_ig(env_, biomass, reserve, gains, cost, sb, sr, juvenile=juvenile)
        b, r, gn, c, ssb, ssr = (np.asarray(x[di], dtype=np.float64) for x in (biomass, reserve, gains, cost, sb, sr))
        me = float(fg.max_energy_reserve); ec = float(fg.params['energy_content']); u = float(fg.maintenance_level)
        fill = np.where(b > 0, r / np.maximum(b * me, 1e-30), 0.0)
        price = ec   # c = 0 for the planktivores (section 241)
        gate = float(env_.set_point_growth[interactions.light_index(env_)][di]) if getattr(env_, '_has_set_point', False) else 1.0
        terms = dict(ceiling=b * float(fg.growth_rate) * np.maximum(fill - u, 0.0) * price * gate,
                     material=float(env_.dm_material_share[di]) * np.maximum(gn, 0.0) * price / ec,
                     above=np.maximum(ssr - u * me * ssb, 0.0),
                     surplus=np.maximum(gn - c, 0.0))
        paid = np.asarray(sr[di], dtype=np.float64) - np.asarray(nr[di], dtype=np.float64)
        stack = np.stack([terms[k] for k in KEYS]); arg = np.argmin(stack, axis=0)
        live = b > 0
        for i, k in enumerate(KEYS):
            acc[k] += float(paid[live & (arg == i)].sum())       # growth paid where this term binds
            acc['pot_' + k] += float(terms[k][live].sum())       # the term's own total
        acc['paid'] += float(paid.sum()); acc['B'] += float(b.sum()); acc['n'] += 1
        return nb, nr
    movement.income_growth = ig
    days = []
    for t in range(years * 365 * tpd):
        env.step()
        if (t + 1) % tpd == 0:
            days.append(dict(day=len(days), gate=float(env.set_point_growth[interactions.light_index(env)][di]),
                             **{k: v for k, v in acc.items()}))
            for k in acc:
                acc[k] = 0.0 if k != 'n' else 0
    json.dump(dict(start_doy=float(fg.params['daylight']['start_tick']) / tpd + 1, days=days), open(out, 'w'))
    print('done', flush=True)
