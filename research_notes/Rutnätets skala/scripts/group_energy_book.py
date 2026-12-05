"""A decision maker's energy book per 30 days in the probe world with FROZEN policies on a given grid (2026-12-05; user:
"1." = why the planktivores are leaner on 60x60). Wraps movement.apply_energy_costs: per tick the drawn action shares
(biomass-weighted), the gain (MJ, assimilated, after the reserve-room cap), the action cost (RM x Q10 x the action's
cost, unfished), tonnes eaten per prey, and the group's overlap ('seen' = group-weighted prey density / box mean) and
the box-mean density of each prey; the outside exchange books (import / export tonnes) and the fill at the month end.
Usage: python3 group_energy_book.py CKPT RUN_CONFIG LIBRARY H W YEARS GROUP OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import movement, interactions
from inference import load_policies_and_stats
ckpt, cfg_path, library, H, W, years, G, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7], sys.argv[8]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library); config['grid'] = [H, W]
seed = int(config['seed']); torch.set_num_threads(4)
acc = {}
def add(k, v): acc[k] = acc.get(k, 0.0) + float(v)
orig = movement.apply_energy_costs
def wrapped(env, actions):
    i = env.dm_ids.index(G); fg = env.fgs[G]
    B = np.asarray(fg.biomass, float); R = np.asarray(fg.energy_reserve, float); ME = float(fg.max_energy_reserve)
    rest = actions.rest[i].astype(float); eat = actions.eat[i].sum(axis=0).astype(float); move = actions.move[i].sum(axis=0).astype(float)
    gain = np.asarray(fg.temp_energy_gains, float)
    tm = interactions.metabolism_temperature(env); RM = float(env.dm_resting_metabolism[i]) * (float(tm[i]) if tm is not None else 1.0)
    tau = float(env.dm_tau[i]) if getattr(env, '_has_tau', False) else 1.0
    cr, ce, cm = float(env.dm_cost_rest[i]), float(env.dm_cost_eat[i]), float(env.dm_cost_move[i])
    cost = B * RM * (rest * cr + eat * ce + move * (tau * cm + (1 - tau) * ce))
    f = np.where(B > 0, R / np.maximum(B * ME, 1e-12), 0.0)
    add('Bt', B.sum()); add('rest', (B * rest).sum()); add('eat', (B * eat).sum()); add('move', (B * move).sum())
    add('gain', gain.sum()); add('cost', cost.sum()); add('fill_bw', (B * f).sum())
    row = env._tick_dm_intake[i]
    for j, q in enumerate(env.global_fg_order):
        if row[j] > 0: add('eaten:' + q, row[j])
    for q in ('zooplankton', 'krill', 'microzooplankton'):
        if q in env.fgs:
            P = np.asarray(env.fgs[q].biomass, float)
            add('seen:' + q, (B * P).sum() / max(P.mean(), 1e-12)); add('mean:' + q, P.mean() * B.sum())
    return orig(env, actions)
movement.apply_energy_costs = wrapped
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    acc.clear()
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    rec = {'grid': [H, W], 'group': G, 'months': []}
    def books():
        return {'import': float((getattr(env, 'gain_exchange', {}) or {}).get(G, 0.0)), 'export': float((getattr(env, 'loss_exchange', {}) or {}).get(G, 0.0)),
                'starvation': float(env.loss_starvation.get(G, 0.0)), 'natural': float(env.loss_natural.get(G, 0.0)), 'predation': float(env.loss_predation.get(G, 0.0))}
    b0 = books()
    for t in range(years * tpy):
        env.step()
        if (t + 1) % (30 * tpd) == 0:
            fg = env.fgs[G]; B = np.asarray(fg.biomass, float); b1 = books()
            rec['months'].append(dict(acc, tick=t + 1, B=float(B.sum()), fill=float(np.asarray(fg.energy_reserve, float).sum() / (B.sum() * fg.max_energy_reserve)),
                                      **{k: b1[k] - b0[k] for k in b1}))
            acc.clear(); b0 = b1
        if (t + 1) % tpy == 0:
            json.dump(rec, open(out, 'w')); print('year', (t + 1) // tpy, flush=True)
    json.dump(rec, open(out, 'w'))
