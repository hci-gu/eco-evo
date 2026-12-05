"""Porpoises' (and seals') energy book per 30 days in the probe world with FROZEN policies on a given grid (2026-12-05;
user: "Utred tumlarnas lagre fyllnad pa 60x60 forst"). Wraps movement.apply_energy_costs: per tick the drawn action
shares (biomass-weighted rest / eat / move), the gain (MJ, assimilated, after the reserve-room cap), the action
cost (MJ, RM x the action's cost; mammals have no Q10 or impact factor unfished), the tonnes eaten, and the gain
split by the cell's fill before the tick (< 0.5, 0.5-0.9, >= 0.9) and by whether the cell had any intake.
Usage: python3 porpoise_energy_book.py CKPT RUN_CONFIG LIBRARY H W YEARS OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import movement
from inference import load_policies_and_stats
ckpt, cfg_path, library, H, W, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library); config['grid'] = [H, W]
seed = int(config['seed']); torch.set_num_threads(4)
GROUPS = ('porpoises', 'seals')
KEYS = ('Bt', 'rest', 'eat', 'move', 'gain', 'cost', 'eaten', 'gain_lo', 'gain_mid', 'gain_hi', 'Bt_lo', 'Bt_mid', 'Bt_hi',
        'eat_noprey', 'Bt_room0')
acc = {g: dict.fromkeys(KEYS, 0.0) for g in GROUPS}
orig = movement.apply_energy_costs
def wrapped(env, actions):
    for g in GROUPS:
        i = env.dm_ids.index(g); fg = env.fgs[g]
        B = np.asarray(fg.biomass, float); R = np.asarray(fg.energy_reserve, float); ME = float(fg.max_energy_reserve)
        rest = actions.rest[i].astype(float); eat = actions.eat[i].sum(axis=0).astype(float); move = actions.move[i].sum(axis=0).astype(float)
        gain = np.asarray(fg.temp_energy_gains, float)
        RM = float(env.dm_resting_metabolism[i]); tau = float(env.dm_tau[i]) if getattr(env, '_has_tau', False) else 1.0
        cr, ce, cm = float(env.dm_cost_rest[i]), float(env.dm_cost_eat[i]), float(env.dm_cost_move[i])
        cost = B * RM * (rest * cr + eat * ce + move * (tau * cm + (1 - tau) * ce))
        f = np.where(B > 0, R / np.maximum(B * ME, 1e-12), 0.0)
        a = acc[g]; a['Bt'] += B.sum(); a['rest'] += (B * rest).sum(); a['eat'] += (B * eat).sum(); a['move'] += (B * move).sum()
        a['gain'] += gain.sum(); a['cost'] += cost.sum(); a['eaten'] += float(env._tick_dm_intake[i].sum())
        for tag, m in (('lo', f < 0.5), ('mid', (f >= 0.5) & (f < 0.9)), ('hi', f >= 0.9)):
            a['gain_' + tag] += gain[m].sum(); a['Bt_' + tag] += B[m].sum()
        a['eat_noprey'] += (B * (eat + move) * (gain <= 0)).sum()
        a['Bt_room0'] += B[f >= 0.995].sum()
    return orig(env, actions)
movement.apply_energy_costs = wrapped
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    for g in GROUPS: acc[g] = dict.fromkeys(KEYS, 0.0)
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    rec = {'grid': [H, W], 'months': []}
    for t in range(years * tpy):
        env.step()
        if (t + 1) % (30 * tpd) == 0:
            m = {'tick': t + 1}
            for g in GROUPS:
                fg = env.fgs[g]; B = np.asarray(fg.biomass, float)
                m[g] = dict(acc[g], B=float(B.sum()), fill=float(np.asarray(fg.energy_reserve, float).sum() / (B.sum() * fg.max_energy_reserve)),
                            starvation=float(env.loss_starvation.get(g, 0.0)))
                acc[g] = dict.fromkeys(KEYS, 0.0)
            rec['months'].append(m)
        if (t + 1) % tpy == 0:
            json.dump(rec, open(out, 'w')); print('year', (t + 1) // tpy, flush=True)
    json.dump(rec, open(out, 'w'))
