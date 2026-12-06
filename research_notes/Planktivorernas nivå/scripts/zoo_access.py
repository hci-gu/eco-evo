"""The planktivores' zooplankton pair in the engine, per tick (2026-12-05): ration_parts.py found the spring
zooplankton (Mar-May, 1.1-1.9 x its start) almost uneaten (0.1-0.7 t/t/yr of the ration). Per month: the
zooplankton total, the pair's visible zooplankton (multi_prey_rate's Bp, after the hide floor), the pair's a
per tick with every multiplier on it (light, depth access), the planktivores' ingestion q10 factor, and the
planktivore-weighted visible zooplankton, and the visible share weighted by the pair's a per tick (dark_ratio
0.03: the share seen when the planktivores actually hunt, i.e. by day). Usage as ration_parts.py.

(Set-up copied from ration_parts.py:)
Where the planktivores' ration is lost: foraging time, placement or the prey field (2026-12-05).

Frozen policies in the long-run probe world (as stage_budget.py). Each tick the engine's own multi-prey response
for the planktivores (interactions.multi_prey_rate: per tonne of FORAGING predator, T = 1, every menu prey
attacked, the tick's visible prey, light, depth access and interference) is captured with the foraging time T
per cell (interactions.attack_choice on decisions.forage_shares: eat share plus the movers' 1 - tau). Per tick,
summed over the menu prey:
  R    = sum_c B(c) T(c) f(c) / B      the ration the policy takes (before the reserve-room cap and harvest caps)
  Ppos = sum_c B(c) f(c) / B           T = 1 where the fish stand
  Puni = mean_c f(c)                   T = 1 spread over equal cells (the static potential's spread)
R / Ppos is the foraging-time loss, Ppos / Puni the placement, Puni against budget_gate's static potential the
prey field. t/t/yr with the tick's ingestion q10 factor.

Usage: python3 ration_parts.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import interactions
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
    i = env.dm_ids.index(FID)
    menu = [j for j in range(env.N_all) if env.eat_static_mask[i, j]]
    names = [env.global_fg_order[j] for j in menu]
    state = {'T': None}
    acc = {'R': 0.0, 'Ppos': 0.0, 'Puni': 0.0, 'Tmean': 0.0, 'n': 0, 'Rj': np.zeros(len(menu)), 'Pj': np.zeros(len(menu))}
    o_choice, o_rate = interactions.attack_choice, interactions.multi_prey_rate

    def w_choice(eat):
        T, p = o_choice(eat)
        state['T'] = np.asarray(T[i, 0], dtype=np.float64)
        return T, p

    jz = env.global_fg_order.index('zooplankton')
    kz = menu.index(jz)
    zacc = {'Z': 0.0, 'Zvis': 0.0, 'Zvis_w': 0.0, 'a': 0.0, 'a_w': 0.0, 'q': 0.0, 'aZ': 0.0, 'aZvis': 0.0, 'n': 0}

    def w_rate(*a, **k):
        f = o_rate(*a, **k)
        if state['T'] is not None:
            att, bp = a[0], a[2]
            q = interactions.ingestion_temperature(env)
            q = 1.0 if q is None else float(q[i])
            B = np.asarray(env.fgs[FID].biomass, dtype=np.float64); Bt = B.sum()
            av = np.broadcast_to(np.asarray(att, dtype=np.float64)[i, jz], B.shape)
            zv = np.broadcast_to(np.asarray(bp, dtype=np.float64)[min(i, bp.shape[0] - 1), jz], B.shape)
            zacc['Z'] += float(np.asarray(env.fgs['zooplankton'].biomass, dtype=np.float64).mean())
            zacc['Zvis'] += float(zv.mean()); zacc['Zvis_w'] += float((zv * B).sum() / Bt)
            ztot = np.asarray(env.fgs['zooplankton'].biomass, dtype=np.float64)
            zacc['aZ'] += float((av * ztot).mean()); zacc['aZvis'] += float((av * zv).mean())   # a-weighted: when it hunts
            zacc['a'] += float(av.mean()); zacc['a_w'] += float((av * B).sum() / Bt); zacc['q'] += q; zacc['n'] += 1
            state['T'] = None
        return f

    interactions.attack_choice, interactions.multi_prey_rate = w_choice, w_rate
    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    start_doy = env.fgs[FID].params['daylight']['start_tick'] / tpd + 1   # settle() has moved it past the warm-up
    rec = {'start_doy': start_doy, 'menu': names, 'days': []}
    for t in range(years * 365 * tpd):
        env.step()
        if (t + 1) % tpd == 0:
            n = max(acc['n'], 1)
            n = max(zacc['n'], 1)
            rec['days'].append({k: zacc[k] / n for k in zacc if k != 'n'})
            for k in zacc:
                zacc[k] = 0 if k == 'n' else 0.0
        if (t + 1) % (365 * tpd) == 0:
            json.dump(rec, open(out, 'w'))
            print('year', (t + 1) // (365 * tpd), flush=True)
    d = rec['days']
    doy = (start_doy - 1 + np.arange(len(d))) % 365
    mon = np.minimum((doy / (365 / 12)).astype(int), 11)
    print('month  Z t/cell  visible  vis/Z  vis at plankt  a/tick (cells)  a at plankt  q10  vis/Z weighted by a (daylight)')
    for m in range(12):
        s = [x for x, mm in zip(d, mon) if mm == m]
        g = {k: np.mean([x[k] for x in s]) for k in s[0]}
        print(f"  {m + 1:2d}  {g['Z']:7.2f}  {g['Zvis']:7.2f}  {g['Zvis'] / g['Z']:.3f}  {g['Zvis_w']:7.2f}"
              f"  {g['a']:.3e}  {g['a_w']:.3e}  {g['q']:.2f}  {g['aZvis'] / g['aZ']:.3f}", flush=True)
