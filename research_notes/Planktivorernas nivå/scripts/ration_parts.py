"""Where the planktivores' ration is lost: foraging time, placement or the prey field (2026-12-05).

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

    def w_rate(*a, **k):
        f = o_rate(*a, **k)
        if state['T'] is not None:
            q = interactions.ingestion_temperature(env)
            q = 1.0 if q is None else float(q[i])
            fi = np.asarray(f[i], dtype=np.float64)[menu] * q * 1460.0          # (P, H, W) t/t/yr
            B = np.asarray(env.fgs[FID].biomass, dtype=np.float64)
            Bt = B.sum()
            T = state['T']
            rj = (fi * (B * T)[None]).sum(axis=(1, 2)) / Bt
            pj = (fi * B[None]).sum(axis=(1, 2)) / Bt
            acc['R'] += rj.sum(); acc['Ppos'] += pj.sum(); acc['Puni'] += float(fi.sum(axis=0).mean())
            acc['Tmean'] += float((B * T).sum() / Bt); acc['Rj'] += rj; acc['Pj'] += pj; acc['n'] += 1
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
            rec['days'].append(dict(day=(t + 1) // tpd, R=acc['R'] / n, Ppos=acc['Ppos'] / n, Puni=acc['Puni'] / n,
                                    T=acc['Tmean'] / n, Rj=list(acc['Rj'] / n), Pj=list(acc['Pj'] / n), n=acc['n']))
            acc.update(R=0.0, Ppos=0.0, Puni=0.0, Tmean=0.0, n=0, Rj=np.zeros(len(menu)), Pj=np.zeros(len(menu)))
        if (t + 1) % (365 * tpd) == 0:
            json.dump(rec, open(out, 'w'))
            print('year', (t + 1) // (365 * tpd), flush=True)
    d = rec['days']
    doy = (start_doy - 1 + np.arange(len(d))) % 365
    mon = np.minimum((doy / (365 / 12)).astype(int), 11)
    yr = np.arange(len(d)) // 365
    for y in range(years):
        print(f'year {y + 1}: month  R  Ppos  Puni  (t/t/yr)  T  R/Ppos  Ppos/Puni   menu {names}')
        rows = []
        for m in list(range(12)) + [None]:
            s = [x for x, mm, yy in zip(d, mon, yr) if yy == y and (m is None or mm == m)]
            R, Pp, Pu, T = (np.mean([x[k] for x in s]) for k in ('R', 'Ppos', 'Puni', 'T'))
            Rj = np.mean([x['Rj'] for x in s], axis=0)
            print(f'  {"year" if m is None else m + 1:>4}  {R:5.2f} {Pp:5.2f} {Pu:5.2f}  {T:.3f}  {R / Pp:.3f}  {Pp / Pu:.3f}'
                  f'   R by prey {" ".join(f"{v:.2f}" for v in Rj)}', flush=True)
