"""Is the planktivores' ration capped by their reserve room? (2026-12-05)

The long-run probe ration of fix127's planktivores is 5.1-5.3 t/t/yr at every checkpoint (u0-u130) while the
training worlds' eat share moved 0.43-0.81, and their static potential at the realised zooplankton is the field
Q/B 6.2. Frozen policies in the long-run probe world (as stage_budget.py): each tick predation._reserve_room_cap
is wrapped and, for the planktivores, the demand's energy before and after the cap is summed (the energy the
room cut), with the set point s_T of the tick, the group's fill and the share of its biomass in capped cells.
Per day in OUT.json; per month in the log.

Usage: python3 room_cap.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import predation, interactions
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
    acc = {'e_in': 0.0, 'e_out': 0.0, 'b_capped': 0.0, 'b': 0.0, 'n': 0, 'sT': 0.0}
    orig = predation._reserve_room_cap

    def wrapped(env_, demand, predator_biomass, reserve_offset):
        res = orig(env_, demand, predator_biomass, reserve_offset)
        g = predation.energy_gain_matrix(env_)[i][:, None, None]
        e_in = float((demand[i] * g).sum(dtype=np.float64))
        e_out = float((res[i] * g).sum(dtype=np.float64))
        cut = (demand[i] * g).sum(axis=0) > (res[i] * g).sum(axis=0) * (1 + 1e-6) + 1e-12
        b = np.asarray(predator_biomass[i], dtype=np.float64)
        acc['e_in'] += e_in; acc['e_out'] += e_out
        acc['b_capped'] += float(b[cut].sum()); acc['b'] += float(b.sum()); acc['n'] += 1
        if getattr(env_, '_has_set_point', False):
            acc['sT'] += float(env_.set_point_table[interactions.light_index(env_)][i])
        return res

    predation._reserve_room_cap = wrapped
    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    start_doy = env.fgs[FID].params['daylight']['start_tick'] / tpd + 1   # settle() has moved it past the warm-up
    rec = {'start_doy': start_doy, 'days': []}
    fg = env.fgs[FID]
    for t in range(years * 365 * tpd):
        env.step()
        if (t + 1) % tpd == 0:
            b = float(fg.biomass.astype(np.float64).sum())
            r = float(fg.energy_reserve.astype(np.float64).sum())
            n = max(acc['n'], 1)
            rec['days'].append(dict(day=(t + 1) // tpd, B=b, fill=r / (b * float(env.dm_max_energy_reserve[i])),
                                    e_in=acc['e_in'], e_out=acc['e_out'],
                                    capped_share=acc['b_capped'] / max(acc['b'], 1e-12), sT=acc['sT'] / n))
            for k in acc:
                acc[k] = 0 if k == 'n' else 0.0
        if (t + 1) % (365 * tpd) == 0:
            json.dump(rec, open(out, 'w'))
            print('year', (t + 1) // (365 * tpd), flush=True)
    d = rec['days']
    doy = (start_doy - 1 + np.arange(len(d))) % 365
    mon = np.minimum((doy / (365 / 12)).astype(int), 11)
    yr = np.arange(len(d)) // 365
    for y in range(years):
        print(f'year {y + 1}: month  cut share of demand energy  B share in capped cells  fill  s_T')
        for m in range(12):
            s = [x for x, mm, yy in zip(d, mon, yr) if mm == m and yy == y]
            ein = sum(x['e_in'] for x in s); eout = sum(x['e_out'] for x in s)
            print(f'  {m + 1:2d}  {1 - eout / max(ein, 1e-12):.3f}  {np.mean([x["capped_share"] for x in s]):.3f}'
                  f'  {np.mean([x["fill"] for x in s]):.3f}  {np.mean([x["sT"] for x in s]):.3f}')
        s = [x for x, yy in zip(d, yr) if yy == y]
        print(f'  year  {1 - sum(x["e_out"] for x in s) / max(sum(x["e_in"] for x in s), 1e-12):.3f}', flush=True)
