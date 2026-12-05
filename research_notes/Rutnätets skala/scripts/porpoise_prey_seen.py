"""What the porpoises meet, per 30 days, in the probe world with FROZEN policies on a given grid (2026-12-05): the
porpoise-weighted density of each prey relative to its box mean ('seen'), and the reserve fill of the planktivores
and benthivores box-wide and where the porpoises stand. Usage: python3 porpoise_prey_seen.py CKPT RUN_CONFIG LIBRARY H W YEARS OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from inference import load_policies_and_stats
ckpt, cfg_path, library, H, W, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library); config['grid'] = [H, W]
seed = int(config['seed']); torch.set_num_threads(4)
PREY = ('planktivorous_fish', 'benthivorous_fish', 'whiting')
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    acc = None; n = 0; rec = {'grid': [H, W], 'months': []}
    for t in range(years * tpy):
        P = np.asarray(env.fgs['porpoises'].biomass, float); Pt = P.sum()
        row = {}
        for q in PREY:
            fg = env.fgs[q]; B = np.asarray(fg.biomass, float); R = np.asarray(fg.energy_reserve, float); ME = float(fg.max_energy_reserve)
            row[q + '_seen'] = (P * B).sum() / Pt / B.mean()
            row[q + '_fill_box'] = R.sum() / (B.sum() * ME)
            row[q + '_fill_porp'] = (P * R).sum() / max((P * B).sum() * ME, 1e-12)
            row[q + '_share_cells_with_porp_gt0.1mean'] = float(((B > 0.1 * B.mean()) * P).sum() / Pt)
        acc = row if acc is None else {k: acc[k] + row[k] for k in row}; n += 1
        env.step()
        if (t + 1) % (30 * tpd) == 0:
            rec['months'].append({'tick': t + 1, 'day_of_year': float(getattr(env, 'day_of_year', lambda: -1)() if callable(getattr(env, 'day_of_year', None)) else -1), **{k: float(v / n) for k, v in acc.items()}})
            acc = None; n = 0
        if (t + 1) % tpy == 0:
            json.dump(rec, open(out, 'w')); print('year', (t + 1) // tpy, flush=True)
    json.dump(rec, open(out, 'w'))
