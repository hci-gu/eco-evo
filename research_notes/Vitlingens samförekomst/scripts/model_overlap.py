"""Model co-occurrence of whiting with the benthivores, split as field_overlap.py splits the GOV hauls
(2026-12-05). Frozen policies in the training tool's long-run probe world (whiting_ration_probe.py's set-up),
every 15 days: per bed class (< 100 / 100-150 / 150-250 / >= 250 m) the mean benthivore biomass x, whiting y
and x*y per cell; L, L_btw, L_in as in field_overlap.py (cells are equal areas). y is all whiting and the
pair's window (stage_access: f_J J + f_A A); "eff" carries the pair's depth_access map m(c) (the encounter
is a m(c) x y), the quantity the copy P calibration (349) set at the field class shares with L_in = 1.

Usage: python3 model_overlap.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
"""
import json
import os
import sys

ROOT = '/home/simon/eco-evo'
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np
import torch
import yaml

from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.world import habitat
from inference import load_policies_and_stats

ckpt, cfg_path, library, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
config = json.load(open(cfg_path))
config['library'] = os.path.abspath(library)
seed = int(config['seed'])
torch.set_num_threads(4)
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights()
    env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    man = yaml.safe_load(open(config['project'], encoding='utf-8-sig'))
    H, W = config['grid']
    depth = habitat.load_depth_map(man, config['project'], (H, W))
    cls = np.digitize(depth, [100.0, 150.0, 250.0])
    pair = env.fgs['benthivorous_fish'].params['interaction']['benthivorous_fish_preys_on_whiting']
    f_j, f_a = (float(v) for v in pair['stage_access'])
    m = np.asarray(pair.get('_depth_access_map', np.ones((H, W))), dtype=float)

    def arr(fid, name='biomass'):
        return np.asarray(getattr(env.fgs[fid], name), dtype=float)

    def split(x, y, weight):
        mx = [float(x[cls == k].mean()) for k in range(4)]
        my = [float(y[cls == k].mean()) for k in range(4)]
        mxy = [float((weight * x * y)[cls == k].mean()) for k in range(4)]
        mw = [float(weight[cls == k].mean()) for k in range(4)]
        a = [float((cls == k).mean()) for k in range(4)]
        X, Y = sum(ai * v for ai, v in zip(a, mx)), sum(ai * v for ai, v in zip(a, my))
        L = sum(ai * v for ai, v in zip(a, mxy)) / (X * Y)
        Lb = sum(ai * w * u * v for ai, w, u, v in zip(a, mw, mx, my)) / (X * Y)
        Lk = [mxy[k] / (mw[k] * mx[k] * my[k]) if mx[k] > 0 and my[k] > 0 else None for k in range(4)]
        return dict(L=L, Lb=Lb, Lin=L / Lb, Lk=Lk,
                    sx=[ai * v / X for ai, v in zip(a, mx)], sy=[ai * v / Y for ai, v in zip(a, my)])

    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    rec = {'stage_access': [f_j, f_a], 'snapshots': []}
    one = np.ones((H, W))
    for t in range(years * 365 * tpd):
        if t % (15 * tpd) == 0:
            x = arr('benthivorous_fish')
            yb = arr('whiting')
            yj = arr('whiting', 'juvenile')
            yw = f_j * yj + f_a * (yb - yj)
            rec['snapshots'].append(dict(day=t // tpd, B_benth=float(x.sum()), B_whiting=float(yb.sum()),
                                         all=split(x, yb, one), window=split(x, yw, one),
                                         window_eff=split(x, yw, m)))
        env.step()
        if (t + 1) % (365 * tpd) == 0:
            json.dump(rec, open(out, 'w'))
            print('year', (t + 1) // (365 * tpd), flush=True)
