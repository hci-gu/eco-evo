"""Planktivores' placement per 30 days (mean of daily snapshots) in the probe world with FROZEN policies on a given grid
(2026-12-05): bed-depth shares (< 100 / 100-150 / 150-250 / >= 250 m), and for zooplankton and krill the effective
encounter where they stand, sum(B_pl x depth_mult x B_prey) / (sum B_pl x box mean B_prey) (depth_mult = the pair's
depth_access_table map, equal-cell mean 1), split into overlap (no mult) and the mult.
Usage: python3 plank_placement.py CKPT RUN_CONFIG LIBRARY H W YEARS OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch, yaml
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.world import habitat
from inference import load_policies_and_stats
ckpt, cfg_path, library, H, W, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library); config['grid'] = [H, W]
seed = int(config['seed']); torch.set_num_threads(4)
G = 'planktivorous_fish'
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    man = yaml.safe_load(open(config['project'], encoding='utf-8-sig'))
    depth = habitat.load_depth_map(man, config['project'], (H, W))
    cls = [((depth >= a) & (depth < b)) for a, b in [(0, 100), (100, 150), (150, 250), (250, 1e9)]]
    i = env.dm_ids.index(G)
    mult = {q: (env.pair_depth_mult[i, env.global_fg_order.index(q)].astype(float) if env._has_pair_depth else np.ones((H, W)))
            for q in ('zooplankton', 'krill')}
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    rec = {'grid': [H, W], 'class_cells': [int(c.sum()) for c in cls], 'mult_by_class': {q: [float(mult[q][c].mean()) for c in cls] for q in mult}, 'months': []}
    acc = None; n = 0
    for t in range(years * tpy):
        if t % tpd == 0:
            B = np.asarray(env.fgs[G].biomass, float); Bt = B.sum()
            row = {'share_%d' % k: B[c].sum() / Bt for k, c in enumerate(cls)}
            for q in mult:
                P = np.asarray(env.fgs[q].biomass, float); m = P.mean()
                row['overlap_' + q] = (B * P).sum() / Bt / m
                row['effective_' + q] = (B * mult[q] * P).sum() / Bt / m
                row['mult_' + q] = (B * mult[q]).sum() / Bt
            acc = row if acc is None else {k: acc[k] + row[k] for k in row}; n += 1
        env.step()
        if (t + 1) % (30 * tpd) == 0:
            rec['months'].append({k: float(v / n) for k, v in acc.items()}); acc = None; n = 0
    json.dump(rec, open(out, 'w')); print('done', flush=True)
