"""Mammals' monthly budget in the training tool's long-run probe world with FROZEN policies on a given grid
(2026-12-05; user: seed 12 on 60x60 keeps porpoises at 48 t where the 30x30 probe grows them to 2.1x).
Every 30 days: biomass, reserve fill (sum R / (B ME)), the biomass share in cells at fill < 0.2 and < u + 0.05,
Lloyd crowding, and the cumulative books (starvation, natural M1, predation) and intake per prey.
Usage: python3 mammal_budget_probe.py CKPT RUN_CONFIG LIBRARY H W YEARS OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from inference import load_policies_and_stats
ckpt, cfg_path, library, H, W, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library); config['grid'] = [H, W]
seed = int(config['seed']); torch.set_num_threads(4)
GROUPS = ('porpoises', 'seals')
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    def snap(t):
        rec = {'tick': t}
        for g in GROUPS:
            fg = env.fgs[g]; B = np.asarray(fg.biomass, float); R = np.asarray(fg.energy_reserve, float)
            tot = B.sum(); ME = float(fg.max_energy_reserve); u = float(getattr(fg, 'maintenance_level', 0.0) or 0.0)
            f = np.where(B > 0, R / np.maximum(B * ME, 1e-12), 0.0)
            rec[g] = {'B': float(tot), 'fill': float(R.sum() / (tot * ME)) if tot else None,
                      'share_fill_lt_0.2': float(B[f < 0.2].sum() / tot) if tot else None,
                      'share_fill_lt_u+0.05': float(B[f < u + 0.05].sum() / tot) if tot else None,
                      'share_fill_gt_0.95': float(B[f > 0.95].sum() / tot) if tot else None,
                      'lloyd': float((B * B).sum() / tot / B.mean() - 1.0 / B.mean() * 0 ) / 1.0 if tot else None,
                      'starvation': float(env.loss_starvation.get(g, 0.0)), 'natural': float(env.loss_natural.get(g, 0.0)),
                      'predation': float(env.loss_predation.get(g, 0.0)),
                      'intake': {q: float(v) for q, v in env.intake_by_pred_prey.get(g, {}).items()}}
        return rec
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    rec = {'grid': [H, W], 'months': []}
    for t in range(years * tpy):
        if t % (30 * tpd) == 0:
            rec['months'].append(snap(t))
        env.step()
        if (t + 1) % tpy == 0:
            json.dump(rec, open(out, 'w')); print('year', (t + 1) // tpy, flush=True)
    rec['months'].append(snap(years * tpy)); json.dump(rec, open(out, 'w'))
