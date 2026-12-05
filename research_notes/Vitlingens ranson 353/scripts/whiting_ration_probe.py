"""Whiting's ration shortfall (2026-12-05; user: "Utred ransonen"). The training tool's long-run probe world
(frozen_probe.py's set-up: 30x30, unfished, warm-up re-anchored, fix123's seed) with FROZEN policies; every 30 days
it records whiting's reserve fill, its bed-depth spread, the density of each of its prey and of the benthivores
where the whiting stand (whiting-weighted mean) against the box mean, the same for the benthivores, and per year
the intake per predator-prey pair. Usage: python3 whiting_ration_probe.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch, yaml
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.world import habitat
from inference import load_policies_and_stats
ckpt, cfg_path, library, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library)
seed = int(config['seed']); torch.set_num_threads(4)
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights(); env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    man = yaml.safe_load(open(config['project'], encoding='utf-8-sig'))
    H, W = config['grid']; depth = habitat.load_depth_map(man, config['project'], (H, W))
    CLASSES = [(0, 100), (100, 150), (150, 250), (250, 1e9)]
    cls = [((depth >= a) & (depth < b)) for a, b in CLASSES]
    PREY = ['mobile_epifauna', 'krill', 'planktivorous_fish', 'zooplankton', 'benthivorous_fish', 'whiting', 'predatory_fish']
    def B(g): return np.asarray(env.fgs[g].biomass, dtype=float)
    def snap():
        out = {}
        for who in ('whiting', 'benthivorous_fish'):
            w = B(who); tot = w.sum(); fg = env.fgs[who]
            rec = {'B': float(tot), 'fill': float(np.asarray(fg.energy_reserve).sum() / (tot * fg.max_energy_reserve)) if tot else None,
                   'depth_share': [float(w[c].sum() / tot) for c in cls] if tot else None,
                   'seen': {p: float((w * B(p)).sum() / tot / max(B(p).mean(), 1e-12)) for p in PREY if p in env.fgs} if tot else None}
            out[who] = rec
        out['prey_mean_by_class'] = {p: [float(B(p)[c].mean()) for c in cls] for p in ('mobile_epifauna', 'krill')}
        return out
    tpd = int(round(24 / int(config.get('tick_hours', 6)))); tpy = 365 * tpd
    rec = {'classes': CLASSES, 'class_cells': [int(c.sum()) for c in cls], 'months': [], 'years': []}
    i0 = {p: dict(r) for p, r in env.intake_by_pred_prey.items()}
    for t in range(years * tpy):
        if t % (30 * tpd) == 0:
            rec['months'].append(dict(tick=t, **snap()))
        env.step()
        if (t + 1) % tpy == 0:
            i1 = {p: dict(r) for p, r in env.intake_by_pred_prey.items()}
            rec['years'].append({p: {q: float(v) - float(i0.get(p, {}).get(q, 0.0)) for q, v in i1[p].items()} for p in ('whiting', 'benthivorous_fish')})
            i0 = i1
            json.dump(rec, open(out, 'w'))
            print('year', (t + 1) // tpy, flush=True)
