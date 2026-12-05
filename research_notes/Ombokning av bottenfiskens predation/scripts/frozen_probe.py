"""Section 353: the training tool's long-run probe (training_progress: 30x30, unfished, 60-day warm-up re-anchored,
3 years, seed of the run) with FROZEN policies from CKPT on LIBRARY; writes OUT/progress/{config.json, probe.jsonl,
probe_latest.json} so tools/probes/probe_diets.py OUT reads it. Usage:
  python3 frozen_probe.py CKPT RUN_CONFIG LIBRARY OUT"""
import json, os, sys, time
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from inference import load_policies_and_stats
ckpt, cfg_path, library, out = sys.argv[1:5]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library)
seed = int(config['seed']); torch.set_num_threads(4)
t0 = time.time()
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights()
    env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)
    result = tp.run_probe(env, int(config['ticks']), float(config['lower']), float(config['upper']))
trajectory = result.pop('trajectory', None)
os.makedirs(os.path.join(out, 'progress'), exist_ok=True)
json.dump(config, open(os.path.join(out, 'progress', 'config.json'), 'w'), indent=2)
rec = dict(evaluation=1, step=0, evaluation_seconds=time.time() - t0, **result)
open(os.path.join(out, 'progress', 'probe.jsonl'), 'w').write(json.dumps(rec, allow_nan=False) + '\n')
if trajectory is not None:
    json.dump(dict(step=0, evaluation=1, seed=seed, **trajectory), open(os.path.join(out, 'progress', 'probe_latest.json'), 'w'))
print('year_end_ratio', {g: [round(x, 3) for x in v] for g, v in result['year_end_ratio'].items()})
