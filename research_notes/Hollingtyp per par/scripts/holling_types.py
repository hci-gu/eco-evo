import sys, os
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
from lib.gpu.config import EnvironmentBuilder
from lib.environments.ecosystem_env import interactions
env = EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12), migration=True)()
m3 = env._type3_pred_mask[:, :, 0, 0]
eat = np.asarray(env.eat_static_mask).reshape(env.N_dm, env.N_all)
h = np.asarray(env.handling_time_mat).reshape(env.N_dm, env.N_all)
mats = interactions.build_interaction_matrices(env) if hasattr(interactions, 'build_interaction_matrices') else None
rt = mats.response_type if mats is not None else None
order = env.global_fg_order
for i, p in enumerate(env.dm_ids):
    n = int(eat[i].sum())
    for j, q in enumerate(order):
        if eat[i, j] > 0:
            src = ('forced' if rt is not None and rt[i, j] else ('specialist' if n == 1 else 'generalist default'))
            print(f"{p:20s} {q:26s} {'III' if m3[i, j] > 0 else 'II':3s} h {h[i, j]:7.1f}  {src}")
print('--- NDM grazers')
for e in getattr(env, 'ndm_grazers', []):
    print(e['grazer'], e['prey'], 'threshold', e.get('threshold', 0.0), 'edibility', e.get('edibility') is not None, 'h', e['h'])
