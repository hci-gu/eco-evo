"""Run whiting_ration_probe.py with the equilibrium start of mobile_epifauna taking its M2 spread by the
predators' field placement (bed_production.py's map, way A) instead of evenly. Usage: as whiting_ration_probe."""
import os, runpy, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from lib.world import habitat
from lib.world.impact_maps import load_impact_map_npz
from lib.world.growth_budget import active_predation
from lib.diagnostics import field_diet
from lib.environments.ecosystem_env import open_pool
_build, _m2 = habitat.build, habitat.predation_m2
_ctx = {}

def build(project, project_path, library, grid_size, active_ids, *a, **k):
    _ctx.update(depth=habitat.load_depth_map(project, project_path, grid_size), grid=tuple(grid_size), lib=library)
    return _build(project, project_path, library, grid_size, active_ids, *a, **k)

def predation_m2(fg_id, library, active_ids):
    m2 = _m2(fg_id, library, active_ids)
    if fg_id != 'mobile_epifauna' or 'depth' not in _ctx:
        return m2
    depth, G = _ctx['depth'], _ctx['grid']; S = library['species_definitions']
    F = habitat.annual_impact_loss(fg_id, library, {'bottom_trawling': load_impact_map_npz(
        'maps/fishing_bottom_otter_trawls.npz', 'bottom_trawling', G[0], G[1])}, G)
    g = S[fg_id]['growth_rate'] * 1460
    tgt = habitat.capacity_map(habitat.parse_capacity_table(S[fg_id]), depth)
    tgt = tgt * np.clip(1 - (F + m2) / g, 0, 1)   # not the fit target (K changed), only the weighting
    out = np.zeros(G)
    for p, v in active_predation(fg_id, S, library['interaction_definitions'], active_predators=active_ids).items():
        if p == 'whiting':
            s = field_diet.field_cell_weights(depth, field_diet.FIELD_BED_SHARES['whiting'][0]) * depth.size
        elif p == 'benthivorous_fish':
            ad = field_diet.field_cell_weights(depth, field_diet.FIELD_STAGE_BED_SHARES[p][0]) * depth.size
            juv = open_pool.depth_weight_map(open_pool._parse_rows(S[p]['juvenile_stage']['recruit_depth_table'], 'weight', 'x'), depth, G)
            jb = float(np.mean(S[p]['juvenile_stage']['start_share'])); s = jb * juv / juv.mean() + (1 - jb) * ad
        else:
            s = np.ones(G)
        out += v * s * tgt.sum() / (s * tgt).sum()
    print('field M2 map for mobile_epifauna: mean %.3f, min %.3f, max %.3f' % (out.mean(), out.min(), out.max()), flush=True)
    return out

habitat.build, habitat.predation_m2 = build, predation_m2
sys.argv = [os.path.join(os.path.dirname(__file__), 'whiting_ration_probe.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
