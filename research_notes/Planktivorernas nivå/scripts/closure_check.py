"""Option B of section 361 (user: "Ja, testa B", 2026-12-06): does each fish group's field ration cover what the
engine needs to pay its field growth at T = 1?

Per tonne per year, the copy P world (T = 1: every tick an eat tick, unfished, cost factor 1):
  cost      RM x the year-mean temperature multiplier (env.metabolism_temp_table) x feeding_cost x 1460
  growth    P x tonne price at the reference fill s_ref: ec + c (ec + s_ref ME) (energy_balance.tonne_price)
  reserve   P x s_ref x ME: the reserve the new tonnes need to stay at the fill (a new tonne arrives empty)
  gametes   sum over the spawning entries of share x gamete_energy
  need      = cost + growth + reserve + gametes (assimilated MJ/t/yr)
against the field ration's assimilated energy: field Q/B x the booked diet's net energy gain per tonne eaten
(env.energy_gain_mat: prey energy at the reference fill x (assimilation - SDA), weighted by the booked flows
M2_j x start density_j). Mackerel per tonne present (target 4.99, section 346). B's target = max(field, need):
Q/B_B = need / gain per tonne.

Usage: python3 closure_check.py RUN_CONFIG LIBRARY OUT.json
"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, yaml, torch
from lib.runners import training_progress as tp
from lib.world import energy_balance
from lib.diagnostics.field_diet import FIELD_QB

cfg_path, library, out = sys.argv[1], sys.argv[2], sys.argv[3]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library)
seed = int(config['seed']); torch.set_num_threads(4)
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
L = yaml.safe_load(open(library)); IT = L['interaction_definitions']
man = yaml.safe_load(open(config['project'], encoding='utf-8-sig'))
DENS = {}
for v in man.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                DENS[e['group_id']] = float(e['inference_initial_biomass']) / 3600.0
QB = {g: FIELD_QB[g][0] for g in ('benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish')}
QB['mackerel'] = 4.99
tpy = 1460
res = {}
for g, qb in QB.items():
    i = env.dm_ids.index(g); fg = env.fgs[g]; p = fg.params
    temp = float(np.mean(env.metabolism_temp_table[:, i])) if getattr(env, '_has_temperature', False) else 1.0
    cost = float(env.dm_resting_metabolism[i]) * temp * float(env.dm_cost_eat[i]) * tpy
    P = float(p.get('somatic_production') or 0.0)
    s_ref = float(p.get('growth_reference_fill') or 1.0)
    ME = float(fg.max_energy_reserve); ec = float(p.get('energy_content') or 0.0)
    c = float(energy_balance.growth_cost(p))
    price = ec + c * (ec + s_ref * ME)
    gam = sum(float(e.get('share', 0)) * float(e.get('gamete_energy', 0)) for e in (p.get('spawning') or []))
    flows = {}
    for k, d in IT.items():
        pr, _, prey = k.partition('_preys_on_')
        if pr == g and d.get('preys_on') and float(d.get('predation_mortality', 0) or 0) > 0 and prey in DENS:
            flows[prey] = float(d['predation_mortality']) * DENS[prey]
    tot = sum(flows.values())
    gain = sum(f / tot * float(env.energy_gain_mat[i, env.global_fg_order.index(prey)]) for prey, f in flows.items())
    field = qb * gain
    need = dict(cost=cost, growth=P * price, reserve=P * s_ref * ME, gametes=gam)
    N = sum(need.values())
    res[g] = dict(QB=qb, gain_per_t=gain, field=field, need=need, need_total=N, ratio=N / field,
                  QB_B=max(qb, N / gain), temp=temp, P=P, s_ref=s_ref, price=price)
    print(f"{g:18s} field Q/B {qb:5.2f} x gain {gain:6.0f} = {field:6.0f} | need: cost {cost:6.0f} (temp x{temp:.3f})"
          f" growth {P * price:5.0f} reserve {P * s_ref * ME:5.0f} gametes {gam:4.0f} = {N:6.0f} | need/field "
          f"{N / field:5.3f} -> Q/B_B {res[g]['QB_B']:.3f}", flush=True)
json.dump(res, open(out, 'w'), indent=1)
