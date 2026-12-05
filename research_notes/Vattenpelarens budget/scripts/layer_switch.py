"""Section 351 (2026-12-04, user: "Mat effekten forst"): what moving the water column's temperature layer from at_50m
to bottom does to its cost and its intake, policy-free. Engine formulas (lib/world/temperature.py): cost multiplier
q10^((T - t_ref)/10), with t_ref 'annual_mean' normalised to an annual mean of exactly 1; ingestion f = q10^(T/10)
normalised to an annual mean of 1 on the same layer, applied to a and 1/h together, so the potential at every tick
scales by f exactly (interference included). Usage: python3 layer_switch.py (repo root on sys.path)."""
import sys
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo')
from lib.world import temperature as T

lay = yaml.safe_load(open('/home/simon/eco-evo/mareld2.yaml', encoding='utf-8-sig'))['simulation_settings']['temperature']['layers']
Q10M, Q10I, RM, TREF = 2.3, 2.25, 3.29, 8.37
mon = lambda x: np.array([x[int(i * 1460 / 12):int((i + 1) * 1460 / 12)].mean() for i in range(12)])
for L in ('at_50m', 'bottom'):
    print(f'{L}: monthly C {np.round(lay[L], 2)} mean {np.mean(lay[L]):.2f}')
    mm = T.metabolism_multiplier(lay[L], 6, Q10M, T.ANNUAL_MEAN)
    mf = T.metabolism_multiplier(lay[L], 6, Q10M, TREF)
    raw = np.power(Q10I, T.tick_temperatures(lay[L], 6) / 10); f = raw / raw.mean()
    print(f'  cost, t_ref annual_mean: annual mean {mm.mean():.4f}; t_ref {TREF} C: {mf.mean():.4f}')
    print('  cost (t_ref 8.37) by month', np.round(mon(mf), 3))
    print('  ingestion f by month      ', np.round(mon(f), 3))
k = np.mean(T.metabolism_multiplier(lay['bottom'], 6, Q10M, TREF)) / np.mean(T.metabolism_multiplier(lay['at_50m'], 6, Q10M, TREF))
print(f'RM re-read at the bottom layer (223.26 convention, annual_mean kept): {RM} x {k:.4f} = {RM * k:.3f} MJ/t/tick')
cost, growth, gam, income = 10279, 2352, 19, 11104       # cost_vs_ration.md, water column (MJ/t/yr)
print(f'need/income: at_50m {(cost + growth + gam) / income:.3f}; bottom with RM re-read {(cost * k + growth + gam) / income:.3f}')
print(f'150-250 m class (arm C, design prey, T = 1): potential 8 953 vs cost {cost} -> {cost * k:.0f}; '
      f'vs need {cost + growth + gam} -> {cost * k + growth + gam:.0f}')
