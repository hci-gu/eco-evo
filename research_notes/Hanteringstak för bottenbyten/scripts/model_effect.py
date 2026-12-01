"""What a handling (bite-rate) ceiling on the infauna pair does to the benthivores' energy intake (2026-12-01).

Engine: shared-handling multi-prey Holling II, fixed attack (p = 1 on every pair met; section 265.1), h_j = E_j / c_j
with c_j the per-prey energy ceiling (MJ/t/tick). At X >> 1 the energy intake rate is the encounter-weighted
mean of the per-prey ceilings:  G = sum c_j x_j / (1 + sum x_j)  (x_j = a_j h_j A_j).
A handling ceiling below digestion on the infauna (Jeschke 1/max(b, c)) multiplies its h by k >= 1: x_inf -> k x_inf,
c_inf -> c_inf / k. Shown for the start densities (X 128) and the fix116 realised means (resume 332.1, year 3).
Bed pairs only (the fish pairs add < ~1 to X). Assimilation and SDA are the same factor on both sides of a ratio.
Usage: python3 -I model_effect.py
"""
E = {'inf': 2600.0, 'epi': 3750.0, 'neph': 3600.0}
h = {'inf': 111.9, 'epi': 257.6, 'neph': 285.6}
c = {k: E[k] / h[k] for k in E}
CEIL = 26.18  # group ceiling MJ/t/tick at 7.4 C
print('per-prey ceilings MJ/t/tick: ' + ', '.join(f'{k} {v:.2f}' for k, v in c.items()) + f' (group {CEIL})')
cases = {'start (X 128)': {'inf': 53.63, 'epi': 66.37, 'neph': 8.06},
         'fix116 yr 3 (X 31)': {'inf': 20.54, 'epi': 7.28, 'neph': 3.31}}


def G(x, k):
    xs = dict(x); xs['inf'] = x['inf'] * k
    cs = dict(c); cs['inf'] = c['inf'] / k
    return sum(cs[j] * xs[j] for j in xs) / (1 + sum(xs.values()))


for name, x in cases.items():
    g0 = G(x, 1.0)
    print(f'\n== {name}: intake {g0:.2f} MJ/t/tick = {g0/CEIL:.2f} of the group ceiling; infauna share of encounters '
          f'{x["inf"]/sum(x.values()):.2f}')
    for k in (1.5, 2, 3, 5, 10, 30):
        g = G(x, k)
        print(f'  infauna h x{k:<4}: intake {g:.2f} = {g/CEIL:.2f} of ceiling ({g/g0:.2f} of today); '
              f'infauna share of energy (invariant in k) {c["inf"]/k*x["inf"]*k/(g*(1+sum(x.values())+x["inf"]*(k-1))):.2f}')
