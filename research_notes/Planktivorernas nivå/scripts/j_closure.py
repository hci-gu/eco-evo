"""Can today's library hold the planktivores' juveniles at their design level? Policy-free (2026-12-22).

Part 1, the predators' side: budget_gate's 298 block at the DESIGN densities (what copy P calibrates on: T = 1,
every prey attacked, the month's light, q10 and seasons) gives each predator's potential take of planktivores per
tonne of predator and month. Times the predator's design biomass that is the flow copy P has built into the attack
rates; a pair's stage access splits it into J and A at the month's design J/B (start_share).

Part 2, the juveniles' side: a paper budget of J on the library's own numbers, the adults held on their migration
target A(t) = outside_density x season (as every run has them, 358):

    dJ/dt = I(t) + phi p(t) B kappa J / (kappa J + A) - (gamma + M1 + e_J + F_J + m(t)) J,     B = J + A,

I the recruit import (shaped by the recruitment months), p(t) the somatic production P paid over the set point's
growth window, phi the share of P realised (1 = the design), kappa / gamma the stage's growth ratio and
graduation rate, M1 the flat natural mortality, e_J the emigration, F_J the pelagic F x the stage selectivity,
m(t) the predation on J per tonne of J. Daily steps to the periodic year.

Usage: python3 j_closure.py [--realised M2_J PHI [EXTRA_LOSS]]
"""
import contextlib, inspect, io, os, runpy, sys
import numpy as np, yaml
ROOT = '/home/simon/eco-evo'
sys.path.insert(0, ROOT); os.chdir(ROOT)
import lib.diagnostics.field_diet as fd

FID, AREA = 'planktivorous_fish', 3600.0
assert fd.USE_DESIGN_DENSITY
fd.FIELD_QB.setdefault('porpoises', (1.0, 'p')); fd.FIELD_QB.setdefault('seals', (1.0, 'p'))
orig, REC = fd.potential_ration, {}


def wrapped(attack, handling, prey, *a, **kw):
    out = orig(attack, handling, prey, *a, **kw)
    loc = inspect.currentframe().f_back.f_locals
    pid, rows = loc.get('pid'), loc.get('rows')
    if pid is not None and rows is not None:
        REC.setdefault(pid, []).append({r[0]: float(t) for t, r in zip(out[1], rows)})
    return out


fd.potential_ration = wrapped
ARGS = list(sys.argv)
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
env, density = G['env'], G['density']
L = yaml.safe_load(open(os.path.join(ROOT, 'fgconfig', 'fg_library.yaml')))
IT = L['interaction_definitions']
pl = env.fgs[FID].params
st = pl['juvenile_stage']
share = np.asarray(st['start_share'], dtype=np.float64)                     # design J/B by month
B_des = np.array([fd.design_density(pl, density[FID], m) for m in range(12)]) * AREA
J_des, A_des = B_des * share, B_des * (1.0 - share)
print(f'planktivores: start {density[FID] * AREA:.0f} t; design B by month (t): ' + ' '.join(f'{x:.0f}' for x in B_des))
print(f'  design annual mean B {B_des.mean():.0f} t ({B_des.mean() / (density[FID] * AREA):.2f} of the start), '
      f'J {J_des.mean():.0f} t, A {A_des.mean():.0f} t, J/B {J_des.mean() / B_des.mean():.3f}')

print('\n=== part 1: predation on the planktivores that copy P builds in, at the design densities ===')
print(f"{'predator':18s} {'B design':>9s} {'take t/t/yr':>11s} {'flow t/yr':>10s} {'M2 on B':>8s} {'booked':>7s} "
      f"{'f_J':>6s} {'f_A':>6s} {'M2 on J':>8s} {'booked J':>8s} {'M2 on A':>8s}")
m2j_month, m2a_month = np.zeros(12), np.zeros(12)
smean = float(share.mean())
tot = np.zeros(5)
for pid, months in REC.items():
    if len(months) != 12 or FID not in months[0]:
        continue
    pair = IT.get(f'{pid}_preys_on_{FID}', {})
    fj, fa = (float(v) for v in (pair.get('stage_access') or [1.0, 1.0]))
    take = np.array([m[FID] for m in months])
    b_pred = np.array([fd.design_density(env.fgs[pid].params, density.get(pid, 0.0), m) for m in range(12)]) * AREA
    flow = take * b_pred                                                       # t/yr if the month lasted a year
    mix = fj * share + fa * (1.0 - share)
    mj, ma = flow / B_des * fj / mix, flow / B_des * fa / mix
    m2j_month += mj; m2a_month += ma
    booked = float(pair.get('predation_mortality') or 0.0)
    bj = booked * fj / (fj * smean + fa * (1.0 - smean))
    print(f'{pid:18s} {b_pred.mean():9.0f} {take.mean():11.3f} {flow.mean():10.0f} {flow.mean() / B_des.mean():8.3f} '
          f'{booked:7.4f} {fj:6.3f} {fa:6.4f} {(flow * fj * share / mix).mean() / J_des.mean():8.3f} {bj:8.3f} '
          f'{(flow * fa * (1 - share) / mix).mean() / A_des.mean():8.3f}')
    tot += [flow.mean(), flow.mean() / B_des.mean(), booked, (flow * fj * share / mix).mean() / J_des.mean(), bj]
print(f"{'sum':18s} {'':9s} {'':11s} {tot[0]:10.0f} {tot[1]:8.3f} {tot[2]:7.4f} {'':6s} {'':6s} {tot[3]:8.3f} {tot[4]:8.3f}")
print('M2 on J by month (/yr): ' + ' '.join(f'{x:.2f}' for x in m2j_month))
M2J_DESIGN, M2J_BOOKED = float(tot[3]), float(tot[4])

print('\n=== part 2: the juveniles\' paper budget on the library ===')
I = float(st['recruit_import']) * AREA
rec = np.asarray(st['recruitment'], dtype=np.float64); rec = rec / rec.mean()
kappa, gamma = float(st['growth_ratio']), float(st['graduation_rate'])
e_j = float((st.get('emigration') or [0.0, 0.0])[0])
m1 = float(pl['natural_mortality']) * 1460.0
P = float(pl['somatic_production'])
F_J = 0.089 * float((st.get('fishing_selectivity') or {}).get('pelagic_trawling', 1.0))
day = np.arange(365)
mid = 15.0 + 30.4 * np.arange(12)


def monthly(v, d):
    """Linear between mid-months, periodic."""
    x = np.concatenate([[mid[-1] - 365.0], mid, [mid[0] + 365.0]])
    y = np.concatenate([[v[-1]], v, [v[0]]])
    return np.interp(d, x, y)


A_day = monthly(A_des, day)
I_day = monthly(rec, day); I_day = I_day / I_day.mean() * I                    # t/yr, annual total I
window = ((day >= 104) & (day <= 241)).astype(float)                           # 15 Apr - 30 Aug (271)
p_day = P * window / window.mean()
print(f'import I {I:.0f} t/yr ({I / J_des.mean():.3f} per t design J); P {P} /yr paid over {int(window.sum())} d; '
      f'kappa {kappa}, graduation {gamma}, M1 {m1:.3f}, e_J {e_j}, F_J {F_J:.3f} /yr')


JT_day = monthly(J_des, day)                                                  # the juveniles' design level


def cycle(m, phi=1.0, extra=0.0, k=0.0):
    """Periodic J(day) for predation m (/yr per t J: scalar or 12 monthly values); k (/yr) a juvenile window,
    J relaxing to its design level (0 = today's engine)."""
    m_day = monthly(np.asarray(m, dtype=np.float64), day) if np.ndim(m) else np.full(365, float(m))
    J = float(J_des.mean())
    for _ in range(60):
        out = np.empty(365)
        for d in range(365):
            a = A_day[d]
            grow = phi * p_day[d] * (J + a) * kappa * J / (kappa * J + a)
            J = max(J + (I_day[d] + grow + k * (JT_day[d] - J)
                         - (gamma + m1 + e_j + F_J + extra + m_day[d]) * J) / 365.0, 0.0)
            out[d] = J
    return out


def report(label, m, phi=1.0, extra=0.0):
    J = cycle(m, phi, extra)
    grow = (phi * p_day * (J + A_day) * kappa * J / (kappa * J + A_day)).mean()
    mm = (monthly(np.asarray(m, dtype=np.float64), day) if np.ndim(m) else np.full(365, float(m)))
    print(f'{label:58s} J {J.mean():6.0f} t ({J.mean() / J_des.mean():.2f} of design)  B / design '
          f'{(J.mean() + A_day.mean()) / B_des.mean():.2f}  J/B {J.mean() / (J.mean() + A_day.mean()):.2f}  '
          f'growth into J {grow / J.mean():.2f}, import {I / J.mean():.2f}, predation {(mm * J).mean() / J.mean():.2f} /t J')
    return J.mean()


lo, hi = 0.0, 3.0
for _ in range(40):
    mid_m = 0.5 * (lo + hi)
    if cycle(mid_m).mean() > J_des.mean():
        lo = mid_m
    else:
        hi = mid_m
print(f'predation on J the design budget can pay (J at design, growth at P): {lo:.3f} /yr per t J')
print(f'  booked {M2J_BOOKED:.3f}; built into the attack rates at design {M2J_DESIGN:.3f} '
      f'({M2J_DESIGN / lo:.2f} x what the budget pays)')
report('booked M2 on J (a rate per t of the July start), growth at P', M2J_BOOKED)
FLOW = M2J_BOOKED * float(np.mean(share)) * density[FID] * AREA / J_des.mean()
print(f'  the same booked flow per tonne of design J: {FLOW:.3f} /yr; the SMS source rate (before 243.3\'s '
      f'x12000/17000): {M2J_BOOKED * 17000.0 / 12000.0:.3f} /yr')
report('booked flow per t design J, growth at P', FLOW)
report('SMS source rate on J, growth at P', M2J_BOOKED * 17000.0 / 12000.0)
report('copy-P design M2 on J (annual mean), growth at P', M2J_DESIGN)
report('copy-P design M2 on J (by month), growth at P', m2j_month)
for phi in (0.85, 0.7):
    report(f'copy-P design M2 on J (by month), growth {phi} P', m2j_month, phi)
if '--realised' in ARGS:
    k = ARGS.index('--realised')
    m, phi = float(ARGS[k + 1]), float(ARGS[k + 2])
    extra = float(ARGS[k + 3]) if len(ARGS) > k + 3 else 0.0
    report(f'realised: M2 on J {m}, growth {phi} P, extra loss {extra}', m, phi, extra)
print('\n=== part 3: a juvenile window, J relaxing to its design level at k per year (paper model) ===')
print('k /yr     J / design at: built-in predation, growth P | built-in, growth 0.64 P, starvation 0.2 | '
      'predation 1.5 (W unfished), 0.64 P, 0.2')
for k in (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 36.5):
    a = cycle(m2j_month, 1.0, 0.0, k).mean() / J_des.mean()
    b = cycle(m2j_month, 0.64, 0.2, k).mean() / J_des.mean()
    c = cycle(1.5, 0.64, 0.2, k).mean() / J_des.mean()
    ad = A_day.mean() / B_des.mean()
    print(f'{k:5.1f}     {a:.2f} (B / design {ad + a * J_des.mean() / B_des.mean():.2f})   |   {b:.2f} '
          f'(B / design {ad + b * J_des.mean() / B_des.mean():.2f})   |   {c:.2f} '
          f'(B / design {ad + c * J_des.mean() / B_des.mean():.2f})')
