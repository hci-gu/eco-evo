"""Growth-mortality trade-off for the benthivores (Werner & Anholt 1993 / Gilliam mu/g), box numbers (2026-12-01).

A fish chooses its foraging share alpha (0-1 of the day). Intake (units of the group ceiling C):
  I(alpha) = X alpha / (1 + X alpha)       Holling at the bed pairs' saturation X (per unit foraging time)
Growth  g = k_g (I - I_m - c alpha)        I_m maintenance (rest), c the activity cost of foraging (feeding_cost)
Mortality mu = mu_0 + mu_1 alpha           mu_1 the activity-coupled part (risk(active)/risk(rest) = r)
Criteria: (i) minimise mu/g (Gilliam, stationary population), (ii) maximise g - mu (r-selected proxy),
(iii) maximise g at mu fixed (no risk) for reference.
Numbers [J from the library / booking]: C 26.18 MJ/t/tick; resting cost 3.33 -> I_m 0.127; foraging cost 1.02 x RM
-> c 0.130; k_g from the field P 0.74 /yr at the field feeding level 0.36 of C. Predation on benthivores booked
0.25 /yr (whiting 0.107, WC 0.058, porpoises 0.048, seals 0.037), M1 adults 0.30, juveniles 0.64 (part predation).
r (active/rest) 1.3-5 ("Vilans avkastning": seals ~2 (1-5), fish predators ~1.1). mu_1 = P_act (r-1)/r, P_act the
predation subject to activity (booked M2, or M2 + half of M1 as upper case).
Usage: python3 -I tradeoff.py
"""
import numpy as np

I_m, c = 3.33 / 26.18, 1.02 * 3.33 / 26.18
k_g = 0.74 / (0.36 - I_m - c * 1.0)   # field: alpha ~1, I 0.36
alphas = np.linspace(0.01, 1, 991)
print(f"I_m {I_m:.3f}, c {c:.3f}, k_g {k_g:.2f} /yr")
for X in (1.0, 3.0, 30.0, 128.0):
    for P_act, M_other in ((0.25, 0.30), (0.25 + 0.15, 0.15), (0.25 + 0.32, 0.32)):
        for r in (1.3, 2.0, 5.0):
            mu1 = P_act * (r - 1) / r
            mu0 = M_other + P_act - mu1
            I = X * alphas / (1 + X * alphas)
            g = k_g * (I - I_m - c * alphas)
            mu = mu0 + mu1 * alphas
            ok = g > 0
            a1 = alphas[ok][np.argmin(mu[ok] / g[ok])] if ok.any() else np.nan
            a2 = alphas[np.argmax(g - mu)]
            a3 = alphas[np.argmax(g)]
            f = lambda a: X * a / (1 + X * a)
            print(f"X {X:5.0f} P_act {P_act:.2f} r {r:3.1f}: mu1 {mu1:.3f} | mu/g: alpha {a1:.2f} I {f(a1):.2f} | "
                  f"g-mu: alpha {a2:.2f} I {f(a2):.2f} | no risk: alpha {a3:.2f} I {f(a3):.2f}")
