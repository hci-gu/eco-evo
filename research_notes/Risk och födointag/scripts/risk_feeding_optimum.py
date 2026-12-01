"""Optimal chronic feeding level under a growth-mortality trade-off (Gilliam's
mu/g rule and the g - mu rule), with predation risk that rises with foraging time.

Form [J], outputs [D]. No model code is imported; every input is listed below.

Decision: foraging time share A in [0, 1].
Feeding level (intake / Cmax): f(A) = min(1, s A), s = intake rate while foraging
expressed in Cmax units (s <= 1: the gut is never filled even foraging all the time).
NOTE: the model's potential/need 1.5-2.3 ("Vilans avkastning") is NOT s; at a need
of ~0.3-0.5 Cmax it corresponds to s ~0.5-1.1 [J].
Production (somatic + gonad, /yr): g(f) concave or linear above the maintenance
feeding level fc:
    b = 0:  g = G (f - fc)
    b > 0:  g = G (1 - exp(-b (f - fc))) / b
G is set so that g(f_field) = P_field (only matters for the g - mu rule).
Mortality (/yr): mu(A) = M_other + Mp (1 + (r - 1) A) / (1 + (r - 1) A_ref),
r = risk per unit time foraging / at rest, Mp the predation mortality realised at
the reference foraging share A_ref (the booked / field value).

Gilliam / lifetime production: maximise g / mu (expected lifetime production of a
stationary adult = g / mu; Gilliam's rule for juveniles is the same optimum).
Growing-population rule: maximise g - mu.
"""
import numpy as np

A = np.linspace(1e-4, 1.0, 100001)


def optimum(s, fc, b, Mp, r, M_other, A_ref, P_field, f_field, rule):
    f = np.minimum(1.0, s * A)
    if b == 0:
        shape = f - fc
        G = P_field / (f_field - fc)
    else:
        shape = (1 - np.exp(-b * (f - fc))) / b
        G = P_field / ((1 - np.exp(-b * (f_field - fc))) / b)
    g = G * shape
    mu = M_other + Mp * (1 + (r - 1) * A) / (1 + (r - 1) * A_ref)
    if rule == "g/mu":
        obj = np.where(g > 0, g / mu, -np.inf)
    else:
        obj = g - mu
    i = int(np.argmax(obj))
    return f[i], A[i], g[i], mu[i]


def main():
    fc = 0.2          # maintenance feeding level (Andersen-type f_c ~0.2) [J/S]
    f_field = 0.4     # field feeding level, mid of 0.22-0.53 [S, project notes]
    P_field = 0.7     # somatic production /yr (benthivore SMS P 0.74, whiting 0.61) [project]
    M_other = 0.2     # M1 + fishing, /yr [J]
    A_ref = 0.5       # foraging share at which Mp is realised [J]
    print("Optimal feeding level f* (intake/Cmax) and foraging share A*")
    print("fc %.2f, f_field %.2f, P_field %.2f /yr, M_other %.2f /yr, A_ref %.2f" %
          (fc, f_field, P_field, M_other, A_ref))
    print()
    print("Curvature b: g(1)/g(0.5) = 2.67 linear (b 0), see table at the end")
    for rule in ("g/mu", "g-mu"):
        print("=== rule: maximise %s ===" % rule)
        print("%4s %4s %5s %6s | %s" % ("s", "b", "Mp", "r", "f*  (A*)"))
        for s in (0.75, 1.0, 1.5, 2.0, 3.0):
            for b in (0, 3, 6, 10):
                for Mp in (0.1, 0.3, 0.5):
                    row = []
                    for r in (1.13, 2.0, 5.0, 100.0):
                        f, a, g, mu = optimum(s, fc, b, Mp, r, M_other, A_ref,
                                              P_field, f_field, rule)
                        row.append("r %5.2f: f* %.2f (A %.2f)" % (r, f, a))
                    print("%4.2f %4d %5.2f | %s" % (s, b, Mp, "  ".join(row)))
            print()
    print("Curvature reference: g(1)/g(0.5) and g(0.5)/g(1) per b (fc 0.2)")
    for b in (0, 1, 3, 6, 10):
        if b == 0:
            g1, g5 = 0.8, 0.3
        else:
            g1 = 1 - np.exp(-b * 0.8)
            g5 = 1 - np.exp(-b * 0.3)
        print("  b %2d: g(1)/g(0.5) %.2f; production at f 0.5 is %.0f %% of that at f 1"
              % (b, g1 / g5, 100 * g5 / g1))
    print()
    # Extreme case: rest is perfectly safe and every death is predation while
    # foraging (M_other 0, r -> inf): mu proportional to A. Which b gives f* = 0.3 / 0.5?
    print("Extreme bound (mu proportional to A, no other mortality), rule g/mu:")
    for target in (0.3, 0.5, 0.7):
        for b in np.arange(0.5, 40.01, 0.5):
            f, a, g, mu = optimum(2.0, fc, b, 1.0, 1e6, 0.0, 0.5, P_field, f_field, "g/mu")
            if f <= target + 1e-3:
                g1 = 1 - np.exp(-b * 0.8)
                g5 = 1 - np.exp(-b * 0.3)
                print("  f* <= %.1f needs b >= %.1f (g(1)/g(0.5) <= %.2f)" % (target, b, g1 / g5))
                break
    print()
    # Analytic note: with linear g, d ln(g/mu)/dA = s/(sA - fc) - mu'/mu > 1/A - mu'/mu >= 0
    # for any mu >= 0 linear in A with mu(0) >= 0, so f* = 1 (A* = 1/s) whatever Mp and r.
    print("Linear g: f* = 1 for every Mp, r (analytic: s/(sA - fc) > 1/A >= mu'/mu).")


if __name__ == "__main__":
    main()


def gut_variant():
    """Variant: diminishing intake per unit foraging time (stomach filling slows
    intake, local depletion): f(A) = 1 - exp(-c A), production linear in f
    (the measured adult cod / haddock / plaice shape). Rule g/mu."""
    fc, M_other, A_ref = 0.2, 0.2, 0.5
    print()
    print("Variant: f(A) = 1 - exp(-c A), g linear in f (fc 0.2), rule g/mu")
    for c in (2.0, 4.0, 8.0):
        f = 1 - np.exp(-c * A)
        g = f - fc
        for Mp in (0.1, 0.3, 0.5):
            row = []
            for r in (1.13, 2.0, 5.0, 100.0):
                mu = M_other + Mp * (1 + (r - 1) * A) / (1 + (r - 1) * A_ref)
                obj = np.where(g > 0, g / mu, -np.inf)
                i = int(np.argmax(obj))
                row.append("r %5.2f: f* %.2f (A %.2f)" % (r, f[i], A[i]))
            print("  c %.0f (f at A=1: %.2f) Mp %.1f | %s" % (c, 1 - np.exp(-c), Mp, "  ".join(row)))


if __name__ == "__main__":
    gut_variant()


def power_risk_bound():
    """Gilliam optimum with g = k (f - fc) and foraging mortality accelerating in
    the feeding level, mu = M0 + Mf (f / f*)^n (Holt & Jorgensen 2014 use n = 3 on
    foraging intensity). First-order condition 1/(f - fc) = n Mf / (f mu) gives
    f* = n q fc / (n q - 1), q = Mf / mu the share of total mortality that is
    foraging-induced at the optimum (interior only if n q > 1 and f* <= 1)."""
    print()
    print("Power-law foraging risk, g linear (fc 0.2): f* = n q fc / (n q - 1)")
    print("  q = foraging-induced share of total mortality at the optimum")
    qs = (0.1, 0.2, 0.33, 0.5, 0.67, 1.0)
    print("  n  | " + "  ".join("q %.2f" % q for q in qs))
    for n in (1, 2, 3, 4):
        row = []
        for q in qs:
            fc = 0.2
            if n * q <= 1:
                row.append("  1.00")
            else:
                f = n * q * fc / (n * q - 1)
                row.append("  %.2f" % min(1.0, f))
        print("  %d  | %s" % (n, "".join(r.rjust(8) for r in row)))


if __name__ == "__main__":
    power_risk_bound()


def box_q():
    """Share q of TOTAL mortality that predation makes up per fish group, from
    library / manifest values (inputs listed; booked M2 from "Vilans avkastning"
    rest_payoff table; M1 = natural_mortality per tick x 1460 or the adult stage M1;
    F = today's baseline fishing of AGENTS.md, which training runs without).
    q_all: every tonne of predation counted as foraging-induced (extreme bound).
    q_rest: only the part rest avoids at r 2, A 0.5: (r - 1) A / (1 + (r - 1) A) = 1/3."""
    groups = {
        # name: (M2 booked fish + mammal, M1 /yr, F /yr)
        "planktivores": (0.349 + 0.071, 0.000144644 * 1460, 0.089),
        "benthivores (adult M1)": (0.165 + 0.085, 0.303, 0.17),
        "whiting (adult M1)": (0.337 + 0.155, 0.227, 0.075),
        "water column": (0.018, 0.000189238 * 1460, 0.260),
        "mackerel": (0.021, 0.000108783 * 1460, 0.012 + 0.002),
    }
    fc = 0.2
    print()
    print("Box q from library values, f* = n q fc/(n q - 1) at n 3 (1.00 = no interior optimum)")
    for name, (m2, m1, F) in groups.items():
        for label, f_ in (("fished", F), ("unfished", 0.0)):
            mu = m2 + m1 + f_
            out = []
            for qn, q in (("q_all", m2 / mu), ("q_rest", m2 / mu / 3)):
                fs = 1.0 if 3 * q <= 1 else min(1.0, 3 * q * fc / (3 * q - 1))
                out.append("%s %.2f -> f* %.2f" % (qn, q, fs))
            print("  %-24s %-8s M2 %.3f M1 %.3f F %.3f | %s" % (name, label, m2, m1, f_, "; ".join(out)))


if __name__ == "__main__":
    box_q()
