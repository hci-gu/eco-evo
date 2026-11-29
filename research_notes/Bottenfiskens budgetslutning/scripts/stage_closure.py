"""Field-only stage closure per member (no model output).
J (ages 0-1) / A (2+): dJ = I + (P_J - Z_J - E_J - gam) J ; dA = gam J + (P_A - Z_A - E_A) A.
Steady state: B/I = (1 + gam / a_A) / a_J with a_J = Z_J + E_J + gam - P_J, a_A = Z_A + E_A - P_A.
SMS 2013-22 stage rates (sms_budget.py), WP2 E (migration.md), library graduation gam 1.02.
Available I/B is scale-free: k (R/B)_SMS, k = box share of recruits / box share of biomass (WP3)."""
gam = 1.02
M = {  # P_J, Z_J, P_A, Z_A, R/B_stock, s_R (lo, hi), s_B (lo, hi) [Q3 for haddock age0, Q1 for cod age1], E_J, E_A
 "haddock": dict(PJ=1.703, ZJ=1.363, PA=0.406, ZA=0.680, RB=0.129, sR=(0.0075, 0.0127), sB=(0.0034, 0.0049), EJ=(1.2, 0.8, 1.7), EA=(0.1, 0.0, 0.2)),
 "cod":     dict(PJ=2.503, ZJ=1.768, PA=0.589, ZA=0.970, RB=0.083, sR=(0.0370, 0.0516), sB=(0.0193, 0.0230), EJ=(0.0, 0.0, 0.0), EA=(0.3, 0.1, 0.5)),
}
def ib_needed(m, EJ, EA):
    aJ = m["ZJ"] + EJ + gam - m["PJ"]; aA = m["ZA"] + EA - m["PA"]
    if aA <= 0: return float("nan"), float("nan")
    BI = (1 + gam / aA) / aJ
    return 1 / BI, 1 / (1 + gam / aA)   # I/B needed, implied J/B
for n, m in M.items():
    klo, khi = m["sR"][0] / m["sB"][1], m["sR"][1] / m["sB"][0]
    kc = (sum(m["sR"]) / 2) / (sum(m["sB"]) / 2)
    print(f"\n{n}: k = s_R/s_B {kc:.2f} ({klo:.2f}-{khi:.2f}); available I/B = k R/B {kc*m['RB']:.3f} ({klo*m['RB']:.3f}-{khi*m['RB']:.3f})")
    for lab, EJ, EA in (("central E", m["EJ"][0], m["EA"][0]), ("low E", m["EJ"][1], m["EA"][1]), ("high E", m["EJ"][2], m["EA"][2]), ("no E", 0, 0)):
        ib, jb = ib_needed(m, EJ, EA)
        print(f"  {lab:10s} E_J {EJ:.2f} E_A {EA:.2f}: needed I/B {ib:.3f}, implied J/B {jb:.2f}, covers {kc*m['RB']/ib:.0%}")
    # E_J that closes at the central k (E_A central)
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ib_needed(m, mid, m["EA"][0])[0] > kc * m["RB"]: hi = mid
        else: lo = mid
    print(f"  closing E_J at central k and E_A: {lo:.2f}")
