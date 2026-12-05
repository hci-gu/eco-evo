"""need / income of the water column's budget when each term takes a FIELD value from evidence.md (no fitting).

Usage: python3 -I closure_grid.py
Model structure as cost_vs_ration.py: need = RM x T-factor x 1460 x activity + P x (ec + 0.71 ME) + gametes;
income = Q/B x kept energy 3924 MJ/t (library diet, assimilation - SDA). Every input below is a field value or
range quoted in evidence.md (item numbers in brackets); the library row is the 348 library.
"""
KEPT, RM, PRICE, GAM = 3924.0, 3.29, 4180 + 0.71 * 2000, 19.0

def ratio(qb, act, P, tf=1.0):
    need = RM * tf * 1460 * act + P * PRICE + GAM
    return need / (qb * KEPT)

rows = [
    ("library (348)", 2.83, 2.14, 0.42, 1.0),
    ("Q/B today's member shares 2.87 [Q1]", 2.87, 2.14, 0.42, 1.0),
    ("Q/B per tonne present, group 2.92 [Q2]; cost per tonne present at_50m x1.050 [C5]; P present 0.40 [P3]", 2.92, 2.14, 0.40, 1.050),
    ("as above, cost at the A17 150-200 m bed water x0.922 [C5]", 2.92, 2.14, 0.40, 0.922),
    ("as above + members' own growth, P 0.36 [P4]", 2.92, 2.14, 0.36, 0.922),
    ("library + activity 1.81 (otolith, mass exp -0.10) [C3]", 2.83, 1.81, 0.42, 1.0),
    ("library + activity 1.59 (otolith, no mass term, deep T) [C3]", 2.83, 1.59, 0.42, 0.922),
    ("library + activity 2.0-2.5 at Uopt, top 2.5 [C2]", 2.83, 2.5, 0.42, 1.0),
    ("library + Q/B 3.6 (Ecopath NS 1991 adult saithe) [Q4]", 3.6, 2.14, 0.42, 1.0),
    ("library + Q/B 2.0 (empirical formula / Barents) [Q5,Q6]", 2.0, 2.14, 0.42, 1.0),
    ("library + P 0.55 (VBGF top) [P2]", 2.83, 2.14, 0.55, 1.0),
    ("library + P 0.30 (SMS ages >= 45 cm only) [P1]", 2.83, 2.14, 0.30, 1.0),
]
print(f"{'case':100s} {'Q/B':>5s} {'act':>5s} {'P':>5s} {'Tfac':>5s} {'need/inc':>8s}")
for lab, qb, act, P, tf in rows:
    print(f"{lab:100s} {qb:5.2f} {act:5.2f} {P:5.2f} {tf:5.3f} {ratio(qb, act, P, tf):8.3f}")
