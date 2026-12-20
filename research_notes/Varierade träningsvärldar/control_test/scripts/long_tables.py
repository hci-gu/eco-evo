"""Rule of LONG.md.  long_tables.py  -> long.txt; first the same rule on update 550."""
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load(p):
    z = np.load(os.path.join(D, p + "_1y.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


SHIFTS = ("T-3", "T+3", "T+5")


def at(a, c, f="reward"):
    return a[f][list(a["conditions"]).index(c)]


def rule(read, blind, label):
    dms = list(read["dm_ids"])
    print(f"\n{label}: B = reading - blind, mean (four start days); + benefit, - harm")
    print(f"  identical at today: {np.abs(at(read, 'today') - at(blind, 'today')).max():.1e}")
    good, bad = [], []
    for i, g in enumerate(dms):
        marks, row = [], ""
        for c in SHIFTS:
            b = (at(read, c) - at(blind, c))[:, i]
            m = b.mean()
            s = "+" if m >= .02 and (b > 0).sum() >= 3 else "-" if m <= -.02 and (b < 0).sum() >= 3 else " "
            marks.append(s)
            row += f"  {c} {m:+.3f}{s} (" + " ".join(f"{x:+.3f}" for x in b) + ")"
        print(f"  {g:20s}{row}")
        if "-" in marks:
            bad.append(g)
        elif marks.count("+") >= 2:
            good.append(g)
    v = ("READING PAYS" if len(good) >= 2 and not bad else "READING COSTS" if len(bad) >= 2 and not good
         else "MIXED" if good and bad else "NO BENEFIT SHOWN")
    print(f"  {v}  benefit {good}  harmed {bad}")


v, vb = load("fix132_u550"), load("after/V_blind")
rule(v, vb, "update 550 (known before)")
runs = {"550": v, "550 blind": vb}
if os.path.exists(os.path.join(D, "long/V1653_blind_1y.npz")):
    w, wb = load("long/V1653"), load("long/V1653_blind")
    rule(w, wb, "update 1653")
    runs.update({"1653": w, "1653 blind": wb})
runs.update({"fix131": load("fix131_u1260"), "fix130": load("fix130_u1133")})
print("\nReward today, then its change from today\n" + " " * 24 + "".join(f"{k:>12s}" for k in runs))
for i, g in enumerate(v["dm_ids"]):
    print(g)
    for c in ("today",) + SHIFTS:
        print(f"  {c:22s}" + "".join(
            f"{(at(a, c)[:, i] - (0 if c == 'today' else at(a, 'today')[:, i])).mean():+12.3f}" for a in runs.values()))
print("\nYear-mean biomass against the run's own today")
for c in SHIFTS:
    print(c)
    for i, g in enumerate(v["ids"]):
        print(f"  {g:26s}" + "".join(
            f"{at(a, c, 'totals')[:, 0, i].mean() / at(a, 'today', 'totals')[:, 0, i].mean():12.2f}" for a in runs.values()))
