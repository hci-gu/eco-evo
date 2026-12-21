"""Tables of the warming runs.  tables.py > tables.txt
Each value: a group's year-mean biomass at +s C over the same training's run at
0 C, same fishing. 'mid [lo hi]' = middle and range of the three trainings."""
import glob
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
runs = {os.path.basename(p).split("_10y")[0]: np.load(p, allow_pickle=True)
        for p in sorted(glob.glob(os.path.join(D, "*_10y.npz")))}
first = next(iter(runs.values()))
ids, conds, fishing = list(first["ids"]), list(first["conditions"]), list(first["fishing"])
ORDER = ["phytoplankton", "subsurface_phytoplankton", "microzooplankton", "zooplankton", "krill",
         "benthic_infauna", "mobile_epifauna", "norway_lobster", "planktivorous_fish", "benthivorous_fish",
         "whiting", "predatory_fish", "mackerel", "porpoises", "seals"]
ORDER += [g for g in ids if g not in ORDER]
print("Runs:", ", ".join(runs), "\n")


def ratio(r, c, k, year):
    t = r["totals"]                       # [condition, fishing, year, group]
    return t[conds.index(c), k, year] / t[conds.index("T+0"), k, year]


for k, f in enumerate(fishing):
    label = "today's fishing" if f else "unfished"
    for year in (0, 2, 4, 9):
        print(f"{label}, year {year + 1}: biomass / same run at 0 C   (middle [lowest highest] of the trainings)")
        print(f"  {'':26s}" + "".join(f"{c:>20s}" for c in conds[1:]))
        for g in ORDER:
            i = ids.index(g)
            row = ""
            for c in conds[1:]:
                v = np.sort([ratio(r, c, k, year)[i] for r in runs.values()])
                row += f"{v[len(v) // 2]:8.2f} [{v[0]:.2f} {v[-1]:.2f}]".rjust(20)
            print(f"  {g:26s}{row}")
        print()
print("Context, 0 C: year-10 / year-1 biomass per training (fished | unfished)")
print(f"  {'':26s}" + "".join(f"{n:>22s}" for n in runs))
for g in ORDER:
    i = ids.index(g)
    print(f"  {g:26s}" + "".join(
        f"{r['totals'][conds.index('T+0'), 0, 9, i] / r['totals'][conds.index('T+0'), 0, 0, i]:10.2f} |"
        f"{r['totals'][conds.index('T+0'), 1, 9, i] / r['totals'][conds.index('T+0'), 1, 0, i]:9.2f}" for r in runs.values()))
print("\nStarved tonnes, 10 years, fished: 0 C -> +5 C per training")
lo = list(first["loss_order"]).index("starvation")
for g in ORDER:
    i = ids.index(g)
    print(f"  {g:26s}" + "".join(
        f"{r['loss'][conds.index('T+0'), 0, lo, i]:12.0f} -> {r['loss'][conds.index('T+5'), 0, lo, i]:<10.0f}"
        for r in runs.values()))
