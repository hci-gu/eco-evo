"""Reading beside the verdict: how each run's reward moves from its own value at
today's climate (mean of the four start days), the follow-up runs of AFTER.md,
and the 3-year totals V / C.  after_tables.py  > after_tables.txt"""
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load(name):
    z = np.load(os.path.join(D, name + ".npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


runs = {"V": "fix132_u550_1y", "C": "fix133_u550_1y", "Y131": "fix131_u1260_1y", "Y130": "fix130_u1133_1y",
        "C blind": "after/C_blind_1y", "V blind": "after/V_blind_1y",
        "C+whitV": "after/C_whitingV_1y", "C+zooV": "after/C_zooV_1y"}
a = {k: load(v) for k, v in runs.items() if os.path.exists(os.path.join(D, v + ".npz"))}
ids, dms = list(a["V"]["ids"]), list(a["V"]["dm_ids"])
for k in a:
    if "blind" in k:
        b = a[k[0]]
        print(f"{k} at today's climate against {k[0]}: largest reward difference "
              f"{np.abs(a[k]['reward'][0] - b['reward'][list(b['conditions']).index('today')]).max():.1e}")


def at(k, c, field):
    return a[k][field][list(a[k]["conditions"]).index(c)]


print("\nReward at today's climate, then its change from that (mean of 4 start days)")
print(f"{'':28s}" + "".join(f"{k:>9s}" for k in a))
for g in dms:
    i = dms.index(g)
    print(g)
    for c in a["V"]["conditions"]:
        row = [(at(k, c, "reward")[:, i] - (0 if c == "today" else at(k, "today", "reward")[:, i])).mean()
               if c in a[k]["conditions"] else np.nan for k in a]
        print(f"  {c:26s}" + "".join(f"{x:+9.3f}" for x in row))
print("\nYear-mean biomass against the run's own at today's climate")
for c in ("T-3", "T+3", "T+5"):
    print(c)
    for g in ids:
        i = ids.index(g)
        print(f"  {g:26s}" + "".join(
            f"{at(k, c, 'totals')[:, 0, i].mean() / at(k, 'today', 'totals')[:, 0, i].mean():9.2f}" for k in a))
v, c3 = load("fix132_u550_3y"), load("fix133_u550_3y")
print("\n3 years from day 306: V / C, year means 1 / 2 / 3")
print(f"{'':26s}" + "".join(f"{c:>17s}" for c in v["conditions"]))
for i, g in enumerate(ids):
    print(f"{g:26s}" + "".join(f"{'/'.join(f'{x:.2f}' for x in v['totals'][j, 0, :, i] / c3['totals'][j, 0, :, i]):>17s}"
                               for j in range(len(v["conditions"]))))
print("\nPer start day (306, 32, 123, 214): reward difference at the same condition")
for x, y in (("V", "V blind"), ("C", "C blind"), ("C+whitV", "C"), ("C+zooV", "C"), ("V", "Y131"), ("V", "Y130")):
    print(f"{x} - {y}")
    for g in dms:
        i = dms.index(g)
        print(f"  {g:20s}" + "   ".join(
            f"{c} {d.mean():+.3f} (" + " ".join(f"{q:+.3f}" for q in d) + ")" for c in ("T-3", "T+3", "T+5")
            for d in [at(x, c, "reward")[:, i] - at(y, c, "reward")[:, i]]))
