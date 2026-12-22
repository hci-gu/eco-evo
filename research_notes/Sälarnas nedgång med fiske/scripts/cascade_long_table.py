"""Table and readings for the follow-up batch (../CASCADE_CRITERION.md, follow-up).

    cascade_long_table.py ../data/cascade_long.npz
"""
import sys

import numpy as np

DESIGN_T = 13030.0


def yearly(T, w, g, per_year, years):
    return np.array([T[w, 1 + i * per_year:1 + (i + 1) * per_year, g].mean() for i in range(years)])


def main(path):
    d = np.load(path, allow_pickle=True)
    ids = list(d["ids"])
    T, worlds = d["totals"], d["worlds"]
    per_year = 1460 // int(d["block"])
    years = (T.shape[1] - 1) // per_year
    s, p, bv = (ids.index(g) for g in ("seals", "planktivorous_fish", "benthivorous_fish"))
    seals = {}
    print("world (fishing, scale, seed) | plankt y6-20 / design | benth yearly / start (y1,5,10,15,20)")
    for w, (f, k, sd) in enumerate(worlds):
        pl = T[w, 5 * per_year + 1:, p].mean() / DESIGN_T
        be = yearly(T, w, bv, per_year, years) / T[w, 0, bv]
        sy = yearly(T, w, s, per_year, years)
        seals[(f, k, int(sd))] = (sy, pl)
        print(f"({f:.0f}, {k:.1f}, {int(sd)}) | {pl:.2f} | " + " ".join(f"{be[i]:.2f}" for i in (0, 4, 9, 14, 19)))
        print("      seals yearly means:", " ".join(f"{v:.1f}" for v in sy))
    print()
    for sd in sorted({int(x[2]) for x in worlds}):
        fished, free = seals[(1.0, 1.5, sd)], seals[(0.0, 1.5, sd)]
        sy = fished[0]
        q1 = sy[-1] / free[0][-1]
        x = np.arange(15, 20)
        q2 = np.exp(np.polyfit(x, np.log(sy[15:20]), 1)[0]) - 1
        pk = int(np.argmax(sy))
        q3 = (sy[-1] / sy[pk]) ** (1.0 / max(len(sy) - 1 - pk, 1)) - 1
        print(f"seed {sd}: plankt {fished[1]:.2f} of design | Q1 fished/unfished y20 {q1:.2f} "
              f"({'held down' if q1 < 0.8 else 'not held down'}) | Q2 y16-20 {100 * q2:+.1f} %/yr "
              f"({'levelled' if abs(q2) <= 0.01 else ('still falling' if q2 < -0.01 else 'rising')}) | "
              f"Q3 peak y{pk + 1} -> y20 {100 * q3:+.1f} %/yr "
              f"({'field-compatible' if -0.06 <= q3 <= -0.01 else 'outside -1..-6'})")
        base = seals[(1.0, 1.0, sd)][0]
        print(f"        fished x1.0 seals y10 {base[9]:.1f}, y20 {base[19]:.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
