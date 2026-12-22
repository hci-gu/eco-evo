"""Table and verdict for the cascade test (../CASCADE_CRITERION.md).

    cascade_table.py ../data/cascade.npz
"""
import sys

import numpy as np

DESIGN_T = 13030.0          # planktivores' design density x box area, t (348)


def main(path):
    d = np.load(path, allow_pickle=True)
    ids = list(d["ids"])
    T, worlds = d["totals"], d["worlds"]
    per_year = 1460 // int(d["block"])
    s, p, bv = ids.index("seals"), ids.index("planktivorous_fish"), ids.index("benthivorous_fish")
    years = (T.shape[1] - 1) // per_year
    jan = [k * per_year for k in range(years)]       # 1 January of years 1..10 (criterion)
    print("world (fishing, plankt scale) | plankt y6-10 / design | benth y6-10 / start | seals 1 Jan y1..y10 (t)")
    rows = []
    for w, (f, k) in enumerate(worlds[:, :2]):
        pl = T[w, 5 * per_year:, p].mean() / DESIGN_T
        be = T[w, 5 * per_year:, bv].mean() / T[w, 0, bv]
        seals = T[w, jan, s]
        trend = (seals[-1] / seals[0]) ** (1.0 / (len(seals) - 1)) - 1.0
        worst = (seals[1:] / seals[:-1]).min() - 1.0
        rows.append((f, k, pl, trend, worst))
        print(f"({f:.0f}, {k:.1f}) | {pl:.2f} | {be:.2f} | " + " ".join(f"{v:.1f}" for v in seals))
        print(f"      trend {100 * trend:+.1f} %/yr, worst year {100 * worst:+.1f} %, "
              f"fill min {d['fill'][w].min():.2f}, starving max {d['starving'][w].max():.2f}")
    fished = [r for r in rows if r[0] > 0]
    pl = np.array([r[2] for r in fished])
    best = int(np.argmin(np.abs(pl - 1.0)))
    if abs(pl[best] - 1.0) <= 0.05:
        trend, worst = fished[best][3], fished[best][4]
        how = f"world scale {fished[best][1]:.1f} (plankt {pl[best]:.2f} of design)"
    else:
        order = np.argsort(pl)
        x = pl[order]
        if not (x[0] <= 1.0 <= x[-1]):
            print("design level not bracketed: no verdict")
            return
        trend = np.interp(1.0, x, np.array([fished[i][3] for i in order]))
        worst = np.interp(1.0, x, np.array([fished[i][4] for i in order]))
        how = "interpolated at plankt 1.00 of design"
    if trend < -0.06 or worst < -0.10:
        verdict = "STILL A CRASH"
    elif trend > -0.01:
        verdict = "NO DECLINE"
    else:
        verdict = "CASCADE AS IN THE FIELD"
    print(f"\n{how}: trend {100 * trend:+.1f} %/yr, worst year {100 * worst:+.1f} % -> {verdict}")


if __name__ == "__main__":
    main(sys.argv[1])
