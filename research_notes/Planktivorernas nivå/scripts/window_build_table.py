"""Table and verdict of the built juvenile exchange (see ../closure/BUILD_CHECK.md).

    window_build_table.py ON.npz [OFF.npz]
"""
import sys

import numpy as np

PLANK = "planktivorous_fish"
SHOW = ("benthivorous_fish", "whiting", "predatory_fish", "mackerel", "porpoises", "seals",
        "zooplankton", "krill", "mobile_epifauna")
# The emulation W (closure/evaluate_10y.txt, seed 12): the window's net import per year.
W_IMPORT = {1.0: (2675, 5732, 5779, 5904, 6081, 6019, 5950, 6118, 6050, 6199),
            0.0: (2306, 5443, 5764, 6136, 6600, 6872, 6963, 7213, 7227, 7412)}
W_END = {1.0: {"whiting": 1.53, "benthivorous_fish": 0.84, "seals": 2.40, "mobile_epifauna": 1.02},
         0.0: {"whiting": 1.18, "benthivorous_fish": 1.89, "seals": 2.57, "mobile_epifauna": 0.58}}


def table(path):
    d = np.load(path)
    ids = [str(x) for x in d["ids"]]
    g = ids.index(PLANK)
    flow, loss = [str(x) for x in d["flow_names"]], [str(x) for x in d["loss_names"]]
    key, per = str(d["key"]), 1460 // int(d["block"])
    B, J, R, des = d["totals"][:, :, g], d["juvenile"], d["reserve"], d["design"]
    years = (B.shape[1] - 1) // per
    cum = lambda a: np.diff(np.concatenate([np.zeros_like(a[:, :1]), a], 1), axis=1)   # per year
    fl, ls = cum(d["year_flow"]), cum(d["year_loss"])
    eaten = cum(d["year_diet"]).sum(-1)
    verdicts = []
    for w, (fishing, seed) in enumerate(d["worlds"]):
        print(f"\n=== key {key}, {'fished' if fishing else 'unfished'}, seed {int(seed)} ===")
        print("year  B/design    J/B   fill   J leg net (in / out) t/yr   recruits  eaten t/yr  starved t/yr | "
              + " ".join(f"{s[:9]:>9}" for s in SHOW))
        ratio, jb, net = [], [], []
        for y in range(years):
            s = slice(y * per + 1, (y + 1) * per + 1)
            ratio.append(float(np.mean(B[w, s] / des[s])))
            jb.append(float(J[w, s].mean() / B[w, s].mean()))
            fill = float(np.mean(R[w, s] / (B[w, s] * float(d["max_reserve"]))))
            jin, jout = (fl[w, y, flow.index(k), g] for k in ("juvenile_import", "juvenile_export"))
            net.append(float(jin - jout))
            end = d["totals"][w, (y + 1) * per] / np.maximum(d["totals"][w, 0], 1e-30)
            print(f"{y + 1:4d}     {ratio[-1]:.3f}  {jb[-1]:.3f}   {fill:.2f}   {net[-1]:9.0f} ({jin:6.0f} / {jout:5.0f})"
                  f"   {fl[w, y, flow.index('recruit'), g]:8.0f}  {eaten[w, y]:10.0f}  "
                  f"{ls[w, y, loss.index('starvation'), g]:12.0f} | "
                  + " ".join(f"{end[ids.index(s)]:9.2f}" for s in SHOW))
        r, q = ratio[2:], jb[2:]
        if key == "on":
            ok1, ok2 = 0.96 <= min(r) and max(r) <= 1.00, 0.40 <= min(q) and max(q) <= 0.43
            line = (f"1. B / design years 3-{years}: {min(r):.3f}-{max(r):.3f} -> {'as expected' if ok1 else 'NOT as expected'}; "
                    f"2. J/B {min(q):.3f}-{max(q):.3f} -> {'as expected' if ok2 else 'NOT as expected'}")
            if int(seed) == 12:
                rel = [net[y] / W_IMPORT[float(fishing)][y] - 1.0 for y in range(2, years)]
                ok3 = max(abs(x) for x in rel) <= 0.15
                line += (f"; 3. net import against W, years 3-{years}: {min(rel):+.1%} to {max(rel):+.1%} -> "
                         f"{'as expected' if ok3 else 'outside +-15 %'}")
                ends = d["totals"][w, years * per] / np.maximum(d["totals"][w, 0], 1e-30)
                line += "\n   year 10 / first day (W in brackets): " + ", ".join(
                    f"{s} {ends[ids.index(s)]:.2f} ({v:.2f})" for s, v in W_END[float(fishing)].items())
            verdicts.append(ok1 and ok2)
        else:
            ok = 0.69 <= min(r) and max(r) <= 0.75
            line = f"4. B / design years 3-{years}: {min(r):.3f}-{max(r):.3f} -> {'as expected' if ok else 'NOT as expected'}"
            verdicts.append(ok)
        print(line)
    print(f"\nkey {key}: {'every world as expected' if all(verdicts) else 'NOT every world as expected'}")


for p in sys.argv[1:]:
    table(p)
