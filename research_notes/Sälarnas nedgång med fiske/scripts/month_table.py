"""Monthly seal table from seal_months.py.  month_table.py DATA.npz > table.txt
Blocks of 30 days from ~1 January (day 306 start + 60 d warm-up)."""
import sys

import numpy as np

z = np.load(sys.argv[1], allow_pickle=True)
ids, prey, lo = list(z["ids"]), list(z["prey"]), list(z["loss_order"])
E = z["energy"]
per = 1460 // int(z["block"])          # blocks per year (12)
for k, f in enumerate(z["fishing"]):
    print(f"\n{'today fishing' if f else 'unfished'}  (per block; ration = t eaten / mean seal t, per year)")
    print("yr mo  seals  fill starv%  ration  benth whit  wc  plank |  eat  rest move | B at seals: benth plank | box: benth plank | starved t")
    for b in range(z["seals"].shape[1]):
        y, mo = divmod(b, per)
        if y not in (0, 1, 4, 5, 9):
            continue
        s = z["seals"][k, b]
        d = z["diet"][k, b]
        tot = d.sum()
        sh = [d[ids.index(g)] / tot if tot else 0 for g in prey]
        a = z["actions"][k, b]
        pa, pb = z["prey_at_seals"][k, b], z["prey_box"][k, b]
        print(f"{y + 1:2d} {mo + 1:2d} {s:6.1f} {z['fill'][k, b]:5.2f} {100 * z['starving'][k, b]:5.1f}"
              f"  {tot / max(s, 1e-9) * per:6.1f}  " + " ".join(f"{x:4.2f}" for x in sh)
              + f" | {a[3]:4.2f} {a[2]:4.2f} {a[1]:4.2f} | {pa[0]:5.2f} {pa[3]:5.2f} | {pb[0]:5.2f} {pb[3]:5.2f}"
              + f" | {z['loss'][k, b, lo.index('starvation')]:.2f}")
