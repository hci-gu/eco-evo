"""The batch of warming.py against single plain runs (climate_reward.run_set),
over a short run: fished and unfished worlds at 0 and +3 C must match."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import warming as W  # noqa: E402

D = sys.argv[1]
TICKS = 200
batch = W.run(D, ticks=TICKS, verbose=False)
names = list(batch["conditions"])
worst = 0.0
for k, fishing in enumerate(W.FISHING):
    single = W.CR.run_set(D, {c: W.CONDITIONS[c] for c in ("T+0", "T+3")}, [W.DAY], TICKS, TICKS,
                          (), 2, "auto", fishing=fishing, verbose=False)
    for j, c in enumerate(("T+0", "T+3")):
        a = batch["totals"][names.index(c), k]
        b = single["totals"][j, 0]
        d = np.abs(a - b).max() / np.abs(b).max()
        worst = max(worst, d)
        print(f"fishing {fishing:g} {c}: largest relative total difference {d:.1e}")
f, u = (batch["totals"][names.index("T+0"), k, 0] for k in range(2))
ids = list(batch["ids"])
print("fished / unfished at 0 C, benthivores:", round(f[ids.index("benthivorous_fish")] / u[ids.index("benthivorous_fish")], 4))
print("PASS" if worst < 1e-4 else "FAIL")
