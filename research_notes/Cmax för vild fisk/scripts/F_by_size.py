"""Single-stomach ratios by cod size class against the three denominators (FB4, Jobling 1988 =
Bjornsson-equivalent below ~1 kg, library ceiling), content cap 20 % BW, prey E 4.2.
Run: python3 -I scripts/F_by_size.py PATH_TO_all_DIR > tables/F_by_size_stdout.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from C_ices_daily_ration import load, rates  # noqa: E402

raw, _ = load(Path(sys.argv[1]))
df = rates(raw[raw.pct_bw <= 20.0])
df = df[df.species == "cod"].copy()
df["area"] = np.where(df.region == "Baltic", "Baltic", "NS+Sk+Kat")
df["Lc"] = pd.cut(df.L_cm, [0, 30, 40, 50, 200], right=False, labels=["<30", "30-39", "40-49", ">=50"])
print("area       L      n   W_med_g  FB4: mean p95 >1   Jobling: mean p95 >1   library: mean p95 >1")
for (a, lc), g in df.groupby(["area", "Lc"], observed=True):
    if len(g) < 30:
        continue
    s = [f"{len(g):6d} {g.W.median():8.0f}"]
    for c in ("x_lab", "x_lab2", "x_lib"):
        x = g[c].to_numpy()
        s.append(f"{x.mean():5.2f} {np.percentile(x, 95):5.2f} {(x > 1).mean():5.3f}")
    print(f"{a:10s} {lc:>5s} " + "   ".join(s))
