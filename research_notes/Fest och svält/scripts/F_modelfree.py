"""Model-free split of the mean-vs-Cmax gap from the stomach data alone (pooled square-root evacuation).

Run: python3 -I scripts/F_modelfree.py data/fish.csv > tables/F_modelfree_stdout.txt
Ration per fish r = 24 R' sqrt(S) (% BW/d); I = mean r / lab Cmax (FB4 cod, cod curve for haddock, ARV whiting).
Since r = 0 for an empty stomach, I = (1 - P0) x I_fed, so the log gap ln(1/I) splits exactly into
  empty-stomach (waiting) part ln(1/(1 - P0)) and fed part ln(1/I_fed).
P0 here is the observed share empty or < 0.03 % BW (detection), fed_u fish excluded from I_fed but counted as fed.
Also: share of fish holding >= 5 % BW (a satiation-size meal), the diel-balanced P0 (3-h bins weighted
equally, bins with >= 20 fish), and the emptying time of a 0.5 / 1 / 5 % BW meal (h, median fish).
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import r_prime, cmax_pct  # noqa: E402


def main(p):
    f = pd.read_csv(p)
    f = f[f.empties_coded & ~f.regurg & f.species.isin(["cod", "whiting", "haddock", "plaice", "mackerel", "saithe"])].copy()
    f["reg"] = np.where(f.region == "Baltic", "Baltic", "NS+Sk+Kat")
    f["e"] = (f.status.isin(["empty", "empty0"]) | (f.pct_bw < 0.03)) & (f.status != "fed_u")
    f["Rp"] = [r_prime(s, L, t) for s, L, t in zip(f.species, f.L_cm, f["T"])]
    f["cm"] = np.nan
    for sp in f.species.unique():
        m = f.species == sp
        f.loc[m, "cm"] = cmax_pct(sp, f.loc[m, "W"].values, f.loc[m, "L_cm"].values, f.loc[m, "T"].values)
    f["r"] = 100 * 24 * f.Rp * np.sqrt(f.prey_g.clip(lower=0)) / f.W
    f["x"] = f.r / f.cm
    rows = []
    for (sp, reg, q), g in f.groupby(["species", "reg", "quarter"]):
        if len(g) < 60:
            continue
        w = g[g.status != "fed_u"]
        P0 = g.e.mean()
        Ifed = w[~w.e].x.mean()       # weighed fed fish
        I = (1 - P0) * Ifed            # P0 over all fish (censored fed counted as fed)
        hb = pd.cut(g.hour, np.arange(0, 25, 3), right=False)
        hh = g.groupby(hb, observed=True).e.agg(["mean", "size"])
        hh = hh[hh["size"] >= 20]
        W = g.W.median(); Rp = np.median(g.Rp)
        te = [2 * np.sqrt(m / 100 * W) / Rp for m in (0.5, 1.0, 5.0)]
        rows.append(dict(species=sp, region=reg, Q=q, n=len(g), P0=P0, P0_diel_bal=hh["mean"].mean(), n_hbins=len(hh),
                         I_cmax=I, I_fed=Ifed, wait_log=np.log(1 / (1 - P0)) / np.log(1 / I) if I < 1 else np.nan,
                         share_ge5pct=(w.pct_bw >= 5).mean(), share_ge2pct=(w.pct_bw >= 2).mean(),
                         te_0p5_h=te[0], te_1_h=te[1], te_5_h=te[2]))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
