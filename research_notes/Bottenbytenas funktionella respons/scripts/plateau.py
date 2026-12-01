"""Plateau check: stomach content and evacuation-implied ration at the high-B end vs Cmax.

Usage: python3 -I plateau.py <fish_records_csv>
Evacuation (WGSAM 2024 Table 3-7 generic cylinder model, as in ../../Fodoniva.../B_evacuation.py):
  ration (g/d) = 24 R' sqrt(S), R' = rho M exp(delta T) L^lambda E^-0.85
  gadoid parameters; E 3.5 kJ/g (benthos) or 4.2 (mixed food); M 1 (soft) / 0.5 (armoured, J).
Cmax: cod FB4 (Hansson et al. 1996) 0.099 W^-0.195 f(T) g of 4.184 kJ/g prey per g per day,
converted to g of E kJ/g prey; used for haddock and whiting too (J).
T: Q1 7 C, Q2 8, Q3 10, Q4 10 (bottom water, J). Pooled records use sqrt(mean S) (upper bound).
"""
import sys, math
import numpy as np
import pandas as pd
GER = {"cod": (0.00224, 1.30, 0.083), "haddock": (0.00191, 1.30, 0.083), "whiting": (0.00171, 1.35, 0.081)}
TQ = {1: 7.0, 2: 8.0, 3: 10.0, 4: 10.0}

def kitchell_f(T, CQ=2.41, CTO=13.7, CTM=21.0):
    V = (CTM - T) / (CTM - CTO)
    Z = math.log(CQ) * (CTM - CTO); Y = math.log(CQ) * (CTM - CTO + 2)
    X = Z ** 2 * (1 + (1 + 40 / Y) ** 0.5) ** 2 / 400
    return V ** X * math.exp(X * (1 - V))

D = pd.read_csv(sys.argv[1]); D = D[D.n_st > 0]
for sp in ["cod", "haddock", "whiting", "plaice", "long_rough_dab"]:
    d = D[D.sp == sp].copy()
    hb = d.drop_duplicates("tblHaulID")
    q75, q25 = hb.B_total.quantile(.75), hb.B_total.quantile(.25)
    print(f"== {sp}")
    for lab, k in [("all matched", d.B_total > 0), ("top B quartile", d.B_total >= q75), ("bottom B quartile", d.B_total <= q25)]:
        dk = d[k]; w = dk.n_eff
        cb = 100 * np.average(dk.bed / dk.W, weights=w); ca = 100 * np.average(dk.total_food / dk.W, weights=w)
        s = f"   {lab:18s} fish {w.sum():5.0f}  content bed {cb:5.2f} % BW, all food {ca:5.2f} % BW"
        if sp in GER:
            rho, lam, dl = GER[sp]
            T = dk.Q.map(TQ).values
            out = []
            for E, M, col in [(3.5, 1.0, "bed"), (3.5, 0.5, "bed"), (4.2, 1.0, "total_food")]:
                Rp = rho * M * np.exp(dl * T) * dk.L.values ** lam * E ** -0.85
                ration = 24 * Rp * np.sqrt(dk[col].values)            # g/d
                cmax = np.array([0.099 * wt ** -0.195 * kitchell_f(t) * 4.184 / E for wt, t in zip(dk.W, T)]) * dk.W.values
                out.append(np.average(ration, weights=w) / np.average(cmax, weights=w))
            s += f" | ration/Cmax: bed soft {out[0]:.2f}, bed armoured {out[1]:.2f}, all food {out[2]:.2f}"
        print(s)
