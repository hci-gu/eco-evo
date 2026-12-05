"""Von Bertalanffy somatic growth of every water-column member at its box length composition.

Usage: <python with pyarrow> -I members_P.py <popgrowth.parquet> <pred_length_biomass.csv>
For each member: every FishBase v24.07 popgrowth row (Loo, K; rows marked 'doubtful' and duplicate (Loo, K) pairs dropped), G(L) = 3 K (Loo/L - 1) clipped at 0,
weighted by the member's box GOV biomass by 5-cm class (pooled Q1+Q3), then the median and range over rows.
Group value = biomass shares of the library member_species. A length-based route: no ages in the box, b = 3.
"""
import sys
import numpy as np
import pandas as pd

g = pd.read_parquet(sys.argv[1])
LB = pd.read_csv(sys.argv[2])
MEM = [("saithe", 1343, 0.797), ("spurdog", 139, 0.097), ("hake", 30, 0.048), ("anglerfish", 716, 0.027),
       ("ling", 33, 0.014), ("velvet belly", 687, 0.009), ("pollack", 34, 0.008)]
tot = {}
for name, code, share in MEM:
    rows = g[(g.SpecCode == code) & g.Loo.notna() & g.K.notna()]
    rows = rows[rows.Auxim.fillna("").str.lower() != "doubtful"].drop_duplicates(subset=["Loo", "K"])
    lb = LB[LB.common == name]
    if lb.empty:
        print(f"{name}: no box length data"); continue
    w = (lb.pooled / lb.pooled.sum()).values; L = (lb.L5 + 2.5).values
    vals = []
    for _, r in rows.iterrows():
        G = np.clip(3 * r.K * (r.Loo / L - 1), 0, None)
        vals.append(float((w * G).sum()))
    vals = np.array(vals)
    Lmed = float(np.interp(0.5, np.cumsum(w), L))
    print(f"{name:13s} share {share:.3f}: box biomass-median L {Lmed:5.1f} cm; FishBase rows {len(vals):3d}; "
          f"P median {np.median(vals):.3f} (p10 {np.percentile(vals, 10):.3f}, p90 {np.percentile(vals, 90):.3f})")
    tot[name] = (share, np.median(vals), np.percentile(vals, 10), np.percentile(vals, 90))
s = sum(v[0] for v in tot.values())
for k, i in (("median", 1), ("p10", 2), ("p90", 3)):
    print(f"group ({k} per member, shares renormalised over {s:.3f}): {sum(v[0] * v[i] for v in tot.values()) / s:.3f}")
others = {k: v for k, v in tot.items() if k != "saithe"}
so = sum(v[0] for v in others.values())
print(f"non-saithe members together (share {so:.3f}): median-weighted P {sum(v[0] * v[1] for v in others.values()) / so:.3f}")
