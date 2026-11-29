"""SMS 2023 (2013-22) partial M2 of model predators on a prey group, scaled to the box.

Usage: python3 -I sms_pair_m2.py <sms dir>

For each prey member and SMS predator, the stock-level partial M2 on the member's whole biomass, then scaled to the
box by the predator:prey biomass ratio, box over stock:
  M2_box = M2_stock x (B_pred,box / B_prey,box) / (B_pred,stock / B_prey,stock)
Box tonnes are the library's start biomass x member share (predator member shares as in the library). The stock
tonnes are SMS mean biomass. Stage composition differences are ignored (stated): a stock-J/B rate.
Model pairs: benthivores (cod, haddock as predators), water column (saithe, hake), whiting, mackerel.
"""
import sys

import pandas as pd

d = sys.argv[1]
P = pd.read_csv(f"{d}/partial_m2.out", sep=r"\s+")
S = pd.read_csv(f"{d}/summary.out", sep=r"\s+")
for X in (P, S):
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
P = P[P.Year.between(2013, 2022)]
S = S[S.Year.between(2013, 2022)].copy()
S["B"] = S["N.bar"] * S.west
names = [l.strip().strip("_") for l in open(f"{d}/species_names.in")][:27]
NO = {n: i + 1 for i, n in enumerate(names)}
NAME = {i + 1: n for i, n in enumerate(names)}
B = S.set_index(["Year", "Quarter", "Species.n", "Age"]).B
P = P.join(B.rename("Bprey"), on=["Year", "Quarter", "Prey.no", "Prey.age"])
P["eaten"] = P["Part.M2"] * P.Bprey
Bst = {n: S[S["Species.n"] == NO[n]].groupby(["Year", "Quarter"]).B.sum().mean() for n in
       ("Cod", "Haddock", "Whiting", "Saithe", "Mackerel", "Herring", "Nor.pout", "Sprat")}
# box tonnes (library start x member share)
BOX = {"Cod": 5500 * 0.314, "Haddock": 5500 * 0.386, "Whiting": 1605, "Saithe": 2220 * 0.797,
       "Mackerel": 3060 * 0.94, "Herring": 17000 * 0.554, "Nor.pout": 17000 * 0.35, "Sprat": 17000 * 0.021}
GROUPS = {"whiting": [("Whiting", 1.0)],
          "planktivorous_fish": [("Herring", 0.554), ("Nor.pout", 0.35), ("Sprat", 0.021)]}
PRED = {"benthivorous_fish": ["Cod", "Haddock"], "predatory_fish": ["Saithe"], "whiting": ["Whiting"],
        "mackerel": ["Mackerel"]}
print("SMS 2013-22 partial M2 on the prey's whole biomass: stock level, and scaled to the box predator:prey ratio")
for grp, mem in GROUPS.items():
    print(f"\nprey {grp}")
    tot = {}
    for sp, w in mem:
        p = P[P["Prey.no"] == NO[sp]]
        Bt = S[S["Species.n"] == NO[sp]].B.sum()
        for pg, preds in PRED.items():
            if pg == grp:
                continue
            m_st, m_box = 0.0, 0.0
            for pr in preds:
                m = float(p[p["Predator.no"] == NO[pr]].eaten.sum() / Bt * 4)
                scale = (BOX[pr] / BOX[sp]) / (Bst[pr] / Bst[sp])
                m_st += m
                m_box += m * scale
                print(f"  {sp:9s} <- {pr:9s} ({pg:18s}) stock {m:.4f}  box/stock ratio x{scale:.2f}  box {m * scale:.4f}")
            tot[pg] = tot.get(pg, 0.0) + w / sum(x for _, x in mem) * m_box
    print("  GROUP (member-weighted, box): " + ", ".join(f"{k} {v:.4f}" for k, v in tot.items()))
