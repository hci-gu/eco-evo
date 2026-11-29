"""Stage-specific M1 for the staged fish groups from SMS 2023 (2013-22).

Usage: python3 -I juvenile_m1.py <sms dir with partial_m2.out, summary.out, species_names.in>

For each prey stock and stage (J = ages 0-1, A = 2+), per year on the stage's biomass:
  M0     SMS residual M1 (biomass-weighted, quarterly x 4)
  M2_out partial M2 of the predators that are NOT model decision makers for that prey group (they belong
         in M1 by the library's convention, section 129.1): birds, grey seal, and predation from inside
         the prey's own model group (cannibalism and within-group fish predation; unchecked, section 160)
  M2_in  partial M2 of the predators the model has as pairs (shown for reference: the pairs carry these)
M1_stage = M0 + M2_out. Group values are weighted by the library member shares (members without SMS take
the group's SMS members' values).
"""
import sys

import numpy as np
import pandas as pd

d = sys.argv[1]
P = pd.read_csv(f"{d}/partial_m2.out", sep=r"\s+")
S = pd.read_csv(f"{d}/summary.out", sep=r"\s+")
for X in (P, S):
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
Y0, Y1 = 2013, 2022
P = P[P.Year.between(Y0, Y1)]
S = S[S.Year.between(Y0, Y1)].copy()
S["B"] = S["N.bar"] * S.west
names = [l.strip().strip("_") for l in open(f"{d}/species_names.in")][:27]
NAME = {i + 1: n for i, n in enumerate(names)}
NO = {v: k for k, v in NAME.items()}
B = S.set_index(["Year", "Quarter", "Species.n", "Age"]).B
P = P.join(B.rename("Bprey"), on=["Year", "Quarter", "Prey.no", "Prey.age"])
P["eaten"] = P["Part.M2"] * P.Bprey
P["pred"] = P["Predator.no"].map(NAME)

BIRDS = {"Fulmar", "Guillemot", "Her.Gull", "Kittiwake", "GBB.Gull", "Gannet", "Puffin", "Razorbill"}
# Model predator groups (decision makers with pairs on the prey group). Everything else -> M1.
MODEL = {
    "benthivorous_fish": {"Saithe", "Hake", "Whiting", "H.porpoise"},          # WC, whiting, porpoises (+ harbour seals, not in SMS)
    "whiting": {"Cod", "G.gurnards", "A.radiata", "Saithe", "Hake", "H.porpoise"},  # benthivores, WC, porpoises
    "planktivorous_fish": {"Saithe", "Hake", "Whiting", "Cod", "G.gurnards", "A.radiata", "Haddock",
                           "Mackerel", "N.horse.mac", "W.horse.mac", "H.porpoise"},
}
MEMBERS = {
    "benthivorous_fish": [("Haddock", 0.386), ("Cod", 0.314)],
    "whiting": [("Whiting", 1.0)],
    "planktivorous_fish": [("Herring", 0.554), ("Nor.pout", 0.35), ("Sprat", 0.021)],
}
print(f"SMS 2023 {Y0}-{Y1}: stage M1 = SMS M0 + partial M2 of predators outside the model's pairs (/yr on the stage's B)")
for grp, mem in MEMBERS.items():
    rows, wsum = [], sum(w for _, w in mem)
    print(f"\n{grp}  (model predators: {', '.join(sorted(MODEL[grp]))})")
    print("  member     stage  M0     M2_out  M2_in   M1 = M0 + M2_out   largest outside predators")
    acc = {"J": np.zeros(3), "A": np.zeros(3)}
    for sp, w in mem:
        n = NO[sp]
        s = S[S["Species.n"] == n]
        p = P[P["Prey.no"] == n]
        for st, sel in (("J", lambda a: a <= 1), ("A", lambda a: a >= 2)):
            ss = s[s.Age.map(sel)]
            Bt = ss.B.sum()
            m0 = float((ss.M1 * ss.B).sum() / Bt * 4)
            pp = p[p["Prey.age"].map(sel)]
            by = pp.groupby("pred").eaten.sum() / Bt * 4
            inn = float(by[[k for k in by.index if k in MODEL[grp]]].sum())
            out = float(by[[k for k in by.index if k not in MODEL[grp]]].sum())
            top = by[[k for k in by.index if k not in MODEL[grp]]].sort_values(ascending=False).head(4)
            print(f"  {sp:9s}  {st}     {m0:.3f}  {out:.3f}   {inn:.3f}   {m0 + out:.3f}            "
                  + ", ".join(f"{k} {v:.3f}" for k, v in top.items()))
            acc[st] += w / wsum * np.array([m0, out, inn])
    for st in ("J", "A"):
        m0, out, inn = acc[st]
        print(f"  GROUP      {st}     {m0:.3f}  {out:.3f}   {inn:.3f}   {m0 + out:.3f}")
