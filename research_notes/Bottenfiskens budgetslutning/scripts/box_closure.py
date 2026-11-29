"""Box budget of cod and haddock on ONE basis (summary.md section 6).

Usage: python3 -I box_closure.py <cpue_age_all.csv.gz> <sms summary.out> [Y0 Y1]

Box biomass at age and quarter on the SMS basis: b_{a,q} = r_{a,q'} B_{a,q}, where
- B is SMS stock biomass (N.bar x west);
- r is the pooled GOV density ratio unit / STOCK (catchability at age cancels), from Q1 for
  quarters 1-2 and from Q3 for quarters 3-4;
- GOV Age_6 is the 6+ plus group, so r_6 is used for SMS ages 6-10.
Every rate is weighted by the all-quarter composition (as closure_249.growth): P from cohort weight
at age, and M1, M2, F, Z, all annual.

E per stage (J = ages 0-1, A = 2+) is WP2's central value (migration.md section 4): haddock 1.2 / 0.1,
cod 0 / 0.3; E is 0 in the STOCK null test.

The import is the recruit-stage standing biomass (haddock age 0 Q3, cod age 1 Q1) x r at that
stage, per year, the convention of sms_budget.py and closure_249.

net = I/B + P - Z - E. STOCK (r = 1, E = 0) must reproduce sms_budget.py's stock budget: the null
test of the weighting.
"""
import sys

import numpy as np
import pandas as pd

src, sms = sys.argv[1:3]
Y0, Y1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2001, 2022)
ALL = {126436: ("cod", 16, (1, 1), (0.0, 0.3)), 126437: ("haddock", 18, (0, 3), (1.2, 0.1)),
       126438: ("whiting", 17, (1, 1), (0.2, 0.3)), 126417: ("herring", 21, (1, 1), (0.0, 0.6)),
       126444: ("norway_pout", 24, (1, 1), (0.7, 0.6)), 126425: ("sprat", 25, (1, 1), (0.1, 0.6))}
WANT = sys.argv[5].split(",") if len(sys.argv) > 5 else ["cod", "haddock"]
SP = {k: v for k, v in ALL.items() if v[0] in WANT}
AMAX, GMAX = 10, 6

d = pd.read_csv(src)
d = d[(d.Gear.astype(str).str.strip() == "GOV") & d.AphiaID.isin(SP) & d.Year.between(Y0, Y1)
      & d.Quarter.isin([1, 3])].copy()
cols = [f"Age_{a}" for a in range(GMAX + 1)]
d[cols] = d[cols].astype(float).fillna(0.0)
d["rect"] = d.SubArea.astype(str).str.strip()
d["haul"] = list(zip(d.Year, d.Quarter, d.Ship.astype(str).str.strip(), d.HaulNo,
                     d.ShootLat.round(4), d.ShootLon.round(4)))
d = d.drop_duplicates(["haul", "AphiaID"])
masks = {"BOX": (d.ShootLat >= 57.81) & (d.ShootLat <= 58.31) & (d.ShootLon >= 10.07) & (d.ShootLon <= 11.15),
         "SKA50": (d.Area == 8) & (d.Depth >= 50), "STOCK": d.Area.between(1, 9)}
IDX = {u: (d[m].groupby(["AphiaID", "Year", "Quarter"])[cols].mean() if u == "BOX" else
           d[m].groupby(["AphiaID", "Year", "Quarter", "rect"])[cols].mean().groupby(level=[0, 1, 2]).mean())
       for u, m in masks.items()}

S = pd.read_csv(sms, sep=r"\s+")
for c in S.columns:
    S[c] = pd.to_numeric(S[c], errors="coerce")
S = S[S.Year.between(Y0, Y1)].copy()
S["B"] = S["N.bar"] * S.west


def ratio(u, aph, q):
    if u == "STOCK":
        return np.ones(AMAX + 1)
    bi, si = IDX[u].xs(aph, level=0).xs(q, level=1), IDX["STOCK"].xs(aph, level=0).xs(q, level=1)
    yrs = bi.index.intersection(si.index)
    r = (bi.loc[yrs, cols].sum() / si.loc[yrs, cols].sum()).values
    return np.concatenate([r, np.repeat(r[GMAX], AMAX - GMAX)])


print(f"years {Y0}-{Y1} (SMS to {int(S.Year.max())})")
for aph, (name, spn, (ra, rq), (eJ, eA)) in SP.items():
    s = S[S["Species.n"] == spn]
    w = s.groupby(["Year", "Quarter", "Age"]).west.mean()
    print(f"\n{name}: E_J {eJ}, E_A {eA} (WP2 central)")
    print("  unit   J/B    P      Z    (M1   M2    F)    E     I/B    net")
    for u in ("STOCK", "BOX", "SKA50"):
        r = {q: ratio(u, aph, q) for q in (1, 3)}
        rq_of = {1: r[1], 2: r[1], 3: r[3], 4: r[3]}
        x = s.copy()
        x["b"] = [row.B * rq_of[int(row.Quarter)][int(row.Age)] for row in x.itertuples()]
        x["b"] = x["b"].fillna(0.0)
        bt = x.b.sum()
        vals = {k: float((x[k] * x.b).sum() / bt * 4) for k in ("M1", "M2", "F", "Z")}
        g, gb = 0.0, 0.0
        for row in x.itertuples():
            y, q, a = int(row.Year), int(row.Quarter), int(row.Age)
            nxt = (y, q + 1, a) if q < 4 else (y + 1, 1, min(a + 1, AMAX))
            if nxt in w.index and row.west > 0 and w[nxt] > 0 and row.b > 0:
                g += 4 * np.log(w[nxt] / row.west) * row.b
                gb += row.b
        P = g / gb
        jb = x[x.Age <= 1].b.sum() / bt
        E = 0.0 if u == "STOCK" else jb * eJ + (1 - jb) * eA
        rec = x[(x.Age == ra) & (x.Quarter == rq)].groupby("Year").b.sum().mean()
        Bm = x.groupby(["Year", "Quarter"]).b.sum().mean()
        IB = rec / Bm
        net = IB + P - vals["Z"] - E
        print(f"  {u:6s} {jb:.2f}  {P:.3f}  {vals['Z']:.3f} ({vals['M1']:.2f} {vals['M2']:.2f} {vals['F']:.2f})"
              f"  {E:.3f}  {IB:.3f}  {net:+.3f}")
    ann = s[s.Quarter == 1].groupby("Year").B.sum()
    print(f"  SMS stock Q1 trend {np.polyfit(ann.index, np.log(ann.values), 1)[0]:+.3f} /yr")
