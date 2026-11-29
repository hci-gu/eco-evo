"""The box's age structure on one basis (summary.md 5.1).

Usage: python3 -I box_age_basis.py <cpue_age_all.csv.gz> <sms summary.out> [Y0 Y1]

Units as WP2 (Bestandsreglering scripts/mig_cohort_rates.py): BOX = GOV hauls inside the grid
(haul mean), STOCK = roundfish areas 1-9 (mean of rectangle means). Ages 0-10, GOV ages >= 10
pooled into 10 (SMS's oldest age).

Bases:
  SMS basis  box biomass at age b_a ~ r_a B_a: r_a = pooled box / stock density ratio at age
             (catchability at age cancels), B_a = SMS stock biomass at age (N.bar x west), same
             quarter and years.
  GOV q 1    b_a ~ box GOV numbers per hour at age x SMS weight at age (every age caught alike;
             the library's J/B 0.15 basis is GOV biomass at q 1).
On the SMS basis, also:
  P_a, Z_a, M1/M2/F_a  SMS annual rates at age (quarterly, biomass-weighted within the age over
                       the year's four quarters);
  E_a  steady-state net emigration from the profile, ln(r_a / r_{a+1}) per year (Q1 profile for
       ages >= 1, Q3 for age 0 -> 1); the plus group takes the mean of ages 5-9;
  I/B  r_rec B_rec / sum_a r_a B_a (recruit stage as closure_249: haddock age 0 Q3, cod age 1 Q1),
       scale-free.
  net = I/B + P - Z - E, a consistency check of the basis (0 up to non-stationarity and noise),
        not a test of the box.
"""
import sys

import numpy as np
import pandas as pd

src, sms = sys.argv[1:3]
Y0, Y1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2013, 2022)
UNIT = sys.argv[5] if len(sys.argv) > 5 else "BOX"
SP = {126436: ("cod", 16, (1, 1)), 126437: ("haddock", 18, (0, 3))}
AMAX = 10

d = pd.read_csv(src)
d = d[(d.Gear.astype(str).str.strip() == "GOV") & d.AphiaID.isin(SP) & d.Year.between(Y0, Y1)
      & d.Quarter.isin([1, 3])].copy()
ages = [f"Age_{a}" for a in range(16)]
d[ages] = d[ages].astype(float).fillna(0.0)
d["A10"] = d[[f"Age_{a}" for a in range(10, 16)]].sum(axis=1, min_count=1)
cols = [f"Age_{a}" for a in range(10)] + ["A10"]
d["rect"] = d.SubArea.astype(str).str.strip()
d["haul"] = list(zip(d.Year, d.Quarter, d.Ship.astype(str).str.strip(), d.HaulNo,
                     d.ShootLat.round(4), d.ShootLon.round(4)))
d = d.drop_duplicates(["haul", "AphiaID"])
box = (d.ShootLat >= 57.81) & (d.ShootLat <= 58.31) & (d.ShootLon >= 10.07) & (d.ShootLon <= 11.15)
if UNIT == "SKA50":
    box = (d.Area == 8) & (d.Depth >= 50)
stock = d.Area.between(1, 9)
BOXI = (d[box].groupby(["AphiaID", "Year", "Quarter"])[cols].mean() if UNIT == "BOX" else
        d[box].groupby(["AphiaID", "Year", "Quarter", "rect"])[cols].mean().groupby(level=[0, 1, 2]).mean())
STI = d[stock].groupby(["AphiaID", "Year", "Quarter", "rect"])[cols].mean().groupby(level=[0, 1, 2]).mean()

S = pd.read_csv(sms, sep=r"\s+")
for c in S.columns:
    S[c] = pd.to_numeric(S[c], errors="coerce")
S = S[S.Year.between(Y0, Y1)].copy()
S["B"] = S["N.bar"] * S.west

print(f"unit {UNIT}, years {Y0}-{Y1}; hauls per survey (median):",
      int(d[box].groupby(["Year", "Quarter"]).haul.nunique().median()))
for aph, (name, spn, (ra, rq)) in SP.items():
    s = S[S["Species.n"] == spn]
    w = s.groupby(["Year", "Quarter", "Age"]).west.mean()
    # annual rates at age (quarterly x 4, biomass-weighted over the year's quarters)
    rate = {}
    for a in range(AMAX + 1):
        x = s[s.Age == a]
        Bt = x.B.sum()
        r = {k: float((x[k] * x.B).sum() / Bt * 4) for k in ("M1", "M2", "F", "Z")}
        g, gb = 0.0, 0.0
        for _, row in x.iterrows():
            y, q = int(row.Year), int(row.Quarter)
            nxt = (y, q + 1, a) if q < 4 else (y + 1, 1, min(a + 1, AMAX))
            if nxt in w.index and row.west > 0 and w[nxt] > 0:
                g += 4 * np.log(w[nxt] / row.west) * row.B
                gb += row.B
        r["P"] = g / gb if gb > 0 else np.nan
        rate[a] = r
    prof = {}
    for q in (1, 3):
        bi = BOXI.xs(aph, level=0).xs(q, level=1)
        si = STI.xs(aph, level=0).xs(q, level=1)
        yrs = bi.index.intersection(si.index)
        ratio = (bi.loc[yrs, cols].sum() / si.loc[yrs, cols].sum()).values
        Bq = s[s.Quarter == q].groupby("Age").B.mean().reindex(range(AMAX + 1)).values
        wq = s[s.Quarter == q].groupby("Age").west.mean().reindex(range(AMAX + 1)).values
        nbox = bi.loc[yrs, cols].mean().values
        prof[q] = dict(ratio=ratio, B=Bq, w=wq, nbox=nbox, years=len(yrs))
    print(f"\n{name} ({prof[1]['years']} Q1 / {prof[3]['years']} Q3 survey years)")
    print("  age  r_Q1   r_Q3   B_SMS(Q1) t   P      Z    | E_a (profile)")
    r1, r3 = prof[1]["ratio"], prof[3]["ratio"]
    E = np.full(AMAX + 1, np.nan)
    if r3[0] > 0 and r1[1] > 0:
        E[0] = np.log(r3[0] / r1[1]) / 0.5    # Aug age 0 -> Feb age 1
    for a in range(1, AMAX):
        if r1[a] > 0 and r1[a + 1] > 0:
            E[a] = np.log(r1[a] / r1[a + 1])
    E[AMAX] = np.nanmean(E[5:AMAX])
    for a in range(AMAX + 1):
        print(f"  {a:3d}  {r1[a]:5.2f}  {r3[a]:5.2f}  {prof[1]['B'][a]:11,.0f}  {rate[a]['P']:5.2f}  "
              f"{rate[a]['Z']:5.2f} | {E[a]:+.2f}")
    for lab, q in (("Q1", 1), ("Q3", 3)):
        p = prof[q]
        b_sms = np.nan_to_num(p["ratio"] * p["B"])
        b_gov = np.nan_to_num(p["nbox"] * p["w"])
        out = []
        for basis, b in (("SMS basis", b_sms), ("GOV q 1", b_gov)):
            jb = b[:2].sum() / b.sum()
            Pg = sum(b[a] * rate[a]["P"] for a in range(AMAX + 1)) / b.sum()
            Zg = sum(b[a] * rate[a]["Z"] for a in range(AMAX + 1)) / b.sum()
            Eg = sum(b[a] * np.nan_to_num(E[a]) for a in range(AMAX + 1)) / b.sum()
            m1 = sum(b[a] * rate[a]["M1"] for a in range(AMAX + 1)) / b.sum()
            m2 = sum(b[a] * rate[a]["M2"] for a in range(AMAX + 1)) / b.sum()
            f = sum(b[a] * rate[a]["F"] for a in range(AMAX + 1)) / b.sum()
            out.append((basis, jb, Pg, Zg, Eg, m1, m2, f, b))
        for basis, jb, Pg, Zg, Eg, m1, m2, f, b in out:
            line = (f"  {lab} {basis:9s}: J/B {jb:.2f}  P {Pg:.3f}  Z {Zg:.3f} (M1 {m1:.2f} M2 {m2:.2f} "
                    f"F {f:.2f})  E {Eg:+.3f}")
            if basis == "SMS basis":
                rp = prof[rq]
                IB = rp["ratio"][ra] * rp["B"][ra] / np.nansum(rp["ratio"] * rp["B"])
                line += f"  I/B {IB:.3f}  net {IB + Pg - Zg - Eg:+.3f}"
            print(line)
