"""SMS 2023 key run, 2013-22: stock-level biomass budget of cod (16) and haddock (18).
Per stage (J = ages 0-1, A = 2+), biomass-weighted annual rates from quarterly values:
M1, M2, F, Z (instantaneous, x4 from quarterly), P = 4 ln(w_next/w) biomass-weighted (as closure_249),
recruit biomass R (age 0 Q3 haddock, age 1 Q1 cod, as closure_249), stock trend dlnB/dt."""
import sys, numpy as np, pandas as pd
S = pd.read_csv(sys.argv[1], sep=r"\s+")
for c in S.columns:
    S[c] = pd.to_numeric(S[c], errors="coerce")
S["B"] = S["N.bar"] * S.west
Y0, Y1 = 2013, 2022
rec = {16: (1, 1), 18: (0, 3)}
for sp, name in ((16, "cod"), (18, "haddock")):
    d = S[(S["Species.n"] == sp)]
    w = d.groupby(["Year", "Quarter", "Age"]).west.mean()
    out = {}
    for stage, sel in (("J", lambda a: a <= 1), ("A", lambda a: a >= 2), ("all", lambda a: a >= 0)):
        dd = d[(d.Year >= Y0) & (d.Year <= Y1) & d.Age.map(sel)]
        Bt = dd.B.sum()
        r = {k: float((dd[k] * dd.B).sum() / Bt * 4) for k in ("M1", "M2", "F", "Z")}
        # quarterly rates in SMS summary are per quarter? check Z == M+F
        pg, pb = 0.0, 0.0
        for _, row in dd.iterrows():
            y, q, a = int(row.Year), int(row.Quarter), int(row.Age)
            nxt = (y, q + 1, a) if q < 4 else (y + 1, 1, a + 1)
            if nxt in w.index and row.west > 0 and w[nxt] > 0:
                pg += 4 * np.log(w[nxt] / row.west) * row.B; pb += row.B
        r["P"] = pg / pb
        r["Bshare"] = Bt
        out[stage] = r
    tot = out["all"]["Bshare"]
    a, q = rec[sp]
    R = d[(d.Age == a) & (d.Quarter == q) & (d.Year >= Y0) & (d.Year <= Y1)].groupby("Year").B.sum().mean()
    Bmean = d[(d.Year >= Y0) & (d.Year <= Y1)].groupby(["Year", "Quarter"]).B.sum().mean()
    annual = d[d.Quarter == 1].groupby("Year").B.sum()
    tr = np.polyfit(range(Y0, Y1 + 1), np.log(annual.loc[Y0:Y1].values), 1)[0]
    jb = out["J"]["Bshare"] / tot
    print(f"\n{name}: stock J/B {jb:.3f}, mean B {Bmean:,.0f} t, recruits (age {a} Q{q}) {R:,.0f} t/yr -> R/B {R/Bmean:.3f}; Q1 trend dlnB/dt {tr:+.3f}")
    print("  stage    M1     M2      F      Z      P    P-Z")
    for st in ("J", "A", "all"):
        r = out[st]
        print(f"  {st:4s}  {r['M1']:.3f}  {r['M2']:.3f}  {r['F']:.3f}  {r['Z']:.3f}  {r['P']:.3f}  {r['P']-r['Z']:+.3f}")
    print(f"  stock budget P - Z + R/B = {out['all']['P']-out['all']['Z']+R/Bmean:+.3f} vs trend {tr:+.3f}")
    for jbox in (0.15,):
        z = jbox * out["J"]["Z"] + (1 - jbox) * out["A"]["Z"]; p = jbox * out["J"]["P"] + (1 - jbox) * out["A"]["P"]
        m1 = jbox * out["J"]["M1"] + (1 - jbox) * out["A"]["M1"]; m2 = jbox * out["J"]["M2"] + (1 - jbox) * out["A"]["M2"]
        f = jbox * out["J"]["F"] + (1 - jbox) * out["A"]["F"]
        print(f"  at box J/B {jbox}: M1 {m1:.3f} M2 {m2:.3f} F {f:.3f} Z {z:.3f} P {p:.3f} P-Z {p-z:+.3f}")
