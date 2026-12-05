"""Somatic production P (per tonne per year) of saithe at the box's size composition, four routes.

Usage: python3 -I saithe_P.py <SMS summary.out> <pred_length_biomass.csv> <fishbase popgrowth parquet or ->
Inputs (prior downloads, read only):
  SMS: ICES WGSAM North Sea key run 2023 summary.out (species 19 = saithe; west = stock mean weight at age
       by quarter, kg; Lsea = length in the sea, mm; N.bar thousands).
  Box: NS-IBTS GOV long-run (2001-25) saithe biomass by 5-cm length class in the box, Q1, Q3, pooled
       ("Fiskgrupper i rutan"/predators/tables/pred_length_biomass.csv).
Routes:
  B2 as B but each box length class takes the SMS age whose Q3 Lsea brackets it (no L-W relation);
  A  the section 250 number: SMS 2+ quarterly log-growth weighted by STOCK biomass (closure_249.py), 2013-22;
  B  SMS weight-at-age growth (Q3 -> Q3 next year, cohort-followed) interpolated to each box length class's
     weight (length-weight W = a L^b, FishBase-type a 0.0093 g, b 3.0 [J]) and weighted by box biomass;
  C  von Bertalanffy, G(L) = b K (Linf / L - 1), FishBase saithe parameter sets, weighted by box biomass;
  D  SMS Lsea growth (3 ln(L_{a+1}/L_a)), same weighting as B.
Also: presence-weighted (per tonne present) quarter growth, using the library outside_season (quarter means).
Nothing here reads model output.
"""
import sys
import numpy as np
import pandas as pd

sms, lenb = sys.argv[1], sys.argv[2]
S = pd.read_csv(sms, sep=r"\s+")
S = S[S["Species.n"] == 19].copy()
for c in ("west", "N.bar", "Lsea"):
    S[c] = pd.to_numeric(S[c], errors="coerce")
S["B"] = S["N.bar"] * S["west"]

def period(y0, y1):
    return S[(S.Year >= y0) & (S.Year <= y1)]

# ---- A: closure_249 reproduction
def route_A(d):
    w = d.groupby(["Year", "Quarter", "Age"]).west.mean(); b = d.groupby(["Year", "Quarter", "Age"]).B.sum()
    num = den = 0.0
    for (y, q, a), wv in w.items():
        if a < 2:
            continue
        nxt = (y, q + 1, a) if q < 4 else (y + 1, 1, a + 1)
        if nxt in w.index and wv > 0 and w[nxt] > 0:
            num += 4 * np.log(w[nxt] / wv) * b[(y, q, a)]; den += b[(y, q, a)]
    return num / den

# ---- per-age annual growth Q3 -> Q3 (cohort followed), mean over years
def age_growth(d):
    w = d[d.Quarter == 3].groupby(["Year", "Age"]).west.mean()
    L = d[d.Quarter == 3].groupby(["Year", "Age"]).Lsea.mean()
    out = {}
    for a in range(0, 10):
        gw, gl, ww = [], [], []
        for y in sorted(set(i[0] for i in w.index)):
            if (y, a) in w.index and (y + 1, a + 1) in w.index:
                gw.append(np.log(w[(y + 1, a + 1)] / w[(y, a)])); ww.append(np.sqrt(w[(y + 1, a + 1)] * w[(y, a)]))
                gl.append(3 * np.log(L[(y + 1, a + 1)] / L[(y, a)]))
        if gw:
            out[a] = dict(G_w=np.mean(gw), G_L=np.mean(gl), W_mid=np.mean(ww), W_q3=w.xs(a, level=1).mean(),
                          L_q3=L.xs(a, level=1).mean() / 10)
    return pd.DataFrame(out).T

LB = pd.read_csv(lenb)
LB = LB[LB.common == "saithe"].copy()
LB["Lmid"] = LB.L5 + 2.5
a_lw, b_lw = 0.0093, 3.0                      # g, cm  [J: FishBase-type saithe L-W]
LB["W"] = a_lw * LB.Lmid ** b_lw / 1000.0     # kg

def box_weight(col, f):
    w = LB[col] / LB[col].sum()
    return float((w * f).sum())

for y0, y1 in ((2013, 2022), (2000, 2022), (1991, 2022)):
    d = period(y0, y1)
    ag = age_growth(d)
    print(f"\n=== SMS saithe {y0}-{y1}")
    print(f"A  stock-biomass-weighted 2+ quarterly growth (closure_249 form): P = {route_A(d):.3f} /yr")
    print("   per age (Q3 -> Q3 next year): G_w from west, G_L = 3 ln(L ratio) from Lsea; W at Q3 kg; L at Q3 cm")
    print(ag.round(3).to_string())
    # B: interpolate G_w on ln W_mid
    lw = np.log(ag.W_mid.values); gw = ag.G_w.values; gl = ag.G_L.values
    GB = np.interp(np.log(LB.W.values), lw, gw)
    GD = np.interp(np.log(LB.W.values), lw, gl)
    # B2: map box length to age by the SMS Lsea at Q3 (mid-interval length), G_w of that age
    lmid = (ag.L_q3.values[:-1] + ag.L_q3.values[1:]) / 2   # length midway between age a and a+1 at Q3
    GB2 = np.interp(LB.Lmid.values, lmid, gw[:-1])
    for col in ("q3", "pooled", "q1"):
        print(f"B  box {col:6s} biomass-weighted SMS weight growth (W by L-W): P = {box_weight(col, GB):.3f} /yr"
              f" | B2 (age by Lsea): {box_weight(col, GB2):.3f} | D  Lsea length growth: {box_weight(col, GD):.3f} /yr")
    big = (LB.Lmid >= 45).values
    print(f"   box fish >= 45 cm only (share {LB.loc[big, 'q3'].sum() / LB.q3.sum():.2f} of Q3 biomass): "
          f"B {float((LB.q3[big] * GB[big]).sum() / LB.q3[big].sum()):.3f}, B2 "
          f"{float((LB.q3[big] * GB2[big]).sum() / LB.q3[big].sum()):.3f}")

# ---- C: von Bertalanffy sets
VB = [(87.7, 0.211, "63N 150 m, males"), (106.0, 0.14, "ref 719"), (107.0, 0.19, "Norwegian Sea"),
      (120.0, 0.15, "66N 17W tagging"), (128.0, 0.13, "66N 17W"), (101.0, 0.196, "Faroe Bank otoliths"),
      (118.0, 0.17, "ref 967"), (136.5, 0.0975, "Norwegian Sea Lmax/Lm/tm"), (106.0, 0.17, "NW Atlantic")]
if len(sys.argv) > 3 and sys.argv[3] != "-":
    print("\n(FishBase popgrowth parquet given: sets above are its Pollachius virens rows, typed in)")
print("\n=== C  von Bertalanffy G(L) = 3 K (Linf/L - 1), box biomass-weighted (L < Linf only)")
for Linf, K, lab in VB:
    G = np.clip(3 * K * (Linf / LB.Lmid.values - 1), 0, None)
    print(f"   Linf {Linf:6.1f} K {K:.3f} ({lab:28s}): q3 {box_weight('q3', G):.3f}  pooled {box_weight('pooled', G):.3f}")

# ---- presence weighting of quarterly growth (per tonne present), SMS 2013-22, ages 3-6
season = [0.2159, 0.1619, 0.2339, 0.5217, 0.9715, 1.4933, 1.7991, 1.7991, 1.7811, 1.5292, 0.9715, 0.5217]
pq = np.array([np.mean(season[3 * i:3 * i + 3]) for i in range(4)]); pq = pq / pq.mean()
d = period(2013, 2022)
w = d.groupby(["Quarter", "Age"]).west.mean()
print(f"\n=== presence by quarter (library outside_season, mean 1): {np.round(pq, 3)}")
for a in range(2, 9):
    g = [np.log(w[(q + 1, a)] / w[(q, a)]) if q < 4 else np.log(w[(1, a + 1)] / w[(4, a)]) for q in (1, 2, 3, 4)]
    print(f"   age {a}: quarterly log growth {np.round(g, 3)}; annual {sum(g):.3f}; per tonne present "
          f"{4 * np.dot(pq, g) / 4:.3f} x4 -> {np.dot(pq, g):.3f}")
