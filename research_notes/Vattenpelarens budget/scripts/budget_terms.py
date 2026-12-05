"""The water column's three budget terms on one basis, from field inputs only (2026-12-04).

Usage (from research_notes/): python3 -I "Vattenpelarens budget/scripts/budget_terms.py" \
    <SMS summary.out> <pred_length_biomass.csv> <alewijnse_master_data.csv> <FB4_Parameters_official.csv>
Library values are typed in below (fgconfig/fg_library.yaml predatory_fish, mareld2.yaml at_50m) and the model
budget numbers are those of research_notes/"Mötestakt ur magar"/rule348/acceptance/cost_vs_ration.md; nothing
here reads model output or fits anything to it.
Units: MJ per tonne per year unless stated; 1 mg O2/kg/h = 119.1 MJ/t/yr = 0.0816 MJ/t/tick (13.6 J/mg O2).
"""
import csv
import math
import sys

import numpy as np
import pandas as pd

sms, lenb, ale, fb4 = sys.argv[1:5]
MGKGH = 13.6e-3 * 24 * 365          # MJ/t/yr per mg O2/kg/h
TICK = 1460.0

# ---------------- library / model budget (typed in) ----------------
RM, FC, Q10, SDA = 3.29, 2.14, 2.3, 0.12
QB, INCOME, P, EC, ME, FILL, GAM = 2.83, 11104.0, 0.42, 4180.0, 2000.0, 0.71, 19.0
KEPT = INCOME / QB                   # kept energy per tonne eaten (assimilated - SDA)
GROSS = KEPT / 0.68                  # cost_vs_ration: kept/gross 0.68
PRICE = EC + FILL * ME
cost = RM * TICK * FC; growth = P * PRICE; need = cost + growth + GAM
print("== 0. Model budget at the field ration (library 348, reproduced)")
print(f"   income {INCOME:.0f} (Q/B {QB} x kept {KEPT:.0f} MJ/t; gross {GROSS:.0f} MJ/t)  cost {cost:.0f}  growth {growth:.0f}"
      f"  gametes {GAM:.0f}  need {need:.0f}  need/income {need / INCOME:.3f}")
print(f"   single-term closures: Q/B {need / KEPT:.3f} | feeding_cost {(INCOME - growth - GAM) / (RM * TICK):.3f} | "
      f"P {(INCOME - cost - GAM) / PRICE:.3f} /yr (P = 0 still leaves need/income {(cost + GAM) / INCOME:.3f})")
sda_y = SDA * QB * GROSS
print(f"   model FMR incl. SDA at the field ration: activity {cost:.0f} + SDA {sda_y:.0f} = {cost + sda_y:.0f} MJ/t/yr"
      f" = {(cost + sda_y) / MGKGH:.1f} mg O2/kg/h at the at_50m annual mean 8.37 C (activity part {cost / MGKGH:.1f})")

# ---------------- temperature and presence ----------------
at50 = np.array([7.7, 7.2, 6.6, 6.6, 6.8, 7.2, 8.0, 8.5, 10.2, 11.7, 10.6, 9.3])
# SHARK A17 (Skagerrak, 344 m station) monthly means at 150 and 200 m ("Sejens djupläge"/tables/hydro_by_depth_stdout.txt)
a17_150 = np.array([8.00, 7.29, 6.97, 6.93, 6.88, 7.05, 7.23, 7.39, 7.52, 7.76, 7.94, 8.52])
a17_200 = np.array([7.84, 7.18, 6.71, 6.81, 6.85, 7.04, 7.24, 7.35, 7.44, 7.67, 7.81, 8.14])
deep = (a17_150 + a17_200) / 2
pres = np.array([0.2159, 0.1619, 0.2339, 0.5217, 0.9715, 1.4933, 1.7991, 1.7991, 1.7811, 1.5292, 0.9715, 0.5217])
pres = pres / pres.mean()
def mult(T, Tref):
    return Q10 ** ((T - Tref) / 10)
Tref = at50.mean()
print("\n== 1. Temperature basis of the cost (Q10 2.3; RM is the SMR at the at_50m annual mean)")
print(f"   at_50m annual mean {Tref:.2f} C; presence-weighted {np.dot(pres, at50) / 12:.2f} C -> cost per tonne PRESENT "
      f"x{np.dot(pres, mult(at50, Tref)) / 12:.3f}")
print(f"   A17 150-200 m (adult saithe stand within ~35 m of 150-250 m beds): annual {deep.mean():.2f} C -> x{mult(deep, Tref).mean():.3f};"
      f" presence-weighted {np.dot(pres, deep) / 12:.2f} C -> x{np.dot(pres, mult(deep, Tref)) / 12:.3f}")

# ---------------- Q/B from SMS: stock, box age mix, presence ----------------
S = pd.read_csv(sms, sep=r"\s+")
S = S[(S["Species.n"] == 19) & (S.Year >= 2013) & (S.Year <= 2022)].copy()
for c in ("west", "N.bar", "ration", "Lsea"):
    S[c] = pd.to_numeric(S[c], errors="coerce")
S["C"] = S.ration * S["N.bar"]; S["B"] = S.west * S["N.bar"]
qa = S.groupby(["Quarter", "Age"])[["C", "B", "ration", "west", "Lsea"]].mean()
cb_qa = (qa.C / qa.B)                                       # C/B per quarter by age
stock_q = S.groupby("Quarter").C.sum() / S.groupby("Quarter").B.sum()
stock_annual = S.groupby("Year").C.sum().mean() / (S.groupby(["Year", "Quarter"]).B.sum().groupby("Year").mean().mean())
print("\n== 2. Q/B, SMS 2023 key run saithe 2013-22 (ration a W^b per quarter; no temperature term)")
print(f"   stock: annual C / mean B = {stock_annual:.2f}; per quarter C/B {np.round(stock_q.values, 3)}")
qp = np.array([pres[3 * i:3 * i + 3].mean() for i in range(4)])
print(f"   presence by quarter {np.round(qp, 3)}: stock C/B per tonne present = {4 * np.dot(qp, stock_q.values) / qp.sum():.2f}")
# box age mix by length (age whose Q3 Lsea brackets the 5-cm class, as saithe_P.py route B2)
LB = pd.read_csv(lenb); LB = LB[LB.common == "saithe"]; Lmid = (LB.L5 + 2.5).values
L3 = qa.xs(3, level=0).Lsea / 10
ages = L3.index.values; edges = (L3.values[:-1] + L3.values[1:]) / 2
box_age = {a: 0.0 for a in ages}
for col in ("q3", "pooled"):
    for a in ages: box_age[a] = 0.0
    w = (LB[col] / LB[col].sum()).values
    for L, ww in zip(Lmid, w):
        box_age[ages[np.searchsorted(edges, L)]] += ww
    cb_box_q = np.array([sum(box_age[a] * cb_qa[(q, a)] for a in ages if (q, a) in cb_qa.index) /
                         sum(box_age[a] for a in ages if (q, a) in cb_qa.index) for q in (1, 2, 3, 4)])
    print(f"   box age mix ({col}: " + ", ".join(f"{a}:{box_age[a]:.2f}" for a in ages if box_age[a] > 0.005) +
          f"): C/B per quarter {np.round(cb_box_q, 3)}; annual {cb_box_q.sum():.2f}; per tonne present "
          f"{4 * np.dot(qp, cb_box_q) / qp.sum():.2f}")
print("   per-age annual C/B (sum of quarters): " + ", ".join(
    f"{a}:{sum(cb_qa[(q, a)] for q in (1, 2, 3, 4) if (q, a) in cb_qa.index):.2f}" for a in ages if a >= 1))

# ---------------- empirical Q/B (Palomares & Pauly 1998) ----------------
print("\n== 3. Empirical Q/B, Palomares & Pauly 1998: log10 Q/B = 7.964 - 0.204 log10 Winf - 1.965 T' + 0.083 A")
for Winf in (11331, 16514):
    for T in (7.4, 8.4):
        for A in (1.3, 1.7, 2.2):
            tp = 1000 / (T + 273.15)
            print(f"   Winf {Winf} g, T {T} C, A {A}: Q/B {10 ** (7.964 - 0.204 * math.log10(Winf) - 1.965 * tp + 0.083 * A):.2f}")

# ---------------- otolith FMR (Alewijnse 2022 dataset; Chung 2019 cod calibration) ----------------
C0, K0 = 0.243, 8.80e-3
rows = [r for r in csv.DictReader(open(ale, encoding="utf-8", errors="replace")) if r["species"] == "Pollachius_virens"]
print("\n== 4. Otolith FMR, saithe (n 5, Celtic Sea shelf 50.25 N 8.5 W, 2010, outer edge; FMR includes SDA)")
vals = []
for r in rows:
    c, T, m = float(r["c_resp_mean"]), float(r["temp_mean"]), float(r["body_mass"])
    v = -math.log(1 - c / C0) / K0
    vals.append((v, T, m))
    print(f"   C_resp {c:.3f}  T {T:.1f} C  mass {m:.0f} g  VO2 {v:.0f} mg O2/kg/h")
sda_mg = sda_y / MGKGH
for Tbox, lab in ((Tref, "at_50m annual 8.37"), (deep.mean(), "A17 150-200 m annual")):
    for bexp in (0.0, -0.10, -0.20):
        fm = [v * Q10 ** ((Tbox - T) / 10) * (1200.0 / m) ** bexp for v, T, m in vals]
        mean = float(np.mean(fm))
        act = [(f - sda_mg) * MGKGH / (RM * mult(Tbox, Tref) * TICK) for f in fm]
        print(f"   at {lab} C, mass 1.2 kg (mass exponent {bexp:+.2f}): FMR {mean:.0f} ({min(fm):.0f}-{max(fm):.0f}) mg/kg/h"
              f" = {mean * MGKGH:.0f} MJ/t/yr; minus SDA {sda_mg:.1f} -> activity multiplier on RM at that T "
              f"{np.mean(act):.2f} ({min(act):.2f}-{max(act):.2f}); FMR / model FMR {mean * MGKGH / ((cost * mult(Tbox, Tref)) + sda_y):.2f}")

# ---------------- FB4 respiration analogues (Kitchell REQ 2) ----------------
print("\n== 5. FB4 respiration analogues at 1.2 kg (R = RA W^RB f(T) [g O2/g/d]; x ACT = routine) - ANALOGY")
def kitchell(T, RQ, RTO, RTM):
    V = (RTM - T) / (RTM - RTO); Z = math.log(RQ) * (RTM - RTO); Y = math.log(RQ) * (RTM - RTO + 2)
    X = (Z ** 2 * (1 + (1 + 40 / Y) ** 0.5) ** 2) / 400
    return V ** X * math.exp(X * (1 - V))
for r in csv.DictReader(open(fb4, encoding="utf-8", errors="replace")):
    nm = r["Species"].strip()
    if not (nm.startswith("North Sea cod") or nm.startswith("Walleye pollock (>400") or nm.startswith("Walleye pollock (adult")):
        continue
    RA, RB, RQ, RTO, RTM, ACT = (float(r[k]) for k in ("RA", "RB", "RQ", "RTO", "RTM", "ACT"))
    for T in (7.4, Tref):
        R = RA * 1200 ** RB * kitchell(T, RQ, RTO, RTM) * 1e6 / 24      # mg O2/kg/h
        print(f"   {nm:28s} T {T:.2f}: resting {R:5.1f} mg/kg/h = {R * MGKGH / TICK:.2f} MJ/t/tick ({R * MGKGH / TICK / (RM * mult(T, Tref)):.2f} x RM);"
              f" x ACT {ACT} = {R * ACT * MGKGH / TICK:.2f}")
print(f"   library RM 3.29 MJ/t/tick = {RM * TICK / MGKGH:.1f} mg O2/kg/h at 8.37 C")
