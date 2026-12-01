"""Single-stomach and haul-level evacuation rates of wild cod and whiting against lab Cmax
and against the model library's ceilings (ICES stomach database, on disk).

Question: do wild cod and whiting reach (or exceed) the lab Cmax at times, and how
variable is their intake? An Andersen et al. 2021 (ICES JMS 78:3615) style test for
the waters around the model box, with the Baltic as a large-n comparator.

Input (untrusted download, read only): the ICES stomach database already on disk,
  research_notes/"Födonivå och mättnad i fält"/data/A_ices_stomach/all/
Run: python3 -I scripts/C_ices_daily_ration.py PATH_TO_all_DIR > tables/C_ices_daily_ration_stdout.txt

Method (assumptions marked J):
- Records: single fish (Number == 1), StomachEmpty given, not regurgitated, every prey
  record weighed; a fed record with zero summed prey weight is dropped (not weighed).
  Excluding regurgitated stomachs biases the upper tail LOW (regurgitation is commonest
  in full stomachs) - J.
- Unit-error filter: stomach content > CAP % body weight dropped (CAP 20; sensitivity
  10 and none). The Baltic uploads hold records > 100 % BW (prior note
  "Bottenbytenas dygnsrytm" ices_diel_capacity.py).
- Body weight: the species length-weight fit on single-fish records (as the prior
  scripts), lengths = class midpoint.
- Evacuation (ICES WGSAM 2024 Table 3-7, generic square-root cylinder model, as in
  "Födonivå och mättnad i fält"/scripts/B_evacuation.py):
      R' = rho exp(delta T) L^lambda E^-0.85  (g/h),  r = 24 R' sqrt(S)  (g/d)
  r is the INSTANTANEOUS evacuation rate of the content found. In steady state it is the
  daily ration; for one fish it is an episodic rate (a meal above the sustained fill is
  not a day at Cmax). Prey energy E = 4.2 kJ/g (J; fish and soft prey), sensitivity
  E 5.5 (clupeids / sandeel; lowers r x 0.79 in g, raises it x 1.04 in kJ).
- Temperature: not in the database. Quarter means of the project's at_50m series
  (mareld2.yaml) for every region (J). Against the lab Cmax formulas the ratio is
  nearly T-free (GER and Cmax rise ~e^0.08 T alike, Andersen et al. 2021); against the
  library's fixed annual ceilings it is not.
- Denominators, kJ per kg fish per day:
    cod:     FB4 (Hansson et al. 1996) Cmax, prey 4.184 kJ/g; Jobling (1988) Cmax as used
             by Andersen et al. 2021 / Neuenfeldt et al. 2020; library benthivore ceiling
             26.18 MJ/t/tick x 4 = 104.7 (annual, bottom layer).
    whiting: Andersen & Riis-Vestergaard (2003) Wmax (sandeel 6.08 kJ/g); library
             whiting ceiling 31.34 x 4 = 125.4.
  x = r E / denominator. x > 1: the stomach holds more than the fill that sustains
  that Cmax (Essington et al. 2000's s > 1; Andersen et al. 2021's S > Smax).
- Haul level: hauls with >= 5 such fish of one species; haul mean of x = a local,
  short-term group feeding level (a model cell's biomass eats as a group).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPECIES = {126436: "cod", 126438: "whiting", 126437: "haddock"}
GER = {"cod": (0.00224, 1.30, 0.083), "haddock": (0.00191, 1.30, 0.083),
       "whiting": (0.00171, 1.35, 0.081)}  # rho, lambda, delta (WGSAM 2024 Table 3-7)
AT50 = [7.7, 7.2, 6.6, 6.6, 6.8, 7.2, 8.0, 8.5, 10.2, 11.7, 10.6, 9.3]  # mareld2.yaml
TQ = [sum(AT50[3 * q:3 * q + 3]) / 3 for q in range(4)]
LIB = {"cod": 26.18 * 4, "whiting": 31.34 * 4}  # kJ/kg/d (MJ/t/tick x 4 ticks/d)


def region(lat, lon):
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return None
    if 51.0 <= lat <= 62.0 and -4.0 <= lon <= 7.0:
        return "NorthSea"
    if 57.0 <= lat <= 59.5 and 7.0 < lon <= 11.5:
        return "Skagerrak"
    if 54.0 <= lat < 57.0 and 9.5 < lon <= 13.0:
        return "Kattegat"
    if 53.5 <= lat <= 60.0 and 13.0 < lon <= 24.0:
        return "Baltic"
    return None


def kitchell(T, CQ=2.41, CTO=13.7, CTM=21.0):
    V = (CTM - T) / (CTM - CTO)
    Z = math.log(CQ) * (CTM - CTO)
    Y = math.log(CQ) * (CTM - CTO + 2)
    X = Z ** 2 * (1 + (1 + 40 / Y) ** 0.5) ** 2 / 400
    return V ** X * math.exp(X * (1 - V))


def cod_fb4(W, T):
    return 0.099 * W ** -0.195 * kitchell(T) * 4184.0


def cod_jobling(W, T):
    return 0.223 * math.exp(0.104 * T - 0.000112 * T ** 3) * W ** 0.802 / (W / 1000.0)


def whiting_arv(L, T, W):
    return 0.00122 * L ** 2.28 * math.exp(0.076 * T) * 6.08 / (W / 1000.0)


def load(d):
    kw = dict(low_memory=False, on_bad_lines="skip")
    pred = pd.read_csv(d / "PredatorInformation.csv", **kw)
    prey = pd.read_csv(d / "PreyInformation.csv", **kw)
    haul = pd.read_csv(d / "HaulInformation.csv", **kw)
    pred["species"] = pd.to_numeric(pred.AphiaIDPredator, errors="coerce").map(SPECIES)
    pred = pred[pred.species.notna()].copy()
    haul["lat"] = pd.to_numeric(haul.ShootLat, errors="coerce")
    haul["lon"] = pd.to_numeric(haul.ShootLong, errors="coerce")
    haul["region"] = [region(a, b) for a, b in zip(haul.lat, haul.lon)]
    pred = pred.merge(haul[["tblHaulID", "region"]], on="tblHaulID", how="left")
    pred = pred[pred.region.notna()].copy()
    for c in ["Number", "StomachEmpty", "Regurgitated", "IndWgt", "Length", "Month"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    inc = pd.to_numeric(pred.MeasurementIncrement, errors="coerce").fillna(1.0)
    pred["L_cm"] = pred.Length + inc / 2.0
    pred["IndWgt"] = pred.IndWgt * np.where(
        pred.groupby(["species", "Year"]).IndWgt.transform("median") < 5.0, 1000.0, 1.0)
    fulton = 100.0 * pred.IndWgt / pred.Length ** 3
    ok = (pred.Number == 1) & (pred.Length >= 10) & fulton.between(0.5, 1.8)
    lw = {}
    for sp, g in pred[ok].groupby("species"):
        b, loga = np.polyfit(np.log(g.Length + 0.5), np.log(g.IndWgt), 1)
        lw[sp] = (math.exp(loga), b)
    pred["W"] = [lw[sp][0] * L ** lw[sp][1] for sp, L in zip(pred.species, pred.L_cm)]
    prey["Wt"] = pd.to_numeric(prey.Weight, errors="coerce")
    cont = prey.groupby("tblPredatorInformationID").Wt.agg(["sum", lambda s: s.isna().sum()])
    cont.columns = ["prey_g", "n_noW"]
    pred = pred.merge(cont, left_on="tblPredatorInformationID", right_index=True, how="left")
    pred["prey_g"] = pred.prey_g.fillna(0.0)
    pred["n_noW"] = pred.n_noW.fillna(0)
    keep = ((pred.Number == 1) & pred.StomachEmpty.notna() & (pred.Regurgitated.fillna(0) == 0)
            & (pred.n_noW == 0) & pred.Month.between(1, 12))
    keep &= ~((pred.StomachEmpty == 0) & (pred.prey_g <= 0))  # fed but not weighed
    keep &= np.where(pred.species == "whiting", pred.L_cm.between(15, 50), pred.L_cm.between(15, 120))
    pred = pred[keep].copy()
    pred.loc[pred.StomachEmpty == 1, "prey_g"] = 0.0
    pred["pct_bw"] = 100 * pred.prey_g / pred.W
    pred["quarter"] = ((pred.Month - 1) // 3 + 1).astype(int)
    pred["T"] = [TQ[q - 1] for q in pred.quarter]
    return pred, lw


def rates(df, E=4.2):
    out = df.copy()
    rp = np.array([GER[s][0] * math.exp(GER[s][2] * T) * L ** GER[s][1] * E ** -0.85
                   for s, T, L in zip(out.species, out["T"], out.L_cm)])
    out["r_kj_kg_d"] = 24 * rp * np.sqrt(out.prey_g) * E / (out.W / 1000.0)
    lab1, lab2, lib = [], [], []
    for s, W, L, T in zip(out.species, out.W, out.L_cm, out["T"]):
        if s == "cod":
            lab1.append(cod_fb4(W, T)); lab2.append(cod_jobling(W, T)); lib.append(LIB["cod"])
        elif s == "whiting":
            lab1.append(whiting_arv(L, T, W)); lab2.append(np.nan); lib.append(LIB["whiting"])
        else:  # haddock: cod FB4 x 1 (no haddock Cmax), library benthivore ceiling
            lab1.append(cod_fb4(W, T)); lab2.append(np.nan); lib.append(LIB["cod"])
    out["x_lab"] = out.r_kj_kg_d / np.array(lab1)
    out["x_lab2"] = out.r_kj_kg_d / np.array(lab2)
    out["x_lib"] = out.r_kj_kg_d / np.array(lib)
    return out


def tail(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    m = x.mean()
    return dict(n=len(x), mean=m, cv=x.std() / m if m > 0 else np.nan,
                p50=np.percentile(x, 50), p90=np.percentile(x, 90), p95=np.percentile(x, 95),
                p99=np.percentile(x, 99), max=x.max(), gt1=(x > 1).mean(), gt2=(x > 2).mean())


def fmt(d):
    if d.get("n", 0) == 0:
        return "n 0"
    return ("n {n:6d} mean {mean:5.2f} cv {cv:4.2f} p50 {p50:5.2f} p90 {p90:5.2f} p95 {p95:5.2f} "
            "p99 {p99:5.2f} max {max:6.2f} >1 {gt1:5.3f} >2 {gt2:5.3f}").format(**d)


def main(path):
    d = Path(path)
    raw, lw = load(d)
    print("length-weight fits (g, cm):", {k: (round(a, 5), round(b, 3)) for k, (a, b) in lw.items()})
    print("quarter temperatures (C):", [round(t, 2) for t in TQ])
    print("records kept (single fish, weighed, not regurgitated):")
    print(raw.groupby(["species", "region"]).size().to_string())
    for cap in (20.0, 10.0, None):
        df = raw if cap is None else raw[raw.pct_bw <= cap]
        df = rates(df)
        print("\n" + "#" * 100)
        print(f"# content cap {cap} % BW (None = no filter); prey E 4.2 kJ/g; x = evacuation rate / denominator")
        print("#" * 100)
        groups = [("cod", ["NorthSea", "Skagerrak", "Kattegat"], "NS+Sk+Kat"), ("cod", ["Baltic"], "Baltic"),
                  ("whiting", ["NorthSea", "Skagerrak", "Kattegat"], "NS+Sk+Kat"), ("whiting", ["Baltic"], "Baltic"),
                  ("haddock", ["NorthSea", "Skagerrak", "Kattegat"], "NS+Sk+Kat")]
        for sp, regs, lab in groups:
            g = df[(df.species == sp) & df.region.isin(regs)]
            if len(g) < 30:
                print(f"\n{sp} {lab}: n {len(g)} (< 30, not summarised)")
                continue
            print(f"\n== {sp} {lab}, single fish (empties included), empty share {(g.prey_g == 0).mean():.3f}")
            print("  vs lab (FB4 cod / ARV whiting / cod FB4 for haddock):", fmt(tail(g.x_lab)))
            if sp == "cod":
                print("  vs lab (Jobling 1988 cod):                       ", fmt(tail(g.x_lab2)))
            print("  vs library ceiling:                              ", fmt(tail(g.x_lib)))
            if cap == 20.0:
                for q, gq in g.groupby("quarter"):
                    if len(gq) >= 30:
                        print(f"    Q{q} lab: ", fmt(tail(gq.x_lab)))
                gl = g.copy()
                gl["Lc"] = pd.cut(gl.L_cm, [0, 30, 50, 200], right=False, labels=["<30", "30-49", ">=50"])
                for lc, gq in gl.groupby("Lc", observed=True):
                    if len(gq) >= 30:
                        print(f"    L {lc:>5s} lab: ", fmt(tail(gq.x_lab)))
            # haul level
            hh = g.groupby("tblHaulID").agg(n=("x_lab", "size"), x_lab=("x_lab", "mean"),
                                            x_lib=("x_lib", "mean"))
            hh = hh[hh.n >= 5]
            if len(hh) >= 10:
                print(f"  HAUL means (>= 5 fish; {len(hh)} hauls, median {int(hh.n.median())} fish/haul)")
                print("    vs lab:    ", fmt(tail(hh.x_lab)))
                print("    vs library:", fmt(tail(hh.x_lib)))
                # within-haul vs between-haul variability (lab ratio)
                gg = g[g.tblHaulID.isin(hh.index)]
                within = gg.groupby("tblHaulID").x_lab.std().mean()
                print(f"    mean within-haul SD {within:.2f}; between-haul SD of means {hh.x_lab.std():.2f}")
        if cap == 20.0:
            print("\n-- prey energy sensitivity (E 5.5 kJ/g; cap 20) --")
            df55 = rates(raw[raw.pct_bw <= 20.0], E=5.5)
            for sp, regs, lab in groups[:4]:
                g = df55[(df55.species == sp) & df55.region.isin(regs)]
                if len(g) >= 30:
                    print(f"  {sp} {lab} vs lab:", fmt(tail(g.x_lab)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
