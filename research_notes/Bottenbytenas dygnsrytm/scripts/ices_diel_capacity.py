#!/usr/bin/env python3
"""ICES stomach database: (1) diel pattern of stomach content by haul time; (2) upper tail of
single-fish stomach content (% body weight) as a check on whether field stomachs reach capacity.

Supporting evidence only: the database is a subset of survey sampling not designed for diel work
(most hauls are daytime survey hauls; a haul time of exactly 1200 occurs in 956 hauls and is
treated as a placeholder and dropped). The time zone is not stated in the database (assumed UTC
or local; at 55-58 N the difference is 1-2 h). Input: the download already on disk in
research_notes/"Födonivå och mättnad i fält"/data/A_ices_stomach/all/ (fetched 2026-10-26).
Run: python3 -I scripts/ices_diel_capacity.py PATH_TO_all_DIR > tables/ices_diel_capacity_stdout.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPECIES = {126436: "cod", 126437: "haddock", 126438: "whiting", 127143: "plaice",
           127139: "dab", 127137: "long rough dab", 127141: "witch"}


def region(lat, lon):
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return None
    if 51.0 <= lat <= 62.0 and -4.0 <= lon <= 7.0:
        return "North Sea"
    if 57.0 <= lat <= 59.5 and 7.0 < lon <= 11.5:
        return "Skagerrak"
    if 54.0 <= lat < 57.0 and 9.5 < lon <= 13.0:
        return "Kattegat-Belts"
    if 53.5 <= lat <= 60.0 and 13.0 < lon <= 24.0:
        return "Baltic"
    return None


def main(d):
    d = Path(d)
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
    for c in ["Number", "StomachEmpty", "Regurgitated", "IndWgt", "Length", "Month", "Time"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    inc = pd.to_numeric(pred.MeasurementIncrement, errors="coerce").fillna(1.0)
    pred["L_cm"] = pred.Length + inc / 2.0
    pred["IndWgt"] = pred.IndWgt * np.where(
        pred.groupby(["species", "Year"]).IndWgt.transform("median") < 5.0, 1000.0, 1.0)
    # body weight: own record if single fish with plausible Fulton K, else species L-W fit
    fulton = 100.0 * pred.IndWgt / pred.Length ** 3
    ok = (pred.Number == 1) & (pred.Length >= 10) & fulton.between(0.5, 1.8)
    lw = {}
    for sp, g in pred[ok].groupby("species"):
        b, loga = np.polyfit(np.log(g.Length + 0.5), np.log(g.IndWgt), 1)
        lw[sp] = (np.exp(loga), b)
    fit = np.array([lw[s][0] * L ** lw[s][1] if s in lw else np.nan for s, L in zip(pred.species, pred.L_cm)])
    pred["bw"] = np.where(ok, pred.IndWgt, fit)
    bad = ((pred.species == "whiting") & (pred.L_cm > 60)) | ((pred.species == "cod") & (pred.L_cm > 150))
    pred = pred[~bad & pred.StomachEmpty.notna() & (pred.Number == 1)].copy()
    pred["Regurgitated"] = pred.Regurgitated.fillna(0)
    prey["W"] = pd.to_numeric(prey.Weight, errors="coerce")
    cont = prey.groupby("tblPredatorInformationID").W.agg(["sum", lambda s: s.isna().sum()])
    cont.columns = ["prey_g", "n_noW"]
    pred = pred.merge(cont, left_on="tblPredatorInformationID", right_index=True, how="left")
    pred["prey_g"] = pred.prey_g.fillna(0.0)
    pred["n_noW"] = pred.n_noW.fillna(0)
    nonempty = (pred.StomachEmpty == 0)
    # keep weighed records only (non-empty with all prey weighed and some weight); drop regurgitated
    keep = (pred.Regurgitated == 0) & (pred.n_noW == 0) & (~nonempty | (pred.prey_g > 0))
    pred = pred[keep & pred.bw.notna() & (pred.bw > 0)].copy()
    pred["pct"] = 100.0 * pred.prey_g / pred.bw
    pred["quarter"] = ((pred.Month - 1) // 3 + 1).astype("Int64")
    pred["Lclass"] = pd.cut(pred.L_cm, [0, 30, 50, 1000], right=False, labels=["<30", "30-49", ">=50"])
    print("single-fish, non-regurgitated, fully weighed records per species x region:")
    print(pred.groupby(["species", "region"]).size().to_string())
    print()

    print("## 1. Upper tail of stomach content, % body weight (single fish, empties included)")
    print("   'max meal' reference: cod lab satiation meals 2.8 (crabs) - 17.8 (plaice) % BW (Arnott &")
    print("   Pihl 2000, 1-group); dab satiation meal 1.7-2.8 % BW (Bagge 1995); whiting one 14 cm sandeel")
    print("   ~5.8 % BW of a 224 g fish (Mergardt & Temming 1997 eq. 7)")
    print("   p99 is contaminated in the Baltic cod uploads by unit errors (single records > 100 % BW);")
    print("   read p50 / p90 and the shares above 3 and 5 % BW.")

    rows = []
    for k, g in pred.groupby(["species", "region", "quarter", "Lclass"], observed=True):
        if len(g) < 40:
            continue
        x = g.pct.values
        rows.append(dict(species=k[0], region=k[1], q=k[2], L=k[3], n=len(g),
                         empty=round((g.StomachEmpty == 1).mean(), 2),
                         mean=round(x.mean(), 2), p50=round(np.percentile(x, 50), 2),
                         p90=round(np.percentile(x, 90), 2), p99=round(np.percentile(x, 99), 2),
                         share_gt3=round((x > 3).mean(), 3), share_gt5=round((x > 5).mean(), 3)))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    print()

    print("## 2. Diel pattern: mean content % BW and empty share by 3-h haul-time bin")
    print("   (haul time 1200 exactly dropped as a likely placeholder; records > 30 % BW dropped as")
    print("   probable unit errors; n = stomachs)")
    p2 = pred[pred.Time.notna() & (pred.Time != 1200) & (pred.pct <= 30.0)].copy()
    hh = (p2.Time // 100).astype(int)
    p2["bin"] = pd.cut(hh, [0, 3, 6, 9, 12, 15, 18, 21, 24], right=False,
                       labels=["00-03", "03-06", "06-09", "09-12", "12-15", "15-18", "18-21", "21-24"])
    for (sp, rg, q), g in p2.groupby(["species", "region", "quarter"], observed=True):
        if len(g) < 200:
            continue
        s = g.groupby("bin", observed=False).agg(n=("pct", "size"), mean=("pct", "mean"),
                                                 empty=("StomachEmpty", "mean"))
        if (s.n >= 20).sum() < 4:
            continue
        line = "  ".join(f"{b}: {r['mean']:4.2f}/{r['empty']:4.2f}/{int(r['n'])}" if r['n'] >= 20 else f"{b}: -"
                         for b, r in s.iterrows())
        print(f"{sp:8s} {rg:15s} Q{q}  {line}")
    print("   cell = mean % BW / empty share / n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
