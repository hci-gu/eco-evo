"""Per-fish table for the meal-process fits (ICES stomach database on disk; untrusted input).

Run: python3 -I scripts/B_prepare.py PATH_TO_all_DIR data/fish.csv > tables/B_prepare_stdout.txt

Records: single fish (Number == 1), North Sea / Skagerrak / Kattegat (+ Baltic cod as a large-n
comparator), Regurgitated in 1/2/3 flagged ('regurg'; analyses drop them, sensitivity adds them as fed).
Status per fish:
  empty  : StomachEmpty == 1, or StomachEmpty == 0/NaN with prey records summing to 0 g where every
           prey record is weighed (none such kept as empty unless flagged) -> see 'status' rules below
  fed_w  : prey records, every one weighed, sum > 0
  fed_u  : prey records, at least one unweighed (content unknown, > 0)  -> censored in the fits
  unknown: no StomachEmpty flag and no prey records (not analysed or empty: dropped)
Contradictions (StomachEmpty == 1 with weighed prey > 0) are counted and dropped.
Body weight: IndWgt if present and plausible (Fulton 0.4-2.0), else the species L-W fit on the data
(literature default if < 30 weighed fish). Length = class lower bound + increment/2 (cm; mm uploads
converted when the species-year median length > 150).
Temperature: quarter mean of the project's at_50m series (mareld2.yaml), as in
"Cmax för vild fisk"/scripts/C_ices_daily_ration.py [J].
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SP = {126436: "cod", 126437: "haddock", 126438: "whiting", 126441: "saithe", 127143: "plaice",
      127137: "long_rough_dab", 127139: "dab", 126417: "herring", 127023: "mackerel"}
LW_DEFAULT = {"plaice": (0.0089, 3.05), "long_rough_dab": (0.0062, 3.15), "dab": (0.0083, 3.08),
              "mackerel": (0.0046, 3.16), "herring": (0.0058, 3.13), "saithe": (0.0095, 3.0),
              "cod": (0.0055, 3.14), "haddock": (0.0035, 3.27), "whiting": (0.0051, 3.13)}
AT50 = [7.7, 7.2, 6.6, 6.6, 6.8, 7.2, 8.0, 8.5, 10.2, 11.7, 10.6, 9.3]
TQ = [sum(AT50[3 * q:3 * q + 3]) / 3 for q in range(4)]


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


def hour(t):
    try:
        v = int(float(str(t).strip().strip('"')))
    except ValueError:
        return np.nan
    h, m = divmod(v, 100)
    if 0 <= h < 24 and 0 <= m < 60:
        return h + m / 60.0
    return np.nan


def main(src, out):
    d = Path(src)
    kw = dict(low_memory=False, on_bad_lines="skip")
    pred = pd.read_csv(d / "PredatorInformation.csv", **kw)
    prey = pd.read_csv(d / "PreyInformation.csv", **kw)
    haul = pd.read_csv(d / "HaulInformation.csv", **kw)
    pred["species"] = pd.to_numeric(pred.AphiaIDPredator, errors="coerce").map(SP)
    pred = pred[pred.species.notna()].copy()
    haul["lat"] = pd.to_numeric(haul.ShootLat, errors="coerce")
    haul["lon"] = pd.to_numeric(haul.ShootLong, errors="coerce")
    haul["region"] = [region(a, b) for a, b in zip(haul.lat, haul.lon)]
    haul["hdepth"] = pd.to_numeric(haul.Depth, errors="coerce")
    haul["hhour"] = [hour(t) for t in haul.Time]
    pred = pred.merge(haul[["tblHaulID", "region", "lat", "lon", "hdepth", "hhour"]], on="tblHaulID", how="left")
    pred = pred[pred.region.notna()].copy()
    pred = pred[(pred.region != "Baltic") | (pred.species == "cod")].copy()
    for c in ["Number", "StomachEmpty", "Regurgitated", "IndWgt", "Length", "Month", "Year",
              "MeasurementIncrement"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    pred = pred[pred.Number == 1].copy()
    # length units
    med = pred.groupby(["species", "tblUploadID"]).Length.transform("median")
    mm = med > 150
    inc = pred.MeasurementIncrement.fillna(1.0)
    pred["L_cm"] = np.where(mm, (pred.Length + inc / 2.0) / 10.0, pred.Length + inc / 2.0)
    # weight units (kg uploads)
    wm = pred.groupby(["species", "tblUploadID"]).IndWgt.transform("median")
    pred["IndW"] = pred.IndWgt * np.where(wm < 5.0, 1000.0, 1.0)
    fulton = 100.0 * pred.IndW / pred.L_cm ** 3
    okw = pred.IndW.notna() & fulton.between(0.4, 2.0) & (pred.L_cm >= 8)
    lw = {}
    for sp in pred.species.unique():
        g = pred[okw & (pred.species == sp)]
        if len(g) >= 30:
            b, la = np.polyfit(np.log(g.L_cm), np.log(g.IndW), 1)
            lw[sp] = (float(np.exp(la)), float(b))
        else:
            lw[sp] = LW_DEFAULT[sp]
    print("L-W used (a, b; g, cm):", {k: (round(a, 5), round(b, 3)) for k, (a, b) in lw.items()})
    pred["W"] = np.where(okw, pred.IndW, [lw[s][0] * L ** lw[s][1] for s, L in zip(pred.species, pred.L_cm)])
    # prey
    prey["Wt"] = pd.to_numeric(prey.Weight, errors="coerce")
    # units from the prey records: UnitWgt 'mg' -> g; GravMethod DRYWT -> wet x 4.5 [J: wet/dry ~4-5]
    prey.loc[prey.UnitWgt.astype(str).str.strip().str.lower() == "mg", "Wt"] /= 1000.0
    dry = prey.GravMethod.astype(str).str.upper().str.contains("DRY")
    print("prey records converted from mg:", int((prey.UnitWgt.astype(str).str.strip().str.lower() == "mg").sum()),
          "; dry-weight records x4.5:", int(dry.sum()))
    prey.loc[dry, "Wt"] *= 4.5
    prey["Cnt"] = pd.to_numeric(prey.Count, errors="coerce")
    prey["DS"] = pd.to_numeric(prey.DigestionStage, errors="coerce")
    prey["aph"] = pd.to_numeric(prey.AphiaIDPrey, errors="coerce")
    g = prey.groupby("tblPredatorInformationID")
    agg = pd.DataFrame({
        "n_rec": g.size(),
        "n_noW": g.Wt.apply(lambda s: s.isna().sum()),
        "prey_g": g.Wt.sum(min_count=1),
        "n_items": g.Cnt.sum(min_count=1),
        "ds_min": g.DS.min(), "ds_max": g.DS.max(),
        "g_ds1": g.apply(lambda x: x.loc[x.DS == 1, "Wt"].sum()),
        "max_item_g": g.apply(lambda x: (x.Wt / x.Cnt.where(x.Cnt > 0, 1)).max()),
    })
    pred = pred.merge(agg, left_on="tblPredatorInformationID", right_index=True, how="left")
    pred["n_rec"] = pred.n_rec.fillna(0)
    regu = pred.Regurgitated.isin([1, 2, 3])
    status = np.full(len(pred), "unknown", dtype=object)
    se = pred.StomachEmpty
    has = pred.n_rec > 0
    allw = has & (pred.n_noW == 0)
    pos = allw & (pred.prey_g > 0)
    status[(se == 1) & ~has] = "empty"
    status[(se == 1) & has & (pred.prey_g.fillna(0) <= 0)] = "empty"
    status[(se == 1) & pos] = "conflict"
    status[(se != 1) & pos] = "fed_w"
    status[(se != 1) & has & (pred.n_noW > 0)] = "fed_u"
    status[(se == 0) & ~has] = "fed_u"   # flagged fed, no prey records: content unknown
    status[(se != 1) & allw & (pred.prey_g <= 0)] = "empty0"  # weighed prey summing to 0 g (traces)
    status[(se.isin([2, 3]))] = "unknown"
    # Swedish U3 SSS cod/whiting uploads never flag empties; their no-prey share (0.20) matches the
    # explicitly coded DK uploads, so no-prey = empty there [J]. SE IBTS no-prey records (95 % of
    # fish) are read as not analysed and stay 'unknown' (dropped) [J].
    fi = pd.read_csv(d / "File_information.csv", **kw)[["tblUploadID", "CruiseID"]]
    cr = pred[["tblUploadID"]].merge(fi, on="tblUploadID", how="left").CruiseID.astype(str).values
    sss = np.array(["U3" in c and "SSS" in c for c in cr])
    status[sss & se.isna().values & ~has.values] = "empty"
    pred["status"] = status
    pred["regurg"] = regu
    print("\nstatus x species x region (regurgitated included in counts):")
    print(pd.crosstab([pred.species, pred.region], [pred.status]).to_string())
    print("\nregurgitated by species/region:")
    print(pred.groupby(["species", "region"]).regurg.agg(["sum", "size"]).to_string())
    keep = (pred.status.isin(["empty", "empty0", "fed_w", "fed_u"]) | regu) & pred.Month.between(1, 12)  # regurgitated kept, flagged
    keep &= pred.L_cm.between(10, 130)
    f = pred[keep].copy()
    f["prey_g"] = np.where(f.status.isin(["empty", "empty0"]), 0.0, f.prey_g)
    f["pct_bw"] = 100.0 * f.prey_g / f.W
    um = f[f.status == "fed_w"].groupby("tblUploadID").pct_bw.median()
    print("\nuploads with fed median content > 5 % BW after unit conversion:", um[um > 5].round(2).to_dict())
    n0 = len(f)
    f = f[~(f.pct_bw > 20.0)].copy()  # unit-error filter as in C_ices_daily_ration.py (fed_u kept)
    print(f"dropped {n0 - len(f)} fish with content > 20 % BW")
    f["quarter"] = ((f.Month - 1) // 3 + 1).astype(int)
    f["T"] = [TQ[q - 1] for q in f.quarter]
    f["hour"] = f.hhour
    f["fresh_share"] = np.where(f.prey_g > 0, f.g_ds1 / f.prey_g, np.nan)
    f = f.merge(fi, on="tblUploadID", how="left")
    # uploads that code empties at all (any 'empty' fish); fits use only these [J]
    f.loc[f.regurg, "status"] = "regurg"
    coded = f.groupby("tblUploadID").status.apply(lambda s: s.isin(["empty", "empty0"]).any())
    f["empties_coded"] = f.tblUploadID.map(coded)
    cols = ["species", "region", "tblUploadID", "CruiseID", "tblHaulID", "Year", "Month", "quarter", "hour", "lat", "lon",
            "hdepth", "L_cm", "W", "T", "status", "prey_g", "pct_bw", "n_rec", "n_items", "ds_min", "ds_max",
            "fresh_share", "max_item_g", "empties_coded", "regurg"]
    f[cols].to_csv(out, index=False)
    print(f"\nwrote {len(f)} fish to {out}")
    print(pd.crosstab([f.species, f.region], f.status).to_string())
    print("\nonly uploads that code empties:")
    print(pd.crosstab([f[f.empties_coded].species, f[f.empties_coded].region], f[f.empties_coded].status).to_string())
    print("\nDigestionStage codes among kept fed fish (ds_min):", f.ds_min.value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
