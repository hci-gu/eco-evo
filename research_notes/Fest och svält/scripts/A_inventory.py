"""Inventory of the ICES stomach database on disk: records per predator species x region,
single fish vs pooled, weighed, empty, regurgitated, time of day present.
Run: python3 -I scripts/A_inventory.py PATH_TO_all_DIR > tables/A_inventory_stdout.txt
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SP = {126436: "cod", 126437: "haddock", 126438: "whiting", 126441: "saithe", 127143: "plaice",
      127139: "long_rough_dab", 127149: "dab", 126417: "herring", 127023: "mackerel",
      126439: "blue_whiting", 126444: "hake", 126440: "pollack", 126445: "norway_pout", 126425: "sprat",
      127160: "sole", 105865: "spurdog", 126439: "blue_whiting", 126735: "grey_gurnard", 127133: "witch",
      127138: "lemon_sole"}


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
    return "other"


def main(p):
    d = Path(p)
    kw = dict(low_memory=False, on_bad_lines="skip")
    pred = pd.read_csv(d / "PredatorInformation.csv", **kw)
    haul = pd.read_csv(d / "HaulInformation.csv", **kw)
    prey = pd.read_csv(d / "PreyInformation.csv", **kw)
    pred["aph"] = pd.to_numeric(pred.AphiaIDPredator, errors="coerce")
    print("top predator AphiaIDs:\n", pred.aph.value_counts().head(25).to_string())
    haul["region"] = [region(a, b) for a, b in zip(pd.to_numeric(haul.ShootLat, errors="coerce"),
                                                   pd.to_numeric(haul.ShootLong, errors="coerce"))]
    pred = pred.merge(haul[["tblHaulID", "region", "Depth"]], on="tblHaulID", how="left")
    pred["sp"] = pred.aph.map(SP).fillna("other")
    for c in ["Number", "StomachEmpty", "Regurgitated", "FullStomWgt", "IndWgt"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    prey["Wt"] = pd.to_numeric(prey.Weight, errors="coerce")
    w = prey.groupby("tblPredatorInformationID").Wt.agg(["sum", lambda s: s.isna().sum(), "size"])
    w.columns = ["prey_g", "n_noW", "n_prey"]
    pred = pred.merge(w, left_on="tblPredatorInformationID", right_index=True, how="left")
    pred["time_ok"] = pd.to_numeric(pred.Time.astype(str).str.strip('"'), errors="coerce").notna()
    g = pred.groupby(["sp", "region"])
    t = pd.DataFrame({
        "n": g.size(),
        "single": g.apply(lambda x: (x.Number == 1).sum()),
        "empty_known": g.apply(lambda x: x.StomachEmpty.notna().sum()),
        "empty1": g.apply(lambda x: (x.StomachEmpty == 1).sum()),
        "regurg": g.apply(lambda x: (x.Regurgitated == 1).sum()),
        "weighed_fed": g.apply(lambda x: ((x.n_prey > 0) & (x.n_noW == 0)).sum()),
        "unweighed_fed": g.apply(lambda x: ((x.n_prey > 0) & (x.n_noW > 0)).sum()),
        "time": g.apply(lambda x: x.time_ok.sum()),
        "years": g.apply(lambda x: f"{int(x.Year.min())}-{int(x.Year.max())}"),
        "hauls": g.tblHaulID.nunique(),
    })
    t = t[t.n >= 50]
    pd.set_option("display.width", 200)
    print(t.to_string())
    print("\nRegurgitated values:", pred.Regurgitated.value_counts(dropna=False).head().to_dict())
    print("StomachEmpty values:", pred.StomachEmpty.value_counts(dropna=False).head().to_dict())
    print("Number values:", pred.Number.value_counts(dropna=False).head(8).to_dict())
    print("DigestionStage values:", prey.DigestionStage.value_counts(dropna=False).head(10).to_dict())
    print("Time examples:", pred.Time.dropna().astype(str).head(10).tolist())
    ns = pred[pred.region.isin(["NorthSea", "Skagerrak", "Kattegat"])]
    print("\nNS/Sk/Kat by upload country/year for main species:")
    fi = pd.read_csv(d / "File_information.csv", **kw)
    ns = ns.merge(fi[["tblUploadID", "Country", "CruiseID"]], on="tblUploadID", how="left")
    for sp in ["cod", "haddock", "whiting", "saithe", "plaice", "long_rough_dab", "dab", "herring", "mackerel"]:
        x = ns[ns.sp == sp]
        if len(x):
            print(sp, x.groupby(["CruiseID"]).size().sort_values(ascending=False).head(8).to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
