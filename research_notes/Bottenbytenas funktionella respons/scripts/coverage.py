"""Step 1 coverage: predators of interest x area x year x quarter x ICES rectangle, with bed prey.

Usage: python3 -I coverage.py <ices_stomach_dir> <out_dir> <worms_dir> [...]
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fr_common import PRED, area_of, fnum, Lineage, classify

root, outd = sys.argv[1], sys.argv[2]
lin = Lineage(sys.argv[3:])
H = pd.read_csv(os.path.join(root, "HaulInformation.csv"), on_bad_lines="skip", dtype=str)
P = pd.read_csv(os.path.join(root, "PredatorInformation.csv"), on_bad_lines="skip", dtype=str)
Y = pd.read_csv(os.path.join(root, "PreyInformation.csv"), on_bad_lines="skip", dtype=str)
F = pd.read_csv(os.path.join(root, "File_information.csv"), on_bad_lines="skip", dtype=str)

P = P[P.AphiaIDPredator.isin(PRED)].copy()
P["sp"] = P.AphiaIDPredator.map(PRED)
H["lat"] = H.ShootLat.map(fnum); H["lon"] = H.ShootLong.map(fnum)
H["area"] = [area_of(a, b) for a, b in zip(H.lat, H.lon)]
P = P.merge(H[["tblHaulID", "area", "ICESrectangle", "Depth", "lat", "lon"]], on="tblHaulID", how="left")
P = P.merge(F[["tblUploadID", "Country", "CruiseID"]], on="tblUploadID", how="left")
P["Year"] = P.Year.astype(int); P["Month"] = P.Month.map(fnum)
P["Q"] = ((P.Month - 1) // 3 + 1)
P["N"] = P.Number.map(fnum).fillna(1)
Y = Y[Y.tblPredatorInformationID.isin(P.tblPredatorInformationID)]
Y = Y[Y.GravMethod.str.upper() != "DRYWT"]
Y["pool"] = [classify(lin.get(a))[0] if isinstance(a, str) else "U" for a in Y.AphiaIDPrey]
bed = set(Y.loc[Y.pool == "B", "tblPredatorInformationID"])
anyprey = set(Y.tblPredatorInformationID)
P["has_prey"] = P.tblPredatorInformationID.isin(anyprey)
P["has_bed"] = P.tblPredatorInformationID.isin(bed)
P["empty"] = P.StomachEmpty.str.strip().isin(["1", "E", "Y", "TRUE", "True"]) | (~P.has_prey)

pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print("Predator records (rows) and fish (sum Number) by species x area")
g = P.groupby(["sp", "area"]).agg(rows=("N", "size"), fish=("N", "sum"), with_bed=("has_bed", "sum"),
                                   hauls=("tblHaulID", "nunique"), rects=("ICESrectangle", "nunique"),
                                   y0=("Year", "min"), y1=("Year", "max"))
print(g.to_string())
print("\nPooled records (Number > 1) share by species:")
print(P.groupby("sp").apply(lambda d: (d.N > 1).mean()).round(3).to_string())
print("\nStomachEmpty values:", P.StomachEmpty.value_counts(dropna=False).to_dict())
print("IndWgt present share by sp:", P.groupby("sp").IndWgt.apply(lambda s: s.notna().mean()).round(2).to_dict())
print("Length present share by sp:", P.groupby("sp").Length.apply(lambda s: s.notna().mean()).round(2).to_dict())
ns = P[P.area.isin(["Kattegat", "Skagerrak", "NNS", "CSNS"])]
print("\nNorth Sea / Skagerrak / Kattegat: species x year x quarter (rects with >=1 bed-prey stomach / hauls / fish)")
t = ns.groupby(["sp", "Year", "Q"]).apply(lambda d: pd.Series({
    "fish": d.N.sum(), "with_bed": d.has_bed.sum(), "hauls": d.tblHaulID.nunique(),
    "rects": d.ICESrectangle.nunique(), "rects_bed": d.loc[d.has_bed, "ICESrectangle"].nunique(),
    "cruises": ",".join(sorted(set(d.CruiseID.dropna())))[:60]}))
print(t.to_string())
print("\nNS/Sk/Kt rectangles with >= 1 bed-prey stomach, by species (all years):")
print(ns[ns.has_bed].groupby("sp").ICESrectangle.nunique().to_string())
print("\nBaltic/other: species x area rows:")
print(P[~P.area.isin(["Kattegat", "Skagerrak", "NNS", "CSNS"])].groupby(["sp", "area"]).agg(
    fish=("N", "sum"), with_bed=("has_bed", "sum"), rects=("ICESrectangle", "nunique")).to_string())
ns[["tblPredatorInformationID", "tblHaulID", "sp", "area", "ICESrectangle", "Year", "Month", "Q",
    "lat", "lon", "Depth", "N", "has_bed", "empty", "CruiseID"]].to_csv(os.path.join(outd, "coverage_ns_records.csv"), index=False)
