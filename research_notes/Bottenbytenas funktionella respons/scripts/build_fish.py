"""Per-stomach-record table: bed-prey content by group, predator weight, matched NSBS 1986 benthos
biomass (stations within RADIUS km of the haul), and NS-IBTS consumer density (same rectangle,
year, quarter).

Usage: python3 -I build_fish.py <ices_stomach_dir> <nsbs_stations_csv> <cpue_age_all_csv_gz>
                                  <out_dir> <worms_dir> [...]
Rules (see ices_stomach_benthos.md):
- North Sea, Skagerrak, Kattegat hauls; cod, haddock, whiting, plaice, long rough dab.
- Prey wet weight (GravMethod WETWT; 'mg' -> g); DRYWT rows dropped; SubFactor is 1 or empty.
- Prey rows without AphiaID: unidentified remains weighed as OtherWgt (pool U), or a placeholder row
  of an empty stomach (no weight). A record is used only if every identified prey row is weighed,
  or it has no prey mass and all its fish are declared empty (StomachEmpty >= Number).
- Regurgitated: single-fish record with Regurgitated >= 1 dropped; pooled record: n_eff = Number -
  Regurgitated (YoS convention: regurgitated stomachs out of the denominator, empties in).
- Content per fish = sum of prey weight in the record / n_eff (empties count as zero).
- Length midpoint L + inc/2 for 2-50 cm classes; weight from a length-weight relation (fit on
  plausible IndWgt in the file for cod, haddock, whiting, plaice; long rough dab 0.0105 L^3.08).
- AFDW -> wet weight factors (AFDW/WW, judgement after Ricciardi & Bourget 1998, Brey 2001):
  polychaetes 0.155, molluscs (shell on) 0.06, echinoderms 0.08, crustaceans 0.16, other 0.10.
"""
import os, sys, math
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fr_common import PRED, area_of, fnum, Lineage, classify

root, st_csv, cpue_gz, outd = sys.argv[1:5]
lin = Lineage(sys.argv[5:])
RADIUS = 35.0
AFDW_WW = {"poly": 0.155, "moll": 0.06, "echi": 0.08, "crus": 0.16, "other": 0.10}
SP = {"cod", "haddock", "whiting", "plaice", "long_rough_dab"}

H = pd.read_csv(os.path.join(root, "HaulInformation.csv"), on_bad_lines="skip", dtype=str)
P = pd.read_csv(os.path.join(root, "PredatorInformation.csv"), on_bad_lines="skip", dtype=str)
Y = pd.read_csv(os.path.join(root, "PreyInformation.csv"), on_bad_lines="skip", dtype=str)
F = pd.read_csv(os.path.join(root, "File_information.csv"), on_bad_lines="skip", dtype=str)
P["sp"] = P.AphiaIDPredator.map(PRED)
P = P[P.sp.isin(SP)].copy()
H["lat"] = H.ShootLat.map(fnum); H["lon"] = H.ShootLong.map(fnum)
H["area"] = [area_of(a, b) for a, b in zip(H.lat, H.lon)]
H["hdepth"] = H.Depth.map(fnum)
P = P.merge(H[["tblHaulID", "area", "ICESrectangle", "hdepth", "lat", "lon", "Gear"]].rename(
    columns={"Gear": "hgear"}), on="tblHaulID", how="left")
P = P[P.area.isin(["Kattegat", "Skagerrak", "NNS", "CSNS"])].copy()
P = P.merge(F[["tblUploadID", "Country", "CruiseID"]], on="tblUploadID", how="left")
P["Year"] = P.Year.astype(int); P["Month"] = P.Month.map(fnum); P["Q"] = ((P.Month - 1) // 3 + 1).astype(int)
t = P.Time.fillna("").str.replace(":", "").str.zfill(4)
P["hour"] = pd.to_numeric(t.str[:2], errors="coerce") + pd.to_numeric(t.str[2:4], errors="coerce") / 60
P["N"] = P.Number.map(fnum).fillna(1)
P["Rg"] = P.Regurgitated.map(fnum).fillna(0)
P["inc"] = P.MeasurementIncrement.map(fnum).fillna(1)
P["L"] = P.Length.map(fnum) + np.where(P.inc >= 2, P.inc / 2, 0)
P["Wobs"] = P.IndWgt.map(fnum)
P = P[(P.L > 3) & (P.L < 130)]
single = P.N <= 1
P = P[~(single & (P.Rg >= 1))].copy()
P["n_eff"] = np.where(P.N > 1, P.N - P.Rg, 1.0)
P = P[P.n_eff >= 1].copy()

# length-weight
LW = {"long_rough_dab": (0.0105, 3.08)}
print("Length-weight (fit on records with 0.004 < IndWgt/L^3 < 0.02 g/cm3):")
for sp in ["cod", "haddock", "whiting", "plaice"]:
    d = P[(P.sp == sp) & (P.N <= 1) & (P.Wobs > 0)]
    d = d[(d.Wobs / d.L ** 3 > 0.004) & (d.Wobs / d.L ** 3 < 0.02)]
    b, la = np.polyfit(np.log(d.L), np.log(d.Wobs), 1)
    LW[sp] = (math.exp(la), b)
    print(f"  {sp:8s} n {len(d):5d}  a {math.exp(la):.5f}  b {b:.3f}  W(30 cm) {math.exp(la) * 30 ** b:.0f} g")
print("  long_rough_dab a 0.0105 b 3.08 (earlier note's table, J)")
P["W"] = [LW[s][0] * l ** LW[s][1] for s, l in zip(P.sp, P.L)]

# prey
Y = Y[Y.tblPredatorInformationID.isin(P.tblPredatorInformationID)]
Y = Y[Y.GravMethod.str.upper() != "DRYWT"].copy()
Y["w"] = Y.Weight.map(fnum) * np.where(Y.UnitWgt == "mg", 1e-3, 1.0)
# rows without an AphiaID: unidentified remains (OtherItems/OtherWgt, g) or a placeholder of an empty stomach
noid = Y.AphiaIDPrey.isna()
Y.loc[noid, "w"] = Y.loc[noid, "OtherWgt"].map(fnum)
cl = {a: classify(lin.get(a)) for a in Y.AphiaIDPrey.dropna().unique()}
Y["pool"] = Y.AphiaIDPrey.map(lambda a: cl.get(a, ("U", "no_id"))[0])
Y["sub"] = Y.AphiaIDPrey.map(lambda a: cl.get(a, ("U", "no_id"))[1])
GMAP = {"polychaete": "poly", "bivalve": "moll", "other_mollusc": "moll", "ophiuroid": "echi",
        "other_echinoderm": "echi", "amphipod": "crus_s", "peracarid_other": "crus_s", "other_crust": "crus_s",
        "mysid": "crus_s", "crangonid": "shrimp", "pandalid": "shrimp", "other_decapod": "shrimp",
        "crab_hermit": "crab", "nephrops": "nephrops", "other_inv": "other_inv"}
Y["g"] = np.where(Y.pool == "B", Y["sub"].map(GMAP), Y.pool)
nowt = set(Y.loc[Y.w.isna() & ~noid & (Y.pool != "drop"), "tblPredatorInformationID"])
Y["w"] = Y.w.fillna(0)
C = Y.pivot_table(index="tblPredatorInformationID", columns="g", values="w", aggfunc="sum").fillna(0)
P = P.merge(C, left_on="tblPredatorInformationID", right_index=True, how="left")
gcols = [c for c in C.columns]
P[gcols] = P[gcols].fillna(0)
P["has_prey_row"] = P.tblPredatorInformationID.isin(set(Y.loc[~(noid & Y.w.isna()), "tblPredatorInformationID"]))
P["E"] = P.StomachEmpty.map(fnum)
# validity: prey rows all weighed, or no prey rows and every fish declared empty
P["valid"] = np.where(P.has_prey_row, ~P.tblPredatorInformationID.isin(nowt),
                      (P.E >= P.N) | ((P.N <= 1) & (P.E >= 1)))
print("\nRecord validity (prey rows weighed, or declared empty), by species x cruise: valid share")
vv = P.groupby(["sp", "CruiseID"]).agg(n=("valid", "size"), valid=("valid", "mean"))
print(vv[vv.valid < 0.95].round(2).to_string())
P = P[P.valid].copy()
for c in gcols:
    P[c] = P[c] / P.n_eff
bedg = ["poly", "moll", "echi", "crus_s", "shrimp", "crab", "nephrops", "other_inv"]
for g in bedg:
    if g not in P:
        P[g] = 0.0
P["bed"] = P[bedg].sum(axis=1)
P["infauna_type"] = P[["poly", "moll", "echi", "crus_s"]].sum(axis=1)
P["fish_prey"] = P.get("F", 0.0)
P["unid"] = P.get("U", 0.0)
P["total_food"] = P[[c for c in gcols if c not in ("drop",)]].sum(axis=1)

# NSBS match
st = pd.read_csv(st_csv)
grp = ["poly", "moll", "echi", "crus", "other"]
for g in grp:
    st[g + "_ww"] = st[g] / AFDW_WW[g]
edge = ((st.lat * 2) % 1 == 0) & (st.lon % 1 == 0)
print(f"\nNSBS stations exactly on a rectangle corner: {edge.sum()} of {len(st)}")
slat = np.radians(st.lat.values); slon = np.radians(st.lon.values)
hk = P[["tblHaulID", "lat", "lon"]].drop_duplicates("tblHaulID")
rows = []
for hid, la, lo in hk.itertuples(index=False):
    if la != la:
        continue
    a1, o1 = math.radians(la), math.radians(lo)
    d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((slat - a1) / 2) ** 2 + np.cos(a1) * np.cos(slat) * np.sin((slon - o1) / 2) ** 2))
    k = d <= RADIUS
    r = {"tblHaulID": hid, "n_st": int(k.sum()), "d_near": float(d.min())}
    for g in grp:
        r["B_" + g] = float(st[g + "_ww"].values[k].mean()) if k.any() else np.nan
        r["A_" + g] = float(st[g].values[k].mean()) if k.any() else np.nan
    rows.append(r)
M = pd.DataFrame(rows)
M["B_total"] = M[["B_" + g for g in grp]].sum(axis=1, min_count=5)
M["A_total"] = M[["A_" + g for g in grp]].sum(axis=1, min_count=5)
P = P.merge(M, on="tblHaulID", how="left")

# consumer density: NS-IBTS CPUE-at-age (numbers/h, ages 1+), mean over hauls per rectangle-year-quarter
cp = pd.read_csv(cpue_gz)
ages = [c for c in cp.columns if c.startswith("Age_") and c != "Age_0"]
cp["n1"] = cp[ages].sum(axis=1, min_count=1)
cp = cp[cp.Gear == "GOV"]
SPN = {"Gadus morhua": "cod", "Melanogrammus aeglefinus": "haddock", "Merlangius merlangus": "whiting",
       "Pleuronectes platessa": "plaice"}
cp = cp[cp.Species.isin(SPN)].copy(); cp["sp"] = cp.Species.map(SPN)
hauls = cp.groupby(["Year", "Quarter", "SubArea", "Ship", "HaulNo"]).size().reset_index()[["Year", "Quarter", "SubArea", "Ship", "HaulNo"]]
w = cp.pivot_table(index=["Year", "Quarter", "SubArea", "Ship", "HaulNo"], columns="sp", values="n1", aggfunc="sum")
w = hauls.set_index(["Year", "Quarter", "SubArea", "Ship", "HaulNo"]).join(w).fillna(0)
w["benth4"] = w[["cod", "haddock", "whiting", "plaice"]].sum(axis=1)
R = w.groupby(level=["Year", "Quarter", "SubArea"]).mean().reset_index()
R = R.rename(columns={"SubArea": "ICESrectangle", "Quarter": "Q"})
R.columns = [c if c in ("Year", "Q", "ICESrectangle") else "cpue_" + c for c in R.columns]
P = P.merge(R, on=["Year", "Q", "ICESrectangle"], how="left")
P["cpue_own"] = [getattr(r, "cpue_" + r.sp) if r.sp != "long_rough_dab" else np.nan for r in P.itertuples()]

keep = ["tblPredatorInformationID", "tblHaulID", "sp", "CruiseID", "Country", "area", "ICESrectangle", "Year",
        "Month", "Q", "hour", "hdepth", "lat", "lon", "N", "Rg", "n_eff", "L", "W", "has_prey_row",
        "bed", "infauna_type", "fish_prey", "unid", "total_food"] + bedg + ["n_st", "d_near"] + \
       ["B_" + g for g in grp] + ["B_total", "A_total"] + [c for c in P.columns if c.startswith("cpue_")]
P[keep].to_csv(os.path.join(outd, "fish_records.csv"), index=False)
print("\nRecords kept (after regurgitation and length filters), by species: n_rec / n_fish / with NSBS match")
print(P.groupby("sp").apply(lambda d: pd.Series({"rec": len(d), "fish": d.n_eff.sum(), "matched_fish": d.loc[d.n_st > 0, "n_eff"].sum(),
      "matched_hauls": d.loc[d.n_st > 0, "tblHaulID"].nunique(), "matched_rects": d.loc[d.n_st > 0, "ICESrectangle"].nunique(),
      "with_cpue": d.cpue_benth4.notna().sum()})).to_string())
