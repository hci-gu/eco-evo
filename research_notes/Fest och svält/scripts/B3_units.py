"""Prey weight unit / gravimetric method per upload (QA). Run: python3 -I scripts/B3_units.py ALLDIR data/fish.csv"""
import sys
from pathlib import Path
import pandas as pd


def main(src, fish):
    kw = dict(low_memory=False, on_bad_lines="skip")
    prey = pd.read_csv(Path(src) / "PreyInformation.csv", **kw)
    f = pd.read_csv(fish)
    f = f[f.region != "Baltic"]
    m = prey.merge(f[["tblUploadID", "CruiseID", "species"]].drop_duplicates(), on="tblUploadID")
    pd.set_option("display.width", 220)
    print(m.groupby(["species", "CruiseID", "tblUploadID"]).agg(
        unit=("UnitWgt", lambda s: s.astype(str).value_counts().to_dict()),
        grav=("GravMethod", lambda s: s.astype(str).value_counts().to_dict()),
        sub=("SubFactor", lambda s: s.astype(str).value_counts().head(3).to_dict()),
        n=("Weight", "size")).to_string())
    fw = f[f.status == "fed_w"]
    print(fw.groupby(["species", "CruiseID"]).agg(n=("pct_bw", "size"), med=("pct_bw", "median"),
          medW=("W", "median"), medL=("L_cm", "median"), med_prey_g=("prey_g", "median")).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
