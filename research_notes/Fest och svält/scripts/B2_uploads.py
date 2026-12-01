"""Per-upload status counts and content summary for the NS/Sk/Kat species (QA of empties coding).
Run: python3 -I scripts/B2_uploads.py PATH_TO_all_DIR data/fish.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SP = {126436: "cod", 126437: "haddock", 126438: "whiting", 126441: "saithe", 127143: "plaice",
      127137: "long_rough_dab", 127023: "mackerel"}


def main(src, fish):
    kw = dict(low_memory=False, on_bad_lines="skip")
    d = Path(src)
    pred = pd.read_csv(d / "PredatorInformation.csv", **kw)
    fi = pd.read_csv(d / "File_information.csv", **kw)
    prey = pd.read_csv(d / "PreyInformation.csv", **kw)
    pred["species"] = pd.to_numeric(pred.AphiaIDPredator, errors="coerce").map(SP)
    pred = pred[pred.species.notna()]
    n = prey.groupby("tblPredatorInformationID").size().rename("n_rec")
    pred = pred.merge(n, left_on="tblPredatorInformationID", right_index=True, how="left")
    pred["n_rec"] = pred.n_rec.fillna(0)
    pred["SE"] = pd.to_numeric(pred.StomachEmpty, errors="coerce")
    pred["Num"] = pd.to_numeric(pred.Number, errors="coerce")
    pred = pred[pred.Num == 1]
    pred = pred.merge(fi[["tblUploadID", "CruiseID"]], on="tblUploadID", how="left")
    pred["cls"] = np.select([(pred.SE == 1), (pred.SE == 0) & (pred.n_rec > 0), (pred.SE == 0) & (pred.n_rec == 0),
                             pred.SE.isna() & (pred.n_rec > 0), pred.SE.isna() & (pred.n_rec == 0)],
                            ["SE1", "SE0_prey", "SE0_noprey", "NA_prey", "NA_noprey"], "other")
    f = pd.read_csv(fish)
    ups = set(f[f.region != "Baltic"].tblUploadID)
    t = pd.crosstab([pred.species, pred.CruiseID], pred.cls)
    t = t[t.sum(axis=1) >= 40]
    pd.set_option("display.width", 220)
    sub = pred[pred.tblUploadID.isin(ups)]
    t = pd.crosstab([sub.species, sub.CruiseID], sub.cls)
    print(t[t.sum(axis=1) >= 30].to_string())
    print("\nkept fish: content %BW by species/region (fed_w):")
    g = f[(f.status == "fed_w") & (f.region != "Baltic")]
    print(g.groupby(["species", "region"]).pct_bw.describe(percentiles=[.1, .5, .9, .99]).round(3).to_string())
    print("\nhour of haul (kept fish):")
    f["hbin"] = pd.cut(f.hour, [0, 4, 8, 12, 16, 20, 24], right=False)
    print(pd.crosstab([f.species], f.hbin).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
