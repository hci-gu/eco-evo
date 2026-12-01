"""NSBS 1986 macrofauna AFDW biomass (g/m2) per sample -> per ICES rectangle.

Usage: python3 -I nsbs_rect.py <nsbs_dwca_dir> <out_dir>
Biomass in the archive: P01 SDBIOL03 (ash-free dry weight per unit area of bed), one value per
major group (Polychaeta 883, Mollusca 51, Echinodermata 1806, Crustacea 1066, Animalia 2 = other).
A missing group in a sample is taken as 0 (no animals of the group). Replicates averaged per station.
"""
import os, sys, math
import pandas as pd
src, outd = sys.argv[1:3]
m = pd.read_csv(os.path.join(src, "extendedmeasurementorfact.txt"), sep="\t", dtype=str)
e = pd.read_csv(os.path.join(src, "event.txt"), sep="\t", dtype=str)
b = m[m.measurementType == "Biomass"].copy()
b["tax"] = b.occurrenceID.str.extract(r"aphiaID:(\d+)-")[0].map(
    {"883": "poly", "51": "moll", "1806": "echi", "1066": "crus", "2": "other"})
b["v"] = b.measurementValue.astype(float)
w = b.pivot_table(index="id", columns="tax", values="v", aggfunc="sum").fillna(0.0)
ev = e[e.type == "sample"].set_index("eventID")
w = w.join(ev[["parentEventID", "eventDate", "decimalLatitude", "decimalLongitude", "minimumDepthInMeters"]])
w["lat"] = w.decimalLatitude.astype(float); w["lon"] = w.decimalLongitude.astype(float)
w["depth"] = pd.to_numeric(w.minimumDepthInMeters, errors="coerce")
grp = ["poly", "moll", "echi", "crus", "other"]
st = w.groupby("parentEventID").agg({**{g: "mean" for g in grp}, "lat": "first", "lon": "first",
                                       "depth": "first", "eventDate": "first"})
st["total"] = st[grp].sum(axis=1)

def rect(lat, lon):
    row = int(math.floor((lat - 36.0) * 2)) + 1
    if 0 <= lon < 10:
        c = "F%d" % int(math.floor(lon))
    elif 10 <= lon < 20:
        c = "G%d" % int(math.floor(lon - 10))
    elif -10 <= lon < 0:
        c = "E%d" % int(math.floor(lon + 10))
    else:
        return "na"
    return "%02d%s" % (row, c)

st["rect"] = [rect(a, b_) for a, b_ in zip(st.lat, st.lon)]
print("stations", len(st), "samples", len(w), "dates", st.eventDate.str[:7].value_counts().to_dict())
print(st[grp + ["total"]].describe().round(2).to_string())
r = st.groupby("rect").agg(**{g: (g, "mean") for g in grp + ["total"]}, n_st=("total", "size"),
                           lat=("lat", "mean"), lon=("lon", "mean"), depth=("depth", "mean"))
print("rectangles", len(r), "max/min total", round(r.total.max() / r.total.min(), 1),
      "p10-p90", r.total.quantile([.1, .9]).round(2).tolist())
st.to_csv(os.path.join(outd, "nsbs_stations.csv"))
r.to_csv(os.path.join(outd, "nsbs_rect.csv"))
