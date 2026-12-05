"""FishBase v24.07 tables (popqb, oxygen, ration) for the water-column members.

Usage: <venv python with pyarrow> -I fb_members.py <fishbase parquet dir>
Reads the prior download in research_notes/"Fiskgrupper i rutan"/predators/data/physiology/fishbase/
(source and licence in that folder's README; FishBase CC BY-NC 4.0). Prints rows only; no model output.
"""
import sys
import pandas as pd

d = sys.argv[1]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
sp = pd.read_parquet(f"{d}/species.parquet", columns=["SpecCode", "Genus", "Species"])
members = {("Pollachius", "virens"), ("Squalus", "acanthias"), ("Merluccius", "merluccius"),
           ("Lophius", "piscatorius"), ("Molva", "molva"), ("Etmopterus", "spinax"),
           ("Pollachius", "pollachius"), ("Gadus", "chalcogrammus"), ("Gadus", "morhua")}
sp = sp[[(g, s) in members for g, s in zip(sp.Genus, sp.Species)]]
codes = dict(zip(sp.SpecCode, sp.Genus + " " + sp.Species))
print("species codes:", codes)
for t in ("popqb", "ration", "oxygen"):
    df = pd.read_parquet(f"{d}/{t}.parquet")
    df = df[df.SpecCode.isin(codes)].copy()
    df.insert(0, "name", df.SpecCode.map(codes))
    keep = [c for c in df.columns if df[c].notna().any() and c not in ("Entered", "DateEntered",
            "Modified", "DateModified", "Expert", "DateChecked", "TS", "SpecCode", "StockCode")]
    print(f"\n==== {t}: {len(df)} rows; columns {keep}")
    print(df[keep].to_string(max_colwidth=40))
