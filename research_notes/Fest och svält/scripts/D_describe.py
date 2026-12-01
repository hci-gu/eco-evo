"""Descriptive stomach-content distributions per predator x quarter x size, diel pattern, haul ICC.

Run: python3 -I scripts/D_describe.py data/fish.csv > tables/D_describe_stdout.txt
Content s = % BW (wet). Empty = coded empty or s < S_DET (0.03 % BW; traces coded differently by labs).
Only uploads that code empties (empties_coded). Regurgitated fish already excluded (B_prepare.py).
x_lab = 24 R' sqrt(S) / lab Cmax (pooled square-root evacuation), as in "Cmax för vild fisk".
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import r_prime, cmax_pct, size_class  # noqa: E402

S_DET = 0.03


def icc(df, col):
    """One-way ANOVA ICC of a 0/1 or continuous variable over hauls (hauls with >= 2 fish)."""
    g = df.groupby("tblHaulID")[col]
    n = g.size(); n = n[n >= 2]
    d = df[df.tblHaulID.isin(n.index)]
    g = d.groupby("tblHaulID")[col]
    k = len(n); N = len(d)
    if k < 5:
        return np.nan, k
    grand = d[col].mean()
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / (k - 1)
    msw = ((d[col] - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (g.size() ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), k


def main(path):
    f = pd.read_csv(path)
    f = f[f.empties_coded & ~f.regurg & f.species.isin(["cod", "whiting", "haddock", "plaice", "mackerel", "saithe"])].copy()
    f["reg"] = np.where(f.region == "Baltic", "Baltic", "NS+Sk+Kat")
    f["is_empty"] = (f.status.isin(["empty", "empty0"]) | (f.pct_bw < S_DET)).astype(float)
    f.loc[f.status == "fed_u", "is_empty"] = 0.0
    f["size"] = "all"
    for sp in f.species.unique():
        m = f.species == sp
        f.loc[m, "size"] = size_class(sp, f.loc[m, "L_cm"].values)
    f["Rp"] = [r_prime(s, L, T) for s, L, T in zip(f.species, f.L_cm, f["T"])]
    f["cmax"] = np.nan
    for sp in f.species.unique():
        m = f.species == sp
        f.loc[m, "cmax"] = cmax_pct(sp, f.loc[m, "W"].values, f.loc[m, "L_cm"].values, f.loc[m, "T"].values)
    f["ration"] = 100 * 24 * f.Rp * np.sqrt(f.prey_g.clip(lower=0)) / f.W  # % BW/d
    f["x_lab"] = f.ration / f.cmax
    f["tcap8_h"] = 2 * np.sqrt(0.08 * f.W) / f.Rp  # hours to empty an 8 % BW meal
    rows = []
    for keys, g in f.groupby(["species", "reg", "quarter", "size"]):
        w = g[g.status != "fed_u"]
        s = w.pct_bw.fillna(0).values
        rows.append(dict(species=keys[0], region=keys[1], Q=keys[2], size=keys[3], n=len(g), hauls=g.tblHaulID.nunique(),
                         P0=g["is_empty"].mean(), mean_bw=s.mean(), cv=s.std() / s.mean() if s.mean() > 0 else np.nan,
                         p25=np.percentile(s, 25), p50=np.percentile(s, 50), p75=np.percentile(s, 75),
                         p90=np.percentile(s, 90), p99=np.percentile(s, 99),
                         x_lab=w.x_lab.mean(), L=g.L_cm.median(), T=g["T"].mean(), tcap8_h=g.tcap8_h.median()))
    t = pd.DataFrame(rows)
    t = t[t.n >= 30]
    pd.set_option("display.width", 250)
    print("Stomach content (% BW) per stratum; P0 = share empty or < 0.03 % BW; x_lab = mean ration / lab Cmax;")
    print("tcap8_h = median hours to evacuate an 8 % BW meal (square-root model)\n")
    print(t.round(3).to_string(index=False))
    print("\nPooled over size (quarters kept apart):")
    rows = []
    for keys, g in f.groupby(["species", "reg", "quarter"]):
        w = g[g.status != "fed_u"]; s = w.pct_bw.fillna(0).values
        if len(g) < 30:
            continue
        ic, k = icc(g, "is_empty")
        ic2, _ = icc(w.assign(sq=np.sqrt(w.pct_bw.fillna(0))), "sq")
        rows.append(dict(species=keys[0], region=keys[1], Q=keys[2], n=len(g), hauls=g.tblHaulID.nunique(),
                         P0=g["is_empty"].mean(), mean_bw=s.mean(), cv=s.std() / s.mean(), p50=np.median(s),
                         p90=np.percentile(s, 90), x_lab=w.x_lab.mean(), icc_empty=ic, icc_sqrt_content=ic2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nDiel: share empty and mean content by haul hour (UTC/local as reported; 3-h bins)")
    f["hb"] = pd.cut(f.hour, np.arange(0, 25, 3), right=False)
    for (sp, reg), g in f.groupby(["species", "reg"]):
        if len(g) < 100:
            continue
        d = g.groupby("hb", observed=True).agg(n=("is_empty", "size"), P0=("is_empty", "mean"), mean_bw=("pct_bw", "mean"))
        d = d[d.n >= 20]
        print(f"\n{sp} {reg}:\n" + d.round(3).T.to_string())
    print("\nDigestion stage: share of fed fish whose prey are all stage 1 (fresh?) by species (codes vary by lab)")
    fed = f[f.status == "fed_w"]
    print(fed.groupby(["species", "reg"]).agg(n=("ds_min", "size"), ds_known=("ds_min", lambda s: s.notna().mean()),
          all_stage1=("ds_max", lambda s: (s == 1).mean())).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
