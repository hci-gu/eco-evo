"""Field functional response fits: bed-prey stomach content vs local NSBS 1986 bed-prey biomass.

Usage: python3 -I fit_fr.py <fish_records_csv> <nsbs_stations_csv>
Per-record GLM, Tweedie (var power 1.5) with log link, so zeros (empty / no bed prey) stay in;
var_weights = n_eff (pooled records carry their fish count); SEs clustered on ICES rectangle.
Elasticity = coefficient on ln B (B = mean wet biomass of NSBS stations within 35 km of the haul).
"""
import sys, math, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
D = pd.read_csv(sys.argv[1]); st = pd.read_csv(sys.argv[2])
AFDW_WW = {"poly": 0.155, "moll": 0.06, "echi": 0.08, "crus": 0.16, "other": 0.10}
D = D[D.n_st > 0].copy()
ERA = sys.argv[3] if len(sys.argv) > 3 else "year"   # 'year' or 'cruise' (survey x nation x year lab effect)
D["era"] = D.Year.astype(str) if ERA == "year" else D.CruiseID.astype(str)
print(f"# era fixed effect: {ERA}")
D["lnL"] = np.log(D.L)
D["hs"] = np.sin(2 * np.pi * D.hour.fillna(12) / 24); D["hc"] = np.cos(2 * np.pi * D.hour.fillna(12) / 24)
D["lnD"] = np.log(D.hdepth.clip(lower=5)).fillna(np.log(D.hdepth.median()))
D["Qf"] = D.Q.astype(str)
D["c_bed"] = D.bed / D.W
D["c_inf"] = D.infauna_type / D.W
D["c_tot"] = D.total_food / D.W
D["c_bedu"] = (D.bed + D.unid) / D.W  # bed + unidentified remains (sand, shell, tube fragments)
D["r_bed"] = np.sqrt(D.bed) / D.W     # ration index (sqrt evacuation), L-dependence via lnL
for g in ["poly", "moll", "echi", "crus"]:
    D["lnB_" + g] = np.log(D["B_" + g].clip(lower=0.01))
D["lnB"] = np.log(D.B_total)
grab_of = {"poly": "poly", "moll": "moll", "echi": "echi", "crus_s": "crus"}

def fit(d, y, x="lnB", extra="", depth=True, verbose=False):
    terms = [x, "lnL", "hs", "hc"]
    if depth:
        terms.append("lnD")
    if d.era.nunique() > 1:
        terms.append("C(era)")
    if d.Qf.nunique() > 1:
        terms.append("C(Qf)")
    if extra:
        terms.append(extra)
    f = f"{y} ~ " + " + ".join(terms)
    m = smf.glm(f, data=d, family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log()),
                var_weights=d.n_eff)
    try:
        r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.ICESrectangle)[0]}, maxiter=200)
    except Exception as e:
        return None
    return r

def row(r, x="lnB"):
    b = r.params[x]; se = r.bse[x]
    if not np.isfinite(se) or se > 5:
        return b, np.nan, np.nan
    return b, b - 1.96 * se, b + 1.96 * se

GRP = ["poly", "moll", "echi", "crus", "other"]
st_lat = np.radians(st.lat.values); st_lon = np.radians(st.lon.values)
def b_at_radius(d, R):
    """Mean wet B per group of NSBS stations within R km of each haul."""
    hk = d.drop_duplicates("tblHaulID")[["tblHaulID", "lat", "lon"]]
    rows = []
    for hid, la, lo in hk.itertuples(index=False):
        a1, o1 = math.radians(la), math.radians(lo)
        dd = 6371 * 2 * np.arcsin(np.sqrt(np.sin((st_lat - a1) / 2) ** 2 + np.cos(a1) * np.cos(st_lat) * np.sin((st_lon - o1) / 2) ** 2))
        k = dd <= R
        rows.append({"tblHaulID": hid, "lnB_R": math.log(sum(st[g].values[k].mean() / AFDW_WW[g] for g in GRP)) if k.any() else np.nan,
                     "nst_R": int(k.sum())})
    return d.merge(pd.DataFrame(rows), on="tblHaulID", how="left")

def composition(d):
    """Diet composition control: haul x group content (fish-weighted sum) ~ haul FE + group FE + b ln B_g.
    Under any multi-prey Holling II with fixed a_g, b = 1 whatever X is."""
    rows = []
    gmap = {"poly": "poly", "moll": "moll", "echi": "echi", "crus_s": "crus"}
    for hid, h in d.groupby("tblHaulID"):
        if h.bed.sum() <= 0:
            continue
        for gc, gb in gmap.items():
            rows.append({"haul": hid, "rect": h.ICESrectangle.iloc[0], "g": gc,
                         "y": float((h[gc] * h.n_eff).sum() / (h.W * h.n_eff).sum()),
                         "lnBg": float(h["lnB_" + gb].iloc[0])})
    c = pd.DataFrame(rows)
    if c.haul.nunique() < 10:
        return None
    m = smf.glm("y ~ lnBg + C(g) + C(haul)", data=c,
                family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log()))
    try:
        r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(c.rect)[0]}, maxiter=300)
    except Exception:
        return None
    return r.params["lnBg"], r.bse["lnBg"], c.haul.nunique()

def xr(e):
    return "inf" if e <= 0 else f"{1 / e - 1:.2f}" if e < 1 else "<0"

# ---- reliability of ln B (spatial nugget) ----
st["B"] = sum(st[g] / AFDW_WW[g] for g in AFDW_WW)
la = np.radians(st.lat.values); lo = np.radians(st.lon.values)
d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2))
lb = np.log(st.B.values)
iu = np.triu_indices(len(st), 1)
dd = d[iu]; diff2 = (lb[:, None] - lb[None])[iu] ** 2
print("== NSBS ln B (wet, all groups) spatial structure (semivariance 0.5 E[dlnB^2])")
print(f"   var(ln B) across stations {lb.var():.3f}; B wet g/m2 median {np.median(st.B):.1f}, p10 {np.percentile(st.B, 10):.1f}, p90 {np.percentile(st.B, 90):.1f}")
for a, b_ in [(0, 20), (20, 35), (35, 60), (60, 100), (100, 200), (200, 400)]:
    k = (dd > a) & (dd <= b_)
    print(f"   {a:3d}-{b_:3d} km pairs {k.sum():5d}  gamma {0.5 * diff2[k].mean():.3f}")
for sp, g in D.groupby("sp"):
    v = g.drop_duplicates("tblHaulID").lnB.var()
    print(f"   {sp:15s} var(ln B) over matched hauls {v:.3f}")
print()

out = []
for sp in ["plaice", "haddock", "long_rough_dab", "cod", "whiting"]:
    d = D[D.sp == sp].copy()
    print(f"==== {sp}: records {len(d)}, fish {d.n_eff.sum():.0f}, hauls {d.tblHaulID.nunique()}, rects {d.ICESrectangle.nunique()}, years {sorted(d.Year.unique())}")
    hb = d.drop_duplicates("tblHaulID")
    print(f"   B_total (wet g/m2) over hauls: min {hb.B_total.min():.1f} p10 {hb.B_total.quantile(.1):.1f} median {hb.B_total.median():.1f} p90 {hb.B_total.quantile(.9):.1f} max {hb.B_total.max():.1f}; p90/p10 {hb.B_total.quantile(.9) / hb.B_total.quantile(.1):.1f}")
    m_bed = np.average(d.c_bed, weights=d.n_eff)
    tot = d[["poly", "moll", "echi", "crus_s", "shrimp", "crab", "nephrops", "other_inv"]].mul(d.n_eff, axis=0).sum()
    sh = (tot / tot.sum()).round(3)
    print(f"   mean bed content {100 * m_bed:.3f} % BW; empty-of-bed-prey share (single-fish records) {(d[d.N <= 1].bed == 0).mean():.2f}")
    print(f"   bed diet shares: {sh.to_dict()}")
    # eaten grab groups (>= 10 % of the infauna-type content)
    inf = tot[["poly", "moll", "echi", "crus_s"]]; inf = inf / inf.sum()
    eaten = [grab_of[k] for k, v in inf.items() if v >= 0.10]
    d["lnB_eat"] = np.log(sum(d["B_" + g] for g in eaten).clip(lower=0.01))
    print(f"   eaten grab groups (>=10 % of infauna-type content): {eaten}; infauna-type shares {inf.round(2).to_dict()}")
    specs = [("total bed content ~ ln B_all", "c_bed", "lnB", "", True),
             ("  same, no depth covariate", "c_bed", "lnB", "", False),
             ("infauna-type content ~ ln B_eaten", "c_inf", "lnB_eat", "", True),
             ("total bed content ~ ln B_eaten", "c_bed", "lnB_eat", "", True),
             ("RATION index sqrt(S)/W ~ ln B_all", "r_bed", "lnB", "", True),
             ("RATION index ~ ln B_eaten", "r_bed", "lnB_eat", "", True),
             ("bed + unidentified remains ~ ln B_all", "c_bedu", "lnB", "", True),
             ("total food (all prey) ~ ln B_all", "c_tot", "lnB", "", True)]
    for name, y, x, ex, dep in specs:
        r = fit(d, y, x, ex, dep)
        if r is None:
            print(f"   {name:40s} failed"); continue
        b, lo_, hi = row(r, x)
        print(f"   {name:40s} b {b:6.3f} [{lo_:6.3f}, {hi:6.3f}]  X(b) {xr(b)}  X at CI top {xr(hi)}")
        out.append((sp, name, b, lo_, hi))
    # depth strata
    for lab, k in [("depth < 50 m", d.hdepth < 50), ("depth >= 50 m", d.hdepth >= 50)]:
        dk = d[k]
        if dk.ICESrectangle.nunique() >= 10:
            r = fit(dk, "r_bed", "lnB", "", True)
            if r is not None:
                b, lo_, hi = row(r)
                print(f"   RATION ~ ln B_all, {lab:13s} (rects {dk.ICESrectangle.nunique():3d}) b {b:6.3f} [{lo_:6.3f}, {hi:6.3f}]")
    # radius sensitivity (ration index)
    for Rk in (60, 100):
        dk = b_at_radius(d, Rk); dk = dk[dk.lnB_R.notna()]
        r = fit(dk, "r_bed", "lnB_R", "", True)
        if r is not None:
            b, lo_, hi = row(r, "lnB_R")
            print(f"   RATION ~ ln B_all, stations within {Rk} km (mean {dk.drop_duplicates('tblHaulID').nst_R.mean():.1f} st/haul) b {b:6.3f} [{lo_:6.3f}, {hi:6.3f}]")
    # composition control
    cc = composition(d)
    if cc:
        b, se, nh = cc
        print(f"   COMPOSITION control (haul FE, {nh} hauls with bed prey): b {b:6.3f} [{b - 1.96 * se:6.3f}, {b + 1.96 * se:6.3f}]  (1 expected at true B)")
    # positive controls: each grab group's content vs its own B
    for gc, gb in grab_of.items():
        d["y_" + gc] = d[gc] / d.W
        r = fit(d, "y_" + gc, "lnB_" + gb, "", True)
        if r is not None:
            b, lo_, hi = row(r, "lnB_" + gb)
            print(f"   control: {gc:7s} content ~ ln B_{gb:5s} b {b:6.3f} [{lo_:6.3f}, {hi:6.3f}]  (diet share {inf.get(gc, 0):.2f})")
    # ratio form
    for cname in ["cpue_own", "cpue_benth4"]:
        dk = d[d[cname].notna() & (d[cname] > 0)].copy()
        if dk.ICESrectangle.nunique() < 10:
            continue
        dk["lnP"] = np.log(dk[cname])
        r0 = fit(dk, "r_bed", "lnB", "", True)
        r1 = fit(dk, "r_bed", "lnB", "lnP", True)
        dk["lnBP"] = dk.lnB - dk.lnP
        r2 = fit(dk, "r_bed", "lnBP", "", True)
        if r1 is None:
            continue
        b1, b2 = r1.params["lnB"], r1.params["lnP"]
        V = r1.cov_params().loc[["lnB", "lnP"], ["lnB", "lnP"]].values
        se_sum = math.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1])
        z_ratio = (b1 + b2) / se_sum
        print(f"   ratio form ({cname}, recs {len(dk)}, rects {dk.ICESrectangle.nunique()}, P p90/p10 {dk.drop_duplicates('tblHaulID')[cname].quantile(.9) / max(dk.drop_duplicates('tblHaulID')[cname].quantile(.1), 1e-9):.1f}):")
        print(f"      B only: b {r0.params['lnB']:.3f} [{row(r0)[1]:.3f}, {row(r0)[2]:.3f}]  QAIC-like deviance {r0.deviance:.2f}")
        print(f"      B + P : bB {b1:.3f} (se {r1.bse['lnB']:.3f}), bP {b2:.3f} (se {r1.bse['lnP']:.3f}); test bP=0 z {b2 / r1.bse['lnP']:.2f}; test bP=-bB z {z_ratio:.2f}; deviance {r1.deviance:.2f}")
        print(f"      B/P only: b {r2.params['lnBP']:.3f} [{row(r2, 'lnBP')[1]:.3f}, {row(r2, 'lnBP')[2]:.3f}]  deviance {r2.deviance:.2f}")
    # plateau: mean content in the top quartile of B
    q75 = d.drop_duplicates("tblHaulID").B_total.quantile(.75)
    q25 = d.drop_duplicates("tblHaulID").B_total.quantile(.25)
    hi = d[d.B_total >= q75]; lo2 = d[d.B_total <= q25]
    for lab, dk in [("top B quartile", hi), ("bottom B quartile", lo2)]:
        print(f"   {lab}: fish {dk.n_eff.sum():.0f}, mean bed content {100 * np.average(dk.c_bed, weights=dk.n_eff):.3f} % BW, "
              f"all food {100 * np.average(dk.c_tot, weights=dk.n_eff):.3f} % BW, mean L {np.average(dk.L, weights=dk.n_eff):.1f} cm, "
              f"sqrt-mean bed content {np.average(np.sqrt(dk.bed), weights=dk.n_eff):.3f} g^0.5")
    print()
pd.DataFrame(out, columns=["sp", "spec", "b", "lo", "hi"]).to_csv(sys.argv[1].replace("fish_records.csv", f"fit_results_{ERA}.csv"), index=False)
