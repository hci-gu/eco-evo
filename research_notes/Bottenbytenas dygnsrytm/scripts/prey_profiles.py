"""24-h availability profiles of the model's three bed-prey groups, built from per-taxon diel ratios [D].

Usage: python3 -I prey_profiles.py > ../tables/prey_profiles_stdout.txt   (writes ../tables/prey_profiles.json)

Inputs are the graded per-taxon values in prey_availability.md (section 'Per prey type'); every ratio below is
a [J] choice inside the cited range unless the comment says otherwise. Nothing here is fitted to model output.

Conventions
- Local SOLAR time, 58.15 N. 'Day' = sun above -0.833 deg (sunrise to sunset); 'twilight' = the hour on each
  side of sunrise and sunset; 'night' = the rest. At 100-150 m beds the bed light crosses 1e-5 lx within ~1 h of
  sunrise/sunset (tables/bed_light_hours_stdout.txt), so the twilight hour also absorbs the light lag.
- Each taxon has three relative levels (day, twilight, night). R = night/day availability ratio for a bed
  feeder (R > 1: more exposed at night). Nocturnal emergers: twilight = night level (crab and Nephrops dusk
  peaks are as high as night or higher). Taxa that LEAVE the bed at night (Pandalus, mysids): twilight = mean.
- Nephrops (own group): plateau by day on beds < 150 m (UWTV 51-160 m 'diurnal with a plateau'); a midday peak
  on deeper beds (Mediterranean slope, Kattegat 205-220 m 'middle of day'), shaped as trough + (1 - trough) x
  sin(elev)/sin(noon elev) by day. The trough/peak is the night level.
- A taxon's shape is normalised to its 24-h mean (mean 1). Group shapes weight each taxon by
  stock share x its time-mean exposed share f (what a fish meets), then renormalise to mean 1.
- Depth classes: shallow < 150 m (noon bed light > ~1e-4 lx), mid 150-200 m (1e-6 to 1e-4 lx),
  deep >= 200 m (< ~2e-6 lx, below any light cue measured for these taxa). Box weights = area share x the
  group's relative K by depth (see AREA, KREL).
Outputs per group, date, depth class and variant (central / low amplitude / high amplitude):
  trough/peak, mean/peak (= time-mean exposure as a share of the peak exposure), share of the daily availability
  that falls between sunset and sunrise vs the night's share of 24 h, and 6-h block means (00-06, 06-12, 12-18,
  18-24 solar) with the 24-h mean = 1.
"""
import json
import math
import os

import numpy as np

LAT = 58.15
HOURS = np.arange(0.025, 24, 0.05)
DATES = {"21 Jun": 172, "21 Mar/Sep": 80, "21 Dec": 355}
CLASSES = ("shallow <150", "mid 150-200", "deep >=200")
# box area shares from maps/depth.npz: <100 0.232, 100-150 0.299, 150-200 0.192, 200-250 0.132, >=250 0.146
AREA = {"shallow <150": 0.531, "mid 150-200": 0.192, "deep >=200": 0.278}
# relative prey K by class (library depth tables, rough class means, [J]): infauna 132 -> 66 t/km2 at 100 -> 300 m;
# epifauna (E1 table) ~6 / 6 / 9; Nephrops flat to 250 m, ~0 below 300 m (deep class half of it on >= 250 m beds)
KREL = {"infauna": {"shallow <150": 1.0, "mid 150-200": 0.8, "deep >=200": 0.6},
        "epifauna": {"shallow <150": 1.0, "mid 150-200": 1.0, "deep >=200": 1.4},
        "nephrops": {"shallow <150": 1.0, "mid 150-200": 1.0, "deep >=200": 0.6}}

# taxon: (group share, time-mean exposed share f, R by class (central, low-amp, high-amp), twilight rule)
# R = night/day bed availability. Season handled for Pandalus below.
EPI = {
    # crabs/hermits/Munida 0.65 of the group, split portunids 0.5, hermits 0.25, Munida 0.25 [J]
    "portunid crabs": (0.65 * 0.50, 0.6, {"shallow <150": (3.4, 2.0, 5.0), "mid 150-200": (2.0, 1.3, 3.5),
                                         "deep >=200": (1.3, 0.9, 2.5)}, "night"),
    "hermit crabs": (0.65 * 0.25, 0.8, {c: (1.0, 1.0, 1.5) for c in CLASSES}, "night"),
    "Munida": (0.65 * 0.25, 0.5, {c: (1.0, 1.0, 2.0) for c in CLASSES}, "night"),
    "northern shrimp": (0.15, 0.75, {c: (0.4, 0.55, 0.15) for c in CLASSES}, "mean"),
    "small shrimps": (0.09, 0.6, {"shallow <150": (5.0, 2.6, 20.0), "mid 150-200": (3.0, 1.0, 10.0),
                                  "deep >=200": (2.0, 1.0, 3.0)}, "night"),
    "mysids": (0.06, 0.6, {c: (0.5, 1.0, 0.22) for c in CLASSES}, "mean"),
    "cephalopods, small demersal fish": (0.06, 0.6, {c: (2.0, 1.0, 5.0) for c in CLASSES}, "night"),
}
# infauna stock shares: < 150 m from SK3 (100 m, biomass), >= 200 m from LYSE 8 (300 m, NUMBERS, [J] as biomass),
# mid = mean; f = exposed share per taxon (Bentos atkomlighet evidence_A table: Amphiura 0.06, bivalves 0.30,
# polychaetes 0.25; small crustaceans 0.6 [J], others 0.2 [J])
INF_STOCK = {"shallow <150": {"brittle stars": 0.65, "polychaetes": 0.17, "bivalves": 0.12, "small crustaceans": 0.01,
                              "others": 0.05},
             "deep >=200": {"brittle stars": 0.04, "polychaetes": 0.44, "bivalves": 0.44, "small crustaceans": 0.05,
                            "others": 0.03}}
INF_STOCK["mid 150-200"] = {k: 0.5 * (INF_STOCK["shallow <150"][k] + INF_STOCK["deep >=200"][k])
                            for k in INF_STOCK["shallow <150"]}
INF_DIET = {"brittle stars": 0.34, "polychaetes": 0.49, "bivalves": 0.12, "small crustaceans": 0.04, "others": 0.01}
INF_F = {"brittle stars": 0.06, "polychaetes": 0.25, "bivalves": 0.30, "small crustaceans": 0.6, "others": 0.2}
INF_R = {
    "brittle stars": {"shallow <150": (2.0, 1.0, 4.0), "mid 150-200": (1.5, 1.0, 3.0), "deep >=200": (1.0, 1.0, 2.0)},
    "polychaetes": {"shallow <150": (1.5, 1.0, 3.0), "mid 150-200": (1.2, 1.0, 2.0), "deep >=200": (1.0, 1.0, 1.5)},
    "bivalves": {c: (1.0, 1.0, 1.5) for c in CLASSES},
    "small crustaceans": {"shallow <150": (3.0, 1.5, 5.0), "mid 150-200": (2.0, 1.0, 4.0),
                          "deep >=200": (1.5, 1.0, 3.0)},
    "others": {c: (1.0, 1.0, 1.0) for c in CLASSES},
}
# Nephrops: trough/peak by class (central, low-amp, high-amp)
NEP_TROUGH = {"shallow <150": (0.10, 0.30, 0.03), "mid 150-200": (0.12, 0.30, 0.09), "deep >=200": (0.30, 1.0, 0.10)}
VARIANT = {"central": 0, "low amplitude": 1, "high amplitude": 2}

# Aguzzi et al. 2003 Fig. 4 (W Mediterranean, 2-h bins 0-2 ... 22-24 h, mean no. km-2), read off the figure [F]
AGUZZI = {"Oct 100 m": [170, 310, 130, 65, 10, 20, 100, 280, 135, 170, 120, 110],
          "Jun 100 m": [500, 690, 80, 20, 20, 25, 40, 90, 130, 540, 130, 250],
          "Oct 400 m": [500, 550, 500, 2200, 3400, 4500, 4900, 2400, 1200, 500, 450, 600],
          "Jun 400 m": [800, 450, 1250, 1900, 2900, 1950, 2400, 1250, 950, 600, 700, 650]}


def elevation(doy, hour):
    dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365.0)
    ha = math.radians(15 * (hour - 12))
    phi = math.radians(LAT)
    s = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def phases(doy):
    el = np.array([elevation(doy, h) for h in HOURS])
    day = el > -0.833
    rise = HOURS[np.argmax(day)]
    sett = HOURS[len(day) - 1 - np.argmax(day[::-1])]
    twi = (np.abs(HOURS - rise) <= 1.0) | (np.abs(HOURS - sett) <= 1.0)
    return el, day, twi


def two_level(R, doy, twilight_rule):
    el, day, twi = phases(doy)
    d, n = 1.0, R
    t = n if twilight_rule == "night" else 0.5 * (d + n)
    a = np.where(twi, t, np.where(day, d, n))
    return a / a.mean()


def nephrops(trough, cls, doy, crepuscular=False):
    el, day, twi = phases(doy)
    if cls == "shallow <150" and crepuscular:
        # alternative phase on beds < 150 m: Jensen 'night' > 70 m (Skagerrak/Kattegat), Hoglund & Dybern
        # crepuscular at 120-135 m, Biscay and Med ~100 m midday troughs: twilight 1, night 0.5, day = trough [J]
        a = np.where(twi, 1.0, np.where(day, trough, 0.5))
    elif cls == "shallow <150":
        a = np.where(day | twi, 1.0, trough)
    else:
        noon = max(el.max(), 1e-3)
        a = np.where(day, trough + (1 - trough) * np.clip(np.sin(np.radians(el)) / math.sin(math.radians(noon)), 0, 1),
                     trough)
    return a / a.mean()


def season_R(name, R, doy):
    # northern shrimp: Skagerrak Jan-Feb survey finds no day/night effect (berried females on the bed) -> winter ~1
    if name == "northern shrimp" and doy > 300:
        return 1 - 0.5 * (1 - R)  # halfway to 1 in December [J]
    return R


def stats(a, doy):
    el, day, twi = phases(doy)
    night = ~day
    blocks = [float(a[(HOURS >= lo) & (HOURS < lo + 6)].mean()) for lo in (0, 6, 12, 18)]
    return {"trough/peak": float(a.min() / a.max()), "mean/peak": float(a.mean() / a.max()),
            "night share of availability": float(a[night].sum() / a.sum()),
            "night share of 24 h": float(night.mean()), "blocks 00-06,06-12,12-18,18-24": blocks,
            "night mean / day mean": float(a[night].mean() / a[day].mean())}


def group_profile(group, cls, doy, v, weights="stock x f"):
    if group == "nephrops":
        return nephrops(NEP_TROUGH[cls][v], cls, doy)
    acc = np.zeros_like(HOURS)
    wsum = 0.0
    if group == "epifauna":
        for name, (share, f, Rc, rule) in EPI.items():
            R = season_R(name, Rc[cls][v], doy)
            w = share * f
            acc += w * two_level(R, doy, rule)
            wsum += w
    else:
        for name, Rc in INF_R.items():
            if weights == "stock x f":
                w = INF_STOCK[cls][name] * INF_F[name]
            elif weights == "stock":
                w = INF_STOCK[cls][name]
            else:
                w = INF_DIET[name]
            acc += w * two_level(Rc[cls][v], doy, "night")
            wsum += w
    a = acc / wsum
    return a / a.mean()


def fmt(s):
    b = " ".join(f"{x:4.2f}" for x in s["blocks 00-06,06-12,12-18,18-24"])
    return (f"trough/peak {s['trough/peak']:.2f}  mean/peak {s['mean/peak']:.2f}  night/day {s['night mean / day mean']:.2f}"
            f"  night share {s['night share of availability']:.2f} (of 24 h {s['night share of 24 h']:.2f})  blocks [{b}]")


def main():
    out = {}
    print("Aguzzi et al. 2003 Fig. 4 (read off figure): trough/peak, mean/peak, night/day")
    for k, v in AGUZZI.items():
        v = np.array(v, float)
        print(f"  {k}: trough/peak {v.min() / v.max():.3f}  mean/peak {v.mean() / v.max():.2f}  "
              f"6-h blocks (mean 1) {[round(float(v[i:i + 3].mean() / v.mean()), 2) for i in (0, 3, 6, 9)]}")
    for group in ("infauna", "epifauna", "nephrops"):
        wsets = ("stock x f", "stock", "diet") if group == "infauna" else ("stock x f",)
        for wset in wsets:
            print(f"\n===== {group} (weights: {wset}) =====")
            for dname, doy in DATES.items():
                for vname, v in VARIANT.items():
                    box = np.zeros_like(HOURS)
                    bw = 0.0
                    for cls in CLASSES:
                        a = group_profile(group, cls, doy, v, wset)
                        s = stats(a, doy)
                        out[f"{group}|{wset}|{dname}|{vname}|{cls}"] = s
                        if vname == "central" or cls == "shallow <150":
                            print(f"  {dname:10s} {vname:14s} {cls:13s} {fmt(s)}")
                        w = AREA[cls] * KREL["epifauna" if group == "epifauna" else group][cls]
                        box += w * a
                        bw += w
                    box /= bw
                    s = stats(box, doy)
                    out[f"{group}|{wset}|{dname}|{vname}|box"] = s
                    print(f"  {dname:10s} {vname:14s} {'BOX':13s} {fmt(s)}")
    print("\n===== nephrops, beds < 150 m, ALTERNATIVE crepuscular/nocturnal phase (twilight 1, night 0.5, day = trough) =====")
    for dname, doy in DATES.items():
        for vname, v in VARIANT.items():
            s = stats(nephrops(NEP_TROUGH["shallow <150"][v], "shallow <150", doy, crepuscular=True), doy)
            out[f"nephrops crepuscular|{dname}|{vname}|shallow <150"] = s
            print(f"  {dname:10s} {vname:14s} {'shallow <150':13s} {fmt(s)}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables",
                                     "prey_profiles.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
