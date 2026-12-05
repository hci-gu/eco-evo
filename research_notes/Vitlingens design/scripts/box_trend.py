"""Whiting's biomass index in the box, NS-IBTS GOV Q1 and Q3 2000-2025, and its log-linear trend (2026-12-05).

Usage: python3 -I box_trend.py <gov dir> <a_<100> <a_100-150> <a_150-250> <a_>=250>
gov dir: research_notes/"Sejens djupläge"/data/gov (ShootLat haul key). Index per year and quarter = sum over bed
classes of the box's cell share a_k x the class's mean kg/h (whiting all lengths, W = 0.0058 L^3.10; a class
without hauls that year counts at the class's all-year mean ratio to the sampled classes [J]). Trend = OLS slope of
ln(index) on year; 90 % interval from a year bootstrap. Also cod >= 20 cm for the predator side.
"""
import csv, gzip, math, random, sys
from pathlib import Path
d = Path(sys.argv[1]); AREA = [float(v) for v in sys.argv[2:6]]
LAT, LON = (57.7, 58.4), (9.9, 11.3)
W = {126438: ("whiting", 0.0058, 3.10), 126436: ("cod20", 0.0077, 3.07)}
H = {}
with open(d / "hauls.csv") as fh:
    for r in csv.DictReader(fh):
        lat, lon = float(r["ShootLat"]), float(r["ShootLong"])
        if LAT[0] <= lat <= LAT[1] and LON[0] <= lon <= LON[1]:
            dep = float(r["Depth"]); c = sum(dep >= e for e in (100, 150, 250))
            H[(r["Year"], r["Quarter"], r["Ship"].strip(), r["HaulNo"].strip(), r["ShootLat"].strip())] = dict(
                y=int(r["Year"]), q=int(r["Quarter"]), c=c, whiting=0.0, cod20=0.0)
with gzip.open(d / "catch.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        sp = int(r["aphia"])
        if sp not in W: continue
        h = H.get((r["Year"], r["Quarter"], r["Ship"].strip(), r["HaulNo"].strip(), r["ShootLat"].strip()))
        if h is None: continue
        L, n = float(r["length_cm"]), float(r["n_per_h"])
        name, a, b = W[sp]
        if L <= 0 or n <= 0 or (name == "cod20" and L < 20): continue
        h[name] += n * a * L ** b / 1000.0
hauls = list(H.values())

def index(sp, q):
    # all-year class means (for classes missing in a year)
    allm = [sum(h[sp] for h in hauls if h["q"] == q and h["c"] == k) / max(1, sum(1 for h in hauls if h["q"] == q and h["c"] == k)) for k in range(4)]
    out = {}
    for y in sorted({h["y"] for h in hauls if h["q"] == q}):
        sub = [h for h in hauls if h["q"] == q and h["y"] == y]
        m = [None] * 4
        for k in range(4):
            g = [h[sp] for h in sub if h["c"] == k]
            if g: m[k] = sum(g) / len(g)
        have = [k for k in range(4) if m[k] is not None and allm[k] > 0]
        if not have: continue
        scale = sum(m[k] for k in have) / sum(allm[k] for k in have)
        out[y] = (sum(AREA[k] * (m[k] if m[k] is not None else allm[k] * scale) for k in range(4)), len(sub))
    return out

def slope(pts):
    n = len(pts); mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)

def trend(idx, y0, y1):
    pts = [(y, math.log(v)) for y, (v, n) in idx.items() if y0 <= y <= y1 and v > 0]
    random.seed(3); bs = sorted(slope(random.choices(pts, k=len(pts))) for _ in range(2000)
                               if len({p[0] for p in pts}) > 2)
    return slope(pts), bs[100], bs[1899], len(pts)

for sp in ("whiting", "cod20"):
    for q in (1, 3):
        idx = index(sp, q)
        print(f"\n{sp} Q{q} index kg/h (box area-weighted), hauls:")
        print("  " + "  ".join(f"{y}:{v:.0f}({n})" for y, (v, n) in idx.items()))
        for y0, y1 in ((2000, 2025), (2000, 2012), (2013, 2025), (2015, 2025)):
            s, lo, hi, n = trend(idx, y0, y1)
            print(f"  trend {y0}-{y1}: {s:+.3f} /yr (90 % {lo:+.3f} to {hi:+.3f}; {n} years)")
