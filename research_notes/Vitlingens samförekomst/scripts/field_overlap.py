"""Field co-occurrence of whiting with its benthivore predator, split into the part between bed-depth
classes and the part within a class (2026-12-05; user: "utred fältöverlappet i GOV-halen").

Usage: python3 -I field_overlap.py <gov dir> <a_<100> <a_100-150> <a_150-250> <a_>=250>
  gov dir: research_notes/"Sejens djupläge"/data/gov (hauls.csv, catch.csv.gz; NS-IBTS GOV Q1 + Q3
  2000-2025, haul key with ShootLat, parsed text only). a_k: the box's cell share per bed class
  (maps/depth.npz), passed in so this script reads no project file.

Box 57.7-58.4 N, 9.9-11.3 E (tools/make_depth_map.py bbox). Biomass per haul = sum over length classes of
n/h x W(L) (g, cm): whiting 0.0058/3.10, cod 0.0077/3.07 (as gov_overlap.py), haddock 0.0068/3.10 [J,
FishBase North Sea order]. Predator x: cod >= 20 cm (the pair's booked flow is cod's, SMS cod -> whiting);
sensitivity: cod >= 20 cm + haddock >= 20 cm. Prey y: whiting 10-28 cm (cod's window at ratio ~0.40) and all
whiting.

Area-weighted Lloyd overlap over the box (each class's haul means stand for its area a_k):
  L      = sum_k a_k m_k(xy) / (X Y),       X = sum_k a_k m_k(x), Y = sum_k a_k m_k(y)
  L_btw  = sum_k a_k m_k(x) m_k(y) / (X Y)  (the class shares alone, uniform inside a class)
  L_in   = L / L_btw                        (co-occurrence inside the classes, haul scale ~3-4 km)
  L_in,k = m_k(xy) / (m_k(x) m_k(y))
90 % intervals: hauls resampled within each class (1000 draws). The engine's calibration (copy P, 349) spread
both groups uniformly inside their GOV class shares, i.e. it assumed L_in = 1.
"""
import csv
import gzip
import math
import random
import sys
from pathlib import Path

d = Path(sys.argv[1])
AREA = [float(v) for v in sys.argv[2:6]]
LAT, LON = (57.7, 58.4), (9.9, 11.3)
EDGES = (100.0, 150.0, 250.0)
W = {126438: (0.0058, 3.10), 126436: (0.0077, 3.07), 126437: (0.0068, 3.10)}


def cls(depth):
    return sum(depth >= e for e in EDGES)


hauls = {}
with open(d / "hauls.csv") as fh:
    for r in csv.DictReader(fh):
        lat, lon = float(r["ShootLat"]), float(r["ShootLong"])
        if not (LAT[0] <= lat <= LAT[1] and LON[0] <= lon <= LON[1]):
            continue
        key = (r["Year"], r["Quarter"], r["Ship"].strip(), r["HaulNo"].strip(), r["ShootLat"].strip())
        hauls[key] = dict(year=int(r["Year"]), q=int(r["Quarter"]), c=cls(float(r["Depth"])),
                          cod=0.0, codhad=0.0, w1028=0.0, wall=0.0)
with gzip.open(d / "catch.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        sp = int(r["aphia"])
        if sp not in W:
            continue
        h = hauls.get((r["Year"], r["Quarter"], r["Ship"].strip(), r["HaulNo"].strip(), r["ShootLat"].strip()))
        if h is None:
            continue
        L, n = float(r["length_cm"]), float(r["n_per_h"])
        if L <= 0 or n <= 0:
            continue
        a, b = W[sp]
        kg = n * a * L ** b / 1000.0
        if sp == 126438:
            h["wall"] += kg
            if 10 <= L < 28:
                h["w1028"] += kg
        elif L >= 20:
            h["codhad"] += kg
            if sp == 126436:
                h["cod"] += kg
H = list(hauls.values())
print(f"box GOV hauls 2000-2025: {len(H)} (Q1 {sum(h['q'] == 1 for h in H)}, Q3 {sum(h['q'] == 3 for h in H)}); "
      f"per class {[sum(h['c'] == k for h in H) for k in range(4)]}; area shares {AREA}")


def stats(sub, px, py):
    by = [[h for h in sub if h["c"] == k] for k in range(4)]
    mx, my, mxy = [], [], []
    for g in by:
        n = len(g)
        mx.append(sum(h[px] for h in g) / n if n else 0.0)
        my.append(sum(h[py] for h in g) / n if n else 0.0)
        mxy.append(sum(h[px] * h[py] for h in g) / n if n else 0.0)
    # Classes without hauls (>= 250 m) carry no catch: their area dilutes X and Y alike.
    X = sum(a * v for a, v in zip(AREA, mx))
    Y = sum(a * v for a, v in zip(AREA, my))
    if X <= 0 or Y <= 0:
        return None
    L = sum(a * v for a, v in zip(AREA, mxy)) / (X * Y)
    Lb = sum(a * u * v for a, u, v in zip(AREA, mx, my)) / (X * Y)
    Lk = [(mxy[k] / (mx[k] * my[k]) if mx[k] > 0 and my[k] > 0 else float("nan")) for k in range(4)]
    sx = [a * v / X for a, v in zip(AREA, mx)]
    sy = [a * v / Y for a, v in zip(AREA, my)]
    return dict(L=L, Lb=Lb, Lin=L / Lb, Lk=Lk, sx=sx, sy=sy)


def boot(sub, px, py, nb=1000):
    random.seed(7)
    by = [[h for h in sub if h["c"] == k] for k in range(4)]
    out = {"L": [], "Lb": [], "Lin": []}
    for _ in range(nb):
        s = [h for g in by if g for h in random.choices(g, k=len(g))]
        r = stats(s, px, py)
        if r:
            for k in out:
                out[k].append(r[k])
    q = {}
    for k, v in out.items():
        v.sort()
        q[k] = (v[int(0.05 * len(v))], v[int(0.95 * len(v)) - 1])
    return q


def fmt(v):
    return "  nan" if v != v else f"{v:5.2f}"


for label, sub in (("Q1", [h for h in H if h["q"] == 1]), ("Q3", [h for h in H if h["q"] == 3]),
                   ("Q1+Q3", H), ("Q1+Q3 2000-12", [h for h in H if h["year"] <= 2012]),
                   ("Q1+Q3 2013-25", [h for h in H if h["year"] > 2012])):
    print(f"\n{label}: {len(sub)} hauls")
    for px in ("cod", "codhad"):
        for py in ("w1028", "wall"):
            r = stats(sub, px, py)
            if r is None:
                continue
            ci = boot(sub, px, py)
            print(f"  {px:6s} x {py:5s}  L {r['L']:5.2f} ({ci['L'][0]:.2f}-{ci['L'][1]:.2f})  "
                  f"L_btw {r['Lb']:5.2f} ({ci['Lb'][0]:.2f}-{ci['Lb'][1]:.2f})  "
                  f"L_in {r['Lin']:5.2f} ({ci['Lin'][0]:.2f}-{ci['Lin'][1]:.2f})  "
                  f"L_in by class {' '.join(fmt(v) for v in r['Lk'])}")
            print(f"  {'':17s}class shares pred {' '.join(f'{v:.3f}' for v in r['sx'])}   "
                  f"prey {' '.join(f'{v:.3f}' for v in r['sy'])}")
