"""Hours per day that the light AT THE BED exceeds prey-relevant thresholds, by bed depth and date (58.15 N).

Usage: python3 -I bed_light_hours.py > ../tables/bed_light_hours_stdout.txt

Light convention copied (not imported) from research_notes/"Ljus under 65 m"/scripts/deep_light.py and
bed_light.py: clear-sky surface illuminance vs sun elevation x 0.5 cloud factor; 0-2 m K 0.30; 2-20 m
K = 1.56/Secchi(month); 20-50 m 0.109; 50-65 m 0.091; below 65 m the VOTO glider K for 150-250 m beds:
mid-water (>= 100 m above the bed) 0.092 and near-bed bands 75-100 / 50-75 / 25-50 / 0-25 m above the bed
0.098 / 0.102 / 0.115 / 0.139 (median), bracket p25 (bright) 0.076 0.080 0.087 0.098 0.117 and p75 (dark)
0.109 0.116 0.120 0.146 0.160. lx -> umol at 54 lx per umol (the convention).

Thresholds (sources in prey_availability.md):
  1 lx          upper bound of the Nephrops activity window (Farmer 1975, "1 to 10-5 lx")
  1e-5 lx       lower bound of that window
  1.35e-4 lx    = 2.5e-6 umol m-2 s-1, the light that suppressed Amphiura filiformis arm activity in the lab
                (Delroisse et al. 2014: 1.5e12 photons s-1 m-2; 1.5e12 / 6.022e17 = 2.5e-6 umol)
Output: noon bed light per depth and date; hours per day above each threshold; hours of 'bed darkness'
(below 1e-5 lx) = the hours a light-cued prey would treat as night.
"""
import math

import numpy as np

LAT = 58.15
SECCHI = {1: 5.0, 2: 7.0, 3: 7.0, 4: 8.5, 5: 8.0, 6: 7.0, 7: 10.0, 8: 9.5, 9: 8.0, 10: 9.0, 11: 9.0, 12: 11.5}
LX_PER_UMOL = 54.0
KSETS = {
    "median": (0.092, 0.098, 0.102, 0.115, 0.139),
    "p25 bright": (0.076, 0.080, 0.087, 0.098, 0.117),
    "p75 dark": (0.109, 0.116, 0.120, 0.146, 0.160),
}
DATES = {"21 Jun": (172, 6), "21 Mar/Sep": (80, 3), "21 Dec": (355, 12), "15 Feb": (46, 2), "15 Aug": (227, 8)}
DEPTHS = (75, 100, 125, 150, 175, 200, 250, 300)
THRESH = {"1 lx": 1.0, "1.35e-4 lx": 1.35e-4, "1e-5 lx": 1e-5}
HOURS = np.arange(0.025, 24, 0.05)


def surface_lux(h):
    pts = [(-18, 6e-4), (-12, 8e-3), (-6, 3.0), (0, 500.0), (5, 1.3e5 * math.sin(math.radians(5)))]
    if h >= 5:
        return 1.3e5 * math.sin(math.radians(h))
    if h <= -18:
        return 6e-4
    for (h0, e0), (h1, e1) in zip(pts[:-1], pts[1:]):
        if h0 <= h <= h1:
            f = (h - h0) / (h1 - h0)
            return math.exp(math.log(e0) + f * (math.log(e1) - math.log(e0)))
    return 6e-4


def elevation(doy, hour):
    dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365.0)
    ha = math.radians(15 * (hour - 12))
    phi = math.radians(LAT)
    s = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def tau(D, month, ks):
    k_far, k75, k50, k25, k0 = ks
    lay = [(0, 2, 0.30), (2, 20, 1.56 / SECCHI[month]), (20, 50, 0.109), (50, 65, 0.091)]
    for top, bot, k in [(65, D - 100, k_far), (D - 100, D - 75, k75), (D - 75, D - 50, k50),
                        (D - 50, D - 25, k25), (D - 25, D, k0)]:
        top = max(top, 65)
        if bot > top:
            lay.append((top, bot, k))
    t = 0.0
    for top, bot, k in lay:
        if D > top:
            t += k * (min(D, bot) - top)
    return t


def main():
    print(__doc__.split("Usage")[0].strip())
    for kname, ks in KSETS.items():
        print(f"\n=== K set: {kname} ===")
        for dname, (doy, month) in DATES.items():
            E0 = np.array([surface_lux(elevation(doy, h)) * 0.5 for h in HOURS])
            print(f"\n{dname}: noon bed light (lx) and hours/day above threshold")
            print("  bed m   noon lx    midnight lx   " + "  ".join(f">{t:>10s}" for t in THRESH))
            for D in DEPTHS:
                T = math.exp(-tau(D, month, ks))
                E = E0 * T
                hrs = [float(np.sum(E > v)) * 0.05 for v in THRESH.values()]
                print(f"  {D:5d}  {E.max():9.2e}  {E.min():11.2e}   " + "  ".join(f"{h:10.1f} h" for h in hrs))


if __name__ == "__main__":
    main()
