"""Derived numbers for the 'Full-text update (4 papers)' section of literature.md.

Every input is typed in from the papers (page / table given at each constant); no downloaded
file is read. Stomach constants are the ones of s0_derivation.py (WGSAM 2024 square-root
evacuation; Jobling 1988 cod Cmax; Andersen & Riis-Vestergaard 2003 whiting Cmax).

Blocks:
 1. Temming & Mergardt 2002: the sandeel meal in Cmax-days, the population intake as a share
    of Cmax, the time this note's evacuation model needs to empty one sandeel (vs the paper's
    ~4 d), and the field stomach maximum against this note's S0 and G.
 2. Fall et al. 2021: the capelin meal and the capelin-fed consumption rate against Jobling
    Cmax for a 1300 g cod at 0.7 C.
 3. Morrisey et al. 1992: variance shares by spatial scale (Table 3).
 4. Bestley et al. 2008: meal size in % BW and the fasting structure (Table 1, p. 1229).
"""
import math

GER = {"cod": (0.00224, 1.30, 0.083), "whiting": (0.00171, 1.35, 0.081)}
LW = {"cod": (0.0055, 3.138), "whiting": (0.00509, 3.134)}


def rprime(sp, L, T, E):
    rho, lam, delta = GER[sp]
    return rho * math.exp(delta * T) * L ** lam * E ** -0.85  # g^0.5 / h


def cod_jobling_kj(W, T):  # kJ / d for a fish of W g
    return 0.223 * math.exp(0.104 * T - 0.000112 * T ** 3) * W ** 0.802


def whiting_arv_kj(L, T):  # kJ / d
    return 0.00122 * L ** 2.28 * math.exp(0.076 * T) * 6.08


def length_from_weight(sp, W):
    a, b = LW[sp]
    return (W / a) ** (1.0 / b)


def block1():
    print("== 1. Temming & Mergardt 2002 (whiting on sandeel, Scottish coast, May-June 1992)")
    W = 171.8   # mean whiting weight, p. 785 (simulation model)
    T = 7.9     # field temperature, p. 784
    meal = 12.0  # mean sandeel weight in the field, p. 791 (7 % of predator weight)
    interval_d = 3.9  # population mean interval, p. 787 and Table 3 run 3
    L = length_from_weight("whiting", W)
    print(f"whiting {W} g -> L {L:.1f} cm by the LW of s0_derivation (field fish 25-29.9 cm, p. 783)")
    print(f"meal 12 g = {100 * meal / W:.1f} % BW; intake 12 g / {interval_d} d = {meal / interval_d:.2f} g/d "
          f"= {100 * meal / interval_d / W:.2f} % BW/d (paper: 3 g/d, 1.7 % BW, p. 791)")
    # Authors' Cmax: Andersen pers. comm., ~2 % BW/d for sandeel at this size and temperature (p. 791)
    c_and = 0.02 * W
    print(f"vs authors' Cmax ~2 % BW/d ({c_and:.2f} g/d): meal = {meal / c_and:.1f} Cmax-d, "
          f"intake = {meal / interval_d / c_and:.2f} Cmax (paper: 'close to (85%) Cmax')")
    # ARV 2003 Wmax is 0.00122 L^2.28 exp(0.076 T) g SANDEEL / d at 6.08 kJ/g (see
    # ../../Cmax för vild fisk/scripts/C_ices_daily_ration.py), so the sandeel-gram basis needs no
    # energy conversion. The field sandeel were larger and probably richer (p. 791), which would
    # raise the intake share; not corrected here.
    E = 6.08
    c_arv = whiting_arv_kj(L, T) / E  # g sandeel / d
    Rp = rprime("whiting", L, T, E)
    t_empty = 2 * math.sqrt(meal) / Rp / 24  # d
    s0 = (c_arv / (24 * Rp)) ** 2
    phi = 1.28 + (1.92 - 1.28) * (min(max(L, 20), 40) - 20) / 20
    G = phi ** 2 * s0
    print(f"vs ARV 2003 Wmax (sandeel basis, the reference of the ICES whiting x statistics): {c_arv:.2f} g/d = "
          f"{100 * c_arv / W:.2f} % BW/d; meal = {meal / c_arv:.1f} Cmax-d; intake = {meal / interval_d / c_arv:.2f} Cmax [D]")
    print(f"this note's evacuation model (E {E}) empties one 12 g sandeel in {t_empty:.1f} d (paper: interval ~ total "
          f"evacuation time of one sandeel, ~4 d, p. 789); S0 {100 * s0 / W:.1f} % BW, phi {phi:.2f}, G {100 * G / W:.1f} % BW")
    print("paper: field stomach max 19 % BW (4 sandeels, p. 786, 791); fish with two sandeels held > 10 % BW (p. 791); "
          f"max / G = {19 / (100 * G / W):.1f}, max / S0 = {19 / (100 * s0 / W):.1f}; > 10 % BW / S0 > {10 / (100 * s0 / W):.1f}")
    print("field stomach-count shares 0/1/2/3/4 sandeels: 22/57/19/2/0 % (p. 787); best simulation (p 0.3/d) "
          "14-20/44-46/30-31/6-8/0 % (Table 3 runs 3, 3*)")
    print("North Sea mean stomach content ~1.5 % BW (Daan 1989; Hislop et al. 1997) vs ~4 % BW at the site (p. 791)")
    print()


def block2():
    print("== 2. Fall et al. 2021 (Barents Sea cod 30-70 cm on capelin, Aug-Oct 2004-2015)")
    W = 1300.0  # g, the paper's worked example, p. 811
    T = 0.7     # C, p. 811
    meal = 44.0  # g initial capelin meal ('half digested' median 22 g), p. 811
    rate_med = 0.0073  # median capelin consumption of capelin-fed cod, % BW/d / 100, p. 808
    rate_lo, rate_hi = 0.0004, 0.026  # range, p. 808
    kj = cod_jobling_kj(W, T)
    # Jobling Cmax at 0.7 C is an extrapolation and the capelin energy density is a judgement;
    # Fall et al. compute consumption with a capelin-only evacuation model (their Eq. 1), so
    # these ratios are [D/J] only.
    for E in (4.2, 5.0, 6.0):  # kJ/g capelin, autumn capelin are fat; range [J]
        c = kj / E
        print(f"  E {E} kJ/g: Jobling Cmax {c:.1f} g/d = {100 * c / W:.2f} % BW/d; 44 g meal = {100 * meal / W:.1f} % BW "
              f"= {meal / c:.1f} Cmax-d; median capelin-fed rate 0.73 % BW/d = {rate_med * W / c:.2f} Cmax "
              f"(range {rate_lo * W / c:.2f}-{rate_hi * W / c:.1f})")
    print("paper: 38 % of non-empty stomachs held capelin (22 % capelin only + 16 % mixed), capelin 59 % of prey mass; "
          "empties 9.2 % (excluded, p. 805); 'only every third cod had capelin' (p. 808, 811)")
    print("paper: meal digests to the median in ~54 h (p. 811); capelin in stomachs 'generally exceeded the amount that cod "
          "can digest in a day' (p. 811)")
    print()


def block3():
    print("== 3. Morrisey et al. 1992 (Botany Bay, 6 m, Sept 1990; cores 10 cm diameter, 0.5 mm sieve)")
    # Table 3 (p. 201): variance components, untransformed data. Scales: residual = cores 1 m apart;
    # Plot = 10 m; Site = 100 m (sites ~50 m across); Location = 1 km; Side of Bay = 3.5 km.
    names = ["Sides 3.5 km", "Location 1 km", "Site 100 m", "Plot 10 m", "Core 1 m"]
    t3 = {
        "total individuals": [25035, 6508, 25059, 43095, 26130],
        "total no. taxa": [0, 24, 4, 6, 7],
        "polychaetes": [0, 3240, 6501, 1394, 1882],
        "syllids": [0, 394, 1236, 414, 590],
        "spionids": [261, 0, 21, 23, 125],
        "sabellids": [55, 20, 3, 3, 9],
        "cirratulids": [5, 1, 1, 0, 4],
        "amphipods": [26539, 0, 7710, 31011, 17124],
        "caprellids": [0, 65, 2, 22, 61],
        "bivalves": [0, 4, 1, 1, 5],
    }
    print(f"{'taxon':18s} " + " ".join(f"{n:>13s}" for n in names) + "   <=10 m  <=100 m (within 1 km)")
    for k, v in t3.items():
        tot = sum(v)
        sh = [x / tot for x in v]
        print(f"{k:18s} " + " ".join(f"{s:13.2f}" for s in sh) + f"   {sh[3] + sh[4]:6.2f}  {sh[2] + sh[3] + sh[4]:6.2f}")
    v = t3["total individuals"]
    tot = sum(v)
    print(f"total individuals: SD among single cores {math.sqrt(tot):.0f} per core; SD of 1-km location means "
          f"(Location + Sides components) {math.sqrt(v[0] + v[1]):.0f}")
    # The grand mean is not tabulated. Two readings: Fig. 2 by eye (plot means mostly 100-700 per core,
    # grand mean ~300-400) and the delta-method ratio of the untransformed to the (x+1)^0.5 residual
    # variance (26130 / (4 x 11.77) ~ 555). Both [D], rough.
    for mean in (300, 400, 555):
        print(f"  grand mean {mean}/core: CV single cores {math.sqrt(tot) / mean:.2f}; CV of 1-km means "
              f"{math.sqrt(v[0] + v[1]) / mean:.2f}; CV between 1-km locations within a side "
              f"{math.sqrt(v[1]) / mean:.2f}")
    print()


def block4():
    print("== 4. Bestley et al. 2008 (juvenile southern bluefin tuna, archival tags, 1998-2000)")
    L = 99.0  # cm fork length, mean of 19 fish, p. 1224
    W = 3.13088e-5 * L ** 2.9058  # kg, Robins 1963 as in the paper's footnote, p. 1230
    feed = 0.85  # kg mean feed size, p. 1226
    daily = 0.75  # kg/d mean intake, Table 1
    fdays = 0.763  # share of days with feeding, Table 1
    print(f"W(99 cm) = {W:.1f} kg; mean feed {feed} kg = {100 * feed / W:.1f} % BW; daily intake 0.75 kg = "
          f"{100 * daily / W:.1f} % BW/d (paper: ration 3.8 +- 0.5 %, 2.9-4.9 %, p. 1230)")
    print(f"intake per feeding day {daily / fdays:.2f} kg = {100 * daily / fdays / W:.1f} % BW; feeds per feeding day 1.17")
    nonfeed = 1 - fdays
    fast_share = 0.305  # of non-feeding days in fasts of 5-24 d, p. 1229
    print(f"non-feeding days {nonfeed:.3f} of all days; in fasts of 5-24 d: {nonfeed * fast_share:.3f} of all days "
          f"(428 d over 54 fasts in 17 of 19 fish); isolated or short gaps: {nonfeed * (1 - fast_share):.3f}")
    print("99.5 % of fasting days at daily SST > 15 C; 87.8 % of fasts on tortuous track sections (residency), p. 1229")
    print("If every feeding day were one full day's ration, mean / feeding-day intake = share of days fed = "
          f"{fdays:.2f}; outside the >= 5 d fasts {fdays / (1 - nonfeed * fast_share):.2f} of days are fed [D]")
    print()


if __name__ == "__main__":
    block1()
    block2()
    block3()
    block4()
