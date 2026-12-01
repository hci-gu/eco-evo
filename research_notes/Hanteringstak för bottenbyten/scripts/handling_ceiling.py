"""Handling (bite-rate) ceiling versus the digestive Cmax for the benthivore group's bed prey.

Jeschke et al. 2002: maximum intake = 1 / max(b, c), b = digestion time per unit food, c =
handling time per unit food. For an item of wet mass m (mg) and pure handling time t (s),
c = t / m. At the group Cmax the fish needs N = Cmax * M / (E * m) items per day; the handling
those items take is N * t / 3600 hours per day. Handling binds (SSS) where that exceeds the
hours the fish forages.

Run: python3 -I scripts/handling_ceiling.py  (no inputs; every number is below with its grade)
Grades: F full text, A abstract, S secondary (citing source named), D derived here, J judgement.
"""

CMAX = 104.7          # kJ/kg/d, benthivore group ceiling at 7.4 C (library / earlier note)
E = 2.6               # kJ/g wet, infauna (library)
NEED = CMAX / E       # g wet per kg fish per day at Cmax
MASSES = (0.1, 0.5, 2.0)   # kg

# ---- temperature: Holmes 1979 measured at 15 C; box bottom 7.4 C ---------------------------
# Q10 of motor/handling rates 1.5-2.5, central 2 [J]
def tfac(q10):
    return q10 ** ((15.0 - 7.4) / 10.0)
TF = {'lo': tfac(1.5), 'c': tfac(2.0), 'hi': tfac(2.5)}

# ---- pure handling per item at 15 C, Holmes 1979 thesis Appendix 2 + Table 33 [F, D] ----------
# durations (s) summed over all 30-min sessions; BT is logged at 1 s per successful bite, so
# BT = number of bites. Pure handling per item = (LG + BT + CV) / BT.
HOLMES = {  # trial: (fish, mean TL cm, prey, LG s, BT s, CV s, session total s)
    'plaice/worms':     ('plaice', 10.4, 'enchytraeid', 32, 611, 3487, 10800),
    'plaice/corophium': ('plaice', 11.4, 'Corophium', 0, 174, 1313, 10800),
    'flounder/worms':   ('flounder', 10.3, 'enchytraeid', 0, 88, 138, 3600),
    'flounder/coroph':  ('flounder', 10.8, 'Corophium', 1, 103, 686, 7200),
    'sole/worms':       ('sole', 18.1, 'enchytraeid', 0, 713, 1667, 23400),
}
# median attack interval (Table 33, s, measured from 1 s after an attack): plaice W 8, C 21;
# flounder W 7, C 18; sole W 12. Means 16, 56, 40, 56, 30.

print('1. Measured handling per item at 15 C (Holmes 1979, Appendix 2 [F], per item [D])')
print(f"{'trial':18s} {'TL cm':>6s} {'items':>6s} {'handle s/item':>13s} {'cycle s/item':>12s} {'handling share of session':>26s}")
h_worm = []
for k, (fish, tl, prey, lg, bt, cv, tot) in HOLMES.items():
    th = (lg + bt + cv) / bt
    cyc = tot / bt
    print(f"{k:18s} {tl:6.1f} {bt:6d} {th:13.2f} {cyc:12.1f} {(lg + bt + cv) / tot:26.2f}")
    if prey == 'enchytraeid':
        h_worm.append(th)
h_worm.sort()
T15 = {'lo': h_worm[0], 'c': h_worm[1], 'hi': h_worm[2]}           # soft items, 15 C
T74 = {'lo': T15['lo'] * TF['lo'], 'c': T15['c'] * TF['c'], 'hi': T15['hi'] * TF['hi']}
# full cycle (session time per successful bite, pauses and burying included), plaice worms
C15 = {'lo': 9.0, 'c': 10800 / 611, 'hi': 3600 / 88}     # lo = plaice median interval 8 s + 1 s [F]
C74 = {k: C15[k] * TF[k] for k in C15}
print(f"\nSoft-item pure handling at 15 C: {T15['lo']:.2f} / {T15['c']:.2f} / {T15['hi']:.2f} s "
      f"(flounder / sole / plaice on enchytraeids)")
print(f"Temperature factor 15 -> 7.4 C (Q10 1.5 / 2 / 2.5) [J]: {TF['lo']:.2f} / {TF['c']:.2f} / {TF['hi']:.2f}")
print(f"Pure handling at 7.4 C, low / central / high: {T74['lo']:.1f} / {T74['c']:.1f} / {T74['hi']:.1f} s")
print(f"Full cycle at 7.4 C (plaice median interval / plaice session mean / flounder session mean): "
      f"{C74['lo']:.0f} / {C74['c']:.0f} / {C74['hi']:.0f} s")

# ---- bite (item) mass, mg wet: (central, low, high) per fish mass, fixed and scaled ---------
# fixed  = the measured small-fish value held at every fish size (the earlier note's assumption)
# scaled = mass rising with fish size up to the prey-side cap
ITEMS = {
    'Amphiura arm tip': dict(
        fixed=(2.0, 1.0, 5.0),
        scaled={0.1: (2.0, 1.0, 5.0), 0.5: (4.0, 2.0, 9.0), 2.0: (6.0, 3.0, 9.0)},
        src='fixed: Duineveld & van Noort 1986 0.84 g / 420 arms = 2.0 mg [A, D]; '
            'cap: exposed tip 0.03-0.09 of a ~100 mg animal = 3-9 mg [J on earlier note]'),
    'Bivalve siphon tip': dict(
        fixed=(1.2, 0.16, 1.2),
        scaled={0.1: (10.0, 5.0, 15.0), 0.5: (15.0, 5.0, 30.0), 2.0: (15.0, 2.0, 30.0)},
        src='fixed: Sasaki et al. 2002 Wp asymptote 1.23 mg, 0.155 mg at 16 mm SL [F]; '
            'scaled: Tomiyama et al. 2004 age-1 (97-153 mm SL) tips 2.60 x 3.71 mm vs age-0 1.43 x 1.33 mm '
            '= ~9x volume -> ~10 mg [F, D]; Arrighetti et al. 2005 85.5 g / 5921 tips = 14.4 mg '
            '[S, Lees 2024]; 2 kg cap and low end [J] (box bivalves mostly small Abra nitida)'),
    'Polychaete palp/head': dict(
        fixed=(0.5, 0.1, 2.0),
        scaled={0.1: (0.5, 0.1, 2.0), 0.5: (1.0, 0.2, 3.0), 2.0: (2.0, 0.5, 5.0)},
        src='[J]: no measured mass of a cropped palp or head found'),
    'Lugworm-type tail nip': dict(
        fixed=(28.0, 21.0, 37.0),
        scaled={0.1: (28.0, 21.0, 37.0), 0.5: (28.0, 21.0, 37.0), 2.0: (28.0, 21.0, 37.0)},
        src='de Vlas 1979b via Lees 2024 [S]: 120 mg AFDW per worm per yr over 2.2-3.8 nips per month, '
            'Mar-Dec -> 3.2-5.5 mg AFDW per nip; x 1/0.15 AFDW:wet [J] -> 21-37 mg wet [D]'),
    'Whole small polychaete': dict(
        fixed=(30.0, 20.0, 64.0),
        scaled={0.1: (30.0, 20.0, 64.0), 0.5: (64.0, 30.0, 410.0), 2.0: (410.0, 64.0, 1083.0)},
        src='ICES DB box medians (earlier note Q3_ices_items_stdout [D]): plaice 30 mg, all 64 mg '
            '(p75 410), cod 1083 mg'),
    'Whole ophiuroid': dict(
        fixed=(16.0, 7.0, 33.0),
        scaled={0.1: (16.0, 7.0, 33.0), 0.5: (58.0, 16.0, 128.0), 2.0: (128.0, 33.0, 152.0)},
        src='ICES DB box medians [D]: plaice 16 mg, LRD 58, cod 128, all 33 (p25 7, p75 152)'),
}


def hours(n_items, t):
    return n_items * t / 3600.0


print(f"\n2. Bites per day at Cmax and hours of handling per day at 7.4 C")
print(f"Cmax {CMAX} kJ/kg/d / E {E} kJ/g = {NEED:.1f} g wet per kg per day "
      f"({NEED * 0.1:.1f} / {NEED * 0.5:.1f} / {NEED * 2:.1f} g/d at 0.1 / 0.5 / 2 kg)")
print("hours = items x t / 3600; central = central mass x central t; range = (high mass, low t) - "
      "(low mass, high t). 'cycle' = items x full cycle (search + pauses at the lab density, plaice).")
print("ceiling/Cmax = intake a fish could reach in 24 h of pure handling on that item alone / Cmax.\n")
rows = []
for scen in ('fixed', 'scaled'):
    print(f"--- bite mass {scen.upper()} ---")
    print(f"{'item':24s} {'M kg':>5s} {'mg':>6s} {'bites/d':>9s} {'handle h/d':>11s} {'(range)':>15s} "
          f"{'cycle h/d':>10s} {'ceil/Cmax 24h':>13s}")
    for name, it in ITEMS.items():
        for M in MASSES:
            mc, mlo, mhi = it['fixed'] if scen == 'fixed' else it['scaled'][M]
            g_day = NEED * M
            n_c = g_day * 1000 / mc
            h_c = hours(n_c, T74['c'])
            h_lo = hours(g_day * 1000 / mhi, T74['lo'])
            h_hi = hours(g_day * 1000 / mlo, T74['hi'])
            cyc = hours(n_c, C74['c'])
            ceil = 24.0 / h_c
            rows.append((scen, name, M, mc, n_c, h_c, h_lo, h_hi, cyc, ceil))
            print(f"{name:24s} {M:5.1f} {mc:6.1f} {n_c:9.0f} {h_c:11.1f} ({h_lo:5.1f}-{h_hi:6.1f}) "
                  f"{cyc:10.1f} {ceil:13.2f}")
    print()

print("2b. Sensitivity of the handling hours to t (fixed mass, Amphiura arm tip 2 mg):")
for lab, t in (('measured central at 15 C, no temperature factor', T15['c']),
               ('central at 7.4 C (x Q10 2 [J])', T74['c']),
               ('plaice only (the one member measured), 15 C', T15['hi']),
               ('plaice only at 7.4 C (x Q10 2 [J])', T15['hi'] * TF['c'])):
    hh = [NEED * M * 1000 / 2.0 * t / 3600 for M in MASSES]
    print(f"  t {t:5.2f} s  {lab:50s}: {hh[0]:5.1f} / {hh[1]:5.1f} / {hh[2]:6.1f} h/d at 0.1 / 0.5 / 2 kg")
print("  Cmax per kg is held constant over fish mass (the model's group value). With a real mass")
print("  exponent of about -0.25 relative to a ~0.3 kg reference [J], the 2 kg need is ~0.6x and the")
print("  0.1 kg need ~1.3x the values above.\n")
print("Sources of the bite masses:")
for name, it in ITEMS.items():
    print(f"  {name}: {it['src']}")

# ---- 3. group level: share of the diet that is cropped parts ------------------------------
# member weights (long-run 2001-25 GOV, Fiskgrupper i rutan/benthivores) and cropped share of
# the member's diet mass, central (low, high), with the basis
MEMBERS = [
    ('haddock', 0.386, 0.12, 0.05, 0.30,
     'ophiuroids 24 % + polychaetes 31 % of NNS 2025 diet mass [D]; arms per Mattson 1992 via Skold 1994 '
     '[S], but identified ICES haddock ophiuroids are whole Ophiothrix (240 items) and haddock also eat '
     'discs: half the ophiuroid mass as arms + a few polychaete parts [J]; 0.25-0.30 = all as arms'),
    ('cod', 0.314, 0.01, 0.0, 0.05,
     'bed infauna 3-12 % and mostly whole Aphrodita [D]; no cropping reported [J]'),
    ('long rough dab', 0.126, 0.05, 0.0, 0.20,
     'ophiuroids 7.5 % (1991) [D]; ICES items Ophiothrix whole [D]; arms unknown [J]'),
    ('dab', 0.045, 0.25, 0.10, 0.50,
     'arms "important" (Duineveld & van Noort 1986 [A]; Kaiser & Ramsay 1997 [F]) [J]'),
    ('plaice', 0.038, 0.40, 0.20, 0.60,
     'Skagerrak 2024: ophiuroids 47 %, bivalves 26 %, polychaetes 15 % [D]; Wadden Sea 36 % '
     'regenerable (de Vlas 1979a via Lees 2024 [S]) [J]'),
    ('witch', 0.017, 0.20, 0.10, 0.30, 'polychaete feeder (Bergstad et al. 2003) [J]'),
    ('lemon sole', 0.009, 0.45, 0.30, 0.60, 'polychaete heads/palps, polyps (Rae 1965 via FishBase) [J]'),
    ('others', 0.065, 0.05, 0.0, 0.10, 'rays, hagfish, gurnard, weever [J]'),
]
wsum = sum(m[1] for m in MEMBERS)
fc = sum(m[1] * m[2] for m in MEMBERS) / wsum
fl = sum(m[1] * m[3] for m in MEMBERS) / wsum
fh = sum(m[1] * m[4] for m in MEMBERS) / wsum
print("\n3. Cropped parts as a share of each member's diet mass (J on D/S) and group weighting")
for n, w, c, lo, hi, why in MEMBERS:
    print(f"  {n:15s} w {w:5.3f}  cropped {c:4.2f} ({lo:.2f}-{hi:.2f})  {why}")
print(f"  group, biomass-weighted: {fc:.3f} ({fl:.3f}-{fh:.3f}) of the whole diet mass")

# ---- 4. mixed-diet handling hours at Cmax -------------------------------------------------
# cropped parts split as arms 0.5, siphon tips 0.3, palps/heads 0.2 [J]; the rest whole items
# (whole polychaete / ophiuroid mean of the two classes).


def class_hours(scen, name, M):
    for r in rows:
        if r[0] == scen and r[1] == name and r[2] == M:
            return r[5]


PART_MIX = {'Amphiura arm tip': 0.5, 'Bivalve siphon tip': 0.3, 'Polychaete palp/head': 0.2}
print("\n4. Handling hours per day at Cmax for a mixed diet (central t 7.4 C); parts mix arms 0.5,")
print("   siphons 0.3, palps 0.2 [J]; whole items = mean of whole polychaete and whole ophiuroid.")
print("   Hours add as the time per gram: h = sum_i share_i x hours_i (each at the full ration).")
print(f"   'cycle' = the same with the full lab cycle per item (x {C74['c'] / T74['c']:.1f}: search, pauses and")
print("   burying at the lab density of ~190 free prey per m2 included; plaice on worms).")
print(f"{'scenario':8s} {'M kg':>5s} {'parts only':>10s} {'whole only':>10s} "
      f"{'group f':>8s} {'f low':>6s} {'f high':>7s} {'cropper f 0.4':>13s}")
for scen in ('fixed', 'scaled'):
    for M in MASSES:
        hp = sum(s * class_hours(scen, n, M) for n, s in PART_MIX.items())
        hw = 0.5 * (class_hours(scen, 'Whole small polychaete', M) + class_hours(scen, 'Whole ophiuroid', M))
        mix = lambda f: f * hp + (1 - f) * hw
        cf = C74['c'] / T74['c']
        print(f"{scen:8s} {M:5.1f} {hp:10.1f} {hw:10.2f} {mix(fc):8.1f} {mix(fl):6.1f} {mix(fh):7.1f} "
              f"{mix(0.4):13.1f}   cycle: group {mix(fc) * cf:5.1f}, cropper {mix(0.4) * cf:5.1f}")

# ---- 5. field check: juvenile stone flounder (Sasaki et al. 2002, Table 1 [F]) -------------
print("\n5. Field check, juvenile stone flounder on Nuttallia siphon tips (Sasaki et al. 2002 [F])")
SAS = [  # half-month period, SL mm at its start-end, mid-term body g, daily food mg, piece mg,
    #        apparent tips/d (siphons only), tips/d at the stomach share of siphons
    ('Mar 15-31', '16.4-19.9', 0.106, 20.5, 0.155, 131.6, 8.65),
    ('Apr 30-May 15', '28.1-32.3', 0.521, 84.6, 0.926, 91.4, 69.7),
    ('Jun 30-Jul 15', '41.3-42.8', 1.46, 111.0, 1.18, 94.3, 52.2),
]
for d, sl, bw, food, pm, app, fld in SAS:
    print(f"  {d:13s} SL {sl} mm, {bw:5.3f} g: ration {food:5.1f} mg/d ({food / bw / 10:4.1f} % BW), "
          f"piece {pm:5.3f} mg -> {app:5.1f} tips/d if siphons only; handling {app * T15['c'] / 60:4.1f}-"
          f"{app * T15['hi'] / 60:4.1f} min/d at 15 C; field {fld:4.1f} tips/d")
print("  Bite mass rose ~8x while the fish grew ~14x, so the bite count stayed ~90-130 per day; it")
print("  levels off at ~1.2 mg above ~40 mm SL (Wp asymptote), after which bites/day must rise with mass.")
