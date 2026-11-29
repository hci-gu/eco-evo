"""u and starve_rate per decision maker from the field thresholds in ../fish.md,
../mammals_copepods.md and "Makrillens sasong" (a-umlaut). Run: python3 derive_u.py

Conventions (no model output):
  fat fish:   u = storage lipid at 2 % whole-body fat (1 % structural lipid inside the lean
              tonne, as derive_library.py of the mackerel season) x 39.5 MJ/kg / ME.
  liver fish: u = the gadoid danger level, liver lipid ~140 MJ/t fish (0.07 of a 2000 MJ/t liver;
              "Torskfiskars energiinnehall"; Hemre 1993 onset ~100, NIFES live haddock minimum
              HSI 1 % x 0.42 x 39.5 = 166) / ME.
  starve_rate (section 209): at s = 0 the lean tissue burnt pays the routine,
              starve_rate = routine / energy_content / u; routine = 1.5 RM, mackerel 1.02 RM
              (its RM is already the obligate swimming floor, 228.2).
  SUPERSEDED for starve_rate (user, 2026-11-07): starve_rate is a calibrated time to death
  (section 46), not an energy balance; fasting_time.py gives the values that keep today's time.
"""
LIP = 39.5   # MJ/kg

groups = {
    # id: (ME, ec, RM, routine factor, u rule, threshold MJ/t)
    'planktivorous_fish': (4990, 4000, 8.0, 1.5, 'fat 2 %', (0.02 - 0.01) * LIP * 1000),
    'mackerel': (6980, 4670, 4.59, 1.02, 'fat 2 %', (0.02 - 0.01) * LIP * 1000),
    'benthivorous_fish': (1800, 3600, 3.33, 1.5, 'liver danger', 140.0),
    'whiting': (2000, 3900, 3.87, 1.5, 'liver danger', 140.0),
    'predatory_fish': (2000, 4180, 3.29, 1.5, 'liver danger', 140.0),
}
today = {'planktivorous_fish': (0.2, 0.025), 'mackerel': (0.5, 0.0067),
         'benthivorous_fish': (0.5, 0.010), 'whiting': (0.5, 0.0099),
         'predatory_fish': (0.5, 0.0079)}
print(f"{'group':20s} {'rule':13s} {'MJ/t':>6s} {'u':>6s} {'starve':>7s}   today u / starve")
for g, (me, ec, rm, f, rule, mj) in groups.items():
    u = mj / me
    sr = f * rm / ec / u
    print(f"{g:20s} {rule:13s} {mj:6.0f} {u:6.3f} {sr:7.4f}   {today[g][0]} / {today[g][1]}")

# Planktivore group fill by month [J]: members' whole-body fat (fish.md 1.2; pout a proxy),
# storage = (fat - 1 %) x 39.5, clipped at each member's own maximum; group ME 4990.
MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()
herring = [9, 7, 5, 4, 7, 17, 21, 20, 17, 17, 15, 13]       # Wood 1958, Hislop 1991, NIFES [J]
pout = [4, 2.5, 2.5, 2.5, 2.5, 3.5, 5, 5, 5, 5, 4, 4]       # [J] 2-5.5 %, spring low
blue = [6.0, 5.3, 3.9, 2.5, 2.1, 5.7, 6.6, 8.6, 7.1, 6.8, 6.9, 6.4]   # Jacobsen 2002 [F]
sprat = [17, 14, 12, 9, 6, 9, 12, 14, 16, 17, 17, 18]       # Wallace & Hulme, Torbay, Rojbek [J]
W = {'herring': 0.55, 'pout': 0.35, 'blue': 0.07, 'sprat': 0.03}
MAX = {'herring': 7000, 'pout': 2000, 'blue': 3600, 'sprat': 7000}
me_g = sum(W[k] * MAX[k] for k in W)
print(f"\nplanktivore weighted maximum {me_g:.0f} MJ/t (library 4990)")
fills = []
for i in range(12):
    s = 0.0
    for k, ser in (('herring', herring), ('pout', pout), ('blue', blue), ('sprat', sprat)):
        s += W[k] * min(max(ser[i] / 100 - 0.01, 0) * LIP * 1000, MAX[k])
    fills.append(s / 4990)
print('planktivore fill [J]: ' + ', '.join(f'{m} {x:.2f}' for m, x in zip(MONTHS, fills)))

# Gadoid liver groups [J]: liver lipid MJ/t = HSI x lipid share x 39.5; haddock seasonal lipid
# (NIFES Skagerrak + North Sea), HSI shape from NE Arctic immature fish scaled to the
# Skagerrak annual mean 5 %.
for label, hsi, lip in (('spring/summer (May-Jul)', 0.035, 0.435), ('autumn (Sep-Nov)', 0.055, 0.67),
                        ('winter (Jan-Feb)', 0.06, 0.58)):
    mj = hsi * lip * LIP * 1000
    print(f"haddock {label:24s} {mj:5.0f} MJ/t -> fill {mj / 1800:.2f} of 1800, {mj / 2000:.2f} of 2000")
mj = 0.06 * 0.60 * LIP * 1000
print(f"saithe (NIFES, ~6 % liver, 60 % lipid, little season) {mj:.0f} MJ/t -> fill {mj / 2000:.2f}")
