"""Cross-check (superseded by deb_feeding_level.py for the X values). Elasticities of intake on bed-prey density (and consumer density) from
numbers printed in the papers. Values typed by hand from the papers'
tables (sources in comments). Run: python3 -I scripts/elasticities.py
Holling II with shared handling: e = dlnI/dlnB = 1/(1+X) -> X = 1/e - 1.
"""
import math
print("SUPERSEDED for X: the phi-based conversion below is a cross-check only; use deb_feeding_level.py")

def ols(x, y):
    n = len(x); mx = sum(x)/n; my = sum(y)/n
    sxx = sum((a-mx)**2 for a in x); sxy = sum((a-mx)*(b-my) for a, b in zip(x, y))
    b = sxy/sxx; a = my - b*mx
    res = [yy - (a + b*xx) for xx, yy in zip(x, y)]
    s2 = sum(r*r for r in res)/(n-2) if n > 2 else float('nan')
    se = math.sqrt(s2/sxx) if n > 2 else float('nan')
    return b, se, a

def X_of(e):
    return float('inf') if e <= 0 else 1.0/e - 1.0

print("=" * 78)
print("1. van der Veer & Witte 1993 MEPS 101:81-90, 0-group plaice, western Wadden Sea 1986")
print("   Table 1 (food abundance = macrofauna minus Mytilus and Hydrobia, g AFDW m-2)")
print("   Table 3 (length increment mm, 1 Jun - 1 Oct). Richel has no food value; Pannenplaat no growth.")
inter = {  # station: (food g AFDW m-2, growth mm)
    "Balgzand": (18.7, 51), "Lutjeswaard": (10.6, 44), "Wadplaat": (6.6, 45),
    "Vlie": (48.2, 63), "H.Tjaars": (17.9, 51), "Ballastplaat": (32.8, 52),
    "Robbenplaat": (4.9, 42)}
sub = {"Breehorn": (58.4, 44), "Vlieter": (14.9, 39), "Wadden": (7.9, 32),
       "Pollen": (19.7, 31), "Kimstergat": (25.0, 30)}
for L0 in (35.0, 40.0, 45.0):
    print(f"\n   start length L0 = {L0:.0f} mm (1 June; paper: ~4 cm -> 8-10 cm by October)")
    for name, d in (("intertidal", inter), ("sublittoral", sub)):
        B = [v[0] for v in d.values()]; G = [v[1] for v in d.values()]
        lnB = [math.log(b) for b in B]
        # length increment elasticity
        eL, seL, _ = ols(lnB, [math.log(g) for g in G])
        # mass increment ~ (L0+G)^3 - L0^3 (isometric)
        dW = [((L0+g)**3 - L0**3) for g in G]
        eW, seW, _ = ols(lnB, [math.log(w) for w in dW])
        print(f"   {name:11s} n={len(B)} food {min(B):.1f}-{max(B):.1f} (x{max(B)/min(B):.0f}); "
              f"growth {min(G)}-{max(G)} mm; e(length incr)={eL:.3f}+-{seL:.3f}; "
              f"e(mass gain)={eW:.3f}+-{seW:.3f}")
        # intake elasticity: I = maintenance + growth part; phi = share of intake driven by growth
        for phi in (0.4, 0.55, 0.7):
            eI = phi*eW
            print(f"      phi={phi:.2f}: e(intake) ~ {eI:.3f} -> X ~ {X_of(eI):.1f}"
                  f"  (+-1 SE of e: X {X_of(phi*(eW+seW)):.1f}-{X_of(phi*(eW-seW)):.1f})")
# GLM in the paper (Table 4): growth = 59.31 - 0.005 dens + 0.385 food - 16.417 area (n=12)
print("\n   Paper's GLM (Table 4): dGrowth/dFood = 0.385 +- 0.117 mm per g AFDW m-2 (density and area held);")
mean_food = sum(v[0] for v in list(inter.values())+list(sub.values()))/12
mean_g = sum(v[1] for v in list(inter.values())+list(sub.values()))/12
eL_glm = 0.385*mean_food/mean_g
print(f"   at the means (food {mean_food:.1f}, growth {mean_g:.1f} mm): e(length incr) = {eL_glm:.3f} "
      f"(range with +-SE: {(0.385-0.117)*mean_food/mean_g:.3f}-{(0.385+0.117)*mean_food/mean_g:.3f})")
L0 = 40.0
dWdG = 3*(L0+mean_g)**2/((L0+mean_g)**3-L0**3)*mean_g
print(f"   mass-gain elasticity = length-incr elasticity x {dWdG:.2f} (L0 40 mm) = {eL_glm*dWdG:.3f}")
for phi in (0.4, 0.55, 0.7):
    e = phi*eL_glm*dWdG
    print(f"      phi={phi:.2f}: e(intake) ~ {e:.3f} -> X ~ {X_of(e):.1f}")
print("   plaice density coefficient -0.005 +- 0.007 mm per ind/1000 m2 (p 0.51): no consumer effect.")

print("\n" + "=" * 78)
print("2. Ciotti et al. 2013 MEPS 475:213-232, YOY plaice, 22 west-Scotland beaches x 3 yr, mid-August")
print("   Model o: dGYb/d(1 SD of log10 plaice density) = -0.00266 +- 0.000874 d-1; mean GYb ~0.006 d-1")
print("   among-beach SD of log10 density 0.245 (their Table 4; beach-year SD not printed, assume 0.25-0.40)")
for sd in (0.245, 0.30, 0.40):
    slope_log10 = -0.00266/sd
    print(f"   SD {sd:.3f}: dG/dlog10C = {slope_log10:.4f} d-1 (a x10 plaice density lowers growth by "
          f"{-slope_log10:.4f} d-1 against a mean ~0.006 d-1)")
print("   No prey density measured and the productivity proxies were not significant: no X is derived here.")
print("   Authors found no productivity effect and suggest interference or a non-food resource.")

print("\n" + "=" * 78)
print("3. Freitas et al. 2016 J Sea Res 111:65-75, same stations 2009: potential food 4-10 g AFDM m-2")
print("   (x2.5), growth 28.6-63.6 mm (1 May-15 Jul), no relation (p > 0.05).")
for e in (0.1, 0.2, 0.33):
    print(f"   e(mass gain) {e:.2f} predicts a x{2.5**e:.2f} mass-gain difference over x2.5 food "
          f"(station growth spread is x{63.6/28.6:.1f}): undetectable at n=6 per habitat")

print("\n" + "=" * 78)
print("4. Model reference: X ~ 130 -> e = 1/131 = {:.4f}; a x10 prey drop changes intake by {:.1%}".format(
    1/131, (1+130)/(1+13) * 0.1 - 1))
for X in (1, 3, 6, 10, 30, 130):
    r = (1+X)/(1+X/10)*0.1
    print(f"   X={X:4d}: e={1/(1+X):.3f}; intake at 10 % of prey = {r:.2f} of today; at 50 % = {(1+X)/(1+X/2)*0.5:.2f}")
