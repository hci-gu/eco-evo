"""DEB feeding level f per station for van der Veer & Witte 1993 (0-group plaice,
western Wadden Sea 1986, 1 Jun - 1 Oct), with the plaice DEB parameters of
van der Veer et al. 2010 MEPS 416 Table 1 (from van der Veer et al. 2009,
Freitas et al. 2010). Constant f over the period -> von Bertalanffy:
  dL/dt = rB(T) (f Lm - L),  rB = kM g / (3 (f + g)) x c(T)   (L physical length)
f is solved so that L(1 Oct) = L0 + growth. In DEB assimilation = f x {pAm} L^2,
so the elasticity of f on B is the elasticity of intake at given size.
Holling II on total bed prey with the ad-lib ceiling: f = X/(1+X) and e = 1/(1+X).
Run: python3 -I scripts/deb_feeding_level.py
"""
import math

T1 = 283.0; TA = 7000.0; TL = 277.0; TH = 295.0; TAL = 50000.0; TAH = 75000.0
SEX = {"female": dict(g=2.635, Lm=78.0), "male": dict(g=3.930, Lm=52.0)}
kM = 0.0035  # d-1 at 283 K

def cT(Tc):
    T = Tc + 273.15
    num = math.exp(TA/T1 - TA/T)
    s1 = 1 + math.exp(TAL/T1 - TAL/TL) + math.exp(TAH/TH - TAH/T1)
    s = 1 + math.exp(TAL/T - TAL/TL) + math.exp(TAH/TH - TAH/T)
    return num*s1/s

# daily temperature 1 Jun - 1 Oct, linear between mid-month values read from
# van der Veer & Witte 1993 Fig. 6 (1988 high water, J): Jun 15, Jul 18, Aug 17.5, Sep 14, 1 Oct 11
anchors = [(0, 14.0), (15, 15.5), (45, 18.0), (76, 17.5), (106, 14.0), (122, 11.0)]
def temp(day):
    for (d0, t0), (d1, t1) in zip(anchors, anchors[1:]):
        if d0 <= day <= d1:
            return t0 + (t1 - t0)*(day - d0)/(d1 - d0)
    return anchors[-1][1]
DAYS = 122

def grow(f, L0, sex, Tshift=0.0):
    p = SEX[sex]; L = L0
    for d in range(DAYS):
        rB = kM*cT(temp(d) + Tshift)*p["g"]/(3*(f + p["g"]))
        L += rB*(f*p["Lm"] - L)
    return L

def solve_f(L0, L1, sex, Tshift=0.0):
    lo, hi = 0.0, 1.5
    for _ in range(60):
        m = (lo + hi)/2
        if grow(m, L0, sex, Tshift) < L1: lo = m
        else: hi = m
    return (lo + hi)/2

def ols(x, y):
    n = len(x); mx = sum(x)/n; my = sum(y)/n
    sxx = sum((a-mx)**2 for a in x); sxy = sum((a-mx)*(b-my) for a, b in zip(x, y))
    b = sxy/sxx; a = my - b*mx
    s2 = sum((yy-(a+b*xx))**2 for xx, yy in zip(x, y))/(n-2)
    return b, math.sqrt(s2/sxx), a, mx

T975 = {5: 2.571, 3: 3.182, 10: 2.228}
inter = {"Balgzand": (18.7, 51), "Lutjeswaard": (10.6, 44), "Wadplaat": (6.6, 45),
         "Vlie": (48.2, 63), "H.Tjaars": (17.9, 51), "Ballastplaat": (32.8, 52),
         "Robbenplaat": (4.9, 42)}
sub = {"Breehorn": (58.4, 44), "Vlieter": (14.9, 39), "Wadden": (7.9, 32),
       "Pollen": (19.7, 31), "Kimstergat": (25.0, 30)}

def X(e): return float("inf") if e <= 0 else 1/e - 1

print("Check: DEB max growth at 10 C, L=6 cm, f=1 (paper: female 0.065, male 0.048 cm/d):")
for s in SEX:
    p = SEX[s]; rB = kM*p["g"]/(3*(1+p["g"]))
    print(f"   {s}: {rB*(p['Lm']-6.0):.4f} cm/d")
print(f"c(T): 10C {cT(10):.2f}, 15C {cT(15):.2f}, 18C {cT(18):.2f}, 20C {cT(20):.2f}")
print(f"f = 1 length gain over 1 Jun-1 Oct from 4.0 cm: female {grow(1,4.0,'female')-4:.2f} cm, male {grow(1,4.0,'male')-4:.2f} cm")

AFDW_TO_WW = (5.0, 8.0, 15.0)  # J: WW (shell incl.) per AFDW for a bivalve/polychaete mix
for sex in ("female", "male"):
    for L0 in (3.5, 4.0, 4.5):
        print("\n" + "="*78)
        print(f"{sex}, L0 = {L0} cm on 1 June, Wadden Sea temperatures (Fig. 6, J)")
        for name, d in (("intertidal", inter), ("sublittoral", sub)):
            B = [v[0] for v in d.values()]
            fs = [solve_f(L0, L0 + v[1]/10.0, sex) for v in d.values()]
            print(f"  {name}: f per station " + ", ".join(f"{k} {f:.2f}" for k, f in zip(d, fs)))
            e, se, a, mx = ols([math.log(b) for b in B], [math.log(f) for f in fs])
            n = len(B); t = T975[n-2]
            elo, ehi = e - t*se, e + t*se
            fmean = math.exp(a + e*mx)
            Bmid = math.exp(mx)
            Xs = X(e); Xlev = fmean/(1 - fmean) if fmean < 1 else float("inf")
            print(f"    e(f on B) = {e:.3f} (95% CI {elo:.3f} to {ehi:.3f}); X_slope = {Xs:.1f} "
                  f"(CI {X(ehi):.1f} to {'unbounded' if elo <= 0 else f'{X(elo):.1f}'})")
            print(f"    f at mid food ({Bmid:.1f} g AFDW m-2) = {fmean:.2f}; X_level (ceiling = ad lib) = {Xlev:.2f}")
            if e > 0:
                fmax = fmean/(1 - e)
                print(f"    Holling II through the slope: plateau f_max = f/(1-e) = {fmax:.2f} of ad lib; "
                      f"B50 = Bmid/X_slope = {Bmid/Xs:.2f} g AFDW m-2 = "
                      + "/".join(f"{Bmid/Xs*k:.0f}" for k in AFDW_TO_WW) + " t WW km-2 (x5/x8/x15, J)")
                for Bend in (min(B), max(B)):
                    Xe = Bend/(Bmid/Xs)
                    print(f"      X at {Bend:.1f} g AFDW m-2 = {Xe:.1f} (e = {1/(1+Xe):.2f})")

print("\nTemperature sensitivity (female, L0 4.0, intertidal): +-1.5 C on all days")
for dT in (-1.5, 0.0, 1.5):
    fs = [solve_f(4.0, 4.0 + v[1]/10.0, "female", dT) for v in inter.values()]
    e, se, a, mx = ols([math.log(v[0]) for v in inter.values()], [math.log(f) for f in fs])
    print(f"   dT {dT:+.1f}: f range {min(fs):.2f}-{max(fs):.2f}, e = {e:.3f}, X_slope = {X(e):.1f}")
