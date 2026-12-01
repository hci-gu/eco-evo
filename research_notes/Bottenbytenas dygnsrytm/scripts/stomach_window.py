#!/usr/bin/env python3
"""Stomach model: ingestion only inside a daily feeding window, gastric evacuation all day.

Research diagnostic for research_notes/"Bottenbytenas dygnsrytm"/feeding_window.md (predator side).
Run: python3 -I scripts/stomach_window.py > tables/stomach_window_stdout.txt

State S = stomach content in units of a satiation meal (S = 1 is a full stomach, "capacity").
Evacuation (Jones 1974 general model): dS/dt = -k S^b, all 24 h.
  b = 0.5  square-root (Andersen whiting/gadoids, Temming & Herrmann 2003 cod)   [F/S, see note]
  b = 0.37 Mergardt & Temming 1997, whiting on sandeel, total stomach content  [F]
  b = 0    linear (Bagge et al. 1995 dab: straight line fitted, GET 49 h at 7.5 C) [F]
  b = 1    exponential, matched to the same full-stomach rate k
T_e = hours to empty a full stomach = 1 / (k (1 - b)) for b < 1 (for b = 1: k = 2 / T_e, the
square-root model's full-stomach rate at the same T_e).
Feeding: inside one contiguous window of W x 24 h per day (or two windows of W/2, dawn and dusk),
the fish ingests at rate r while HUNGRY. Appetite hysteresis (Seyhan et al. 1998 whiting [S]):
a fish becomes hungry when S <= f_r and stops when S reaches 1. f_r = 1 is pure top-up (eat
whenever below capacity); f_r = 0.4 is the whiting demand-feeding threshold.
r is given as a multiple of the lab ad-lib rate (Cmax_cont / 24 h), r = inf fills instantly.

Denominators:
  F_full  = ration / (24 k)            : relative to a stomach held full all day (no appetite gap)
  F_cont  = ration / Cmax_cont         : Cmax_cont = ration at W = 1, r = inf, same f_r (demand
                                         feeding with food always present: Seyhan, Hall 1987)
  F_daily = ration / Cmax_daily        : Cmax_daily = ration when fed to satiation once a day
                                         (instantaneous meal at one fixed hour; Bagge 1995 dab,
                                         Bjornsson 2001 cod hand-fed to satiation)
  F_bj    = ration / Cmax_bj           : as F_daily but fed 5 days in 7 (Bjornsson 2001 groups F/G
                                         got food 6 days a week, group H 3 days; 5/7 is a middle)
"""
import math
import sys

DT = 0.02  # h


def evac_step(S, k, b, dt):
    """Exact integration of dS/dt = -k S^b over dt."""
    if S <= 0.0:
        return 0.0
    if b == 1.0:
        return S * math.exp(-k * dt)
    x = S ** (1.0 - b) - k * (1.0 - b) * dt
    return x ** (1.0 / (1.0 - b)) if x > 0.0 else 0.0


def k_of(T_e, b):
    return 2.0 / T_e if b == 1.0 else 1.0 / (T_e * (1.0 - b))


def simulate(T_e, b, W, r_abs, f_r, windows=1, days=100, keep=70, schedule=None):
    """Return mean daily ingestion (units of S) over the last `keep` days.

    r_abs: ingestion rate in S per hour (math.inf = instantaneous fill).
    windows: 1 = one window centred on 'night' (start at hour 0), 2 = two windows of W/2
             centred at hours 6 and 18 (dawn / dusk).
    schedule: None (window feeding) or ('daily', days_fed_of_7): one instantaneous satiation
              meal at hour 0 on fed days (fish eats only if hungry, i.e. S <= f_r, as Bagge's
              alternating high/low days suggest; with f_r = 1 it always tops up).
    """
    k = k_of(T_e, b)
    n = int(round(24.0 / DT))
    S, hungry = 0.0, True
    eaten_total = 0.0
    for d in range(days):
        fed_day = True
        if schedule is not None:
            fed_day = (d % 7) < schedule[1]
        for i in range(n):
            t = i * DT
            if schedule is None:
                if windows == 1:
                    inwin = t < W * 24.0
                else:
                    half = W * 12.0
                    inwin = (abs(t - 6.0) < half / 2.0) or (abs(t - 18.0) < half / 2.0)
            else:
                inwin = fed_day and i == 0
            if S <= f_r + 1e-12:
                hungry = True
            eat = 0.0
            if inwin and hungry and S < 1.0:
                if schedule is not None or math.isinf(r_abs):
                    eat = 1.0 - S
                else:
                    eat = min(r_abs * DT, 1.0 - S)
                S += eat
                if S >= 1.0 - 1e-12:
                    hungry = False
            S = evac_step(S, k, b, DT)
            if d >= days - keep:
                eaten_total += eat
    return eaten_total / keep


def closed_form_sqrt(T_e, W):
    """Square root, instant fill, f_r = 1: ration / (24 k)."""
    g = (1.0 - W) * 24.0
    if T_e >= g:
        return 1.0 - (1.0 - W) ** 2 * 12.0 / T_e
    return W + T_e / 48.0


def main():
    print(__doc__)
    # --- 1. Closed-form check (square root, instant fill, f_r = 1) -------------------------
    print("## 1. Check against the closed form (b 0.5, r inf, f_r 1): F_full sim vs formula")
    print("T_e_h   W     sim     closed")
    for T_e in (24.0, 57.0, 80.0):
        for W in (0.17, 0.3, 0.5):
            k = k_of(T_e, 0.5)
            sim = simulate(T_e, 0.5, W, math.inf, 1.0) / (24.0 * k)
            print(f"{T_e:5.0f} {W:5.2f} {sim:7.3f} {closed_form_sqrt(T_e, W):8.3f}")
    print("Old gut_buffer_window.py: Smax 0.5 d of Cmax = T_e 24 h, tau 0.17 -> 0.65 (match).")
    print()

    # --- 2. Lab denominators --------------------------------------------------------------
    print("## 2. Lab protocols relative to a stomach held full (F_full) and to demand feeding")
    print("b     T_e_h  f_r   cont/full  daily/full  bj5of7/full  daily/cont  bj/cont")
    denoms = {}
    for b in (0.5, 0.37, 0.0, 1.0):
        for T_e in (24.0, 48.0, 57.0, 80.0, 120.0):
            for f_r in (0.4, 1.0):
                k = k_of(T_e, b)
                full = 24.0 * k
                cont = simulate(T_e, b, 1.0, math.inf, f_r)
                daily = simulate(T_e, b, 0.0, math.inf, f_r, schedule=("daily", 7), days=98, keep=70)
                bj = simulate(T_e, b, 0.0, math.inf, f_r, schedule=("daily", 5), days=98, keep=70)
                denoms[(b, T_e, f_r)] = (full, cont, daily, bj)
                print(f"{b:4.2f} {T_e:6.0f} {f_r:5.2f} {cont/full:10.3f} {daily/full:11.3f} {bj/full:12.3f}"
                      f" {daily/cont:11.3f} {bj/cont:8.3f}")
    print("Reading: a once-a-day satiation meal already reaches most of demand-feeding Cmax when")
    print("T_e >= ~48 h, i.e. the lab Cmax the library uses is itself a 'window ~0' ration.")
    print()

    # --- 3. Main table: ration / Cmax vs W and in-window rate -------------------------------
    Ws = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0)
    rs = (math.inf, 8.0, 4.0, 2.0, 1.0, 0.5)
    for b, T_e, f_r, label in [
        (0.5, 57.0, 0.4, "whiting: Seyhan refeed at 0.4 every 21 h -> T_e 57 h (sqrt)"),
        (0.5, 57.0, 1.0, "same, pure top-up (f_r 1): the closed-form case"),
        (0.37, 80.0, 0.4, "whiting on sandeel 7 g meal at 7.9 C, Mergardt b 0.37 -> T_e 79 h"),
        (0.5, 48.0, 1.0, "cod 40 cm, 2 % BW fish meal, 7.5 C (T&H) -> T_e 48 h, top-up"),
        (0.5, 76.0, 0.4, "cod 40 cm, 5 % BW fish meal, 7.5 C (T&H) -> T_e 76 h"),
        (0.0, 49.0, 0.4, "dab 170 g, 1.7 % BW satiation meal, 7.5 C, linear (Bagge 1995) -> 49 h"),
        (0.5, 24.0, 0.4, "lower bound, small meal / warm water: T_e 24 h"),
        (1.0, 57.0, 0.4, "exponential evacuation, matched full rate, T_e-equivalent 57 h"),
    ]:
        full, cont, daily, bj = denoms.get((b, T_e, f_r), (None,) * 4)
        if full is None:
            k = k_of(T_e, b)
            full = 24.0 * k
            cont = simulate(T_e, b, 1.0, math.inf, f_r)
            bj = simulate(T_e, b, 0.0, math.inf, f_r, schedule=("daily", 5), days=98, keep=70)
        print(f"## 3. {label}; b {b}, T_e {T_e:.0f} h, f_r {f_r}")
        print("   ration / Cmax_cont (demand-feeding lab Cmax); r = in-window intake rate in units")
        print("   of Cmax_cont/24 h. One window per day. [bracket] = ration / Cmax_bj (5 of 7 days hand-fed).")
        print("   r \\ W   " + "".join(f"{w:>13.1f}" for w in Ws))
        for r in rs:
            r_abs = math.inf if math.isinf(r) else r * cont / 24.0
            row = ""
            for w in Ws:
                rat = simulate(T_e, b, w, r_abs, f_r)
                row += f"{rat / cont:7.2f}[{rat / bj:4.2f}]"
            print(f"   {('inf' if math.isinf(r) else f'{r:.1f}'):>6}  " + row)
        print()

    # --- 4. Two windows (dawn + dusk) vs one ------------------------------------------------
    print("## 4. Two windows (dawn + dusk, W/2 each) vs one window; b 0.5, T_e 57 h, f_r 0.4, r inf and 2")
    T_e, b, f_r = 57.0, 0.5, 0.4
    cont = simulate(T_e, b, 1.0, math.inf, f_r)
    for r in (math.inf, 2.0, 1.0):
        r_abs = math.inf if math.isinf(r) else r * cont / 24.0
        one = [simulate(T_e, b, w, r_abs, f_r) / cont for w in (0.2, 0.3, 0.4)]
        two = [simulate(T_e, b, w, r_abs, f_r, windows=2) / cont for w in (0.2, 0.3, 0.4)]
        print(f"   r {r}: one window W 0.2/0.3/0.4 -> " + " ".join(f"{x:.2f}" for x in one)
              + " ; two windows -> " + " ".join(f"{x:.2f}" for x in two))
    print()

    # --- 5. In-window rate needed for a target share -------------------------------------
    print("## 5. In-window intake rate r (x Cmax_cont/24 h) needed for ration/Cmax_cont = target")
    print("   (bisection; b 0.5, T_e 57 h, f_r 0.4).  r_lin = target / W is the no-gut answer.")
    print("   target   W     r_needed   r_lin")
    for target in (0.22, 0.30, 0.40, 0.53):
        for w in (0.2, 0.3, 0.4, 0.5, 0.6):
            lo, hi = 0.01, 50.0
            f = lambda r: simulate(57.0, 0.5, w, r * cont / 24.0, 0.4, days=60, keep=35) / cont - target
            if f(hi) < 0:
                print(f"   {target:5.2f} {w:5.2f}   unreachable")
                continue
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if f(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            print(f"   {target:5.2f} {w:5.2f}   {0.5*(lo+hi):8.2f}   {target / w:6.2f}")
    items_section()
    return 0


def items_section():
    """Discrete prey items: Poisson captures inside the window, each item m (units of a full
    stomach); eaten whenever hungry (overshoot above 1 allowed: Mergardt found 2-4 sandeels in
    21 % of whiting). Mean in-window intake r = lambda m (x Cmax_cont/24 h)."""
    import random
    rng = random.Random(1)
    T_e, b, f_r = 57.0, 0.5, 0.4
    k = k_of(T_e, b)
    cont = simulate(T_e, b, 1.0, math.inf, f_r)
    print()
    print("## 6. Discrete items (Poisson captures), b 0.5, T_e 57 h, f_r 0.4, 400 days, ration / Cmax_cont")
    print("   m = item size / full stomach; a 14 cm sandeel (12.9 g, Mergardt eq. 7) is ~1.3 full")
    print("   stomachs of a 27.5 cm whiting on Rindorf's Smax (9.6 g) [D]")
    print("   m     r     W 0.2   W 0.3   W 0.4   W 0.6   (continuous-rate value in brackets)")
    dt = 0.05
    n = int(24 / dt)
    for m in (0.25, 0.5, 1.0, 1.3):
        for r in (0.5, 1.0, 2.0, 4.0):
            lam = r * cont / 24.0 / m  # items per hour
            row = ""
            for W in (0.2, 0.3, 0.4, 0.6):
                S, hungry, eaten = 0.0, True, 0.0
                days, burn = 400, 30
                for d in range(days):
                    for i in range(n):
                        t = i * dt
                        if S <= f_r:
                            hungry = True
                        if t < W * 24 and hungry and rng.random() < lam * dt:
                            S += m
                            if d >= burn:
                                eaten += m
                            if S >= 1.0:
                                hungry = False
                        S = evac_step(S, k, b, dt)
                det = simulate(T_e, b, W, r * cont / 24.0, f_r, days=60, keep=35) / cont
                row += f"  {eaten / (days - burn) / cont:5.2f}[{det:4.2f}]"
            print(f"  {m:4.2f} {r:5.1f}" + row)
    print("Reading: for small items (m <= 0.5) the ration is ~r W up to the stomach limit. Whole-meal")
    print("items (m ~1, one sandeel) with the 0.4 refeed rule cut the ration well below r W once")
    print("r W > ~0.4: a fish that took one item waits ~1-1.5 d to be hungry again and then needs")
    print("the window and a capture. Monte Carlo noise ~ +-0.03.")


if __name__ == "__main__":
    sys.exit(main())
