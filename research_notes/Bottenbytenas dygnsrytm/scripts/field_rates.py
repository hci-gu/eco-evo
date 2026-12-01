#!/usr/bin/env python3
"""Field daily rations and in-window intake rates from published diel stomach series (whiting,
haddock, flatfish), as a share of the lab maximum. Arithmetic for feeding_window.md, section 3.
Run: python3 -I scripts/field_rates.py > tables/field_rates_stdout.txt
All inputs are quoted from the sources with their grade; every output is [D].
"""
import math


def wmax_sandeel(L, T):
    """Whiting lab ad-lib ration on sandeel, g/d (Andersen & Riis-Vestergaard 2003 via Rindorf &
    Gislason 2005 appendix [F in prior note]): 0.00122 L^2.28 e^(0.076 T)."""
    return 0.00122 * L ** 2.28 * math.exp(0.076 * T)


def andersen_whiting(L, T, E, S):
    """Whiting gastric evacuation, g/h (Andersen pers. comm. in Velasco & Olaso 2000 [F prior]):
    0.00132 L^1.44 e^(0.078 T) E^-0.875 S^0.5."""
    return 0.00132 * L ** 1.44 * math.exp(0.078 * T) * E ** -0.875 * math.sqrt(S)


def mergardt(T, S, b=0.37, R104=0.087, A=0.1):
    """Whiting on sandeel, total stomach content, dS/dt = -R S^b, R 0.087 at 10.4 C, b 0.37
    (Mergardt & Temming 1997 Table 4 [F]); temperature correction e^(A (T - 10.4)), A 0.1 (their
    choice, range 0.075-0.13)."""
    return R104 * math.exp(A * (T - 10.4)) * S ** b


def main():
    print(__doc__)
    L = 27.5
    W_field = 0.00542 * L ** 3.105  # ICES database L-W fit for whiting (prior note's script)
    W_lab = 224.0                   # Mergardt & Temming's 25-29.9 cm lab whiting [F]
    print(f"whiting 27.5 cm: W {W_field:.0f} g (ICES L-W fit) / {W_lab:.0f} g (Mergardt lab fish)")

    # --- A. Mergardt & Temming 1997, North Sea 57.5 N, 30 May - 1 Jun 1992, 7.9 C ------------------
    T = 7.9
    wm = wmax_sandeel(L, T)
    sandeel14 = 0.035 * 14 ** 2.24  # their eq. 7, g
    print("\n## A. Mergardt & Temming 1997 (whiting on sandeel, late May, 7.9 C, 23 hauls round the clock)")
    print(f"   one 14 cm sandeel (modal prey length; eq. 7) = {sandeel14:.1f} g = "
          f"{100*sandeel14/W_field:.1f} % BW ({W_field:.0f} g) / {100*sandeel14/W_lab:.1f} % BW ({W_lab:.0f} g)")
    print(f"   Wmax (lab ad lib on sandeel) at {T} C = {wm:.2f} g/d; one sandeel = {sandeel14/wm:.1f} days of Wmax")
    print("   Fig. 2 mean stomach content 5-10.5 g, ~7 g overall (read off [F]); 22.3 % empty (Table 2 [F])")
    for S_mean in (5.0, 7.0, 9.0):
        S_ne = S_mean / (1 - 0.223)
        for E in (4.0, 5.0, 6.0):
            ev_a = 0.777 * andersen_whiting(L, T, E, S_ne) * 24
            ev_m = 0.777 * mergardt(T, S_ne) * 24
            print(f"   S mean {S_mean:4.1f} g (non-empty {S_ne:4.1f}), sandeel E {E}: ration Andersen "
                  f"{ev_a:4.2f} g/d = {ev_a/wm:4.2f} Wmax ; Mergardt b 0.37 {ev_m:4.2f} g/d = {ev_m/wm:4.2f} Wmax")
    print("   (Jensen: all non-empty fish set at the non-empty mean; spread in S lowers sqrt-model rations")
    print("   by a few %; the 0.777 factor carries the empties.)")
    print("   Timing: best fit 67 % of intake between 17:00 and 03:00 (10 h) [F]. With ration 0.8 Wmax:")
    for ration in (0.7, 0.8, 1.0):
        r_in = 0.67 * ration / (10 / 24)
        r_out = 0.33 * ration / (14 / 24)
        print(f"     ration {ration:.1f}: in-window rate {r_in:.2f} x Wmax/24h, outside {r_out:.2f}")

    # --- B. Temming et al. 2004, North Sea 54.9 N, 18-22 Jul 1996, 9.0 C -------------------------
    T = 9.0
    wm = wmax_sandeel(L, T)
    print(f"\n## B. Temming et al. 2004 (whiting 25-30 cm on buried 0-group sandeel, July, 9.0 C), Wmax {wm:.2f} g/d")
    for label, S, empty in [("outside the box, all hauls: mean 2.58 g [F]", 2.58, 0.0),
                            ("inside the box: mean 0.50 g [F]", 0.50, 0.0),
                            ("max mean before dawn ~3 g [F]", 3.0, 0.0)]:
        ev = andersen_whiting(L, T, 4.5, S) * 24
        print(f"   {label}: Andersen sqrt at E 4.5 -> {ev:4.2f} g/d = {ev/wm:4.2f} Wmax (upper bound: Jensen)")
    rise = 3.0 - 0.5
    night_h = 7.4
    evac_night = andersen_whiting(L, T, 4.5, 1.5) * night_h
    intake = rise + evac_night
    print(f"   night rise ~{rise:.1f} g over ~{night_h} h + evacuation at S 1.5 g ({evac_night:.2f} g) = intake "
          f"{intake:.1f} g/night = {intake/wm:.2f} Wmax; in-window rate {intake/night_h/(wm/24):.2f} x Wmax/24h")

    box = andersen_whiting(L, T, 4.5, 0.50) * 24 / wm
    print(f"   inside the box: ration <= {box:.2f} Wmax; if all eaten in the {night_h}-h night window, in-window rate"
          f" <= {box/(night_h/24):.2f} x Wmax/24h")
    print("   [J] the 0.5 g start of the night rise is the all-hours box mean, not a measured evening value at")
    print("   the hotspot; the hotspot in-window rate is therefore partly judgement.")

    # --- B2. Rindorf & Gislason 2005 (prior note [F]): intake/Wmax 0.09-0.35, fish prey at dawn and dusk
    print("\n## B2. Rindorf & Gislason 2005 (whiting, early Sep, 8-17 C): intake / Wmax 0.09-0.35 [F prior note]")
    print("   window judged 0.19-0.34 of the day (dawn + dusk, 'Intag under födosök' E4 [J]):")
    for share in (0.09, 0.35):
        for W in (0.19, 0.34):
            print(f"     intake {share:.2f}, W {W:.2f}: in-window rate {share/W:.2f} x Wmax/24h")
    print("   (an upper bound on r for the in-window part: some intake falls outside the peaks)")

    # --- C. Dobby 1995 thesis (Hall et al. 1995 data), Loch Gairloch, 27 Jul - 7 Aug 1989, ~13 C -----
    print("\n## C. Dobby 1995 / Hall et al. 1995, Loch Gairloch (W Scotland), late Jul-early Aug 1989, ~13 C [F]")
    print("   linear digestion fitted per cohort (Table 7.2) and daily uptake from the fitted feeding model")
    print("   (Table 8.1). ration / (24 x digestion rate) = share of the day the stomach is evacuating at")
    print("   its maximum (linear model) = feeding level against the gut's own ceiling [D]")
    rows = [("dab", 70, 0.13, 1.2, "day, morning peak + 17-20 h; very low overnight"),
            ("plaice", 130, 0.55, 5.9, "day, morning + 18-21 h; very low overnight"),
            ("whiting", 100, 0.15, 1.7, "early morning only"),
            ("haddock small", 150, 0.29, 6.2, "low all day, short very high peak around midnight"),
            ("haddock large", 330, 0.62, 12.2, "as small haddock")]
    for sp, w, dr, u, timing in rows:
        cap = 24 * dr
        print(f"   {sp:14s} {w:4d} g  dig {dr:.2f} g/h -> {cap:5.2f} g/d ({100*cap/w:4.1f} % BW/d); ration {u:5.1f} g/d"
              f" ({100*u/w:3.1f} % BW/d) = {u/cap:4.2f} of gut ceiling; {timing}")
    print("   Same data, other estimators (Table 8.3, g/d, negatives kept / set to 0): whiting 3.6 (14.5),")
    print("   large haddock 2.0-5.8 (9.7-12.0): the rations are uncertain by x2-4 [F].")

    # --- D. Bagge et al. 1995 (ICES CM 1995/I:6), dab, Kattegat field vs lab ------------------------
    print("\n## D. Bagge et al. 1995, dab [F]: lab fed to satiety once per 24 h at 9.2-9.8 C and 80-90 % O2: mean")
    print("   2.23 % BW/d (0-7.5); satiation meals 1.7-2.8 % BW; gastric emptying 49 h (7.5 C), 30 h (10.5 C).")
    print("   Field, S Kattegat 1987-91 (5928 stomachs, Mar/May/Nov): mean content 0.2-0.6 % BW (120-220 g dab).")
    lab_meal = 2.2
    for s in (0.2, 0.4, 0.6):
        print(f"   field mean content {s:.1f} % BW = {s/lab_meal:4.2f} of a lab satiation meal; with linear evacuation")
        print(f"     (rate set by the gut, independent of fill) the ration is the share of time the stomach is non-empty;")
        print(f"     with square-root evacuation ration/Cmax ~ sqrt(S/S_lab), S_lab = lab mean fill 1.0-2.2 % BW")
        print(f"     (J: half to one satiation meal; Jensen ignored, so an upper bound) = {math.sqrt(s/1.0):4.2f}-{math.sqrt(s/lab_meal):4.2f}")
    return 0


if __name__ == "__main__":
    main()
