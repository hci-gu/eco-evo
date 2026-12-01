"""Sustained fill S0, gorged content G and emptying times for the gadoid stomach model,
from the same formulas as ../../Cmax för vild fisk/scripts/C_ices_daily_ration.py
(WGSAM 2024 square-root evacuation; Jobling 1988 cod Cmax as used by Andersen et al.
2021; Andersen & Riis-Vestergaard 2003 whiting Cmax). No downloaded data are read.

r(S) = 24 R' sqrt(S) g/d, R' = rho exp(delta T) L^lambda E^-0.85.
S0: r(S0) = Cmax  ->  sqrt(S0) = Cmax_g / (24 R').
G  = phi^2 S0, phi = Andersen et al. 2021 episodic factor (relative to Jobling / ARV).
Time to empty a content M: t = 2 sqrt(M) / R' hours.
"""
import math

GER = {"cod": (0.00224, 1.30, 0.083), "whiting": (0.00171, 1.35, 0.081)}
LW = {"cod": (0.0055, 3.138), "whiting": (0.00509, 3.134)}
E = 4.2  # kJ/g prey


def cod_jobling(W, T):  # kJ/kg/d
    return 0.223 * math.exp(0.104 * T - 0.000112 * T ** 3) * W ** 0.802 / (W / 1000.0)


def whiting_arv(L, T, W):  # kJ/kg/d
    return 0.00122 * L ** 2.28 * math.exp(0.076 * T) * 6.08 / (W / 1000.0)


def phi_andersen(sp, L):
    # linear in L between the reported ends (cod 20 -> 80 cm 1.45 -> 2.71;
    # whiting 20 -> 40 cm 1.28 -> 1.92) [D on F*]
    if sp == "cod":
        return 1.45 + (2.71 - 1.45) * (min(max(L, 20), 80) - 20) / 60
    return 1.28 + (1.92 - 1.28) * (min(max(L, 20), 40) - 20) / 20


def row(sp, L, T):
    a, b = LW[sp]
    W = a * L ** b
    rho, lam, delta = GER[sp]
    Rp = rho * math.exp(delta * T) * L ** lam * E ** -0.85  # g^0.5/h
    if sp == "cod":
        cmax_kj = cod_jobling(W, T)
    else:
        cmax_kj = whiting_arv(L, T, W)
    cmax_g = cmax_kj * W / 1000.0 / E  # g prey / d
    s0 = (cmax_g / (24 * Rp)) ** 2  # g
    phi = phi_andersen(sp, L)
    G = phi ** 2 * s0
    t_meal = {pct: 2 * math.sqrt(pct / 100 * W) / Rp for pct in (2, 5)}
    print(f"{sp:8s} L {L:3.0f} cm W {W:6.0f} g T {T:4.1f}: Cmax {cmax_g / W * 100:4.2f} %BW/d; "
          f"S0 {s0 / W * 100:4.2f} %BW = {s0 / cmax_g:4.2f} Cmax-d; phi {phi:4.2f}; "
          f"G {G / W * 100:4.2f} %BW = {G / cmax_g:4.2f} Cmax-d; empty G in {2 * math.sqrt(G) / Rp:5.1f} h; "
          f"empty 2 %BW {t_meal[2]:5.1f} h, 5 %BW {t_meal[5]:5.1f} h")
    return dict(S0=s0 / cmax_g, G=G / cmax_g, phi=phi)


if __name__ == "__main__":
    for T in (7.0, 10.0):
        for L in (30, 47, 65):
            row("cod", L, T)
        for L in (25, 30, 38):
            row("whiting", L, T)
