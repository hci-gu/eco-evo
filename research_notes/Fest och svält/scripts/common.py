"""Shared constants: evacuation (WGSAM 2024 Table 3-7 square-root model), lab Cmax, strata."""
import math
import numpy as np

# rho, lambda, delta, prey E (kJ/g), grade. Gadoids: WGSAM 2024 Table 3-7 (via the earlier notes' B_evacuation.py).
# saithe: the whiting row (as B_evacuation.py). plaice / mackerel: NO measured row on disk -> judgement:
# plaice = haddock row at E 3.5 (soft benthos); mackerel = whiting row at E 4.2.
GER = {"cod": (0.00224, 1.30, 0.083, 4.2, "D"), "haddock": (0.00191, 1.30, 0.083, 4.2, "D"),
       "whiting": (0.00171, 1.35, 0.081, 4.2, "D"), "saithe": (0.00171, 1.35, 0.081, 4.2, "J"),
       "plaice": (0.00191, 1.30, 0.083, 3.5, "J"), "mackerel": (0.00171, 1.35, 0.081, 4.2, "J")}


def r_prime(sp, L, T):
    rho, lam, dl, E, _ = GER[sp]
    return rho * np.exp(dl * T) * L ** lam * E ** -0.85  # g/h, dS/dt = -R' sqrt(S)


def kitchell(T, CQ=2.41, CTO=13.7, CTM=21.0):
    V = (CTM - T) / (CTM - CTO)
    Z = math.log(CQ) * (CTM - CTO)
    Y = math.log(CQ) * (CTM - CTO + 2)
    X = Z ** 2 * (1 + (1 + 40 / Y) ** 0.5) ** 2 / 400
    return V ** X * np.exp(X * (1 - V))


def cmax_pct(sp, W, L, T):
    """Lab Cmax, % BW/d in g of prey at E 4.2 kJ/g (as C_ices_daily_ration.py); NaN if none."""
    W = np.asarray(W, float); L = np.asarray(L, float); T = np.asarray(T, float)
    if sp in ("cod", "haddock"):  # FB4 cod (Hansson et al. 1996); haddock uses the cod curve [J]
        return 100 * 0.099 * W ** -0.195 * kitchell(T) * 4.184 / 4.2
    if sp == "whiting":  # Andersen & Riis-Vestergaard 2003, sandeel 6.08 kJ/g
        return 100 * 0.00122 * L ** 2.28 * np.exp(0.076 * T) * 6.08 / 4.2 / W
    return np.full(W.shape, np.nan)


def cmax_jobling_pct(W, T):
    W = np.asarray(W, float); T = np.asarray(T, float)
    kj = 0.223 * np.exp(0.104 * T - 0.000112 * T ** 3) * W ** 0.802  # kJ/d (Jobling 1988)
    return 100 * kj / 4.2 / W


def size_class(sp, L):
    if sp == "whiting":
        return np.where(L < 25, "<25", ">=25")
    if sp == "cod":
        return np.where(L < 30, "<30", np.where(L < 50, "30-49", ">=50"))
    return np.full(len(L), "all")
