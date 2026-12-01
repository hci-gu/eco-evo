"""Two checks after review: (a) whiting facing satiating feasts but NOT gorging
(deficit cap 0 = fill only to S0; cap S0); (b) cod with small frequent meals.
Uses ff_stomach_sim.simulate; run from this folder's parent: python3 scripts/ff_sensitivity_extra.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ff_stomach_sim as f

print("whiting (S0 1.58 phi 1.60), feasts at X 30, deficit cap 0 (no gorging) and S0")
for dc in (0.0, 1.58):
    for T_on in (0.25, 1.0):
        for T_off in (2.0, 4.0, 7.0, 14.0, 30.0):
            print("  Dcap %.2f" % dc, f.fmt(f.simulate(T_on, T_off, 30.0, S0=1.58, phi=1.60, D_cap=dc)))
print("cod (S0 1.47 phi 2.02), Poisson small meals m 0.25 Cmax-d")
for T_off in (0.6, 0.7, 0.8):
    print("  ", f.fmt(f.simulate(0.02, T_off, 0.25 / 0.02)))
