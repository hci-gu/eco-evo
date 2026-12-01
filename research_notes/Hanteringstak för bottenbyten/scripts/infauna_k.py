"""Effective multiplier k on the infauna pair's h from a handling (bite-rate) ceiling on cropped parts (2026-12-01).

Per unit mass, cropped parts take max(b, c) (Jeschke 2002, parallel digestion and handling): k_part = max(1, r),
r = c / b = 1 / (W x ceil24), ceil24 = intake from 24 h of pure handling on that item / Cmax (literature agent,
tables/handling_ceiling_stdout.txt), W = foraging share of the day (handling runs only while foraging).
Whole items: k = 1 (ceil24 >= 3 at any size). Infauna pair: k = 1 - f + f k_part, f = parts share of infauna
intake mass = parts share of bed mass (stomach_parts.md: group 0.02-0.03 / 0.17 with haddock [J] / max 0.32)
/ infauna share of the bed diet (field 0.54 / (0.54 + 0.31 + 0.015) = 0.62, Exposure note).
Usage: python3 -I infauna_k.py
"""
CEIL24 = {  # arm tip, (fixed 2 mg, scaled mass) per fish kg
    0.1: (7.59, 7.59), 0.5: (1.52, 3.04), 2.0: (0.38, 1.14)}
INF_SHARE = 0.62
for parts_bed in (0.025, 0.17, 0.32):
    f = min(parts_bed / INF_SHARE, 1.0)
    for W in (1.0, 0.5):
        cells = []
        for M, (fx, sc) in CEIL24.items():
            ks = [1 - f + f * max(1.0, 1.0 / (W * c)) for c in (fx, sc)]
            cells.append(f"{M} kg k {ks[0]:.2f} (fixed) / {ks[1]:.2f} (scaled)")
        print(f"parts {parts_bed:.3f} of bed mass (f {f:.2f} of infauna), foraging {W:.1f} d: " + "; ".join(cells))
print("Needed (model_effect_stdout.txt): k ~2-3 on the whole infauna pair to bring the potential to the field ration.")
