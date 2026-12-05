# Whiting's design against the field (2026-12-05)

User: "Pröva designen." Question: is whiting's library budget (an open population at its start level) consistent
with what the box's whiting actually does? Option A applied the same day (section 357; see the end).

Files:
- `scripts/box_trend.py` -> `tables/box_trend_stdout.txt`: NS-IBTS GOV Q1 and Q3 2000-2025 in the box (ShootLat
  haul key), area-weighted kg/h index by year, log-linear trends with a year bootstrap. Run:
  `python3 -I scripts/box_trend.py "../Sejens djupläge/data/gov" 0.2317 0.2992 0.3236 0.1456`.

## The design (library, /yr per tonne of whiting, J/B 0.165)

| term | value | source |
|---|---|---|
| gross somatic production P | +0.61 | SMS weight-at-age at the box J/B (250) |
| import (recruits 0.0545 + adults 0.1175 t/km2/yr) | +0.386 | SMS age-1 Q1 biomass x the box survey share 0.61-1.12 % (250, split 305) |
| M1 (stage [0.626, 0.227]) | -0.293 | SMS M0 + partial M2 of predators without a model pair (321) |
| emigration [0.2, 0.3] | -0.283 | survey cohorts, e_A 0.3 (0.1-0.6) (`../Beståndsreglering/migration.md` 2.5) |
| **before predation** | **+0.419** | |
| M2 benthivores | -0.200 | SMS cod -> whiting at the model's cod:whiting ratio, 0.18 (223.28) x 4.9612/4.46 (351) |
| M2 water column | -0.157 | North Sea diets: saithe 0.066, hake 0.044, spurdog 0.030, anglerfish + ling 0.017 |
| M2 porpoises, seals | -0.030, -0.014 | offshore diet share (353.9); seals' booking |
| **unfished** | **+0.018** | |
| F (bottom 0.075 + pelagic 0.005) | -0.08 | today's effort maps |
| **fished (today)** | **-0.062** | |

## The field: whiting in the box, GOV 2000-2025 (fished)

| period | Q1 | Q3 |
|---|---|---|
| 2000-2025 | +0.027 (-0.004 to +0.062) | +0.039 (+0.003 to +0.075) |
| 2013-2025 | +0.105 (+0.012 to +0.177) | +0.143 (+0.087 to +0.200) |
| cod >= 20 cm, 2013-2025 | -0.190 (-0.270 to -0.132) | -0.205 (-0.275 to -0.142) |

The region agrees: Skagerrak whiting 2015-25 +0.03 /yr, the 3.a index flat 2015-23 then up, North Sea whiting SSB
doubled 2019-23 (`../Torskfiskarnas reglering/stock_trends_and_mortality.md`).

## Findings

1. **[D] The design under-predicts the box's whiting by ~0.09 /yr (0.06-0.14) against the long-run trend.**
   Under today's fishing it gives -0.06 /yr; the box rose +0.03-0.04 /yr over 2000-25. Unfished the design is
   +0.02 /yr, a knife-edge: any realised predation above booking is a decline (355).
2. **[D] Since 2013 the box's whiting rose +0.10-0.14 /yr while its cod predators fell -0.19-0.21 /yr.** The
   field's own signal is that cod predation controls whiting. The model's benthivores carry the long-run cod
   share (0.314 of the group, the long-run span level), so the long-run trend (+0.03) is the right comparison,
   not the recent one.
3. **[D] The two large predation bookings sit above the field estimates for the box** that "Vitlingens
   predatorer" (250.6) derived from stomachs:

   | pair | booked | field, box (range) |
   |---|---|---|
   | benthivores (cod) -> whiting | 0.200 | 0.13 (0.06-0.26); box-depth stomachs cap the cod part at 0.10-0.14 |
   | water column -> whiting | 0.157 | 0.13 (0.06-0.20); ~0.10 if box saithe is segregated from whiting |

   - At those central values the predation falls by 0.097-0.127 /yr.
   - The design then gives +0.035 to +0.065 /yr fished, about the field's +0.03-0.04.
   - The benthivore booking also rose 0.18 -> 0.20 with the 351 Q/B re-closure. That was the predator's ration;
     the field M2 on whiting did not change.
4. **[J] The other terms carry ranges of the same order** but no field signal pointing one way:
   - emigration e_A 0.1-0.6;
   - the import's box survey share 0.61-1.12 %;
   - M1.

   The predation bookings are the terms with a box field estimate that disagrees.

## Options

- **A. Re-book the two pairs at the box field M2:** benthivores -> whiting 0.13, water column -> whiting 0.13 (or
  0.10). This is the 353 convention (SMS / stomach M2 scaled to the box, as porpoises -> whiting 0.030 and
  whiting -> benthivores 0.0175), followed by a copy P re-run of the two predators: their whiting a falls and
  their other pairs rise a little, since the ration is kept.
- **B. Keep the bookings and widen the budget elsewhere** (import share, emigration) inside their ranges. There
  is no field signal for the direction.
- **C. Keep the design.** Whiting then declines under fishing by construction (-0.06 /yr) while the field rose.

## Applied: option A, water column at 0.13 (section 357)

- Bookings: benthivores -> whiting 0.20023 -> 0.13, water column -> whiting 0.157 -> 0.13.
- Copy P re-run (`rebook/`, log `rebook/perpair.log`, backup `rebook/fg_library_before_357.yaml`):
  - benthivores -> whiting a x0.656;
  - water column -> whiting a x0.826;
  - the two predators' other pairs x1.002-1.010.
- Design: +0.115 /yr unfished, +0.035 /yr fished.
- Frozen fix124, 60x60, unfished, 4 years: whiting 0.94 / 0.90 / 0.82 / 0.74 (was 0.88 / 0.80 / 0.71 / 0.65).
  Realised M2 on whiting 0.31-0.39 against booked 0.304; the excess is mostly the porpoises (up to 2x a small
  booking), the water column (up to 1.24x) and the seals in years 3-4. The frozen policies were trained on the
  old library, so the retrained run is the test.
