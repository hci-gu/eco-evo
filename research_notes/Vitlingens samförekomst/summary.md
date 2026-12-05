# Whiting's co-occurrence with the benthivores, field and model (2026-12-05)

User: "Ja, utred fältöverlappet i GOV-halen." Question: does the benthivores -> whiting pair eat above its
booking because the model co-locates the two groups more than the field does, or because the calibration
(copy P, section 349: both groups spread uniformly inside their GOV bed-class shares) left out a field
co-occurrence inside the classes? Nothing in fgconfig/, lib/, the manifest or tests changed.

Files:
- `scripts/field_overlap.py` -> `tables/field_overlap_stdout.txt`: NS-IBTS GOV Q1 + Q3 2000-2025 in the box
  (436 hauls, haul key with ShootLat: the older `Vitlingens predatorer` box values 1.58 / 1.52 had the
  haul-key collision found in `Vitlingens uteblivna predation`). Run:
  `python3 -I scripts/field_overlap.py "../Sejens djupläge/data/gov" 0.2317 0.2992 0.3236 0.1456`
  (box cell shares per bed class < 100 / 100-150 / 150-250 / >= 250 m, maps/depth.npz).
- `scripts/model_overlap.py` -> `runs/model_{60,30}_2y.json`: frozen fix124 (results/fix124_frozen) in the
  long-run probe world, unfished, 2 years, every 15 days; `scripts/summarise_model.py` ->
  `tables/model_overlap_stdout.txt`.

Decomposition (area-weighted Lloyd): L = predator-weighted prey density / mean prey density; L_btw = the same
from the class means only (uniform inside a class); L_in = L / L_btw, the co-occurrence inside the classes.
The calibration assumed L_in = 1.

## Findings

| | L_btw | L_in | L |
|---|---|---|---|
| Calibration (field_diet class shares) | 1.34 | 1 (assumed) | 1.34 |
| Field, cod >= 20 cm x whiting 10-28 cm, Q1 | 1.33 (1.20-1.48) | 1.13 (0.93-1.34) | 1.50 |
| Field, same, Q3 | 1.00 (0.70-1.37) | 1.58 (0.68-2.40) | 1.57 |
| Field, same, 2013-25 (Q1 + Q3) | 1.17 (0.99-1.38) | 0.96 (0.73-1.26) | 1.13 |
| Field, same, 2000-12 (Q1 + Q3) | 1.02 | 2.69 (0.88-4.23) | 2.73 |
| Model 60x60, year 1 / 2 (window) | 1.51 / 1.57 | 1.03 / 0.99 | 1.55 / 1.56 |
| Model 30x30, year 1 / 2 (window) | 1.75 / 1.82 | 1.11 / 1.05 | 1.94 / 1.91 |

1. **[D] In the field, co-occurrence inside the classes is about 1.** It is 1.13 in Q1 and 0.96 in 2013-25,
   intervals around 1. The high pooled value (1.67) and Q3 come from a few large 2000-12 catches (2000-12:
   2.69, interval 0.88-4.23). Cod + haddock >= 20 cm gives 1.3-1.4 (haddock does not eat whiting in the booked
   flow). So the calibration's L_in = 1 is consistent with the field: no lever on the pair's a.
2. **[D] The model does not clump the two groups inside a class either.** L_in is 1.00-1.03 on 60x60 and
   1.05-1.12 on 30x30.
3. **[D] The model's excess is between the classes.** On 60x60, L_btw is 1.52-1.58 against 1.34 calibrated and
   1.0-1.33 in the field. Reason: the benthivores avoid 150-250 m beds (0.03-0.08 of their biomass, field adults
   0.19) and pile onto 100-150 m (0.58-0.62, field 0.44). In year 1 the whiting also stand deeper than in the
   field (< 100 m 0.46, field 0.77; 0.66 in year 2). With the pair's depth access the effective overlap is
   2.24-2.44 against 2.12 calibrated, i.e. x1.06-1.15. That matches the realised benthivore M2 on whiting on
   60x60: 1.10-1.13x booked (`../Vitlingens ranson 353/tables/fix124_frozen_60_4y_diets.txt`).
4. **[D] The 1.34-1.50x seen in 353.11 was the 30x30 grid.** There L_btw is 1.75-1.82, because halved distances
   put more of both groups on the 100-150 m beds they share. On 60x60 the benthivore pair is near its booking.

## Reading

The benthivores -> whiting a needs no change from the field overlap. On the inference scale (60x60) the
realised M2 on whiting is 0.40 / 0.46 / 0.49 / 0.50 against booked 0.40 (frozen fix124, years 1-4). The excess
of ~0.06-0.10 /yr is spread over four predators: in year 4 porpoises +0.033 (2.1x a small booking of 0.030),
water column +0.030 (1.19x), benthivores +0.024 (1.12x, the between-class placement above) and seals +0.010.
Whiting's paper budget leaves +0.419 /yr before M2 against booked 0.401, so any such excess is a decline. The
ration (0.77-0.81 of Q/B 4.2) and the shallow epifauna (`../Vitlingens ranson 353`) add to it. GOV tows are
~3-4 km and model cells 1 km: the field L_in is at the haul scale [J].
