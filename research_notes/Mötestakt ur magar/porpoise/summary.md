# Where the porpoises starve under their B1 (2026-12-01, resume 342)

User: "Ta tumlarnas svält först." Test only; nothing applied.

Rig: frozen fix116 u143 (results/fix116_frozen, a copy of the run), 60x60, seed 123, currents on, unfished, 3 yr, on
today's library (340 + 341) with the porpoise pairs x0.02028 (the 341.2 B1 level). `kporp.py` = 328's kbooks.py plus
a 5-day snapshot of the porpoises: fill per cell, planktivore density at the porpoises over the box mean, the
biomass share at fill < 0.15 (u 0.089) and its prey density, X/(1+X) at the porpoises (a h B_planktivores),
occupied cells and animals (0.05 t) per cell. Outputs `u_porpB1.txt`, `u_base.txt` (base = no porpoise B1).

| | base | porpoise B1 |
|---|---|---|
| porpoises end yr 1 / 2 / 3 (x start) | 1.10 / 1.20 / 1.32 | 0.61 / 0.40 / 0.27 |
| starvation /yr | 0 | 0.54 / 0.48 / 0.46 |
| mean fill | 0.97 | 0.92-0.93 |
| ration t/t/yr | 24.5-25.4 | 22.7-24.3 |
| planktivores at the porpoises / box mean | 1.33-1.58 | 1.45-2.22 |
| X/(1+X) at the porpoises | 0.98-0.99 | 0.67-0.68 |
| biomass share at fill < 0.15 | 0.000 | 0.008-0.011 (5-14 animals) |
| planktivores at those animals / box mean | - | 0.49-0.53 |
| animals per occupied cell | 1.4-1.5 | 1.2-1.4 |

Reading [J]:
1. Not a level problem. The average porpoise follows its prey (1.5-2.2x the box mean), sits at 0.68 of its ceiling
   and keeps fill 0.92; the ration per tonne stays at the field value.
2. The loss is a TAIL: ~1 % of the biomass at any moment, single animals (1.2-1.4 per occupied cell) on cells
   with half the box-mean planktivores (a quarter of what the average porpoise has). At a x0.02 such a cell gives
   intake below cost; a porpoise's usable reserve lasts ~6 days at its cost (2800 x 0.81 / 90 per tick), so the
   tail turns over every week or two: 0.46-0.54 /yr.
3. The frozen policies were trained satiated: at the old a even a cell at half the mean prey gave X ~75, so
   leaving a poor cell never paid and they did not learn it. They observe the planktivores in their own and
   neighbour cells (encounter rule, own kappa 1.12), so leaving poor cells is learnable; a retrained policy is the
   test. Risk for training: the starting policies lose ~40 %/yr, but the warm-up re-anchors the porpoises (274),
   so each world starts at its drawn total and the loss is inside the scored episode, where it gives a gradient.
