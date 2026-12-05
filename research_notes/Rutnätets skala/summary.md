# Grid scale and the mammals (section 353.13, 2026-12-05)

User: "Markligt, for mig, med seed 12, sa stannar tumlarna pa 48.1 ton efter 10 ar och salarna pa 21.4 t."
Nothing in lib/, fgconfig/, the manifest or the library changed.

fix124 frozen (results/fix124_frozen), inference.py 10 yr, unfished, year-10 / start:

| grid, seed | porpoises | seals | benthivores |
|---|---|---|---|
| 60x60, 12 (user) | 0.57 (48.1 t) | 1.43 (21.4 t) | 0.71 |
| 60x60, 20260530 | 0.60 | 1.38 | 0.73 |
| 30x30, 12 | 2.14 | 1.79 | 0.47 |
| 30x30, 20260530 | 2.12 | 1.96 | 0.45 |

Fished 60x60 seed 12: porpoises 45.9 t, seals 10.2 t, benthivores 0.53. The 30x30 world (training, long-run probe)
is the box resampled nearest-neighbour with 1 km cells: distances and gradients halved.

scripts/mammal_budget_probe.py (probe world, frozen, 3 yr per grid; runs/fix124_{30,60}_3y.json):
- porpoises: ration equal (23.3-25.2 t/t/yr, same diet), fill 0.79-0.95 on 60x60 vs 0.93-0.99, starvation
  0.04-0.10 /yr vs 0.002-0.014, growth +0.02-0.04 vs +0.08-0.09 /yr.
- seals: 60x60 start fill 0.76 (0.90), -13 % in the first 4 months, then +8-9 %/yr as on 30x30.
Open: why the porpoises' fill is lower at the same tonnes on 60x60.

## The porpoises' lower fill on 60x60 (353.14)
scripts/porpoise_energy_book.py, scripts/porpoise_prey_seen.py (2 yr per grid; runs/energy_*, runs/seen_*):
- margin ~2 % on both grids (gain 91.6 / 91.1, cost 89.6 / 89.5 MJ per tonne-tick); costs and action shares equal.
- 60x60: more tonnes (24.2 vs 23.7 t/t/yr) of leaner prey (5 489 vs 5 645 MJ/t); in the planktivores' lean months
  net -1.2 to -1.7, share at fill >= 0.9 0.42-0.67 (30x30 0.84-1.00).
- the planktivores are leaner on 60x60 (box fill 0.40-0.47 vs 0.44-0.51 then; where the porpoises stand 0.42-0.47 vs
  0.52-0.53) and the porpoises' overlap with them is lower in the low months.
Open: why the planktivores are leaner on 60x60.

## Why the planktivores are leaner on 60x60 (353.15)
scripts/group_energy_book.py (runs/plank_*_2y.json), scripts/plank_placement.py (runs/plank_place_*_1y.json):
- gain -5 % (12.31 -> 11.69 MJ per tonne-tick), cost equal, energy per tonne eaten equal; krill ration 2.82 -> 2.64,
  zooplankton 2.60 -> 2.52 t/t/yr; eat 0.84 -> 0.78, move 0.16 -> 0.21; fill 0.53 -> 0.49.
- krill access x3.0 over < 100 m beds; after the autumn arrivals the planktivores reach them later on 60x60 (< 100 m
  share months 1-4 0.20-0.32 vs 0.28-0.41), effective krill encounter ~10 % lower then.
- the 30x30 world halves every distance (1 km cells, half the geography); the policies only know that world.
