# Check of the built juvenile exchange against the emulation W (written before the runs, 2026-12-22)

The engine now carries the juveniles' leg (`juvenile_stage.outside_exchange`, section 409; both engines).
`scripts/window_build.py` runs it on the TENSOR engine with a manifest copy that sets the key on the
planktivores; `mareld2.yaml` is unchanged. Same world as W: frozen fix132 u1653, day 306, 60 d warm-up,
currents on, 10 years, fished (inference maps x1) and unfished (x0); seeds 12 and 13.

What is the same as W: the place in the tick (after the stage exchange), the target (the adults' target of
the tick x s / (1 - s)), the rate (0.025 per tick), the export (pro rata with J), the import (pro rata with
the cells' biomass at each cell's own fill), the recruit import kept. What differs: the engine (tensor, not
CPU: the encounter draws flip at float noise, so long runs are statistically equal, not bit-equal), and
arrivals skip cells below one unit (0.5 kg; negligible).

So this is a confirmation run, not a new test. Expected, per world:

1. B / design (mean of the daily ratio per year), every year 3-10: 0.96-1.00 (W: 0.976-0.982).
2. J/B (yearly mean J over yearly mean B), every year 3-10: 0.40-0.43 (W: 0.411-0.413).
3. Seed 12 only: the juvenile leg's net import per year, years 3-10, within +-15 % of W's value of the same
   year (fished 5 779-6 199 t/yr, unfished 5 764-7 412 t/yr).
4. Key off on the same script (tensor engine baseline): B / design 0.69-0.75 in years 3-10 (CPU: 0.71-0.73).

If 1 or 2 fails, the build is not what was tested: find the difference before reporting. 3 outside its
tolerance alone is reported as a difference in what the predators take. Seed 13 has no W twin: 1 and 2 apply,
its import is reported.

Reported without a pass mark, both seeds: whiting, benthivores, seals, epifauna at year 10 over the first
recorded day (W, seed 12: fished 1.53 / 0.84 / 2.40 / 1.02; unfished 1.18 / 1.89 / 2.57 / 0.58).
