# Juvenile window test: criterion (written before the candidate runs, 2026-12-22)

Finding so far (policy-free, `../scripts/j_closure.py`): on today's library the planktivores'
juvenile budget (recruit import, P, graduation, M1, emigration, F) pays a predation of
0.76 /yr per t J at the design level; the attack rates (copy P, 349-363) take 1.25 /yr there.
The 250 closure expected the rest of the losses to "arrive as older fish through the seasonal
presence", but the engine's window (`open_pool.migrate`) acts on the ADULTS only, so the
juveniles (0.42 of the design biomass) are supplied by the recruit import alone.

Candidates, emulated in `../scripts/stage_budget_inf.py` only (library, manifest, engine untouched),
frozen fix132 u1653, inference world (day 306, seed 12, 60 d warm-up), 10 years, fished and unfished:
- W: the juveniles relax to their design level A_target(t) x s(t) / (1 - s(t)) at the adults' own
  exchange rate (36.5 /yr), `--jwindow 36.5`;
- R: the recruit import x2.4 (the paper closure: the import that pays the built-in predation at the
  design level with growth at P), `--recruit-scale 2.4`;
- baseline: today's library (4 years, the budget runs).

A candidate HOLDS THE LEVEL if, fished AND unfished:
1. B / design (yearly mean of the daily ratio) is within 0.90-1.10 in every year 3-10;
2. J/B (yearly mean) is within 0.35-0.48 in every year 3-10 (design 0.417);
3. B / design over years 6-10 has no trend beyond +-1 %/yr (log-linear fit).
362's lesson: a level that reads right in year 1 can still be eaten down by year 3; years 1-2 do not count.

Reported without a pass mark (they decide whether a holding candidate is acceptable): the year-10
totals of benthivores, whiting, water column, mackerel, porpoises, seals, zooplankton and krill
against the baseline's year 4 and the start; the planktivores' fill and growth / P; the predation
on J and A per predator; the net tonnes the window or the import supplies per year.

Not tuned: K is the adults' library rate, 2.4 is the paper closure. No value is fitted to the outcome.
