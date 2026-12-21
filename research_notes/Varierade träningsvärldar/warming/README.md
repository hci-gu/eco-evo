# Warming scenarios with three trainings (written 2026-12-21T00:47:56+01:00, before the runs)

Question: how does each group answer a warmer sea over 10 years, and how much do
three trainings disagree about it? A description: no pass criterion.

- Policies: fix132 u1653 (varied climates, temperature input), fix131 u1260 and
  fix130 u1133 (no variation, no input). Frozen copies in ../control_test/data.
- World: the inference world (60x60, day 306, 60 d warm-up, currents on), the
  water shifted 0, +1 ... +5 C for the whole run (a step, not a trend; the shift
  moves the Q10 rates only, resume 376/403), with today's fishing and unfished.
  One world seed (world noise < 1 %, resume 404).
- Read: each group's year-mean biomass over the same run at 0 C with the same
  fishing, years 1, 3, 5, 10; the spread over the three trainings is the
  uncertainty shown. Control test (resume 405) for why no run is preferred:
  fix133 (input without variation) is not used.

scripts/warming.py (one set, all 12 worlds in one batch), scripts/check.py (batch
= single runs, PASS 3e-6), scripts/run.sh, scripts/tables.py.
