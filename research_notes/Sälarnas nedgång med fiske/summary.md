# Why the seals decline under today's fishing (resume 407)

**Not the seals' behaviour.** With fishing, even a perfect seal could eat at most
0.82 of its need in years 6-10 (unfished 0.99, designed prey 1.00).

- Prey in the box against the manifest start, years 6-10: benthivores 0.73 fished
  (1.31 unfished), planktivores 0.55 in both.
- With the planktivores at their start level the seals would manage (1.05); with
  the benthivores back at start they would not (0.90).
- The seals do switch: planktivores go from 4-6 % of their diet in winter to
  14-22 % in May-July. They stand on 1.5-2.5x the box's benthivore density.
- The bottleneck is April-June: benthivores at their annual low, planktivores not
  yet arrived. From year 4-5 the seals starve then and lose 15-30 % each spring.

Causes, all known: the planktivore level, the fished benthivores' decline, no
margin in the seals' attack rates (section 348). Options in resume 407.4.

Files: `scripts/seal_months.py` (10 yr, two worlds, ~20 min), `month_table.txt`,
`scripts/month_table.py`, `data/factors_*.json` (input to
`research_notes/Mötestakt ur magar/scripts/potential_mammals_monthly.py`).

## Cascade test (2026-12-21)

Criterion in `CASCADE_CRITERION.md` (written before the run); `scripts/cascade.py`,
`scripts/cascade_table.py`, `cascade_table.txt`. Fished worlds with the planktivores'
outside density x1.0 / 1.4 / 1.8 / 2.2 (403 outside scale; library untouched), unfished x1.0.

| world | planktivores y6-10 / design | benthivores / start | seals y1 -> y10 (t) | trend %/yr | worst year |
|---|---|---|---|---|---|
| fished x1.0 | 0.71 | 0.74 | 15.0 -> 5.5 | -10.6 | -30.6 % |
| fished x1.4 | 0.95 | 0.73 | 15.0 -> 20.0 (y5) -> 13.2 | -1.4 | -14.1 % |
| fished x1.8 | 1.17 | 0.78 | 15.0 -> 18.4 -> 15.3 | +0.2 | -9.1 % |
| fished x2.2 | 1.39 | 0.80 | 15.0 -> 18.2 -> 15.2 | +0.1 | -14.2 % |
| unfished x1.0 | 0.71 | 1.32 | 15.0 -> 26.0 | +6.3 | -2.1 % |

At the design level (interpolated): -1.0 %/yr, worst year -13.0 % -> STILL A CRASH by the
worst-year clause only. The crash is the planktivore level; what remains is overshoot (r_max
growth, no K) and return to about today's level. Fishing holds the seals down (+6 %/yr
unfished at the same planktivores) through the benthivores: right sign, field size
(-3.3 %/yr) not reproduced. Resume 407.6.

**Corrections (407.7).** The verdict stands as written: STILL A CRASH (the table was first
counted over years 1-11, -1.7 %/yr, and aligned to the criterion's years 1-10 after the
numbers were seen). "Overshoot and return" is withdrawn: every lifted world is still falling
in year 11, -7.7 / -4.4 / -2.8 %/yr from the peak (x1.4 / 1.8 / 2.2), while the fished
benthivores level off at 0.72-0.80 from year 6-7. One seed's noise is ~5-7 % in single years,
so the worst-year clause cannot be settled. The static 1.05 (407.1) was at the manifest start,
1.30x design (~the x2.2 world). No unfished world with lifted planktivores was run.

## Follow-up: two seeds, 20 years (2026-12-21)

`cascade_long_table.txt`. Planktivores at 1.00-1.01 of design in the x1.5 worlds.

| | seed 12 | seed 13 |
|---|---|---|
| fished x1.5 seals, years 11-20 (t) | 13.3-14.3 | 12.3-13.8 |
| unfished x1.5 seals, years 11-20 (t) | 28.2-30.7 | 28.1-30.2 |
| fished x1.0 seals, year 20 (t) | 2.5 | 1.7 |
| Q1 fished / unfished year 20 | 0.48 held down | 0.43 held down |
| Q2 trend years 16-20 | -0.1 %/yr levelled | -1.4 %/yr still falling |
| Q3 peak -> year 20 | -2.4 %/yr field-compatible | -1.7 %/yr field-compatible |

Q1 held down in both seeds; Q2 split (seed 12 levelled, seed 13 -1.4 %/yr); Q3 field-compatible
by the rule in both, but as a fall from an r_max peak (seed 12 -11 %/yr over 3 years, seed 13
~-5 %/yr over 5) followed by 0 to -1.4 %/yr, not a sustained decline. The sign of a fishing ->
benthivores -> seals link holds; its size is not validated (fished benthivores 0.75 is a drift
from today's fished start, unfished 1.4x eats the epifauna; neither checked against GOV). Ending
near the start is partly by construction (348) and the 15 t start is uncertain (12-30 t).
The crash needs the low planktivores, so this indicates option A would remove it; but the
planktivores were forced through the outside scale, years 1-8 are still an r_max rise and fall,
and 407.6's STILL A CRASH stands. Resume 407.8.
