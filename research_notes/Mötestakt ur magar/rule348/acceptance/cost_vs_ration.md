# Model cost vs field ration (2026-12-04), scripts/cost_vs_ration.py, 348 library

```
group               ration  income | cost eat  growth gamete    need need/inc | rest only | fc lib fc closing
planktivorous_fish    6.20   20102 |    16066    4912     34   21013     1.05 |      0.73 |   1.65       1.56   (q10 mean 0.834, P 0.66, fill 0.69, c 0.0, kept/gross 0.69)
benthivorous_fish     4.46    9800 |     4959    5898    181   11038     1.13 |      1.12 |   1.02       0.77   (q10 mean 1.000, P 0.74, fill 0.62, c 0.69, kept/gross 0.66)
whiting               4.20   14153 |     8475    3062    275   11813     0.83 |      0.64 |   1.50       1.91   (q10 mean 1.000, P 0.61, fill 0.56, c 0.0, kept/gross 0.68)
predatory_fish        2.83   11104 |    10279    2352     19   12650     1.14 |      0.65 |   2.14       1.82   (q10 mean 1.000, P 0.42, fill 0.71, c 0.0, kept/gross 0.68)
mackerel              4.99   16312 |     6835     681      0    7516     0.46 |      0.45 |   1.02       2.33   (q10 mean 1.000, P 0.0707, fill 0.71, c 0.0, kept/gross 0.68)
seals                31.06  135339 |   127750    1500      0  129250     0.96 |      0.69 |   1.50       1.58   (q10 mean 1.000, P 0.11, fill 0.7, c 0.0, kept/gross 0.86)
porpoises            26.22  137292 |   131400    1046      0  132446     0.96 |      0.65 |   1.50       1.56   (q10 mean 1.000, P 0.1, fill 0.7, c 0.0, kept/gross 0.89)
```

need = cost at feeding every tick (feeding_cost x RM x q10 mean) + growth P at the growth reference fill
((1 + c)(ec + s ME)) + gametes; income = field ration x the booked diet's kept energy (assimilation - SDA).
"rest only" = the same with resting cost 1. "fc closing" = the activity multiplier that closes the budget at the
field ration (library feeding_cost beside it).

Reading: water column 1.14 (closing fc 1.82 inside the saithe field range 1.43-3.15, library 2.14), benthivores
1.13 (closing 0.77 vs 1.02 from field metabolism: the field FMR, Q/B, P and c do not close by ~13 %),
planktivores 1.05, whiting 0.83 (ration generous), mackerel 0.46 (the 4.99 need is ~2x the model's cost), mammals
0.96. The water column's 3-5x booked M2 on fish prey is NOT explained by this 14 %: in copy P its realised M2 on
benthivores is ~4x its design potential (0.25 vs 0.063), on whiting 2.9x, planktivores 1.8x, while its whole
ration is 1.22x: the excess is composition (placement on fish prey), consistent with the known shallow placement
(298.1 / 300.1).
Correction: month_buffer_check.py subtracted SDA twice (assimilation_mat is already net); rerun: whiting A x1.34
(was 1.28), B criteria all lenient now (WC B 0.85, was 1.03); porpoises/seals unchanged (no SDA).
