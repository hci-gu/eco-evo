# Acceptance test results (2026-12-04; criteria in criteria.md, written before the runs)

Frozen fix120 u100 (results/fix120_frozen), kgrowth.py 60x60 seed 123 --currents on, 5 yr.
Variants: 348 = baseline (tables/fix120); P = B1 per pair to the booked diet (rule348/perpair/lib_P.yaml,
scripts/calibrate_perpair.py); H = 348 with every target x 1/0.75 (rule348/margin/lib_H.yaml, calibrate_margin.py;
water column capped at its chain a, x1.30). Tables: tables/acceptance_P, tables/acceptance_H.

Year-5 end/b0 fished / unfished (year-5 net rate /yr):
| group        | 348                          | P                            | H                           |
| benthivores  | 0.32 (-0.12) / 0.44 (-0.07)  | 0.44 (-0.05) / 0.57 (+0.01)  | 0.53 (-0.16) / 0.84 (-0.08) |
| whiting      | 0.30 (+0.03) / 0.28 (+0.02)  | 0.45 (+0.02) / 0.47 (+0.03)  | 0.27 (+0.07) / 0.22 (+0.03) |
| planktivores | 0.67 / 0.66                  | 0.67 / 0.67                  | 0.69 / 0.67                 |
| porpoises    | 0 (yr 2) / 0                 | 0 (yr 1) / 0                 | 0.03 / 0.02                 |
| seals        | 0 (yr 2) / 0 (yr 4)          | 0 (yr 3) / 0.05              | 2.63 / 2.71 (+20 %/yr)      |
C1 (fished holds): fails in all three. C2 (unfished above fished and not declining): P passes for benthivores and
whiting (planktivores equal); H and 348 fail.

Water column in every variant: fill 0.88-0.95, ration 3.46-3.56 t/t/yr (field 2.83) whatever its a (H raised it to
the chain a, P cut its benthivore pair x0.59): satiated, intake = its model cost, biomass held by the exchange.
Its realised M2 year 5: on benthivores 0.24-0.38 (booked 0.058), whiting 0.42-0.49 (0.157), planktivores 0.36-0.44
(0.174). The one loss common to all variants. Planktivores ~0.67 in every variant (J share; WC on J).
H: benthivore growth reaches P (0.72-0.78) but seals satiate (fill 0.98) and grow at r_max, M2 on benthivores
0.20-0.26; porpoises still die (starvation tail).
P: benthivore bed diet (ration 4.7 t), fish M2 by benthivores ~booked; whiting 0.45 (predation 0.58, WC 0.49);
porpoises die in year 1 (gadoid-heavy booked diet on depleted gadoids).
