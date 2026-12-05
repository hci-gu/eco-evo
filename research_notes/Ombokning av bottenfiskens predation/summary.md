# Re-booking the benthivores' predators (section 353 candidate, 2026-12-05; user: "Torsken skall oka ofiskat",
# "Ja, visa effekten forst")

Nothing in fgconfig/, lib/, the manifest or tests changed. Library copies only (runs/<variant>/lib_in.yaml ->
copy P -> runs/<variant>/perpair/lib_P.yaml). Scripts: make_variants.py, paper_budget.py, month_buffer_lib.py
(copy with a library argument), frozen_probe.py (the training tool's long-run probe with frozen policies:
30x30, unfished, 60-day warm-up re-anchored, 3 years, fix123's seed).

## Why
Since copy P (349) each booked pair's a delivers the predator's ration x its booked share, so a booking is no
longer diagnostics only (317.3 "re-booking moves no run" no longer holds). 317.1: whiting -> benthivores booked
0.107 (stomach share x ration) against SMS partial M2 scaled to the box 0.011-0.024 [D], encounter 0.030-0.037;
porpoises -> benthivores 0.048 (coastal stomach sets) against the offshore encounter diet ~0.009 [D/J, rides on the
planktivore a 0.2-3.0]. Precedent for SMS-scaled bookings: benthivores -> whiting (223.28), the planktivore pairs
(223.37).

## Variants
- cur: library today (351 + 352).
- W_lo / W_hi: whiting -> benthivores 0.011 / 0.024 (both ends of the SMS range); copy P re-run (whiting's other
  a's x1.08-1.10, whiting -> benthivores a x0.11 / x0.24).
- WP_hi: W_hi + the porpoise diet as one source (planktivores 0.94, benthivores 0.03, whiting 0.03 of the flow
  outside the water column's 0.020): porpoises -> planktivores 0.089, -> benthivores 0.0088, -> whiting 0.030.
No pair hits the chain cap except the two already capped (WC -> mackerel, seals -> WC).

## Paper budget (copy P potential, start densities; paper_budget.txt)
Benthivores before predation: P 0.740 + import 0.176 - M1 0.355 - emigration 0.312 = +0.249 /yr.
Implied M2 on benthivores: cur 0.300 (whiting 0.119, WC 0.063, seals 0.054, porpoises 0.064) -> net unfished
-0.05; W_lo 0.194 -> +0.05; W_hi 0.210 -> +0.04; WP_hi 0.157 -> +0.09. Fished: each - 0.17.

## Porpoise month check (month_buffer_lib.py, design prey, T = 1)
cur: swing / usable reserve 1.13 (A) / 0.82 (B). WP_hi: 1.45 / 1.03 - the porpoises' ration moves onto the
seasonal planktivores and the spring deficit exceeds the 352 reserve. WP is not recommended.

## Frozen fix123 policies, long-run probe, unfished (runs/frozen; year-end / start, years 1/2/3)
| library | benthivores | whiting | porpoises | seals | planktivores |
|---|---|---|---|---|---|
| fix123's own (349P; reproduces fix123's probe) | 0.92 0.85 0.79 | 0.88 0.81 0.79 | 0.56 0.16 0.01 | 1.23 1.51 1.86 | 0.75 0.70 0.68 |
| cur (351+352) | 1.00 0.99 0.99 | 0.85 0.69 0.70 | 1.05 0.03 0.00 | 1.22 1.51 1.84 | 0.74 0.69 0.68 |
| W_lo | 1.08 1.10 1.15 | 0.84 0.65 0.64 | 1.05 0.55 0.03 | 1.21 1.49 1.84 | 0.74 0.68 0.68 |
| W_hi | 1.07 1.08 1.12 | 0.85 0.66 0.64 | 1.04 0.47 0.03 | 1.23 1.50 1.83 | 0.74 0.69 0.68 |
| WP_hi | 1.09 1.13 1.18 | 0.96 0.83 0.75 | 1.02 0.07 0.01 | 1.21 1.49 1.79 | 0.73 0.68 0.67 |

Realised (probe_diets): cur benthivore ration 5.03 t/t/yr (field 4.96: 351 closes it); M2 on benthivores 0.24-0.26
(seals 0.065 -> 0.105 as the seals grow, 1.7-2.8x their booking; whiting 0.08-0.11). W_lo: 0.14-0.19 (whiting
0.009-0.013). Whiting (cur): ration 3.3-3.6 (0.79-0.85 of 4.2); M2 on it 0.49-0.69 against 0.51 booked, the
benthivores 0.25-0.27 (1.2-1.3x their 351 booking) and the porpoises 0.20-0.21 (1.4-1.5x) while they live; W_lo
raises the benthivores' share (0.26 -> 0.30 with more benthivores) and whiting falls further.

## Reading (one seed; frozen policies trained in the pre-351 world)
- 351 alone turns the unfished benthivores from -8 %/yr to flat: ration 5.03 against the field 4.96.
- Yearly factors: cur 1.004 / 0.981 / 1.008; W_lo 1.084 / 1.016 / 1.040; W_hi 1.071 / 1.011 / 1.034. W over cur:
  +0.08, +0.035, +0.03 /yr. Year 2 is the only year with living porpoises and grown seals: W_lo +1.6 %. Year 3's +4 %
  comes with the porpoises gone (their M2 on benthivores 0.038 -> 0.003). So W gives flat to slightly positive
  once the porpoises survive, not the field's ~+F 0.17.
- The seals decide the trend: their M2 on benthivores rises 0.065 -> 0.090 -> 0.105 (+0.02 /yr, seals +20 %/yr, no
  K). That uses up W's margin within about two more years (extrapolation, not run).
- The SMS value 0.011-0.024 rests on the box J/B of 0.15, which 315.9 judged undecidable (~0.07 on the SMS basis).
  This is a choice between two field sources (stomach share x ration vs SMS partial M2).
- The ends W_lo / W_hi differ by 0.025 at year 3, inside one seed's resolution.
- Whiting: no W effect in year 1 (0.848 cur, 0.844 W_lo), with porpoises alive in both. Porpoise year-2 outcomes
  are threshold-sensitive (0.03 cur vs 0.55 W_lo from an a difference of x1.007), so the whiting and porpoise
  columns in years 2-3 are not variant effects.
- Living porpoises take 0.20 /yr of whiting (booked 0.141, the coastal booking; WP year-1 whiting 0.96 vs 0.85).
  Once 352 keeps the porpoises alive, whiting will do worse than these frozen years 2-3 show.
- Porpoises live through year 1 on 352 (fix123's library 0.56), then crash in year 2 with the planktivores at
  0.68-0.74 of start. The 352 check was at design prey and does not cover that.
- Fished: paper only (each variant - 0.17; realised F 0.215 on deep placement, 318). Not run.
- The displaced whiting ration lands harmlessly: epifauna 1.13 vs 1.20 at year 3, planktivores unchanged.
- WP is rejected: porpoise month check B 1.03 > 1.

## Seals (user: "Ja, utred forst"; nothing changed)
Field (research_notes/"Parametervarden for salar i Skagerrak" population_and_mortality.md, "Barformaga for sal
och tumlare" seals.md): the Kattegat-Skagerrak harbour seal is at or just below K (logistic K 13 965 counted, 2023
count 12 507), counts falling 2.4-3.5 %/yr since the 2016-17 peak (Carroll et al. 2025, HaV 2025); leading
hypothesis food limitation, lower births, lower juvenile survival. r_max 0.11 = the post-1988 growth far below K
(an ideal-conditions rate). Reproduction costs are 1-2 % of the annual bill (324). Hunting today ~0.005-0.02 /yr.
Model: g = (r_max 0.11 + M1 0.10) / ((0.7 - u) 1460) since 346 (paid at the field mean fill 0.7). The probe fill
is ~0.97, so gross growth 0.21 x (0.97 - 0.101) / (0.7 - 0.101) = 0.30, net +0.20 /yr: 0.11 from r_max, 0.09 from
paying an ideal-conditions rate at the field fill. A seal population cannot grow faster than r_max (one pup per
female and year).
S1 (runs/S1): r_max paid at the ideal fill (growth_reference_fill 0 on both mammals, s* = 1; g x0.667). Frozen
fix123, unfished, on the 353 library:
| library | seals | benthivores | whiting | porpoises |
|---|---|---|---|---|
| 353 | 1.23 1.51 1.86 | 1.08 1.09 1.13 | 0.85 0.66 0.65 | 1.05 0.24 0.00 |
| 353 + S1 | 1.11 1.22 1.35 | 1.08 1.11 1.16 | 0.85 0.66 0.63 | 0.99 0.74 0.05 |
S1 halves the seals' growth to r_max (+11 %/yr); the field is ~0 to -3 %/yr. What remains is the field's density
dependence (a K-like regulation, or the box's seals following the coastal metapopulation as an open window).

## Ten years (frozen fix123, unfished, ticks 14600; runs/frozen/*_10y)
| year | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| benthivores, 353 | 1.07 | 1.09 | 1.13 | 1.15 | 1.14 | 1.09 | 1.02 | 0.91 | 0.78 | 0.64 |
| seals, 353 | 1.23 | 1.51 | 1.86 | 2.28 | 2.77 | 3.41 | 4.20 | 5.11 | 6.10 | 6.90 |
| benthivores, 353 + S1 | 1.08 | 1.11 | 1.15 | 1.21 | 1.24 | 1.26 | 1.26 | 1.25 | 1.22 | 1.18 |
| seals, 353 + S1 | 1.11 | 1.22 | 1.35 | 1.50 | 1.65 | 1.84 | 2.04 | 2.27 | 2.52 | 2.79 |
Whiting 0.62 (353) / 0.54 (S1) at year 10; porpoises gone from year 3 in both (frozen policies).

## S1 and the porpoises (paper)
Break-even fill g (s - u) = M1: porpoises 0.37 -> 0.52, seals 0.39 -> 0.53. On the 352 reserve walk (design prey,
T = 1, B need; full in Dec, Jan-May draw-down to ~0.19 in May, full again from July) the mean fill is ~0.79:
porpoise net growth +0.13 -> +0.06 /yr; at a mean fill 0.6 +0.07 -> +0.02. The field porpoise trend is ~stable.
S1 removes margin from the group that keeps dying in the probes (realised winter income 0.74-0.88 of need).

## The remaining seal growth
S1 leaves +11 %/yr against a field ~0 to -3 %/yr. The box's seals are animals at sea from colonies outside it (324,
the colony kernel); births happen ashore. Candidates: seals as a window group (their box total relaxing to the
coastal population's density; design first: edge moves masked for a DM with its own exchange (266.16), out of the
warm-up re-anchor list, reward on the ledger without the exchange; the exchange rate from trip data in
"Daggdjurens saknade kostnader" seals_at_sea.md), or a K (the user's call; the field fits a logistic). Hunting
~0.01 /yr is too small to matter.

## Porpoises -> whiting (user: "Prova ombokning, visa forst"; applied 2026-12-05 as PW_030, user: "Ja, 0,030", resume 353.9)
Whiting's paper budget (J/B 0.165): P 0.61 + import 0.386 - M1 0.293 - emigration 0.283 = +0.419; booked M2 0.512
(benthivores 0.200, WC 0.157, porpoises 0.141, seals 0.014) -> unfished -0.09 /yr by design. The porpoise booking
is the coastal stomach share (317.1: encounter-implied 0.016; offshore derived diet 3 % of the flow = 0.030).
Variants on the 353 library (copy P re-run for porpoises: -> whiting a x0.21 / x0.11, others x1.04-1.14):
PW_030 (0.030) and PW_016 (0.016). Paper: whiting net -0.09 -> +0.02 / +0.03.
Porpoise month check (B, swing / usable reserve): 0.82 -> 0.88 / 0.90; income factor for min fill >= u 1.020 ->
1.030 / 1.032: passes.
Frozen fix123, unfished, 10 years (porpoises die in year 2-3 in every run, so years 4-10 do not test the pair):
| | yr 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| whiting, 353 + S1 | 0.85 | 0.66 | 0.63 | 0.61 | 0.57 | 0.54 |
| whiting, PW_030 | 0.96 | 0.83 | 0.74 | 0.68 | 0.60 | 0.54 |
| whiting, PW_016 | 0.98 | 0.85 | 0.77 | 0.69 | 0.60 | 0.54 |
Benthivores +0.02 (1.20 vs 1.18 at year 10); seals, planktivores unchanged.
After the porpoises are gone whiting still falls ~5-8 %/yr to 0.54: ration 3.50 -> 3.04 t/t/yr (0.72 of 4.2; the
epifauna share 0.19 -> 0.07 while the epifauna stock stays ~1.0) and predation above booking (benthivores
0.26 -> 0.34 = 1.3-1.7x as the benthivores grow, WC 0.14 -> 0.20 = 1.1-1.25x, seals 0.016 -> 0.046).
