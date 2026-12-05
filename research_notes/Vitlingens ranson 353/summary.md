# Whiting's ration shortfall (2026-12-05; user: "Utred ransonen")

(Folder "Vitlingens ranson 353"; the 245 ledger note of 2026-11-07 is in "Vitlingens ranson".)

Nothing in fgconfig/, lib/, the manifest or tests changed. scripts/whiting_ration_probe.py: the training tool's
long-run probe world (30x30, unfished, warm-up, fix123's seed) with frozen fix123 policies on the 353 library
(incl. porpoises -> whiting 0.030), 6 years, a snapshot every 30 days (runs/lib353_6y.json).

## Findings
- Whiting are not satiated: fill swings 0.36-0.86 over the year. Their ration falls 3.5 -> 2.6 t/t/yr (intake
  1441 -> 775 t/yr on a 401 -> 241 t stock); the epifauna share 0.19 -> 0.10, krill 0.55 -> 0.73.
- Placement matches the field: whiting 0.68-0.80 / 0.19-0.29 / 0.01-0.03 / 0.00 of their biomass on beds < 100 /
  100-150 / 150-250 / >= 250 m (GOV in the box 0.769 / 0.204 / 0.027 / 0.001); benthivores 0.32-0.41 / 0.44-0.54 /
  0.08-0.20 / 0.00-0.05 (GOV adults 0.308 / 0.441 / 0.191 / 0.060).
- The epifauna under them is eaten down: t/cell by class at start / year 3 / year 6: < 100 m 3.68 / 1.87 / 1.12,
  100-150 m 3.33 / 2.18 / 1.71, 150-250 m 4.64 / 6.88 / 6.67, >= 250 m 3.88 / 6.90 / 6.92. The box total stays
  ~1.0 because the unvisited deep beds rise to K. The epifauna density where the whiting stand falls 0.88 -> 0.29
  of the box mean.
- Cause: the epifauna K table was fitted so that the start B*(c) = K(c)(1 - (F(c) + M2)/r) reproduces the field
  depth structure with M2 SPREAD EVENLY over the cells (habitat.predation_m2 is one number). Its predators stand
  shallow (field and model alike): the shallow beds carry ~1.7x (benthivores) to ~3x (whiting) their share of the
  predation. Local M2 ~1.2-1.3 + trawl 0.19 on < 100 m beds gives B* = 6.99 (1 - 1.45 / 1.817) = 1.4 t/cell, about
  what the run reaches (1.12). The deep beds, with almost no predator, go to K.
- The benthivores see the whiting at 1.5-1.9x the box mean (shared shallow beds), which is the 1.3-1.7x M2 on
  whiting above its booking.

## Reading
The structure the K tables were fitted to (members' depth structure under today's predation) is the field state
UNDER the field placement of the predators, so the fit should spread the M2 by the predators' field bed shares
(GOV, field_diet.FIELD_BED_SHARES) rather than evenly. Same convention issue on the infauna (refuge) and Nephrops
tables (benthivores only). Not built.

## Correction (same day)
The "~18 t/cell, K x2.5" estimate given in chat was read off the frozen run's eaten-down density; the fit below
(at the field target, fished) gives K x1.72 on < 100 m beds.

## Two ways (user: "räkna fram båda vägarna och visa först"; scripts/bed_production.py ->
## tables/bed_production_stdout.txt; nothing applied)
Target = today's start map at the field state (library K, trawl map unmuted, M2 even); local M2 = each booked pair
spread by the predator's field shape (whiting GOV; benthivores adults GOV + J/B 0.153 on the recruit shape),
flow-conserving at the target. Bands < 100 / 100-150 / 150-250 / >= 250 m.
- Epifauna: M2 at field placement 1.15 / 0.87 / 0.32 / 0.21 (even 0.68). Infauna and Nephrops: only the
  benthivores (M2 0.044 / 0.025) - their K moves <= 9 %, negligible.
- Way A (K refit, r unchanged): epifauna K x1.72 / 1.23 / 0.71 / 0.66 (rows 12.57, 7.82, 4.55, 7.54, 5.53, 3.46;
  rms 10 %). It implies P/B = Z at the field stock 1.24 / 0.96 / 0.64 / 0.46 /yr, i.e. production per area ~3x
  on < 100 m beds against >= 250 m at about the same biomass (3.8 vs 3.4 t/cell). Needs code to start right: the
  engine's equilibrium start spreads M2 evenly, so with K_A the unfished start would be 7.5 / 5.1 / 3.8 / 2.9
  (habitat.predation_m2 would need the field M2 map: 4.4 / 4.2 / 4.9 / 4.1).
- Way B (literature): Cusson & Bourget 2005 (MEPS 297:1-14, 547 marine populations, 0-930 m): depth is not
  retained in the general P or P/B models nor in the 51-930 m model (Table 5, 6); P ~ B^1.01; temperature
  +0.007 log10 P/B per C in the general model (-0.08 in the 51-930 m model, n 38). Bed temperature (SHARK A16/A17
  1991-2020, annual) 7.80 / 7.47 / 7.25 / 6.99 C. g(c)/g: 0.99-1.03 (C&B), 1.00-1.01 (Q10 2, upper bound); the
  members' depth structure (crabs 2:1 shallow, r 0.9; northern shrimp deep, 1.2) makes r 2 % LOWER on shallow
  beds. Way B = today: under field-placed predation the shallow beds hold 2.1-2.2 t/cell, not 4.0.
- So the literature supports production that follows biomass, flat with depth; the field stock structure plus
  the booked M2 at the predators' field placement requires ~3x production on shallow beds. Either the shallow
  stock is under-estimated (crab structure is evidence B, judgement), the booked benthivore M2 on epifauna (0.60)
  is high, or the field predators do not take epifauna in proportion to their biomass placement. Not resolved.

## Frozen test of way A (scripts/frozen_field_m2.py; runs/wayA_6y.json vs runs/lib353_6y.json)
The start uses a field M2 map weighted at K_A's even-M2 start (a small bias in the start only).
| year | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| whiting t, today | 386 | 333 | 302 | 275 | 256 | 241 |
| whiting t, way A | 401 | 350 | 304 | 275 | 251 | 234 |
| epifauna < 100 m t/cell, today | 3.02 | 2.33 | 1.87 | 1.54 | 1.30 | 1.12 |
| epifauna < 100 m t/cell, way A | 4.55 | 3.61 | 2.87 | 2.31 | 1.93 | 1.70 |
| whiting epifauna share, today | 0.193 | 0.167 | 0.142 | 0.123 | 0.107 | 0.096 |
| whiting epifauna share, way A | 0.233 | 0.219 | 0.182 | 0.150 | 0.126 | 0.109 |
Ration per tonne = yearly intake / mean monthly biomass (the Findings' "2.6" was intake over the year-end
biomass; corrected): today 3.51 / 3.28 / 3.18 / 3.14 / 3.10 / 3.06 t/t/yr (0.84 -> 0.73 of 4.2), of which the
epifauna 0.68 -> 0.29: the epifauna is most of the ration's fall. Way A: 3.62 -> 3.09, epifauna 0.85 -> 0.34.
Way A as a K-only change does not hold the shallow epifauna, so whiting is unchanged after year 3.

## Plausibility of way A against the members' own P/B (tables/bed_production_stdout.txt, end)
Stock-weighted member P/B per band (split_e1 massbal_neph stocks, low / central / high): < 100 m 0.66 / 1.01 /
1.38, 100-150 m 0.67 / 1.03 / 1.41, 150-250 m 0.76 / 1.12 / 1.50, >= 250 m 0.88 / 1.24 / 1.66 (crab share 0.73 ->
0.46 with depth). Way A needs 1.24 on < 100 m beds: above central, inside the high bound; 0.46 on >= 250 m: below
the low bound (deep beds under-used, near K). The existing convention for "the shallow stock is under-estimated"
is section 221's mass balance (crabs raised box-wide to consumption / (EE P/B)), here per band with the
consumption where the predators stand.

## Diagnostic clamp (scripts/frozen_epifauna_clamp.py, runs/clamp_6y.json; nothing applied)
Epifauna reset every tick to its post-warm-up map (3.57 / 3.40 / 4.34 / 3.62 t/cell), an upper bound on what any
epifauna fix can do:
| year | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| whiting t, today | 386 | 333 | 302 | 275 | 256 | 241 |
| whiting t, clamp | 399 | 358 | 331 | 319 | 306 | 292 |
| ration t/t/yr, clamp | 3.60 | 3.50 | 3.48 | 3.48 | 3.48 | 3.48 |
| benthivores t, today | 1471 | 1501 | 1562 | 1618 | 1656 | 1673 |
| benthivores t, clamp | 1493 | 1570 | 1665 | 1802 | 1939 | 2067 |
Held epifauna: whiting +21 % at year 6, ration held at 0.83 of the field, fill 0.70; whiting still falls 4-5 %/yr in
years 4-6 (today 6-7 %/yr), while the benthivores grow 1.4x (+7 %/yr) on the held beds and eat more whiting (the
realised M2 above booking, 1.3-1.7x). So the epifauna is about a third of whiting's decline rate and most of its
ration loss; the rest is predation, which a held epifauna makes worse through the benthivores.
