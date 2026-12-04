# fix123 (section 349 mask + copy P, retrained from fix120) - frozen test (2026-12-04)
Frozen results/fix123_frozen (update ~210, still training), lib_349P.yaml, kgrowth.py / wc_placement.py
60x60 seed 123 --currents on, 5 yr (placement 3 yr fished). Tables in fix123/.

Year-5 end/b0 fished / unfished (year-5 net /yr), against frozen fix120 under 348 / copy P / lib_349:
| group        | fix123                        | 348 base    | P           | 349 frozen  |
| benthivores  | 0.45 (-0.06) / 0.69 (-0.07)   | 0.32 / 0.44 | 0.44 / 0.57 | 0.44 / 0.54 |
| whiting      | 0.69 (+0.01) / 0.71 (-0.03)   | 0.30 / 0.28 | 0.45 / 0.47 | 0.36 / 0.33 |
| planktivores | 0.68 / 0.67                   | 0.67 / 0.66 | 0.67 / 0.67 | 0.66 / 0.66 |
| water column | 0.94 / 0.93 (import-held)     |             |             | 0.94 / 0.93 |
| porpoises    | 0 (dead in yr 3) / 0          | 0 / 0       | 0 / 0       | 0 / 0       |
| seals        | 0.31 (peak 1.32 yr 3) / 1.68 (peak 1.77 yr 4) | 0 / 0 | 0 / 0.05 | 0 / 0.20 |
C1 (fished holds) fails; C2 (unfished above fished, not declining): above, but -0.07 /yr benthivores.

Water column, fished yr 1 -> 5: M2 on benthivores 0.056 -> 0.087 (booked 0.058), whiting 0.20 -> 0.25 (0.157),
planktivores 0.16 -> 0.15 (0.174); 348 base 0.24-0.38 / 0.42-0.49 / 0.36-0.44. Ration 1.91-1.97 t/t/yr = 0.68 of
field Q/B 2.83; fill 0.60 (0.35-0.85); starvation 1.0-1.2 /yr, biomass held by the import.
Placement yr 1-3 (< 100 / 100-150 / 150-250 / >= 250): 0.07 0.21 0.61 0.11 | 0.10 0.28 0.51 0.11 | 0.10 0.27 0.51 0.11
(frozen 349 0.05 0.24 0.63 0.08; field 0.04 0.13 0.78 0.05): F1's 150-250 >= 0.60 fails from year 2. The mask
blocks shallower moves, so the drift is import / deaths by class (not checked). Overlap vs field: benth J x1.61,
whiting x1.95 (depth part x1.64 / x2.08), benth A x1.05, plankt x0.83-0.87; aggregation ~1.
Whiting now stands at field depth (< 100 m 0.69, field 0.77; was 0.33); benth J at field; benth A none over 150-250 m.
Benthivores: no starvation, ration 4.6 t/t/yr (field 4.46), fill 0.53 (reference 0.62), growth 0.58 against P 0.74:
the cost_vs_ration gap (need/income 1.13 at the field ration) is the size of the remaining decline.
Seals: boom on benthivores (+15-20 %/yr) then starvation once benthivores fall (fished yr 4-5).
Porpoises: ration 24 t/t/yr (~0.8 of target), fill 0.53, starve 2.5 /yr: unchanged open problem.

## WC budget by bed class (scripts/wc_class_budget.py, fished, 3 yr; fix123/class_budget_fished.*, frozen/ for 349 frozen)
Stage-wrapped tensor engine; the per-class sum closes on the actual dB to the tonne. fix123 year 3, rate on class mean B /yr
(< 100 / 100-150 / 150-250 / >= 250 m):
  share 0.10 0.27 0.51 0.11; fill 0.99 0.99 0.26 0.14
  import +0.85 +0.95 +3.10 +0.86 (3131 of 4004 t/yr into 150-250, as the field shares put it)
  export -0.81 -0.80 -0.25 -0.23; growth +0.48 +0.43 0 0; M1 -0.28 all; fishing -0.13 -0.11 -0.39 -0.54
  relocation -0.09 -0.21 -0.61 +3.36 (tonnes: -19 -111 -621 +750)
  starvation 0 0 -1.57 -3.14 (2288 t/yr; all of the group's starvation is over >= 150 m beds)
349 frozen (fix120 policies) year 3: relocation -1.37 -0.65 -0.08 +3.66, starvation 0 0 -1.82 -3.99, fill 0.98 0.99 0.24 0.09.
Reading:
- The drift to < 150 m is not the import (fixed shares) but the turnover difference: the shallow WC is full (fill 0.99),
  grows and loses ~0.8 /yr, the deep WC starves at 1.6-3.1 /yr, so each tonne imported shallow stays ~4x longer.
  fix123's policies also stopped moving down from < 100 m (-0.09 /yr against -1.37 frozen): fed there, it stays.
- >= 250 m is an absorbing sink of the one-way mask: 150-250 -> >= 250 relocation +750 t/yr, none back, fill 0.14,
  starvation 3.1 /yr. F1's >= 250 <= 0.15 passes because the fish die there.
- The deep WC starves because its prey is not there: fix123 planktivore adults 150-250 m 0.13 (field 0.32; frozen 349
  0.22), benthivore adults 0.07 (field 0.19). Under the mask the deep WC cannot follow prey upslope: < 150 m is a
  refuge from it (open: whether the retrained planktivores moved up to avoid the WC - share 0.22 -> 0.13 suggests it).

## Do the planktivores flee the WC upslope? (scripts/plankt_flight.py, fished 3 yr, one seed; fix123/flight_*.{txt,json})
Blind arm: the planktivores' observation built from a state without the WC (5 slots: its channel in the own cell and
4 neighbours; checked that no other slot changes), warm-up included; every other observer and flow unchanged.
Year 3, base -> blind (< 100 / 100-150 / 150-250 / >= 250; field plankt 0.23 0.30 0.32 0.15):
  plankt adults 0.36 0.42 0.13 0.09 -> 0.34 0.39 0.18 0.09; J 0.27 0.60 0.105 0.03 -> 0.23 0.59 0.15 0.03
  overlap X plankt under a WC tonne 0.84 -> 0.94; WC fill by class 0.99 0.99 0.26 0.14 -> 0.99 0.99 0.26 0.15;
  WC ration 1.94 -> 1.94; plankt end/start equal.
Reading: there is a flight (150-250 m adults +0.045, J +0.046; about half of the 0.22 -> 0.13 move fix123's retraining
made, 1/4 of the gap to the field), but it does not explain the deep WC's starvation: blind leaves its deep fill and
ration unchanged. The planktivores stand shallow mostly for another reason (not measured here).

## Policy-free potential ration of the water column by bed class (2026-12-04)
User: "Rakna vattenpelarens ranson pa djupet policyfritt". scripts/wc_deep_ration.py, fix123/deep_ration.{txt,json};
frozen fix123, lib_349P, fished, currents on, 60x60, seed 123, 3 yr. Each day's prey state through the engine's own
multi-prey algebra per tick (T = 1, every menu prey attacked, light / pair depth tables / q10 / prey energy season /
interference; no room, harvest or demand <= visible cap: an upper bound). Arms: A the run's prey per cell; B the
run's prey TOTALS on the field shapes (placement only); C design month densities on the field shapes (budget_gate
298 set-up). Equal cells within the class. WC cost when foraging every tick: 2.14 x RM x q10 = 10 279 MJ/t/yr; field
ration 2.83 t at the booked diet = 11 101 MJ/t/yr assimilated; P 0.42 x 4180 = ~1 760 MJ/t/yr on top.

Year 3 (< 100 / 100-150 / 150-250 / >= 250 m), t/t/yr | assimilated MJ/t/yr:
  potential A run prey      4.78 4.30 1.43 0.31 | 18 342 16 155  5 049  1 229
  potential B field layout  4.88 4.14 1.62 0.53 | 18 236 15 056  6 054  2 183
  potential C field         5.48 4.59 2.04 0.90 | 20 972 17 455  8 007  3 843
  realised ration           3.52 3.55 1.16 0.10 | 14 121 13 612  3 856    366
  realised / pot A at WC    0.72 0.81 0.72 0.30
  A/B (placement) 0.98 1.04 0.89 0.59; B/C (level) 0.89 0.90 0.79 0.58 (year 1: 150-250 m A/B 0.85, B/C 0.92)
Per prey, C (field prey): planktivores 2.54 2.09 1.13 0.79 at a UNIFORM visible density 1.35 t/km2 (the pair's a
falls x2.2 from < 100 to 150-250 m beds: depth table / deep light); krill 0.94 1.77 0.79 0.05 although the field
krill is denser at depth (5.0 -> 6.1 t/km2 from 100-150 to 150-250 m: the WC krill pair's depth table); whiting and
benthivores are shallow prey. At 150-250 m the run's planktivores are 0.24 t/km2 visible against 1.35 in C
(A 0.26 vs C 1.13 t/t/yr); krill in the run is denser than C there (A 1.08 vs C 0.79).

Findings:
1. With the FIELD prey at the field layout and density (C), a WC tonne over 150-250 m beds foraging every tick can
   assimilate 8 007 MJ/t/yr: below its foraging cost alone (10 279) and 0.72 of the field ration (11 101). Over
   >= 250 m 3 843. Over < 150 m 17-21 000. The deep starvation is set by the library's depth gradient of a
   (planktivore and krill pairs) before any policy or prey placement: the field WC (0.78 at 150-250 m) cannot pay
   there in this library. Rule 348 set the level on the field-spread MEAN (shallow surplus x deep deficit), so it
   inherits the gradient. Same kind of contradiction as section 298/299 (which term is wrong is not shown here).
2. In the run the prey make it worse: 150-250 m potential A 5 049 MJ = 0.63 of C (placement 0.89, level 0.79,
   almost all of it the planktivores: 0.24 vs 1.35 t/km2). Realised 3 856 = 0.72 of A (move time, T < 1).
3. Convention check: C at the field WC shares, per tick 2.46 t/t/yr; with a, h, q10 averaged over the day first
   (budget_gate's convention) 2.69 (calibrate.log 2.80 at 16x16). The per-tick engine delivers ~0.91 of what the
   day/month-mean convention reports (Jensen, the WC's strong light cycle): the 348 calibration overstates the
   engine's potential by ~9 % for the WC.
4. The LEVEL has no headroom either: C at the field WC shares is 9 565 MJ/t/yr (per tick), below the foraging
   cost 10 279 and cost + P ~12 040; the target itself (11 101) is below cost + P. A flat gradient at this mean
   would leave every class short at T = 1, before the 0.72-0.81 realisation. Two things, then: the depth gradient
   (why the deep class starves while the shallow ones are full, fill 0.99 at ~14 000 MJ realised under the room
   cap) and a zero-margin level that the per-tick engine undershoots by ~9 %.
Caveats: the planktivores have no field bed shares (field_prey_shape falls back to equal cells, 1.35 t/km2 in every
class): their B / C layout is "equal cells", not a measurement, and the "field" 0.23 0.30 0.32 0.15 printed by
plankt_flight.py are the cell shares, not field data (the flight section above reads them as field). Finding 1 (C)
is policy-, seed- and fishing-independent (identical all three years); single seed, frozen policies apply to A, B
and realised. The 2.69 vs 2.80 residual against calibrate.log (per-pair copy-P calibration) is not verified
(grid 16x16 there). Diagnostic only, nothing set from it.

## Sensitivity: saithe day scale height Hs 40 m instead of 15 m (2026-12-04)
User: "Rovfisken maste ju inte STA djupare bara for att den befinner sig pa djupt vatten" -> "Kor alternativ 1 med
Hs 40 m". The section 280/299 chain (Ke 0.002, K_deep 0.09) run in two mirrored repo roots (scratchpad) with
krill_pairs_wc.py's central Hs_saithe 15 (reproduces the saved chain and lib_349P's WC tables exactly) and 40.
scripts/hs_variant_lib.py -> lib_349P_Hs40.yaml (WC pairs only: depth tables, dark_ratio, stage_access from the
Hs 40 run, chain a x a40/a15, then each pair re-levelled to its copy-P potential target, budget_gate 298 convention;
a <= chain a); fix123/hs40_lib.txt. Then wc_deep_ration.py --potential-library on the same fix123 run (lib_349P):
fix123/deep_ration_hs40.{txt,json}. NOT a library value: in-area HERAS/IESSNS give Hs 15 m (9-31 m; "Sejens hojd
over botten"); 40 m is the bracket's top.

Chain at Hs 40 (class tables < 100 / 100-150 / 150-250 m):
  WC -> krill         0.0322 / 0.0151 / 0.0026  -> 0.0263 / 0.0165 / 0.00533 (deep x2.0; dark_ratio 0.037 -> 0.050)
  WC -> planktivores  0.04 / 0.0224 / 0.00609   -> 0.0289 / 0.0163 / 0.00456 (all x0.72-0.75: contrast unchanged)
  WC -> benthivores, -> whiting: whole table x0.46-0.55 (less time at the bed); windows f_A 0.011 -> 0.025 (benth)
Re-levelled: krill a 0.000849 -> 0.000482, planktivores 0.00308 -> 0.00291 (chain 0.00297), benthivores 0.00638 ->
0.00448; whiting CAPPED at its chain a 0.00897 (potential 0.094 vs target 0.123); mackerel capped as before.

Year 3, per tick, equal cells in the class (Hs 15 -> Hs 40):
  C field, t/t/yr     5.48 4.59 2.04 0.90 -> 5.17 4.26 2.13 0.86
  C field, MJ         20 972 17 455 8 007 3 843 -> 20 185 16 599 8 269 3 567
  A run prey, MJ      18 342 16 155 5 049 1 229 -> 17 332 15 116 5 474 1 330
  C at the field WC spread: 9 565 -> 9 613 MJ/t/yr (cost of foraging all year 10 279)
  per prey at 150-250 m, C: krill 0.79 -> 0.92, planktivores 1.13 -> 1.10, benthivores 0.064 -> 0.062,
  whiting 0.023 -> 0.014
Findings: lifting saithe to Hs 40 raises the deep class only +3 % (8 007 -> 8 269 MJ) after the re-levelling; the
gradient < 100 / 150-250 m falls 2.6 -> 2.4. Krill gains at depth (the layer 50-120 m above deep beds is met), but
the re-levelling takes most of it back by lowering the krill a everywhere. The planktivore pair's 6.6x class contrast
does not depend on saithe's height: rule A takes the light at the overlap depth, i.e. where the PREY are (pout
within ~1.5 m of the bed by day, herring profile), so a higher saithe meets less of them without seeing better. The
deep deficit is carried by the prey's depth and light, not by the predator's height. The level is unchanged (no
headroom at the field spread). Diagnostic only, nothing set from it.
