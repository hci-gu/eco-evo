# Section 350 (provisional): the potential ration per tick (2026-12-04)

User: "Gor steg 1". The B1 calibrations (346 / 348 / copy P) and budget_gate's section 298 block read the potential
with a, h, the krill layout and q10 averaged over each month FIRST and one Holling term after. The engine eats per
tick. A predator with a strong day / night swing was credited more than the engine can take (Jensen; with
heterogeneous h across prey not a theorem, measured): the water column ~1.10x. Found by
scripts/wc_deep_ration.py (rule349/results_fix123.md, finding 3).

## Change (code)
- lib/diagnostics/field_diet.py: `POTENTIAL_PER_TICK = True` (False = the 298-349 reading).
- tools/probes/budget_gate.py `_potential`: the month's ticks laid along the cell axis (weights / n_ticks), each
  tick with its own light multiplier, ingestion q10 (on a and 1/h = the engine's whole-response scaling), prey
  energy season on h and krill month-weight layout x season; one potential_ration call per month (so the
  calibrators' 12 monthly records are unchanged).
- Check: with the flag off budget_gate's whole stdout is byte-identical to the old code (scratch copy of the old
  function). tests/test_potential_ration.py: the flattening equals the mean of per-tick calls. Full suite 2237
  passed, 12 skipped.
- calibrate_rule348.py, calibrate_perpair.py: child mode reads `PER_TICK` (default 1; 0 = the old reading).

## Per tick / old reading, live (348) library, budget_gate 298 annual potential at the field spread
  water column 0.904 (2.93 -> 2.65 t/t/yr: was 1.04x field Q/B, now 0.94x SHORT), planktivores 0.955 (1.01 ->
  0.96x, now SHORT), mackerel 0.982, benthivores 0.985, whiting 0.995. Mammals: no change (their pairs carry no
  daylight swing: 348 scales identical).

## Recalibrated (same rules, same targets, per tick)
- rule350/design: calibrate_rule348.py on chain_lib, base = live library. Scales: benthivores 2.0161 -> 2.1040,
  whiting 0.12577 -> 0.12663, planktivores 0.099691 -> 0.10616, water column 0.59273 -> 0.71624, mackerel 0.12589 ->
  0.12824, seals 0.38350 and porpoises 0.0075230 unchanged. No pair capped.
- rule350/perpair: calibrate_perpair.py, base = rule350/design/lib_348.yaml. Same two caps as before (WC -> mackerel,
  seals -> water column).
- rule349/lib_349P_tick.yaml = lib_349P with the 21 changed a's (only max_intake_rate; the old lib_P equals
  lib_349P's a's exactly, and the new lib_P differs from the old only in a). WC pairs x1.16-1.26 (krill 1.263,
  whiting 1.201, benthivores 1.168, planktivores 1.160, zooplankton 1.056); planktivores -> zoo 1.083, -> krill
  1.025; benthivores -> krill 1.042, -> whiting 1.029; mackerel 1.018-1.026; whiting <= 1.011; bed pairs 1.000.
- The live fg_library.yaml is NOT changed (348 values stay; the per-tick 348 library is rule350/design/lib_348.yaml).

## Effect on the water column, policy-free (wc_deep_ration.py, 60x60, arm C = design prey on the field layout)
  C per class MJ/t/yr (< 100 / 100-150 / 150-250 / >= 250): 20 972 17 455 8 007 3 843 -> 21 816 18 463 8 953 4 342
  C at the field WC spread: 9 565 -> 10 493 MJ/t/yr (2.46 -> 2.71 t; the 16x16 calibration reads 2.80: grid
  residual 0.97); foraging cost all year 10 279. The level now just pays the cost at the field spread; the
  150-250 m class still does not (8 953). Steps 2 (margin) and 3 (gradient) are open.
Checkpoints keep their shapes; the payoffs change (retrain, --init-from).
