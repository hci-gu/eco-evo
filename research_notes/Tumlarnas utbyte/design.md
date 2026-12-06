# Harbour porpoises as an open window: design (2026-12-06)

User: "Vad gora at tumlarna?" -> option A (an open window on the North Sea population), first step literature and
design. Nothing in lib/, fgconfig/, the manifest or tests changed.

## Why

Frozen fix129 u200, 10 years, unfished (results/fix129_frozen_u200_10y): porpoises 1.10 / 1.31 / 1.49 / 1.69 / 2.15
(years 1 / 3 / 5 / 7 / 10), +8 %/yr throughout, ration per tonne flat (21.4-23.3 t/t/yr): g pays r_max 0.1 at the
ideal fill (section 353) and food never binds. The field level is flat (SCANS 1994-2022). The box (3600 km2) holds
~0.55 % of a ~340 000-animal population whose animals leave a 60 km square in days (evidence.md). The fish window
groups already carry this convention (section 250: no r_max, the level set by exchange with the outside).

Effect size: the porpoises' own level (x2 in 10 years). Their M2 on the planktivores rises 0.13 -> 0.39 /yr
(5.9x booked) but the planktivores' biomass does not move (adults held by migration; J and the import pay).
Benthivores and whiting: porpoise M2 at or below booking.

## The exchange rate k (evidence.md, scripts/exchange_rate.py)

A box-only deficit decays fast and then with a ~1/t tail (returns). The engine relaxes the box TOTAL,
net = (T - B)(1 - exp(-k dt)), so the relevant k is the steady deficit under a sustained in-box difference
(the model's driver is sustained: a growth surplus every year):

| horizon of the in-box difference | k (/yr) |
|---|---|
| pulses (days-weeks), e-fold k_c | 78-93 |
| 90 d | 44-47 |
| 1 yr | 35-37 |
| 2 yr | 32-34 |
| near-100 % resident animals (Wadden Sea bound) | 3-17 |

Proposed: **k = 40 /yr** (range 30-90), outside_exchange_rate = 40/1460 = 0.0274 per tick.
At k = 40 the steady excess of a group growing at g_net is B/T = k/(k - g_net): +0.2 % at the model's 0.08 /yr.
The level is then the field density; r_max moves it by < 1 %.

## Library and manifest values

| key | value | source |
|---|---|---|
| outside_density | 0.023355 t/km2 (84.08 t in the box) | SCANS-IV NS-L 0.519 /km2 x 45 kg (264.11, the manifest start) |
| outside_exchange_rate | 0.0274 (40 /yr) | above |
| outside_season | 0.97 0.97 0.97 0.97 0.98 1.00 1.03 1.05 1.05 1.03 1.00 0.98 | Waggitt et al. 2020 Skagerrak 57.5-59 N, 8-11 E, fitted / mean ("Tumlarnas vinter" tables/waggitt_box_stdout.txt) |
| outside_fill | 0.7 flat | the start_fill (judgement, 323); arrivals matter little (net exchange) |
| warmup.reanchor | porpoises removed | the loader refuses an id with an outside exchange |
| growth_rate | unchanged (r_max 0.1 at s* = 1) | see question 3 |

Consequences in the engines (no new code for these): the porpoises' edge moves are masked (266.16; today they
re-enter on the opposite edge with --migration on); the exchange is booked (loss_exchange / gain_exchange) and
taken out of the reward ledger (energy_ledger), so the policy still learns from its own intake and losses.

## Open design questions (the user's choice)

1. **Where the arrivals enter.** The porpoise unit is 50 kg and the extinction sweep clears cells below
   0.1 x 50 = 5 kg (extinction_threshold_factor 0.1) at the end of a tick, except cells that received an import in that tick (304). At k = 40
   a 10 % deficit imports 84 x 0.1 x 0.0274 = 0.23 t per tick: ~1 kg per edge cell (236 cells), 0.06 kg per cell
   uniformly. Those films are swept at the first tick without an import (whenever the group is above target).
   - (a) Edge entry (mackerel convention): leaks through the sweep as above.
   - (b) Pro rata onto the cells that hold porpoises (the mirror of the export, which is already pro rata;
     fallback to the edges when no cell holds a unit). No film, no sweep loss, the layout stays the policy's.
     Defence: the model's porpoises move at most 4 km/d (1 cell per tick); real ones leave the box in ~4 d, so
     the arrivals' entry point is below the model's resolution of the exchange. New entry mode, both engines.
   - (c) Whole animals drawn onto edge cells (a unit-draw import). New mechanism; keeps an edge origin.
   Recommended: (b).
2. **k**: 40 /yr (sustained differences) or 80-90 /yr (pulses). Recommended 40: the model's driver is sustained.
3. **g**: keep r_max 0.1 at s* = 1 (moves the level < 1 % at k = 40), or replace it with a field gross
   production as the fish windows (needs a porpoise P/B from births + juvenile growth: not yet sourced).
   Recommended: keep in the first step, note the inconsistency; the level is set by k and T either way.
4. **Seals** stay closed (haul-out colonies; their growth turned in year 8 of the probe).

## Validation plan

1. pytest + a one-generation train.py run.
2. Frozen fix129 u200 on the new library, 3 then 10 years on CPU (the policies were trained with edge
   re-entry: a check of the mechanics, not of the behaviour).
3. Retrain with --init-from (payoffs and edge masks change; checkpoint shapes unchanged).

## Applied (section 364, user: "Ja, gor (b) med k = 40", 2026-12-06)

- `open_pool.RESIDENT_KEY` = `outside_entry_residents` (DM only, needs an entry as the fallback): the import's
  per-cell share is `open_pool.resident_weights` (the adults of the cells >= one unit `min_split_biomass`, any
  biomass without a unit; the entry cells when none holds one). CPU `open_pool.migrate`, GPU `_migrate`
  (`open_dm_resident`, `open_dm_unit`); the sweep exemption (304) sees the same arrival cells.
- Library porpoises: outside_density 0.023355, outside_exchange_rate 0.027397 (40 /yr), outside_season
  (Waggitt Skagerrak), outside_fill 0.7, outside_entry_residents true, outside_entry the four edges (fallback).
  r_max, growth_rate and every pair a unchanged. Backup: fg_library_before_364.yaml, mareld2_before_364.yaml.
- mareld2.yaml: porpoises out of `warmup.reanchor`.
- FG editor: "Arrivals join the residents" field. Tests: tests/test_open_dm.py (keys, weights, fallback, CPU
  step, GPU parity, the library), test_edge_closure.py (porpoise edge closed), test_fgconfig_open_pool.py.
- Copy P not re-run: the porpoises' design density is now outside_density x season (+-5 % by month against
  the flat start), a change of the budget_gate design months only.

## Result: frozen fix129 u200, 10 yr, unfished, one seed (results/fix129_frozen_u200_10y_364)

| | before 364 (yr 1 / 5 / 10) | 364 (yr 1 / 5 / 10) |
|---|---|---|
| porpoises | 1.10 / 1.49 / 2.15 | 1.00 / 1.00 / 1.00 (84.1-84.3 t) |
| planktivore M2 (/yr) | 0.65 / 0.69 / 0.79 | 0.65 / 0.62 / 0.62 |
| planktivores B / design | 0.96 / 0.71 / 0.71 | 0.97 / 0.72 / 0.72 |
| benthivores | 1.10 / 1.24 / 1.24 | 1.10 / 1.30 / 1.29 |
| whiting | 1.16 / 0.89 / 0.88 | 1.17 / 0.90 / 0.85 |
| seals | 1.11 / 1.60 / 1.43 | 1.10 / 1.68 / 2.12 |

The seals take the room the porpoises leave (their M2 on whiting 4.4x, on benthivores 2.7x booked at yr 10):
the one group still growing without a regulator. The policies were trained before 364.

## 364.1: r_max 0 (user: "Satt r_max till 0", 2026-12-06)

Question 3 settled on the open-pool convention (section 245): r_max 0.10 -> 0, g pays M1 only (growth_rate
0.000141589 -> 7.07992e-05). Backup: fg_library_before_364_1.yaml.
