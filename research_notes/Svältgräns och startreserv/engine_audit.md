# Engine audit: the maintenance level u and the start reserve (2026-11-07)

Library and manifest as of the uncommitted section 246 build (fgconfig/fg_library.yaml, mareld2.yaml).
No model output is used to set anything here; the probe numbers in section 4 are checks only.

## 1. Where u acts (both engines)

| role | CPU | GPU | reserve_room fish | gate groups (zooplankton, porpoises, seals, seabirds) |
|---|---|---|---|---|
| hunger knee h = min(1, (1 - s)/(1 - u)) | `FunctionalGroup.get_hunger` | `ecosystem.py:847` | inert (h = 1, `ecosystem.py:853`) | live: lowering u cuts appetite at every s < 1 |
| growth zero / starvation onset, dB = B rate (s - u) | `population_change.py:335` | `ecosystem.py:1440` | starvation only (reserve branch off for the material law) | both |
| reserve floor for growth, R - u ME B | `population_change.py:142` | `ecosystem.py:1458` | - | mass-balanced growth |
| material ceiling B g (s - u) p and floor | `movement.py:400-424` | `ecosystem.py:1130-1142` | live | - |
| derived g = gross / ((s* - u) 1460) (x 12/n) | `growth_budget.py` | (loader) | s* = 1, so g x (1 - u_old)/(1 - u_new) and g (1 - u) at s = 1 is invariant | s* itself moves with u (section 2) |
| training start fill U[u - 0.3, u + 0.3] clipped to [0, 1] | `FunctionalGroup.initialize_state` (mode train) | `spawn.py:231` | live | live |

The observation is s itself, not s - u: changing u changes payoffs, not checkpoint shapes.

## 2. Derived growth against u (growth_budget, mareld2 active groups)

reserve_room fish (s* = 1): g scales with 1/(1 - u); production at a full reserve unchanged.

| group | g at u 0.5 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| planktivorous_fish (u 0.2 today) | 0.00266 | 0.00166 | 0.00148 | 0.00140 |
| benthivorous_fish | 0.00159 | 0.000996 | 0.000886 | 0.000839 |
| predatory_fish | 0.00130 | 0.000810 | 0.000720 | 0.000682 |
| whiting | 0.00203 | 0.00127 | 0.00113 | 0.00107 |
| mackerel | 0.000537 | 0.000336 | 0.000299 | 0.000283 |

Gate groups: the ideal reserve s* (where the gate stops the intake) falls with u, so the reserve the
groups settle on falls too; g is re-derived so that g (s* - u) is the same production.

| group | u 0.5: s* / gate / g | u 0.2 | u 0.1 | u 0.05 |
|---|---|---|---|---|
| zooplankton | 0.839 / 0.339 / 0.117 | 0.744 / 0.544 / 0.0725 | 0.713 / 0.613 / 0.0644 | 0.698 / 0.648 / 0.0610 |
| porpoises | 0.776 / 0.276 / 0.000496 | 0.642 / 0.442 / 0.000310 | 0.598 / 0.498 / 0.000275 | 0.575 / 0.525 / 0.000261 |
| seals | 0.794 / 0.294 / 0.000489 | 0.671 / 0.471 / 0.000305 | 0.630 / 0.530 / 0.000271 | 0.610 / 0.560 / 0.000257 |

This is the 187.4 coupling: on the gate a lower u is also a lower set point of the reserve.
Section 240 kept zooplankton on the gate because a frozen-policy probe collapsed the plankton chain
when its g moved; any zooplankton u change needs the same check.

## 3. starve_rate and the u it was built for

Starvation removes B starve_rate (u - s) per tick below u; the tonnes vanish (booked
`loss_starvation`), they pay no cost. At s = 0 the reserve is clipped and any unpaid cost vanishes,
so the drain at s = 0, starve_rate u ec, is the only energy the body gives up there.

Two conventions coexist:
- Section 46 (T_total): T2 = 1 / (starve_rate u) ticks with u 0.5, tuned to literature fasting
  times. Zooplankton 0.2, porpoises 0.5, seals 0.03 (section 147), seabirds 0.2, benthivores 0.010
  (181 d at ME 1800); planktivores 0.025 dates from ME 2400 / u 0.5 and was never re-derived after
  140.6 (u 0.2) or 243.3 (ME 4990).
- Section 209: at s = 0 the lean tissue burnt pays the routine, starve_rate = routine / ec / u with
  u = 0.15 (the review's u, kept off the engine because of the hunger knee): predatory_fish 0.0079
  and whiting 0.0099 (routine 1.5 SMR), mackerel 0.0067 (routine 1.02 RM, 228.2).

Drain at an empty reserve against the resting cost RM, with today's u:

| group | u | starve_rate | ec | RM | drain at s = 0 / RM | u at which drain = RM |
|---|---|---|---|---|---|---|
| zooplankton | 0.5 | 0.2 | 4500 | 22.5 | 20.0 | 0.025 |
| planktivorous_fish | 0.2 | 0.025 | 4000 | 8.0 | 2.5 | 0.080 |
| benthivorous_fish | 0.5 | 0.010 | 3600 | 3.33 | 5.4 | 0.092 |
| predatory_fish | 0.5 | 0.0079 | 4180 | 3.29 | 5.0 | 0.100 (0.15 at 1.5 RM) |
| whiting | 0.5 | 0.0099 | 3900 | 3.87 | 5.0 | 0.100 (0.15 at 1.5 RM) |
| mackerel | 0.5 | 0.0067 | 4670 | 4.59 | 3.4 | 0.147 |
| porpoises | 0.5 | 0.5 | 8500 | 60 | 35 | 0.014 |
| seals | 0.5 | 0.03 | 10000 | 50 | 3.0 | 0.167 |
| seabirds (muted) | 0.5 | 0.2 | 7000 | 135 | 5.2 | 0.096 |

Every fish group loses 2.5-5.4 times its resting cost at an empty reserve. That is by design
(section 46): below u the loss is catabolism AND starvation deaths, and it accelerates as the
reserve empties (proportional to u - s); starve_rate was calibrated to fasting times to death, not
to an energy balance. The routine is a floor (the vanished tonnes must at least carry the cost the
empty reserve no longer pays), not the rate; the 209 construction (routine pays at s = 0) is the
deviation, built for u 0.15 and applied at 0.5. With any new u, starve_rate must be re-calibrated
to the fasting time (section 6), roughly x u_old / u_new.

## 6. Fasting time to death under a new u (model/fasting_time.py)

Resting fast from s0 0.7: s falls by RM / ME per tick (the starvation loss takes the reserve pro
rata, so it does not move s), B loses starve_rate (u - s) per tick below u.

| group | today: days to 50 / 95 % | field u, today's starve_rate | starve_rate keeping today's 95 % time | target (field / section 46) |
|---|---|---|---|---|
| planktivorous_fish (u 0.079) | 128 / 243 | 191 / 482 | 0.0675: 136 / 243 | 30-90; low-fat herring ~half alive at day 78 |
| benthivorous_fish (0.078) | 96 / 210 | 312 / 1049 | 0.0791: 117 / 210 | 181; cod 84+ without deaths, plaice 180-200 |
| whiting (0.070) | 93 / 209 | 336 / 1166 | 0.0866: 114 / 209 | 201 (AmP DEB) |
| predatory_fish (0.070) | 112 / 258 | 414 / 1455 | 0.0681: 137 / 258 | 132 saithe (AmP DEB) |
| mackerel (0.057) | 216 / 394 | 709 / 1825 | 0.0942: 288 / 394 | - |

At the re-calibrated rates the drain at an empty reserve is 2.7 RM (planktivores) and 5.5-6.7 RM (the others), as today. The 209 routine
values (0.017-0.038) would roughly double today's times to death.

## 4. The start reserve today

- Training (train.py worlds, mode train; train_gpu.py `spawn.reserves`): s(0) ~ U[u - 0.3, u + 0.3]
  per cell, clipped. Section 43 (centring on u for E[s(0) - u] = 0, no drift bias in ARS at t = 0;
  wide observation support). The interval is symmetric only for u in [0.3, 0.7]: the planktivores
  start in [0, 0.5] (mean 0.25). With the material law (every fish group) the reserve-funded growth
  branch is off, so the break-even argument has no mechanism behind it for the fish; only the
  observation-support argument is left. For the gate groups q = s - u still drives growth.
- Inference, the long-run probe and train.py's probe worlds (mode inference; GPU inference imports
  the CPU state): s(0) = 0.7 for every group, whatever `inference_start_day_of_year` says.
- The training start day is random (`start_day_of_year: random`); neither `initialize_state` nor
  `spawn.reserves` knows it. A seasonal start fill (the field fill on the start day; mackerel's
  `outside_fill` is already such a table) would be a mechanism change.
- `--warmup-days` (section 200) is the existing mitigation: the reward starts after D days with the
  unperturbed policies (default 0).
- The comment at `config_loader.py:991` ("Uniform(0, ME_X)") is stale.

## 5. Mackerel check (random policies, GPU year, library copy, mortality off, seed 3)

| u / starve_rate | starvation t/yr | exchange t/yr | total after a year |
|---|---|---|---|
| 0.5 / 0.0067 (today) | 1248 (spring arrivals) | 6070 | 6331 |
| 0.15 / 0.0067 | 0 | 6074 | 6479 |
| 0.057 / 0.0176 (derived value 0.0177, model/derive_u.py) | 0 | 6075 | 6479 |

Script: scratchpad ustarve/year_u.py (not kept in the repo).
