# Planktivores below their design level: the juveniles (2026-12-05)

User: "Planktivorerna ligger konsekvent under b0." Nothing in fgconfig/, lib/, the manifest or tests changed.

Files: `scripts/stage_budget.py` -> `runs/fix127_u42_3y.{json,log}`.
- Frozen fix127 at update 42 (`results/fix127_frozen_u42`) in the long-run probe world: 60x60, unfished,
  warm-up re-anchored, the run's seed, CPU.
- Every phase of the tick is wrapped, and the planktivores' J and A are booked to it.
- Run: `python3 stage_budget.py results/fix127_frozen_u42 results/fix127_frozen_u42/probe_config.json
  fgconfig/fg_library.yaml 3 OUT.json`.

## Below b0 by design

- b0 (17 000 t, 4.72 t/km2) is the July HERAS level.
- The design is the adults' migration target 2.111 t/km2 x the presence season, divided by (1 - start_share).
- As a ratio to b0: 1.0 in July, 0.60 in Jan-Feb, 0.77 as the annual mean.

## The real deficit sits in J

| year | A / migration target | J/B (design 0.417) | B / design | production /yr per t B (P 0.66) | fill |
|---|---|---|---|---|---|
| 1 | 0.99 | 0.36 | 0.90 | 0.28 | 0.49 |
| 2 | 0.99 | 0.22 | 0.74 | 0.29 | 0.49 |
| 3 | 0.99 | 0.17 | 0.70 | 0.28 | 0.48 |

- B / design matches the probe's 0.87 / 0.71 / 0.67, so the deficit is entirely the juveniles.
- The adults are held at their target by the exchange (k 36.5 /yr). In year 3 the migration imports +0.52 /yr per
  t A to make up for the adults' own losses.

J budget in year 3 (J 1586 t, design ~5 400 t), per t J per year:

| term | value |
|---|---|
| recruit import | +1.20 |
| emigration | -0.10 |
| growth into J | +0.76 |
| predation | -1.21 |
| graduation | -0.48 |
| M1 + starvation | -0.34 |

Two terms of about the same size drive the fall:

1. **Growth is 0.42 of P.**
   - The group lays down 0.28 /yr against P 0.66.
   - Fill is 0.48 against the reference 0.69, and the ration is 5.1-5.3 against Q/B 6.2.
   - kappa 4.5 sends a share 4.5 J / (4.5 J + A) of the new tonnes to J, so less J also means less growth into J.
     The fall feeds itself.
2. **Predation on J is ~1.6x the booking.**
   - Booked M2 on J at the design J/B is ~0.73 /yr, from each pair's M2 x f_J / (f_J s + f_A (1 - s)).
   - Realised it is 1.07-1.21 /yr.

   | predator | realised M2 on J, year 3 | booked (approx.) |
   |---|---|---|
   | benthivores | 0.40 | 0.19 |
   | water column | 0.37 | 0.30 |
   | whiting | 0.26 | 0.12 |
   | porpoises | 0.10 | 0.07 |
   | mackerel | 0.08 | 0.04 |

Steady state with the year-3 rates [J, rough]: J ~1 400 t (realised 1 586, still falling). With predation at its
booking, ~2 100 t. With growth per t J at the design, ~2 100 t. With both, ~4 200 t, i.e. B / design ~0.9.

## Reading

- The planktivores' shortfall is no level bias of the window: the adults sit on their target.
- It is a juvenile compartment that drains:
  - lean fish (fill 0.48) grow at 0.42 of P;
  - the fish predators take ~1.6x the booked M2 from J.
- One seed. The frozen policies have only ~5 updates on the 357 library.

## The yearly peak "at b0" (2026-12-05, fix127 u134)

User: "Fix127 har tränat ett tag nu. ... Planktivorerna toppar cykliskt vid b0 varje år i fiskat tillstånd.
Genomlys." Frozen fix127 at update 134 (`results/fix127_frozen_u134`, training stopped). Nothing in fgconfig/,
lib/, the manifest or tests changed.

Files (all in `runs/`):
- `inf_u134_{fished,unfished}_4y.npz`: inference.py, GPU, seed 20260530, 4 years.
  - Fished is the manifest's inference maps: bottom and pelagic trawling plus the rotor.
  - Unfished is `mareld2_unfished.yaml`, the same manifest with the two trawling maps in `impact_maps_muted`
    and absolute map paths.
- `inf_u134_fished_3y_s{1..6}.npz`: six more seeds, i.e. six random start days.
- Start day of each run: fitted to the mackerel series (its presence season, ~8 days lag).
  - The fit gives day 207 for seed 20260530.
  - The probe world's built env reads start tick 590 + warm-up 240 = day 208.5, so the fit is right to ~2 days.
- Script `scripts/potential_realised_prey.py`: budget_gate's static potential with the realised zooplankton.
- Script `scripts/room_cap.py` -> `room_cap_u134_2y.{json,log}`.
- Script `scripts/ration_parts.py` -> `ration_parts_u134_2y.{json,log}`.

### The peak at B0: most likely the viewer's start level [J: the user's run is not identified]

- The viewer's B0 is the rollout's own settled start, not the 17 000 t default.
  - The warm-up frames register the start field first.
  - The rollout's first frame, `update_biomass(tick=0)` in inference.py, then resets `_b0` to the total after the
    warm-up.
- With a random start day it is the design level of that day: 0.75-1.10 of 17 000 t across the seeds.
- From year 2 every run settles on the same cycle, whatever the start day:
  - summer peak 12 000-12 300 t, i.e. 0.71-0.72 x 17 000;
  - winter low ~0.39 x 17 000;
  - B / design 0.68-0.69 in year 3.
- Year 1 always peaks at 1.00-1.06 x B0.
- Later peaks read "at B0" only for a start near late Oct-early Nov or late Apr-early May, about one random start
  in ten. Seed 4 starts on day ~307 with B0 = 0.75 x 17 000 and has
  peaks / B0 1.06 / 0.96 / 0.94. A July start gives peaks / B0 0.68-0.74.

| seed | start day | B0 / 17 000 | peaks / B0, years 1-3 | B / design, years 1-3 |
|---|---|---|---|---|
| 20260530 | 207 | 1.04 | 1.00 / 0.74 / 0.69 | 0.90 / 0.72 / 0.69 |
| 1 | 280 | 0.87 | 1.00 / 0.83 / 0.82 | 0.89 / 0.72 / 0.69 |
| 2 | 196 | 0.98 | 1.01 / 0.76 / 0.73 | 0.86 / 0.70 / 0.68 |
| 3 | 228 | 1.10 | 1.00 / 0.72 / 0.65 | 0.94 / 0.73 / 0.69 |
| 4 | 307 | 0.75 | 1.06 / 0.96 / 0.94 | 0.87 / 0.71 / 0.68 |
| 5 | 184 | 0.95 | 1.03 / 0.79 / 0.75 | 0.87 / 0.71 / 0.68 |
| 6 | 173 | 0.92 | 1.05 / 0.81 / 0.78 | 0.87 / 0.71 / 0.68 |

### The level depends neither on fishing nor on training

- **Fishing.** Fished and unfished give the same planktivore level, B / design 0.683 vs 0.681 in year 4. The
  benthivores do respond to fishing: their year-4 mean is 0.66 fished vs 1.07 unfished.
  - Fewer benthivores means less predation on J, but that is a fraction of J's losses.
  - [J, unmeasured] The pelagic F on J (selectivity 0.6) offsets it.
  - B / design also sits on an adult floor of 0.583, so it moves little with J.
- **Training.**
  - Every long-run probe from update 0 to 130 reads 0.74 / 0.68 / 0.66 at year end.
  - The probe ration is 5.05-5.31 t/t/yr at every update, with a krill share of 0.50-0.52.
  - Meanwhile the planktivore weights moved 53 % (relative norm, u42 -> u134), and the training worlds' eat share
    moved between 0.43 and 0.81.
  - The level is set by the library and the world, not by what the policies learn. Waiting for more training does
    not move it.

### Why the fish are lean: the zooplankton hides, which the calibration does not count

Tables: `tables/runs_u134_stdout.txt` (scripts/summarise_runs.py) and `tables/potential_realised_prey_stdout.txt`.
Calendar of the probe world: the record starts on day 208.5. `settle()` moves `params['daylight']['start_tick']`
past the warm-up; the three scripts first added the warm-up again, and the JSONs are corrected.

1. **Not the reserve room.**
   - The cap cuts 2.1-2.3 % of the planktivores' demand energy over the year, up to 10-12 % in March, when s_T is
     0.77.
   - Fill is 0.47-0.48, below s_T (0.76-1.0) all year.
2. **Not the policy.**
   - Foraging time T (eat share plus the movers' 1 - tau) is 0.96 of the tick.
   - The fish stand where the take is better than at equal cells (x1.06).
   - The ration taken, 5.14 / 5.24 t/t/yr, is 0.97 of what they could eat at T = 1 where they stand.
3. **The engine's prey field gives T = 1 at equal cells 4.97 / 5.08 t/t/yr, against the static 6.2.**
   - budget_gate's potential with the run's own monthly zooplankton is still 6.22: the totals are not short.
   - What is short is what the planktivores SEE.
     - The zooplankton's rest is a hide action. Under the pair's visibility floor 0.5 the visible share is
       0.97-1.00 in Jan-Feb, 0.89 in March, 0.72 in April and 0.58-0.66 in May-Oct.
     - The static potential takes the zooplankton as fully visible (`_visible_share` = the pair's access, 1).
     - The hide is inferred from the visible share, not read from the zooplankton's actions.
     - Corroboration: the implied rest share (1 - visible) / 0.5 averages 0.53 over the year. The zooplankton's
       rest share in training is 0.52.
   - With the engine's visible share the static potential is 5.31 (0.86 x Q/B).
   - The hide is ~0.9 of the 1.2 t/t/yr gap. The rest (~0.3) is other prey-field terms of the engine:
     zooplankton patchiness, the krill layout, interference.
4. **The ration gap is the low fill and slow growth.**
   - At ~1.0 t/t/yr x ~4 700 MJ/t x 0.8 x 0.89 the gap is ~3 400 MJ/t/yr assimilated.
   - The missing production is 0.38 t/t/yr x 4 000 MJ/t ~ 1 500 MJ/t/yr; the rest is the fill.

### Reading

The cycle is set by the world, not by what the policies learn.

1. The adults sit on their migration target.
2. The juveniles drain (above).
3. They drain because the fish are lean, ration 0.83 of Q/B, and because predation on J is ~1.6x its booking.
   The predation figure is the u42 measurement; it was not re-run at u134.
4. The fish are lean because the copy P rule (348-350) set their a at T = 1 on a fully visible, uniform
   zooplankton. That leaves no margin, and the engine's zooplankton hides 25-40 % of itself from April to
   October.

The planktivores already forage 96 % of the tick, so training has nothing left to take. The zooplankton's hide
is learned by the zooplankton's policy (its rest share in training ~0.5), under the floor 0.5 of section 162.

Effect size [rough, 358's steady state]:
- with the engine's potential at 6.2 the ration would be ~6.2-6.4, growth near P, J ~2 100 t, B / design ~0.75-0.8;
- with predation on J at its booking as well, ~0.9.

One seed. The probe world is unfished; fished is the same (above).

### The zooplankton seen while the planktivores hunt (user: "Går det inte få siffror på planktivorernas åtkomst av den vertikalvandrade andelen av djurplanktonet?")

`runs/zoo_access_day_u134_1y.{json,log}`. This is zoo_access.py with the visible share weighted by the pair's a
per tick (dark_ratio 0.03), i.e. by day. The calendar is correct.

| month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| visible by day | 0.97 | 1.00 | 0.87 | 0.70 | 0.63 | 0.61 | 0.60 | 0.59 | 0.58 | 0.61 | 0.72 | 0.80 |
| visible, all ticks | 0.98 | 1.00 | 0.89 | 0.72 | 0.63 | 0.61 | 0.59 | 0.58 | 0.60 | 0.66 | 0.74 | 0.81 |

The zooplankton hides as much by day as by night.

Field numbers that exist (`../Sillens vinterföda/zooplankton_refuge.md`, 2026-10-15; herring only, a 100 m
bank, the light at an assumed Kd 0.15):
- The field constrains the PRODUCT, the share accessible by day: summer 0.63-0.90, winter 0.5-0.8. The per-taxon
  split is the note's estimate:
  - small neritic copepods, ~2/3 of the biomass, barely migrate on shelves (Daro 1988, Irigoien et al. 2004);
  - Calanus late stages are 0.3-0.7 accessible.
- It does not constrain the floor alone.
  - ~0.4-0.6 if the migrants sit at 40-60 m.
  - ~0.2 if they sit in the darkest bottom layer.
- Herring themselves stand at 60-80 m by day: Bernreuther et al. 2013; Onsrud et al. 2004 (Oslofjord, in the krill
  layer below ~70 m).
- Not obtained then:
  - any Skagerrak day/night copepod profile;
  - a herring light saturation for biting;
  - Norway pout, sprat and blue whiting.

Reading [WITHDRAWN 2026-12-06, see the next section]:
- This section compared the October share with the model's visible share and read the hide as roughly
  field-like. The two shares have different denominators:
  - the October share is a share of whole-column copepods;
  - the model's zooplankton is A17's WP2 0-25 m stock (183.6).
- The "double count" argument made in chat ("the calibrated a already contains the field's hiding, because it was
  fitted against whole-column density") also rested on a wrong premise.

## The calibration density, not the hide (2026-12-06)

User: "Gör vad du tror är bäst." Field-only checks; nothing in fgconfig/, lib/, the manifest or tests changed.

1. **A17 hauls.**
   - The model's zooplankton target (183.6) is A17's WP2 net, 25 m -> surface.
   - Of the 89 0-25 m hauls with a time in `../Attackrater ur mötesteori/data/vertical/shark/a17_zoo.txt`, 66 are
     between 18 and 05 h, i.e. mostly night. Times are as reported; their zone was not checked.
   - So the target is the night surface stock, with the day migrants risen into it, not a daytime residual.
2. **The calibration density.**
   - Copy P (348-350) gives the zooplankton its manifest start density, flat all year: 35 000 t = 9.76 t/km2, a
     summer value (resume 22374).
   - A17's monthly row (183.6, Jan-Dec 0.21 0.18 1.56 19.3 26.0 11.4 6.9 4.6 3.7 2.9 3.5 0.92) has an annual mean
     of 6.76.
   - At that row today's a gives a potential of 5.44 t/t/yr = 0.88 x Q/B 6.2 (`tables/potential_a17_row_stdout.txt`,
     `potential_realised_prey.py --row`).
3. **The model's zooplankton the planktivores see by day** (total x visible share, u134; the totals are inference
   years 2-4):

   | month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | mean |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | model total | 0.5 | 3.4 | 19.5 | 28.8 | 25.5 | 15.2 | 10.2 | 7.1 | 4.9 | 2.8 | 1.1 | 0.4 | 9.95 |
   | model visible by day | 0.5 | 3.4 | 16.9 | 20.0 | 16.1 | 9.3 | 6.1 | 4.2 | 2.9 | 1.7 | 0.8 | 0.3 | 6.84 |
   | A17 0-25 m | 0.21 | 0.18 | 1.56 | 19.3 | 26.0 | 11.4 | 6.9 | 4.6 | 3.7 | 2.9 | 3.5 | 0.92 | 6.76 |

   - The visible stock has the field's annual mean.
     - The bloom is early, Feb-Mar above the field.
     - Oct-Dec is below.
   - The total is 1.47x the field.

Reading:
- The planktivores are short because copy P credited them a zooplankton of 9.76 t/km2 every month, while the field
  stock they eat their Q/B from averages 6.76 with a strong season.
- In the engine they see about the field's stock, so they cannot reach the ration their a was set for.
- This is a convention on the calibration density, from field values only.
- The floor question (what share of the migrants the members reach by day) is coupled to the model's total being
  1.47x A17: at floor ~1 the planktivores would see 9.95, above the field stock.

Effect [J]:
- copy P at the A17 row raises the potential at field densities by ~0.76 t/t/yr;
- in the engine, visible ~ field, that is ~5.7-5.9 against today's 5.0;
- B / design ~0.72-0.74 (today 0.68).

The zooplankton pairs of mackerel, whiting and the water column would be re-calibrated by the same convention.

## Applied: the zooplankton at A17's annual mean (section 359, 2026-12-06)

User: "Ja, genomför det."

- **Manifest.** In `mareld2.yaml` the zooplankton's start went from 35 000 to 24 350 t (6.764 t/km2). The training
  range went from 17 500-70 000 to 12 175-48 700.
- **Bookings.** The four zooplankton pairs' M2 were multiplied by 35000/24350, which keeps the booked flows:

  | pair | M2 before | M2 after |
  |---|---|---|
  | planktivores | 1.612 | 2.317 |
  | mackerel | 0.090 | 0.12936 |
  | whiting | 0.0039 | 0.0056057 |
  | water column | 0.0017 | 0.0024435 |

- **Copy P re-run** (`rebook/`, log `rebook/perpair.log`, factors `rebook/perpair/factors.json`):
  - planktivores -> zooplankton a x1.428;
  - mackerel -> zooplankton a x1.432;
  - whiting -> zooplankton and water column -> zooplankton are capped at the chain a;
  - the four groups' other pairs x0.995-1.004.
- **Backups:** `rebook/fg_library_before_359.yaml` and `rebook/mareld2_before_359.yaml`.
- **Frozen u134, inference, 4 years** (`runs/inf_u134_359_{fished,unfished}_4y.npz`; unfished = `runs/mareld2_unfished_359.yaml`),
  B / design of the planktivores:

  | | year 1 | year 2 | year 3 | year 4 |
  |---|---|---|---|---|
  | fished, before | 0.90 | 0.72 | 0.685 | 0.683 |
  | fished, after | 0.95 | 0.77 | 0.72 | 0.72 |
  | unfished, after | 0.96 | 0.78 | 0.72 | 0.71 |

- **Year 4, fished** (before -> after):
  - whiting 0.86 -> 0.97;
  - porpoises 0.46 -> 0.66;
  - benthivores 0.66 -> 0.69;
  - seals 1.02 -> 1.20.
- The policies were trained on the old a: retrain.

## Predation on the juveniles (2026-12-06)

User: "Se över predationen på ungfiskarna." Nothing in fgconfig/, lib/, the manifest or tests changed.

Runs and files:
- Frozen u134 on the 359 library, long-run probe world, 3 years, CPU.
- `scripts/stage_budget.py` now also records each predator's total and its Lloyd co-occurrence with J and A.
  Output: `runs/stage_u134_359_3y.{json,log}`.
- `scripts/j_predation.py` -> `tables/j_predation_u134_359.txt`.
- Each predator's overall realised ration is from fix127's long-run probes, evaluations 13-15 (`diets`, 357
  library, same probe world). It is an approximation for the 359 run.

### Three reference levels for M2 on J (/yr per t J)

| reference | M2 on J |
|---|---|
| booked M2 (per tonne of the 17 000 t July start) x f_J / (f_J s + f_A (1 - s)), s 0.417 | 0.730 |
| the source rates (the pre-243.3 M2 on the 12 000 t pool) | 1.034 |
| copy P's T = 1 design (field ration x booked share, at the design densities) | 1.156 |
| realised, years 1 / 2 / 3 | 1.09 / 1.26 / 1.31 |

How the references relate:
- **Booking vs source rate (x12000/17000).** 243.3 multiplied every M2 on the planktivores by 12000/17000 when
  pout's re-estimate raised the pool, keeping the booked flow, i.e. the predators' diets.
- **Copy P vs booking (x1.303 x coverage).**
  - Copy P works in flows. Per tonne of the design mean (13 030 t) that flow is x4.722/3.623 = x1.303 the booking,
    which is 0.92 of the source rates.
  - It then lifts each predator's booked pairs by 1 / coverage, coverage = booked flow / (ration x B): benthivores
    0.963, whiting 0.826, water column 0.915, mackerel 0.374, porpoises 0.682, seals 0.687.
  - Mackerel's coverage gives x3.48 on its pairs and is about a quarter of the booking-to-design gap on J.
- Which anchor is right for the planktivores' predation, the per-capita source rate or the booked flow, is the
  user's choice (243.3 chose the flow).

### Realisation: the neutral level is each predator's own realisation, not 1

Copy P's potential is a T = 1 ceiling. Each predator's overall realised ration / target:

| benthivores | whiting | water column | mackerel | porpoises | seals |
|---|---|---|---|---|---|
| 1.02 | 0.80 | 0.71 | 0.70 | 0.92 | 0.97 |

If each predator took the planktivores in the proportion of its overall realisation (neutral), M2 on J in year 3
would be 0.997 instead of the realised 1.313. The excess of +0.31 per t J, by predator:

| predator | pair realised / design | / its overall realisation | co-occurrence with J (Lloyd) | year-3 excess on J |
|---|---|---|---|---|
| whiting | 1.28-1.49 | 1.6-1.9 | 1.6-1.8 | +0.139 |
| benthivores | 1.20-1.41 | 1.2-1.4 | 1.3 | +0.112 |
| water column | 0.59-0.85 | 0.8-1.2 | 0.6-0.9 | +0.057 |
| porpoises | 1.01-1.14 | 1.1-1.25 | 1.3-1.7 | +0.025 |
| mackerel | J 0.54-0.75, A 0.97-1.14 | J 0.8-1.1 | 0.5-0.6 | -0.012 |
| seals | 0.43-0.82 | 0.4-0.85 | 1.2-1.6 | -0.007 |

- J and A move together for each predator. The excess is placement (where the predators stand relative to the
  planktivores), not the stage windows.
- Whiting and the benthivores stand on the planktivores and carry 0.25 of the 0.31.
- The neutral total (0.997) is close to the source rates (1.034). Measured against the source, the realised
  excess is this placement.

### Effect [J]

The year-3 J budget per t J:
- growth +0.94
- graduation, M1 and starvation -0.75
- import 1 704 t/yr

The steady J is import / (losses - growth). It is an upper estimate: M2 on J rose each year as J fell (1.09 ->
1.31), and the year-3 budget is still net negative.

| M2 on J | steady J | B / design |
|---|---|---|
| realised 1.313 | ~1 520 t | ~0.70 |
| neutral realisation 0.997 | ~2 120 t | ~0.74 |
| source rates 1.034 | ~2 030 t | ~0.73 |
| booking per July tonne 0.730 | ~3 170 t | ~0.82 |
| design (for comparison) | ~5 430 t | 1 |

- The placement excess is worth ~0.04 of B / design.
- The anchor question (flow or rate) is worth up to ~0.08 more.
- At today's growth (fill 0.53 against the design's 0.69), the design J would need M2 on J of about 0.51, below
  even the booking. The planktivores' lean growth is part of the J deficit, whatever the predation.

## The planktivores' fill: flat cycle, summer intake short (2026-12-06)

User: "Undersök planktivorernas magra fyllnad medan fix128 tränar." Nothing in fgconfig/, lib/, the manifest or tests
changed.

Run: frozen u134 on the 359 library, long-run probe world, 2 years, CPU.
- `scripts/fill_budget.py` wraps every phase and reads the group's reserve R and biomass B before and after. The
  energy step is split into intake (assimilated, after the room cap), gametes, costs and growth.
- Output: `runs/fill_u134_359_2y.{json,log}`; `scripts/summarise_fill.py` -> `tables/fill_u134_359.txt`.
- `tables/fill_field_implied.txt` gives the intake the field fat cycle needs.

### The fill is not lean on average; it has no cycle

| month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model, year 2 | 0.54 | 0.50 | 0.50 | 0.54 | 0.57 | 0.60 | 0.61 | 0.60 | 0.57 | 0.56 | 0.57 | 0.57 | 0.56 |
| field (start_fill) | 0.50 | 0.36 | 0.26 | 0.20 | 0.32 | 0.81 | 0.94 | 0.96 | 0.88 | 0.88 | 0.76 | 0.68 | 0.63 |

- Over the year the model is 0.56-0.58 against the field's 0.63.
- In the growth window it is ~0.60 against 0.69.
- The difference is the amplitude: the model is fatter than the field from February to May and much leaner from June
  to December.

### Energy per tonne (MJ/t/yr, years 1 / 2)

| term | MJ/t/yr |
|---|---|
| assimilated intake | 18 524 / 18 855 |
| action costs | 16 474 / 16 403 |
| growth | 1 654 / 1 593 (0.41 / 0.40 t/t/yr, against P 0.66) |
| gametes | 27 |

- The design intake is Q/B 6.2 x 4 699 MJ/t x net assimilation 0.69 (0.8 - SDA 0.11) = 20 102 MJ/t/yr.
- The need is 21 180-21 380: the engine's costs + P x ec 2 640 + gametes + the reserve the new tonnes need at the
  field fill (0.66 x 0.63-0.69 x 4 990).
- **So the design is ~5 % short at T = 1, even with full realisation.** The imports' reserve (stage exchange +566,
  migration -119 MJ/t/yr) covers about half of it.
- The model realises 0.92-0.94 of the design intake.

### Which term limits growth (`scripts/growth_caps.py` -> `tables/growth_caps_u134_359.txt`, year 1)

Growth = min(fill ceiling B g (s - u) ec x window gate, material cap, store above maintenance, the tick's surplus
I - C), per cell.

- **The fill ceiling** sets the growth in the cells that carry 0.79 of the growth paid. Its total is 0.88 of P x ec:
  the window's fill is ~0.60 against the reference 0.69.
- **The surplus** binds where the intake hardly exceeds the cost. There the growth is lost:
  - growth paid / the ceiling's total is 0.90 in May, 0.75 in June, 0.60 in July and 0.46 in August;
  - over the year it is 0.68.
- **The material cap and the store** never bind.

Growth = 0.88 (fill) x 0.68 (surplus) = 0.60 of P. The larger loss is the summer surplus, i.e. intake against cost
in July-August.

### The intake's season is the wrong shape

`start_fill` is the group's row: herring, with a gadoid liver-cycle proxy for Norway pout ("Svältgräns och
startreserv").

The intake the field cycle needs = the engine's costs + P in the growth window + the reserve the field row gains or
loses (and the reserve that fills the new tonnes):

| | Oct-Mar | Apr-Sep | year |
|---|---|---|---|
| field-implied, at the engine's costs | 8 700 | 33 100 | 20 900 (the design's 20 100 within 4 %) |
| model | 14 800 (1.7x) | 22 200 (0.67x) | 18 500 (0.88) |

By month (model / implied): 2.5x in January, 0.64 in May, 0.50 in June, 0.59 in July and August.

The winter side:
- **Winter has already been investigated.** "Krillparen mot vintermagar" (2026-11-12) found that field herring and
  pout meet krill in winter and eat about their maintenance, 0.45-1.0 %BW/d.
- That led to the set point (271). It was designed when the fish were satiated, at the chain a, and it closes their
  room in winter.
- **Under copy P (346-350) the set point hardly acts.** The fish stay at ~0.5, under the room top 0.72-0.85.
  - Only the top decile reaches it, January-May; an earlier run measured a 2-13 % cut.
  - The winter intake is now ~1.0 %BW/d, at the top of the field's range.
  - The fill does not fall towards the field's 0.20 in April, because the model's fish do not stop feeding.

The summer side:
- The field cycle needs 2.1-2.3x the annual mean intake in May-June.
- Copy P's potential at the design densities (`tables/budget_gate_359_stdout.txt`, section 298 block) is
  0.92-1.13x Q/B there. It peaks in July-September at 1.37-1.43x: flat zooplankton, the krill season and the
  planktivores' presence.
- The 1/h ceiling does not bind (ceiling share 0.23). Nor does the room cap after May (s_T = 1).
- The model's zooplankton bloom is in March (17.9 t/km2 against A17's 1.56), before the growth window opens.

Copy P, the user's rule since 346-350, puts the annual field ration at T = 1 with no margin. The seasonal shape
therefore comes only from the prey fields. The field's summer feeding season is behaviour plus the lipostat, which
the model carries only as the set point.

### Effect [J]

Growth at P instead of 0.40 t/t/yr (x1.65 on J, year-3 J budget of 360) gives a steady J of ~3 300 t and
B / design ~0.8, against ~0.70 today. It is an upper estimate. Of the terms found so far, it is the largest.

### Options (none applied)

- **A. Copy P for the planktivores on the season.**
  - The a would make the growth window's T = 1 potential meet the field-implied need, so the annual potential
    exceeds Q/B.
  - The set point (271) as designed then closes the room in winter, as it did on the satiated fish it was built
    for.
  - It departs from the copy P convention (per day, annual mean, every group). The grounds are that the
    planktivores are the one group with an entrained set point.
  - The set point's depth 0.5 (Bull 1996, Berg 2024; room top >= 0.72) stays a field value. The field row's 0.20
    is a check, not a target.
- **B. Margin at T = 1 for every group.** Copy P's target would include the reserve that the new tonnes need,
  which is missing today (~5 % for the planktivores).
  - This is a uniform convention change and moves every group.
  - For the planktivores alone it moves growth by ~+0.05 of P.
- **C. Keep the design.** Growth stays at ~0.6 of P and B / design at ~0.7-0.72.

## Test of option A: copy P on the season (2026-12-06)

User: "Testa". This is a library copy, `seasonA/lib_A.yaml`; fgconfig/ is untouched.

Method:
- `scripts/season_copyp.py` applies one factor k to both planktivore pairs, so the booked diet split is kept.
- k is set so that the T = 1 potential over the growth window (budget_gate's per-tick 298 block, design densities)
  carries the window's field-implied need, 38 247 MJ/t/yr.
- Result: k = 2.35. Zooplankton a 0.000621605 -> 0.00146165; krill a 0.000947396 -> 0.00222771 (chain a not
  reached).

Static check (`seasonA/budget_gate_A_stdout.txt`):
- Potential 10.56 t/t/yr = 1.70x Q/B; by month 1.07-2.45x.
- Diet gate unchanged (krill 0.41, zooplankton 0.59); saturation 0.28-0.34.
- Nothing else moves.
- Potential / field-implied need by month: May 0.71, Jun 0.77, Jul 1.20, Aug 1.42; Oct-Mar 2.9-5.4.

Frozen u134, unfished probe world, 3 years, CPU (`seasonA/fill_u134_A_3y`, `seasonA/stage_u134_A_3y`,
`seasonA/fill_A_table.txt`):

| | 359 | A, years 1 / 2 / 3 |
|---|---|---|
| fill, mean | 0.56-0.58 | 0.85 / 0.84 / 0.83 |
| fill, Jan-Apr / Jun-Oct | 0.48-0.54 / 0.56-0.65 | 0.72-0.82 (on the set point) / 0.88-0.96 |
| intake MJ/t/yr | 18 500-18 900 | 23 600-24 000 (field-implied 20 900) |
| growth t/t/yr | 0.40-0.41 | 0.85 / 0.81 / 0.83 (P 0.66) |
| B / design | 0.96 / 0.78 / 0.72 | 1.14 / 1.01 / 0.90 |
| J (t) | 4 912 / 2 669 / 1 928 | 7 162 / 5 538 / 4 161 |
| M2 on J | 1.09 / 1.26 / 1.31 | 1.03 / 1.28 / 1.46 |
| benthivores (t), year 3 | 6 082 | 7 629 (start 5 500) |
| whiting (t), year 3 | 1 804 | 2 818 (start 1 605) |

Readings [D, frozen policies trained on the old a]:
1. **The summer works.**
   - The fill reaches the field's June-October level (0.88-0.96 against 0.81-0.96).
   - The surplus no longer cuts growth.
2. **Growth overshoots: 1.25-1.3x P.**
   - The fish enter spring at the set point's room top (0.72-0.76 in March-April, field 0.20-0.26).
   - The window fill (~0.88) is above the reference 0.69 that g pays P at.
   - The winter fill sits on s_T and does not fall: the room cap holds the fish there, with intake about equal to
     cost.
   - With depth 0.5 x herring share 0.554 the set point cannot go below 0.72.
3. **The predators take the extra production.**
   - Benthivores grow +30 % and whiting +49 % over years 1-3 (in 359: +8 % and +4 %).
   - Benthivores and whiting eat more of J (0.31 -> 0.52 and 0.26 -> 0.46 per t J).
   - J falls each year and B / design reaches 0.90 in year 3, still falling. Where it settles is not seen in 3 years.

So option A moves the planktivores' energy, but the gain passes up the web, and the winter side is not field-like.

## Test of option B: copy P's target at the engine's own need (2026-12-06)

User: "Ja, testa B". Library copy `optionB/lib_B.yaml`; fgconfig/ is untouched.

### Closure check (`scripts/closure_check.py` -> `optionB/closure_stdout.txt`)

For each fish group at T = 1, unfished, the engine's need per tonne per year is:
- feeding cost: RM x the year-mean temperature factor x feeding_cost x 1460;
- P x the tonne price at the reference fill;
- the new tonnes' reserve, P x s_ref x ME;
- gametes.

It is compared with the field ration's assimilated energy (field Q/B x the booked diet's net gain per tonne eaten).

| group | need / field | Q/B under B = max(field, need / gain) |
|---|---|---|
| planktivores | 1.045 | 6.20 -> 6.48 (sources 5.8-6.6) |
| water column | 1.066 | 2.83 -> 3.02 (2.6-3.6) |
| benthivores | 1.015 | 4.96 -> 5.04 |
| whiting | 0.83 | unchanged |
| mackerel | 0.46 | unchanged |

### Copy P

`scripts/calibrate_B.py` runs calibrate_perpair.py with FIELD_QB patched -> `optionB/perpair/`. The other groups
converged within 0.5 % and were not copied. a changes:
- planktivores x1.07;
- water column x1.13-1.16 (its mackerel and zooplankton pairs stay capped at the chain a);
- benthivores x1.035.

budget_gate (`optionB/budget_gate_B_stdout.txt`): diets unchanged by construction; prey-side M2 within ~1 %.

### Frozen u134, unfished probe world, 3 years, CPU

Outputs: `optionB/fill_u134_B_3y`, `optionB/stage_u134_B_3y`, `optionB/fill_B_table.txt`.

| | 359 | B, years 1 / 2 / 3 |
|---|---|---|
| intake MJ/t/yr | 18 524 / 18 855 | 19 091 / 19 386 / 19 327 (+3 %) |
| growth t/t/yr | 0.413 / 0.398 | 0.458 / 0.438 / 0.436 (0.66-0.69 of P; 359 0.60-0.63) |
| fill, mean (monthly range) | 0.58 / 0.56 (0.47-0.70) | 0.62 / 0.60 / 0.56 (0.48-0.73) |
| B / design | 0.96 / 0.78 / 0.72 | 0.97 / 0.80 / 0.74 |
| J (t) | 4 912 / 2 669 / 1 928 | 5 062 / 2 875 / 2 080 |
| M2 on J | 1.09 / 1.26 / 1.31 | 1.10 / 1.27 / 1.34 |
| benthivores, year 3 (t) | 6 082 | 6 358 (+4.5 %) |
| whiting, year 3 (t) | 1 804 | 1 860 (+3 %) |
| water column, year 3 (t) | 2 112 | 2 137 (+1 %) |

The +7 % on a gives +3 % intake, because the planktivores realise about half of the extra potential. The gain is
smaller than estimated before the test (+0.1 of P and +0.03 of B / design [J]): +0.06 of P and +0.02 of B /
design. The fill keeps its flat shape. The predators gain a few per cent, the benthivores the most (their own a
and more J to eat).

### Applied (section 363, user: "Gör B")

- `lib/diagnostics/field_diet.FIELD_QB`: planktivores 6.4809, water column 3.0179, benthivores 5.0351.
- The 12 a of `optionB/lib_B.yaml` in fgconfig/fg_library.yaml, with "Section 363" comments.
- The test factors from `optionB/perpair/factors.json`.
- Booked M2 untouched.
- fix128 must be restarted with --init-from.

## Why the level cannot hold, policy-free, and a juvenile window test (2026-12-22)

User: "Rätta planktivorernas nivå. Sök orsaken varför de konsekvent ligger under startbiomassan." Nothing in
fgconfig/, lib/, the manifest or tests changed (the fix is the user's decision; fix132's last checkpoint is u1927, 2026-12-21 13:19, so no training
was running during these runs). Files: `scripts/j_closure.py` -> `closure/j_closure.txt`; `scripts/stage_budget_inf.py` (the 358 books
in the inference world of 406 / 407, with two test levers) -> `closure/{base,W,R}_{fished,unfished}_10y.{json,log}`;
`scripts/closure_evaluate.py` -> `closure/evaluate_10y.txt`; `closure/CRITERION.md` (written before the runs).

### Two parts of "below the start"

- By design: the start (17 000 t) is the July level. The design level by month is 10 300-17 800 t, annual mean
  13 043 t = 0.77 of the start. On the inference start day (306) the start is 1.53x that day's design.
- Real: every run settles at ~0.71 of the design, and all of the deficit is juveniles (J/B 0.19 against 0.417;
  the adults sit on their migration target, 0.99).

### The juveniles' supply against what is taken from them (`j_closure.py`, seconds, no policy)

Paper budget of J with the adults on their target: recruit import 1 897 t/yr (0.35 per t design J) and growth
into J at P (1.24), against graduation 0.48, M1 0.21, emigration 0.10 and F 0.05. It can pay a predation of
**0.76 /yr per t J**. Against that, per tonne of design J:

| predation on J | /yr | paper steady state, B / design (growth at P) |
|---|---|---|
| what the budget pays | 0.76 | 1.00 |
| the booked diets' flow (the library's 0.730 is a rate per tonne of the 17 000 t July start) | 0.95 | 0.91 |
| the SMS source rate (before 243.3's x12000/17000) | 1.03 | 0.89 |
| built into the attack rates at the design densities (copy P) | 1.25 | 0.84 |
| realised today, fished / unfished | 1.11 / 1.22 | |

- The supply is short even of the field diets; the coverage lift (copy P gives the uncovered part of each
  ration to the booked prey) adds x1.3 on top.
- Attack rates per predator (booked rate in brackets): water column 0.524 (0.304), benthivores 0.266 (0.194),
  whiting 0.195 (0.124), mackerel 0.129 (0.037, x3.5), porpoises 0.127 (0.066), seals 0.010 (0.005); 9 695 t/yr.
- With growth at 0.64-0.7 P the paper level is 0.75; with the realised year-10 rates (predation on J 1.11, growth
  0.64 P, starvation 0.2 /yr) it is J 1 802 t, B / design 0.72, J/B 0.19, consistent with the engine's 1 799 t,
  0.71, 0.19 (the three rates are that run's own). No policy can hold the design.
- Why the supply is short: 250's closure (`../Öppen population/summary.md` section 2) found that the recruits
  cover 12-37 % of the planktivores' net losses and that the rest "arrives as older fish through the seasonal
  presence". The engine's window (`open_pool.migrate`) acts on the ADULTS only. The juveniles, 0.42 of the design
  biomass, get the recruit import alone.

### Fresh budget, frozen fix132 u1653, inference world, 10 years (CPU, seed 12)

Today's library, year 10: B / design 0.71 fished and unfished, J/B 0.19, fill 0.57, growth 0.64 P, starvation
0.20-0.22 /yr per t B, predation on J 1.11 fished / 1.22 unfished. The predators eat 4 900-5 250 t/yr of
planktivores, half of the 9 695 t/yr their attack rates were calibrated for.

### Two supply-side levers (criterion in `closure/CRITERION.md`)

- **W, juvenile window**: J relaxes to its design level A_target x s / (1 - s) at the adults' rate 36.5 /yr
  (emulated in the script after each tick's stage exchange; the recruit import kept).
- **R, recruit import x2.4** (the paper closure at P).

| run | B / design years 3-10 | J/B | criterion |
|---|---|---|---|
| today, fished / unfished | 0.71-0.72 / 0.71-0.73 | 0.19-0.21 | not met |
| W, fished / unfished | 0.98 / 0.98 | 0.41 | met, by construction |
| R, fished / unfished | 0.84-0.85 / 0.82-0.85 | 0.31-0.32 | not met |

- **W pins the level; it was not a test it could fail.** A pull of 36.5 /yr against a net juvenile loss of ~1.2
  /yr holds J at ~0.97 of its target whatever the predators do.
- The level is a function of the rate (paper model, realised growth and starvation):

  | window rate k, /yr | 0 | 1 | 2 | 5 | 10 | 36.5 |
  |---|---|---|---|---|---|---|
  | B / design | 0.71 | 0.83 | 0.88 | 0.93 | 0.96 | 0.99 |

- 36.5 /yr is the adults' rate, borrowed. A juvenile rate at the box scale has no field source yet: the 1.5-2.5
  years in `../Beståndsreglering/migration.md` is residence in the whole nursery, not in the box.
- R fails as the paper model says it must: the closure assumed growth at P and no starvation.

What W does to the others (year 10 / start; one seed; frozen policies that never met J at design):

| group | today fished | W fished | today unfished | W unfished |
|---|---|---|---|---|
| whiting | 0.93 | 1.53 (flat from year 4) | 0.95 | 1.18 (peak 1.64 in year 4) |
| benthivores | 0.76 | 0.84 | 1.31 | 1.89 |
| seals | 0.31 | 2.40 (+10 %/yr, still rising) | 1.82 | 2.57 |
| epifauna | 1.14 | 1.02 | 0.86 | 0.58 |
| zooplankton | - | -2 % | - | -2 % |

- With J at design the predators take 9 400 t/yr (fished), the flow their attack rates were calibrated for;
  predation on J is 1.26 fished, 1.53 unfished.
- The window supplies 5 700-6 200 t/yr fished and up to 7 400 unfished: 3-4x the recruits (the adults' migration
  already supplies 3 400-4 100).
- **W pays for three things at once**: predation above the field diets, growth at 0.63 P and starvation at 0.25
  /yr (fill 0.55). The lean fish are a defect W hides, not one it mends.
- **W contradicts 407.8.** Under W the fished seals (2.40) grow at r_max like the unfished (2.57), so the "held
  to half by fishing" of the adults-x1.5 runs is not seen within 10 years: fished benthivores 0.84-0.94 against
  0.73-0.77 there, whiting 1.5x - the J-rich planktivores feed the seals' prey.
- Unfished, the benthivores grow to 1.9x on the undepletable J and eat the epifauna down to 0.58.

### Reading

- Cause: the juveniles are closed at the box scale and supplied by recruits only. That supply pays 0.76 /yr of
  predation where the field diets need 0.95-1.03 and the attack rates take 1.25; lean growth and starvation come
  on top. The level is set by the library, not by training.
- Two sides, the user's call (360.1's anchor question): the SUPPLY (a juvenile window at a sourced rate; tested
  only as W at the borrowed 36.5) and the predators' TAKE (the coverage lift on the planktivore pairs, mackerel
  x3.5; untested).
- Nothing applied, nothing built. Either side is a library or engine change and a retrain.

## The juveniles' exchange with the outside, built (2026-12-22, resume 409)

User: "Så, vad göra?" -> the recommendation below -> "Ja, bygg det." Built in both engines, off unless the key
is set; `mareld2.yaml` and `fg_library.yaml` are unchanged. Files here: `closure/BUILD_CHECK.md` (expected
result, written before the runs), `scripts/window_build.py`, `scripts/window_build_table.py`,
`closure/build_{on,off}_10y.npz`, `closure/build_check_10y.txt`.

### The recommendation

- Supply side: let the juveniles exchange with the water around the box as the adults do, then retrain.
- No new parameter. The adults' 36.5 /yr is how fast herring schools cross the 60 km box (directed 1.4 d,
  feeding-mode dispersal 4-18 d; `../Den pelagiska poolens reglering/migration_scale.md` 3.5), nothing
  adult-specific, and 250 planned the window for the whole group. By the k table above the level is >= 0.93 of
  design for any k >= 5 /yr, so the rate is not the deciding question.
- The take side (attack rates down to the booked diets) reaches 0.91 at best and is a convention change for
  every group: not pursued.
- Price: the planktivores become a boundary condition; the predators get their designed food, so the seals
  (no K), whiting and the unfished benthivores are the next open items; the lean growth and starvation remain.

### The rule

Key `juvenile_stage.outside_exchange: true` on the group's project entry (a site value; needs
`outside_density`). Per tick, after the adults' migration and the stage exchange, on the group's J total:

    net = (T_J - J_tot)(1 - exp(-k)),   T_J = T_A(t) s(t) / (1 - s(t))

T_A is the adults' target of the tick (season and outside scale included), s the `start_share` of the tick, k
the group's `outside_exchange_rate`.

- Export: pro rata with each cell's J; the reserve leaves pro rata with the biomass.
- Import: joins the residents, pro rata with the biomass of the cells holding at least one unit, at each cell's
  own fill. It brings no energy the residents lack. (The adults' form, the west / north edges at `outside_fill`,
  would make a juvenile-rich strip the emulation never had and would import fat.) Only when no cell holds a
  unit do the arrivals take the group's entry cells at `outside_fill`.
- Booked as the exchange, of which the new books `gain_juvenile_exchange` / `loss_juvenile_exchange`, and taken
  out of the reward with the rest of the exchange. The recruit import and emigration stay beside it.
- `train_gpu.py --outside-share`: a drawn outside scale now scales such a group's start on both stages.

Code: `lib/environments/ecosystem_env/stages.py` (`outside_exchange`), `lib/gpu/ecosystem.py`
(`_stage_outside_exchange`), `lib/gpu/trainer.py`, `lib/config/site_parameters.py`, the digest, the FG editor
(a checkbox in the Juvenile Stage rows). Tests: `tests/test_juvenile_outside_exchange.py` (34); full suite
2445 passed, 12 skipped. With the key off one `train_gpu.py` update gives policies bit-identical to the code before. With the
key on: two updates with `--init-from results/fix132`, a headless CPU `inference.py` (its digest's planktivore
budget closes, the juvenile rows present) and the long-run probe's own code path all run. The viewer itself
was not opened.

### Check against the emulation W (tensor engine, frozen fix132 u1653, 10 years, seeds 12 and 13)

A confirmation run: same place in the tick, same target, rate, export and import form as W; the engine differs.

| world | B / design, years 3-10 | J/B | net J import against W, years 3-10 |
|---|---|---|---|
| fished, seed 12 | 0.978-0.980 | 0.413 | -0.4 % to +0.2 % |
| unfished, seed 12 | 0.976-0.982 | 0.411-0.412 | -0.2 % to 0.0 % |
| fished, seed 13 | 0.977-0.980 | 0.413 | (no W twin; 5 760-6 330 t/yr) |
| unfished, seed 13 | 0.975-0.982 | 0.411-0.412 | (no W twin; 5 810-7 560 t/yr) |

Every world as expected. With the key off the same script gives B / design 0.705-0.732 in years 3-10 (CPU:
0.71-0.73), fished seals 0.32 / 0.30 at year 10 and unfished 1.85 / 1.72: the tensor engine reproduces the
baseline too. The match is by construction: it confirms that the build is the rule W emulated, and seed 13
adds nothing about the level.

Year 1 differs from W (net import 4 043 against 2 675 t fished, 3 747 against 2 306 unfished) because W's
warm-up ran without the window. J at the first scored tick is 1 450 / 1 500 t higher after a warm-up without
the leg (the key-off run: 5 835 against 4 385 t; the start total is the July level, above November's design),
and W's year-1 import is 1 368 / 1 441 t lower.

Year 10 over the first scored day (W, seed 12, in brackets):

| group | fished 12 | fished 13 | unfished 12 | unfished 13 |
|---|---|---|---|---|
| whiting | 1.51 (1.53) | 1.50 | 1.15 (1.18) | 1.07 |
| benthivores | 0.83 (0.84) | 0.86 | 1.89 (1.89) | 2.00 |
| seals | 2.46 (2.40) | 2.38 | 2.70 (2.57) | 2.31 |
| epifauna | 1.02 (1.02) | 1.01 | 0.57 (0.58) | 0.56 |

- The seals grow 9.4-10.4 %/yr in years 6-10 in all four worlds, fished and unfished.
- In years 3-10 the predators eat 9 000-9 500 t/yr of planktivores fished and 9 700-11 900 unfished
  (calibrated 9 695; 4 900-5 600 with the key off).
- The leanness is not cured and slightly worse (years 3-10, key on / off): growth 0.61-0.66 / 0.62-0.69 of P,
  fill 0.52-0.56 / 0.55-0.59, starvation 0.17-0.26 / 0.15-0.22 /yr per tonne (2 200-3 400 against 1 400-2 100
  t/yr).
- Frozen policies that never met juveniles at design; the retrained long-run probe is the judge.

### State (2026-12-22)

- Committed with 407-408 (e2a095f).
- The key is set in `mareld2.yaml` (user, after the commit; resume 409.7): `outside_exchange: true` under the
  planktivores' `juvenile_stage`. Checkpoints keep their shapes and still load, but inference, the probes and the
  viewer now run them in the world of the table above. Retrain (`--init-from` works).
- `scripts/window_build.py` forces the key on or off in a manifest copy, so `--key off` still gives the closed
  juveniles.
