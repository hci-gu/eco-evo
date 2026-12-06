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
