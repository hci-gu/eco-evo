# Why every group is full all year, and what a fix needs (2026-11-29)

User: "Varför är alla djurgrupper mättade i modellen året runt? Det är inte rimligt!", then "ta fram
underlaget". Design basis only: library, engine and tests are untouched. Files:
- plateaus.md: literature subagent (per-prey intake plateaus, all groups).
- model/: the main agent's sensitivity test (make_scaled_libraries.py; fill_*_fix114.txt).
- papers/: downloads, untrusted, not for commit.
Earlier work this builds on: resume 278.4, 289-296 (research_notes/"Mättnad hos rovfisk",
"Krillens fläckighet", "Mötesfaktorn per grupp"), 323-324 (mammals).

## 1. The gap

Mean reserve fill, frozen fix114 (60x60, seed 123, fished; 5-day samples), against the library's field
start_fill tables (247):

| group | model, year 3 (Jan..Dec) | field |
|---|---|---|
| planktivores | 0.75-0.99, low Mar-Apr | 0.20 (Apr) -> 0.96 (Aug) |
| benthivores | 0.92-0.99, flat | 0.33 (May-Jul) -> 0.81 (Sep-Nov) |
| whiting | 0.94-0.98, flat | 0.30 -> 0.73 |
| water column | 0.89-0.99 | 0.71 flat (no monthly series) |
| mackerel | 0.60 (May) -> 1.00 | 0.13 (May) -> 1.00 |
| porpoises, seals | 0.97, 0.98 flat | lean in summer / autumn |

Zooplankton (0.55) is on the hunger gate, which pins its fill at the knee by design.

Cause, common to all groups: the potential intake exceeds the need in every month. Fish are at
1.4-4.8x the field Q/B over the year, and 1.1-2.1x in their poorest month (budget_gate section 298).
Mammals have a ceiling at 2.3-3.6x their cost, and their prey sits at 2-190x the density they need. With
the reserve-room appetite (eat until full) the reserve then refills in weeks (the field takes 3-6
months), and the fill is a knife edge in the potential (whiting: fill 0.1 -> 1 between feeding levels
0.275 and 0.388, resume 289).

## 2. Ruled out or too small (earlier work and plateaus.md)

- Sub-km prey patchiness: 1 km krill patchiness is too small (effective occupancy 0.77-0.89; 293).
- Foraging-time limits for adults: weak, not sizable (290). A cap on the eat share would be
  predator_share, removed in 221.
- Costs and sinks: the model's cost plus SDA is at or above field FMR for the fish (290). For mammals
  the missing costs are 2-6 % (324).
- A general per-prey plateau: one class (a) datum only (Rindorf & Gislason 2005: whiting on schooling
  fish, September). The same whiting take 0.35-0.7 of Wmax on a sandeel patch, krill stomachs reach
  0.32-0.75, and seals live on one prey. The field and multispecies fits use the shared-handling form,
  as the model does (plateaus.md).
- Lowering a: 296 put field measured-a factors in the library, and fill stayed ~1. The potential stayed
  above the need.

What the field shares across groups is generic: intake is limited by ACQUIRING food, meaning prey met
in a catchable state (Dempster 2011, the farm-saithe natural experiment). The lean seasons have
group-specific causes (plateaus.md):
- herring: light-limited ingestion and a photoperiod-bound winter appetite;
- mackerel: autumn feeding stops while food is still present;
- gadoids: appetite bound to spawning;
- porpoises: no seasonal limit (item size and encounter);
- seals: moult and haul-out (324).

## 3. Sensitivity test: is "potential = need" enough? (model/)

Every fish pair's handling time was divided by k, which cuts the ceiling and, where pairs saturate, the
potential. k = 1 / (potential / field Q/B): annual ('need_mean') or poorest month ('need_min'). The
fix114 policies were frozen, the mammals unchanged, 3 years, fished.

| | base | need_min | need_mean |
|---|---|---|---|
| benthivores fill, yr 3 | 0.92-0.99 | 0.73-0.78 flat | 0.65-0.71 flat |
| whiting fill | 0.94-0.98 | 0.89-0.94 | 0.83-0.87 flat |
| planktivores fill | 0.75-0.99 | 0.69-0.92 | 0.37-0.60 (min Apr-May, max Nov) |
| water column fill | 0.89-0.99 | 0.85-0.97 | 0.76-0.82 |
| mackerel fill | 0.60-1.00 | 0.43-1.00 | 0.37-0.86 |
| B at yr 3: benthivores / whiting / planktivores / seals | 0.61 / 0.94 / 0.85 / 1.27 | 0.34 / 0.83 / 0.80 / 1.25 | 0.26 / 0.69 / 0.69 / 0.71 |
| gross production, benthivores (/yr) | 0.69 | 0.50 | 0.45 |

Readings:
1. A lower potential lowers the fill LEVEL. It does not create the demersal SEASONAL cycle. The model's
   potential / need is flat over the months for the benthivores (1.81-1.98) and whiting (1.55-2.17), so
   any constant cut gives a flat fill. The field cycle needs a seasonal driver of intake or appetite.
2. Lean fish do not pay the field production. The derived g pays P at s* = 1 (the reserve-room ideal),
   and g (s - u) at a fill of 0.7 gives ~0.7 of P. So every hungrier world declined (benthivores 0.26 at
   year 3). Any mechanism that lets the fish be lean must come with g paid at the field mean fill
   (planktivores 0.63, benthivores 0.62, whiting 0.56, water column 0.71, mackerel 0.67), not at 1.
   Otherwise it fabricates a decline, the mirror of section 114.
3. Mammal fill is untouched by the fish cut. The porpoises stay at 0.97. The seals drop only when their
   prey collapses (need_mean), which is the wrong reason.

## 4. What a fix needs (the user decides)

The parts are separable, but none works alone:

- (A) Reference fill (prerequisite). The growth budget pays P at the group's field annual-mean fill
  s_ref instead of s* = 1, so g = P / ((s_ref - u) 1460). This is a small change: growth_budget already
  has reference_fill, and the start_fill tables give s_ref. On its own, with fish still full, it would
  raise growth ~1.4-1.7x. It must therefore come with (B).
- (B) The level: an acquisition step between the encounter-theory a and the realised intake. AGENTS.md
  names the step the chain takes as 1 (search effort, encounter realisation) as unmeasured, and the
  ration / density anchors sit x5-30 lower. Options:
  - (B1) Per-group realisation factors from field ration / density data. These are independent field
    data, not model output, but they use the field ration as an input, so the field fill cycle and the
    long-run probe become the test.
  - (B2) Wait for a mechanism with its own data. None was found in 289-293 or plateaus.md.
- (C) The seasonality, one driver per group:
  - benthivores / whiting: appetite reduced around spawning (279 has the energy only);
  - planktivores: the light-limited ingestion and winter appetite. The set point (271) and the daylight
    pairs already carry part of it;
  - mackerel: the autumn stop;
  - seals: moult (reduced appetite, more haul-out; 324);
  - porpoises: none known.
  Each needs its own field basis, and none may be a season switch on behaviour (the user's rule).

A recommended order [J]: (A) + (B1) as one consistency package, with the fill level and populations
judged against the field fill tables and the long-run probe. Then (C) group by group, starting with
the gadoids' spawning appetite, where the field cycle is largest (0.33 -> 0.81). The mammals' level
(no K) is a separate question: their potential is 2-190x need, and (B1) would have to reach them too.

Caveats: the knife edge (289) means that (B1)'s factors decide between starvation and a full reserve
within a few hundredths of the feeding level. The field fill tables are judgement for pout and the
mammals, and flat for the water column.

## 5. Night (2026-11-30; model/fish_rate_skip{0,180}.txt, frozen fix114, CPU, 20 d from ~22 Jun and ~19 Dec)

User: why does the poor night vision / low night a not force rest? Quarter 0 = 00-06 h, 3 = 18-24 h
solar time; 'pot x T / cost' = potential intake over the eat cost of the tick.

| group, December | eat T night / day | potential per foraging tick night / day | pot x T / cost night / day |
|---|---|---|---|
| planktivores | 0.89 / 0.90 | 22.6 / 26.4 | 1.52 / 1.80 |
| benthivores | 0.79 / 0.92 | 14.9 / 13.6 | 3.46 / 3.67 |
| whiting | 0.92 / 0.95 | 15.1 / 16.0 | 2.40 / 2.62 |
| water column | 0.49 / 0.42 | 16.5 / 41.5 | 1.15 / 2.45 |
| mackerel | 0.17 / 0.10 | 119 / 271 | 4.3 / 5.6 |

In June the 00-06 tick is half light at 58 N and the night drop is smaller still (planktivores 48 / 58,
water column 40 / 44). Readings:
1. Even the darkest tick's potential covers the eat cost (water column 1.15, planktivores 1.5): eating at
   night never loses energy.
2. Rest has no payoff to offset it: against fish predators every fish floor is 1.0 (no refuge), and the
   energy rest saves (eat - rest cost) is discarded at the full reserve, which the day surplus refills.
   The policy is indifferent and keeps eating; the water column and mackerel even eat MORE of the night.
3. The bed pairs carry no light term (tactile / chemical search), so the benthivores' night equals day.
4. Correction: not every group forages 89-97 % of the time ("Vilans avkastning", fix105). Under fix114
   the water column eats 0.40-0.50 of the time and mackerel 0.07-0.17: one eating tick fills them.
So a low night a would force rest only if the night's potential fell below the eat cost, or if rest had
a payoff (a refuge, or energy that is not thrown away).

## 6. Night share of intake against field diel feeding (2026-11-30)

model/diel_intake.py (frozen fix114, CPU, 20 d from day 173 / 263 / 353 / 78; REALISED intake per tick
after the room and harvest caps; dark = sun < -0.833 deg; night/day = least-squares N / D on the
tick's dark share). Field: diel_feeding.md (literature agent; summer records only, mostly raw fullness).

| group, prey | model night/day: Jun / Sep / Dec / Mar | field |
|---|---|---|
| planktivores, zooplankton | 0.91 / 0.11 / 0.05 / 0.30 | herring, Baltic June: night stomachs fall at the evacuation rate, "not feeding or only to a minor extent" [F, Bernreuther et al. 2013]; sprat feed sunset to darkest hour (nautical twilight) [F] |
| benthivores, bed prey | 1.05 / 1.11 / 1.16 / 1.30 | benthos and buried sandeel eaten at night or dusk/dawn (haddock July [F], cod May [A/S]) |
| whiting, epifauna / fish / krill | 1.15 / 0.78 / 1.17 (Jun); 1.32 / 0.49 / 1.16 (Dec) | bottom prey at night at 4 of 5 North Sea sites, shrimp and fish by day, krill dawn/dusk [F, Rindorf 2003] |
| water column, all | 0.85 / 0.68 / 0.48 / 0.75 | no adult saithe / hake / spurdog diel data |
| mackerel, all | 0.85 / 1.02 / 1.02 / 0.76 | eastern North Sea July: night share <= 0.07-0.21, night rate 0.14-0.53 of day [D on F, Dahl & Kirkegaard 1986] |

Readings:
1. Direction right where the prey sets it: whiting eat bed prey more at night and fish more by day, the
   benthivores' bed prey slightly more at night - as in the field.
2. The visual plankton feeders are wrong in summer: planktivores on zooplankton 0.91 and mackerel 0.85
   in June, where the field says herring and mackerel barely feed at night. The pairs' own night/day
   (planktivores -> zoo 0.03, mackerel -> zoo 0.24, -> krill 0.42) do not show: with fill ~1 each tick's
   meal is the room the last tick's cost opened, so wherever the night potential still exceeds that room
   the realised intake is flat over the day. The diel signal appears only where the night potential falls
   below it (planktivores on zooplankton in Sep-Mar, the water column's krill 0.23-0.46).
3. So this comparison cannot test the night ratios while the fish are satiated: the realised diel pattern
   is the room's, not a(t)'s. Even the uncapped potential of the planktivores drops little in June (00-06 h
   tick 48 against 58 MJ/t per foraging tick, section 5's runs): that tick is half light at 58 N, and the
   6-h tick averages a over it. The flat summer night of the visual feeders is therefore the surplus plus
   the tick's light averaging; it is not shown here that their night a is too high, nor that it is right.
Caveats: field records are summer only (no winter diel series for any group), mostly uncorrected
fullness, herring from the Baltic; 6-h ticks mix light and dark at dawn and dusk.
