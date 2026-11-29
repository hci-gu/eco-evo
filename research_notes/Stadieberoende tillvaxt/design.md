# Stage-dependent growth for the staged fish groups: design and effect check (2026-11-29)

Design and a sandboxed effect check only. Nothing in lib/, fgconfig/, tests or the manifest was
changed. The question came from research_notes/"Bottenfiskens budgetslutning" section 3.5 and resume
315.6:
- the engine pays each staged group's somatic production P per tonne flat, whatever its J/B;
- `growth_ratio` kappa only splits the new tonnes between J and A;
- so a group that ages or rejuvenates keeps the same growth per tonne.

The source data (SMS stage rates g_J / g_A) do not behave that way.

Files:
- `scripts/stagep.py`: the sandbox patch (tensor engine only).
- `scripts/books2.py`: the book rig of "Bottenfiskens budgetslutning" with `--stage-p` and an
  all-group table.
- `tables/sp_{nf,f}_{base,stage}.txt`: benthivore books, unfished and fished.
- `tables/spw_f_{base,stage}.txt`: whiting books, fished.

The runs use frozen fix113 u450, 60x60, currents on, seed 123, warm-up 60 d, 10 years.

## 1. The form

The growth ceiling of a material- or income-law DM (`movement.income_growth`, GPU `income_growth`)
is today, per cell:

    ceiling = B g (s - u) p

With stage-dependent growth it becomes

    ceiling = g_A (kappa J + A) (s - u) p,   g_A = g / (1 + (kappa - 1) j_ref)

i.e. g -> g phi with

    phi = (1 + (kappa - 1) J/B) / (1 + (kappa - 1) j_ref)

- **kappa:** the existing `growth_ratio`, SMS g_J / g_A (benthivores 4.1, whiting 4.5,
  planktivores 5.3).
- **j_ref:** the J/B at which the library's P was read, the annual mean of `start_share` (benthivores
  0.153, whiting 0.165, planktivores 0.417; closure_249 used the same).
- **No new library key.** The derived g and the growth budget are unchanged: phi is 1 at j_ref.
- **Split of the new tonnes:** the J share kappa J / (kappa J + A) (`stages.growth_share`) is already
  the share this ceiling implies. The two are consistent by construction.
- **Benthivore check:** g_A = 0.74 / (1 + 3.1 x 0.153) = 0.50, g_J = 2.06, the SMS stage rates.

Engines: one factor on the ceiling where J is already at hand. On the GPU it goes in `movement`
before `income_growth`; on the CPU `income_growth` gains the juvenile argument
(`_dm_juvenile(env)` is computed just above its call). Tests: phi = 1 at j_ref, the stage rates
reproduced, CPU == GPU, unstaged DMs untouched.

## 2. Effect check (sandbox; ceiling-bound, since the fill is 0.97-0.98 in every run)

Benthivores, end of year / start, with growth per mean B and J/B:

| | year 1 | year 5 | year 10 | growth yr 1 -> 10 | J/B yr 1 -> 10 |
|---|---|---|---|---|---|
| unfished, today (flat P) | 1.12 | 1.89 | **3.47** | 0.70 -> 0.69 | 0.13 -> 0.04 |
| unfished, stage P | 1.07 | 1.23 | **1.10** (peak 1.23 at yr 5) | 0.66 -> 0.56 | 0.13 -> 0.06 |
| fished, today | 0.89 | 0.56 | **0.30** | 0.70 -> 0.70 | 0.14 -> 0.19 |
| fished, stage P | 0.87 | 0.53 | **0.27** | 0.68 -> 0.75 | 0.14 -> 0.20 |

Other groups at year 10 (today -> stage P):

| | unfished | fished |
|---|---|---|
| whiting | 0.11 -> **1.89** | 1.13 -> **2.47** |
| epifauna | 0.19 -> 0.74 | 0.98 -> 0.98 |
| Nephrops | 0.32 -> 0.85 | 0.83 -> 0.84 |
| planktivores | 0.60 -> 0.61 | 0.70 -> 0.63 |
| seals | 2.31 -> 1.76 | 1.43 -> 1.30 |
| porpoises | 3.36 -> 3.80 | 3.11 -> 3.13 |
| water column | 0.93 (pinned by the exchange) | |

What happens:

- **Unfished benthivores get the brake.** As the growing group ages (J/B 0.13 -> 0.06), its growth
  per tonne falls from 0.66 to 0.56. Net flips sign at year 6 and the group settles near 1.1-1.2
  instead of 3.5. The benthic prey are kept (epifauna 0.74, Nephrops 0.85) and whiting is not
  overgrazed.
- **Fished benthivores are not helped** (0.27 vs 0.30). The J/B rises only 0.14 -> 0.20, so growth
  rises 0.68 -> 0.75. Meanwhile the per-capita M2 rises 0.13 -> 0.43 as the prey falls (depensatory:
  the predators keep their tonnes). Year 1 is slightly worse, because the model's J/B 0.14 sits below
  j_ref 0.153. The fished gap of the booked budget (-0.14, "Bottenfiskens budgetslutning") is
  untouched: stage P is a brake on the dynamics, not a closure.
- **Whiting runs away.** Whiting's model J/B was already above the field in the flat-P base (0.17
  rising to 0.23 against j_ref 0.165). With stage P it climbs to 0.34 and growth follows,
  0.55 -> 0.72 per tonne. That is a positive loop: more J -> more growth -> new tonnes mostly to J
  (kappa 4.5). Whiting reaches 2.5x in 10 fished years (+8-13 %/yr from year 4).

## 3. Why whiting runs away: half a stage structure

- Stage growth is only half of what holds a stage-structured population at its field J/B. The other
  half is that juveniles DIE faster than adults:
  - SMS cod / haddock Z_J 1.36-1.77 against Z_A 0.68-0.97 (`Bottenfiskens budgetslutning`
    `tables/sms_budget_stdout.txt`);
  - whiting J growth 1.73 and mortality 1.90 (de Roos et al. 2008 inputs, resume 230).
- In the model J and A share one M1. Juvenile predation is the only stage-specific loss, and
  `stage_access` puts J at higher risk, but whiting's predators realise about a quarter of their
  booked M2.
- The model's J therefore accumulates above the field J/B. With flat P that accumulation was
  harmless for the total. With stage P it inflates growth.
- The benthivores' J/B happens to fall, unfished, because their juvenile emigration (1.1 /yr)
  drains J faster than the import refills it as B grows. So they show the brake and not the runaway.
  The sign of phi - 1 depends on where each group's realised J/B drifts, which is set by its
  stage-specific losses.

## 4. Verdict and options

**Do not build stage-dependent growth alone.** It is source-faithful (the SMS stage rates) and gives
the benthivores the unfished brake. But with one M1 for both stages it lets any group whose realised
J/B drifts above the field grow without limit: whiting today, others wherever J piles up.

Consistent options (the user's decision):

1. **Stage growth together with stage mortality.** M1_J and M1_A from the same source (SMS M1 is 0.2
   at both stages; the juvenile excess is SMS M2 from predators the model lacks or leaves unchecked:
   cod cannibalism, birds, grey seals, other fish). This is the high-turnover description of
   "Bottenfiskens budgetslutning" section 6 option (a), and it changes each staged group's budget
   (more J loss, so the import and P balance need re-reading). Large: library, both engines, budget,
   retrain.
2. **Stage growth with phi capped at the field J/B band.** A mechanism standing in for the missing
   juvenile mortality. Not recommended: it is the kind of stand-in that 223.37 and 243.4 removed.
3. **Leave growth flat.** **RETRACTED 2026-11-29 (research_notes/"Utebliven predation på bottenfisk"):** the
   unrealised M2 is mostly over-booking; the encounter can add only ~+0.02 /yr over the realised value.
   Originally: Address the unfished benthivore growth through the predation that is booked
   but not realised (whiting -> benthivores 0.16x, porpoises -> benthivores ~0 of booked M2). That
   would supply the regulating loss the booking already contains, per encounter and placement, not by
   a new term. The fished budget gap stays a separate library question.

Effect sizes for the choice:
- stage growth alone: unfished benthivores 3.47 -> 1.10, fished 0.30 -> 0.27, whiting fished
  1.13 -> 2.47;
- the unrealised M2 on the benthivores is +0.12 /yr against the booking, but only ~0.02 of it is
  realisable by the library's encounter (retraction above).

## 5. The stage package: stage growth + stage M1 + import on one scale (2026-11-29)

User: trawl-free areas are part of the scenarios, so the unfished dynamics are blocking. The package is the
source-consistent stage structure. Sandbox only (`scripts/stagem1.py` with `stagep.py`, via
`scripts/books2.py --stage-p --stage-m1`); nothing built.

### 5.1 Stage M1 from SMS (`scripts/juvenile_m1.py` -> `tables/juvenile_m1_stdout.txt`)

M1_stage = SMS M0 + the partial M2 (SMS 2023, 2013-22, stock level) of predators WITHOUT a pair in the model:
- birds (seabirds are muted in `mareld2.yaml`);
- predation from inside the prey's own group (cod and gurnard on haddock and cod juveniles; whiting cannibalism),
  unchecked by section 160.

Predators with pairs (saithe, hake, whiting, porpoises, mackerel, the benthivores on whiting) are excluded. No
double counting with the pairs, with two exceptions found:
- **Grey seal.** SMS has grey seal; the model has harbour seals, whose pair already takes juveniles fully
  (stage_access [1, 0.50]). In the box, pinniped predation is the harbour-seal pair, so SMS grey-seal M2 in M1
  double-counts it. It is removed in the main variant. The library's current flat M1 also counts grey seal as
  non-model (benthivores 0.09 incl. squid, halibut, megrim; whiting 0.05).
- **Birds** belong in M1 only while seabirds are muted.

| group | stage | M0 | outside M2 (incl. grey seal) | grey seal part | M1 with / without grey seal | library flat M1 |
|---|---|---|---|---|---|---|
| benthivores | J | 0.200 | 0.566 | 0.123 | 0.766 / **0.643** | 0.29 |
| benthivores | A | 0.249 | 0.141 | 0.087 | 0.390 / **0.303** | 0.29 |
| whiting | J | 0.200 | 0.446 | 0.020 | 0.646 / **0.626** | 0.25 |
| whiting | A | 0.200 | 0.049 | 0.022 | 0.249 / **0.227** | 0.25 |
| planktivores | J / A | 0.14 | 0.055 / 0.014 | - | 0.195 / 0.154 | 0.273 (left out: stage growth had no effect there) |

The stock-level rates carry the box-scale question: bird and grey-seal densities in the box are not the North
Sea's.

Why both differences are needed: J's extra growth (+1.56 /yr, 2.06 vs 0.50) is about twice its extra mortality
(M1 +0.34-0.38, total SMS Z +0.7-0.8). The group's net rate still rises with J/B, so the age-structure brake
remains. The mortality difference keeps J from piling up above the field J/B, which was whiting's runaway.

### 5.2 Effect (frozen fix113 u450, 60x60, seed 123, 10 years)

Benthivores at year 10 (start 1), with whiting:

| variant | unfished benthivores | fished benthivores | fished net at year 10 | whiting unfished / fished |
|---|---|---|---|---|
| today (flat P) | 3.47 | 0.30 | -0.13, constant | 0.11 / 1.13 |
| stage P alone | 1.10 | 0.27 | -0.14 | 1.89 / 2.47 |
| C: + stage M1 incl. grey seal | 0.38 | 0.16 | -0.06 | 1.17 / 1.06 |
| D: C + import x1.47 (scale-free central, 315.4) | 0.55 | 0.25 | -0.06 | 1.03 / 0.98 |
| **E: D without grey seal (main)** | **1.13** (peak 1.19 at yr 6; net +0.056 -> -0.023) | **0.35** | **-0.065** (yr 1 -0.145) | **0.88 / 0.99** |

E in detail:

- **Unfished.**
  - The benthivores rise to 1.19 by year 6 and level off. J/B is 0.13 -> 0.08 and growth 0.66 -> 0.58.
  - Epifauna 0.78, Nephrops 0.86, infauna 1.02.
  - Whiting 1.07 at year 3, 0.88 at year 10.
  - The slow late decline of both follows the mammals, which have no K and grow without bound: porpoises 3.8x,
    seals 1.9x.
- **Fished.**
  - The decline brakes: J/B rises 0.15 -> 0.22, growth 0.69 -> 0.79, net -0.145 -> -0.065.
  - It approaches a lower level, but is not stationary at today's start.
  - Year 1 against the consistent paper budget: P 0.74 + I 0.176 - M1 0.354 - M2 0.13 - E 0.31 - F 0.148 =
    **-0.03**. The engine's extra comes from realisation:
    - fishing 0.215 against 0.148 (the deep placement on the trawl grounds, the water column's shallow
      placement, research_notes/"Bottenfiskens vinstkarta"): -0.07;
    - growth at 0.93 P: -0.05.

### 5.3 Reading

- The package gives what the trawl-free scenarios need: unfished benthivores with a level (~1.1-1.2x today), prey
  kept, and whiting without a runaway.
- It does so from source data on both sides: SMS stage growth and SMS stage mortality, with predators sorted by
  whether the model has them.
- Open:
  1. the box scale of the stock-level outside M2 (birds, grey seal);
  2. the fished deficit is realisation (placement, -0.07), not the package;
  3. the mammals' unbounded growth now shows in the late years.

Build scope (user decision):
- library keys for a stage M1 (e.g. `juvenile_stage.natural_mortality: [M1_J, M1_A]`) and the stage growth (no
  new key, section 1);
- both engines, the growth budget unchanged;
- tests and retraining;
- import 0.183 -> 0.269 t/km2/yr.
