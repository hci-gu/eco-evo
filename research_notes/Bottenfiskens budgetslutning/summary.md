# Closing the benthivores' fished budget: a source review of the five terms (2026-11-29)

Investigation only. Nothing in lib/, fgconfig/, tests or the manifest was changed. The question came
from resume 314.8-314.9: in the engine's books (frozen fix113 u450, 60x60, 10 years) the benthivores
fall at a constant -11 %/yr fished and grow at +13 %/yr unfished. The library's own booked budget
closes only without fishing: P + I/B 0.86 against M1 + booked M2 + emigration 0.85, and 0.14 /yr short
with F. This note reviews where each term comes from, whether the terms share a basis, and what each
can move.

Grades: **D** computed from data, **F** stated in a source, **A** analogy, **J** judgement.

Files:
- `scripts/sms_budget.py` -> `tables/sms_budget_stdout.txt`. SMS 2023 key run, 2013-22: cod and
  haddock stage rates (M1, M2, F, Z, P), recruits, the stock budget against the stock trend.
- `scripts/stage_closure.py` -> `tables/stage_closure_stdout.txt`. A two-stage steady state on field
  rates. It does not carry the conclusions (section 3.2).
- `scripts/engine_books.py` -> `tables/engine_books_{fished,unfished}.txt`. The engine's books, resume
  314.8.
- Inputs not copied: `../Fiskgrupper i rutan/benthivores/data/sms2023/summary.out`,
  `../Beståndsreglering/tables/{share_summary,mig_density_ratio_by_age}.csv`,
  `../Fiskgrupper i rutan/tables/long_series_by_year.csv`.

## 1. The field facit

- The box's GOV benthivore index has no lasting trend [D].
  - 2001-25: +0.018 /yr. 2001-20: -0.012 /yr.
  - Annual values range 77-428 kg/h. Haddock varies about 40x (a 2023-25 pulse); cod varies 13-164 kg/h.
- Under the period's fishing, a budget on field terms must therefore close to within the noise. A
  -11 %/yr decline over 10 years (to x0.30) lies far outside the observed span.
- The method's resolution: SMS's own stock budget P - Z + R/B against its Q1 biomass trend misses by
  0.02 for cod (-0.081 vs -0.066) and 0.08 for haddock (+0.069 vs +0.152) [D]. Anything here is
  resolved to about +-0.1 /yr, against a gap of 0.14.

## 2. The five terms

| term | library | source and basis | grade | issue |
|---|---|---|---|---|
| P, somatic production | 0.74 /yr | SMS 2013-22 weight at age, cod and haddock, read at the box J/B 0.15 (stage rates 2.06 J / 0.50 A). Flatfish, rays and hagfish (0.30 of the group) take the same value. | D (cod, haddock); A (flatfish) | Depends steeply on J/B (section 3.2). The engine pays it flat at every J/B (section 3.5). |
| M1 | 0.29 /yr | M0 0.20 (SMS convention) + 0.09 predation by groups not in the model (squid, halibut, megrim, grey seal). SMS M1 at the box J/B: haddock 0.20, cod 0.29. | F/J | Not a lever. The total library natural mortality, M1 + M2 0.54, sits below SMS's 0.64 (SMS M2 also holds cod cannibalism, unchecked in the model by section 160). |
| M2, booked | 0.25 /yr | Model predators' pairs (SMS partial M2 scaled to the box, sections 223.9-251). SMS M2 at the box J/B: haddock 0.34, cod 0.48. | F/J | Lower than SMS, not higher. Realised in the engine 0.11-0.13 (resume 314.8). |
| F | 0.17 on adults, 0.148 on B | Local: the effort maps x a table calibrated to local catch / survey biomass. SMS stock F at the box J/B: haddock 0.24, cod 0.32. | D (local) | The box is fished less than the stock. |
| E, net emigration | e_J 1.1, e_A 0.17 (0.31 on B at J/B 0.15) | WP2 survey cohorts: the box's loss rate BEYOND the stock's Z (`E_rel = -[dln D_box - dln D_stock]/dt`). Haddock e_J 1.2 (0.8-1.7), e_A 0.1; cod e_J 0, e_A 0.3; flatfish 0. | D, upper bound by construction (WP2 section 5) | Defined against stock Z, while the library pairs it with local M and F. |
| I, recruit import | 0.183 t/km2/yr = 0.12 B/yr | SMS recruit tonnes (haddock age 0 Q3, cod age 1 Q1) x the box's survey share of recruits, divided by the library box tonnage (GOV swept area at wing spread, q 1, x1.18 top of span). Haddock and cod only. | D | Two absolute scales (section 3.3). No flatfish recruits (section 3.4). |

## 3. Findings

### 3.1 The bases are mixed, and one convention widens the gap

The terms come from four bases:
- P and I: SMS;
- E: the survey, relative to stock Z;
- M2: the model's predator bookings;
- F: local effort.

E's own definition makes the box's total loss Z_stock + E_rel. At the box J/B 0.15 the SMS stage
rates give Z_stock 0.78 (haddock) and 1.09 (cod), about 0.92 for the pair. The total loss is then
about 1.23, against the library's 1.00 (0.69 + 0.31) [D]. So the consistent convention RAISES the
losses: on stock Z + E at J/B 0.15 the box needs I/B ~0.5, against 0.17-0.31 available.

**Correction to resume 314.9(1) and to the chat on 2026-11-28/29:**
- Field values on one basis do not "nearly close".
- A lower emigration is not, by itself, a sourced way to close the gap.

### 3.2 The box's age structure is the largest unknown, and it depends on the basis

**Corrected 2026-11-29 (section 6):** the library's J/B 0.15 is NOT "GOV biomass at q 1". It is
size-defined and q-corrected (`../Årsungarnas andel/parameters_B.md` section 0):
- J = fish below their species' mean length at age 1 in Q3 (haddock 27.0 cm, cod 27.1, plaice 16.0,
  witch 14.8);
- Walker et al. 2017 catchability at length for cod and haddock;
- member-weighted, flatfish raw;
- 2001-25 box Q1 0.15, Q3 0.16 (the "Q1 0.14 / Q3 0.19" quoted here first was whiting's).

On the SMS basis the box's J/B is 0.4-0.7 (section 6).
- P moves about 1.5 per unit of J/B (stage rates 2.06 / 0.50), and Z moves about as much.
- Stage mismatch: P's stage rates are SMS ages 0-1 / 2+, while the library's J is the shorter,
  size-defined stage.
- The two-stage closure in `stage_closure.py` let J/B float and used the library graduation. It
  carries no conclusion; section 6 replaces it.

### 3.3 The import mixes two absolute scales

The library divides SMS recruit tonnes x the survey share by the GOV q 1 box tonnage. A scale-free
form uses survey shares only:

    I / B = k (R/B)_SMS,   k = box share of recruits / box share of biomass

| member | library I/B | scale-free I/B (k range) |
|---|---|---|
| haddock | 256 / 2126 = 0.12 | k 2.4 (1.5-3.7) x R/B 0.129 = 0.31 (0.20-0.48) |
| cod | 402 / 1730 = 0.23 | k 2.1 (1.6-2.7) x R/B 0.083 = 0.17 (0.13-0.22) |

- Haddock's library box tonnage is 2.2-3.2x the Q3 survey share x the SMS stock (4.5-7x with the Q1
  share). **This corrects the "3.6x / 590 t" in the chat (Q1 and Q3 averaged).**
- Cod's SMS and SAG stock sizes agree (110 vs ~129 kt). Haddock's do not: SMS North Sea 197 kt
  against SAG Northern Shelf TSB ~480 kt (box tonnage / 0.44 %).
- Whether haddock's mismatch is GOV catchability, the stock area (SAG includes 6a), or the period is
  not resolved here.
- Group effect (haddock 0.386, cod 0.314 of B): I/B 0.12 -> 0.12-0.26, central 0.18. On the gap that
  is **0 to +0.14 /yr, central +0.06** [D, the range from the survey shares].

### 3.4 Flatfish have no recruitment

- Flatfish, rays and hagfish are 0.30 of the group's biomass.
- The import counts haddock and cod recruits only.
- With a recruit import the engine allocates none of the group's own new tonnes to recruitment
  (rho 0, section 250).
- The flatfish carry no emigration (WP2 e ~0), yet they take the group's P and losses. They are a
  closed sub-population with no source of young fish.
- Long rough dab and witch are concentrated in the box (1.7 %, 6-9 % of their stocks) and spawn in it
  (section 279).
- **A real structural gap. No data behind any size: ungraded.** What is needed: each member's R/B,
  from SAG where an assessment exists (plaice, witch) and from Z - P otherwise.

### 3.5 The engine pays P flat: no age-structure compensation

- `growth_ratio` kappa only splits the new tonnes between J and A (`stages.growth_share`). The
  group's total growth per tonne is g at every J/B [D, code].
- The books show growth 0.69-0.70 every year while J/B moves:
  - unfished 0.126 -> 0.042 (the group ages as it grows);
  - fished 0.14 -> 0.19 (adults fished harder: J selectivity 0.15).
- On the source's own stage rates (2.06 / 0.50) P would be 0.57 at year 10 unfished and 0.80 fished.
- The field restoring force from age structure is therefore missing in both directions:
  - an ageing, growing group would slow (-0.12 /yr by year 10);
  - a fished, younger group would slow its decline (+0.10 /yr by year 10).
- Year 1 is unchanged (J/B ~0.13-0.14, P ~0.72). This qualifies resume 314.9(3): part of the "no
  density dependence" is this flat P.

### 3.6 Emigration

- Group e_J 1.1 is WP2's haddock-dominated central value. Haddock's own range is 0.8-1.7, and it is an
  upper bound by construction.
- At J/B 0.15 that range moves the group by about +-0.06 /yr.
- The e_J that would close haddock in the stage model (0.49) lies below the measured range. "Low E
  closes" needs e_J and e_A both at their lower bounds.
- **Not a value to adopt because it closes.**

## 4. What can move what

| item | effect on the fished gap (0.14 /yr) | grade | blocks? |
|---|---|---|---|
| box age-structure basis (J/B 0.15 GOV vs 0.5 SMS for haddock) | larger than the gap, sign open | D (both numbers) | yes: no closure verdict at +-0.1 without it |
| import on one scale (3.3) | 0 to +0.14, central +0.06 | D | no |
| flatfish recruitment (3.4) | unknown | none | structural |
| stage-dependent P in the engine (3.5) | 0 in year 1; +-0.1 /yr restoring by year 10 | D (code, books) | no, but it shapes every long run |
| emigration within WP2's range (3.6) | +-0.06 | D, upper bound | no |
| M1, M2 booking, F | each lower than SMS; raising any widens the gap | F/D | no |

## 5. Decisions for the user

1. **Age-structure basis.** Settle the box's J/B on one basis with P and Z: GOV with
   length-dependent q, or the SMS reconstruction with all ages (the ratio table stops at age 5). This
   is the item that decides whether the field terms close. Data and code are on disk; no new download.
2. **Import on one scale** (scale-free k (R/B)_SMS per member, or B and I both on SMS). This is a
   library change: I 0.183 -> about 0.27 t/km2/yr at the central k. Do it together with 1, since 1 can
   change the stage rates P is read at.
3. **Flatfish recruitment.** A literature/data task (SAG R/B for plaice and witch, residence of long
   rough dab), or an explicit decision to leave the flatfish without young (they then decline in any
   world).
4. **Stage-dependent P in the engine** (g_J, g_A from SMS instead of one g). This is a mechanism
   change with tests and both engines, and it changes the payoffs, so retrain. It gives the long runs
   the age-structure compensation that the source data contain.
5. Not recommended: lowering emigration, M1 or the M2 booking to make the budget close.

## 6. The box on one basis (2026-11-29; user: "ja" to decision 1)

`scripts/box_closure.py` -> `tables/box_closure_stdout.txt` (`box_age_basis.py` was a first pass
whose quarter-snapshot weights failed the null test; superseded).

Method. The box biomass at age and quarter is b = r B:
- r: the pooled GOV density ratio unit / stock at age (catchability at age cancels);
- B: SMS stock biomass at age;
- GOV Age_6 is a 6+ plus group (ages 7-15 are always empty), so r_6 is spread over SMS ages 6-10.

Every rate is weighted by the all-quarter composition. E per stage is WP2's central value (haddock
1.2 / 0.1, cod 0 / 0.3). The import is the recruit-stage standing biomass x r, the convention of
`sms_budget.py`.

**Null test (unit = stock, r 1, E 0; must reproduce the SMS stock budget):**
- 2013-22: cod -0.088 against `sms_budget.py` -0.081; haddock +0.093 against +0.069. Pass.
- 2001-22: net minus the stock's Q1 trend is -0.10 for both species, which is the method's resolution.

| member, years | unit | J/B | P | Z (M1 / M2 / F) | E | I/B | net | net - null bias |
|---|---|---|---|---|---|---|---|---|
| cod 2001-22 | BOX | 0.31 | 1.27 | 1.42 (0.23 / 0.84 / 0.34) | 0.21 | 0.10 | -0.26 | -0.15 |
| cod 2001-22 | SKA50 | 0.49 | 1.53 | 1.48 (0.22 / 0.98 / 0.27) | 0.15 | 0.12 | +0.02 | +0.12 |
| cod 2013-22 | BOX | 0.20 | 1.08 | 1.27 (0.27 / 0.72 / 0.28) | 0.24 | 0.07 | -0.36 | -0.34 |
| cod 2013-22 | SKA50 | 0.39 | 1.39 | 1.39 (0.25 / 0.92 / 0.22) | 0.18 | 0.09 | -0.10 | -0.08 |
| haddock 2001-22 | BOX | 0.70 | 1.58 | 1.34 (0.20 / 1.02 / 0.12) | 0.87 | 0.47 | -0.17 | -0.07 |
| haddock 2001-22 | SKA50 | 0.70 | 1.60 | 1.36 (0.20 / 1.04 / 0.12) | 0.87 | 0.50 | -0.13 | -0.03 |
| haddock 2013-22 | BOX | 0.62 | 1.34 | 1.11 (0.20 / 0.81 / 0.11) | 0.78 | 0.35 | -0.20 | -0.14 |
| haddock 2013-22 | SKA50 | 0.64 | 1.63 | 1.28 (0.20 / 0.98 / 0.10) | 0.81 | 0.51 | +0.05 | +0.11 |

(The null bias is the stock's net minus its trend for the same years.)

Reading [D, the stop rule of the method]:

- **The Skagerrak at >= 50 m closes on one basis within the resolution** (-0.08 to +0.12). The field
  terms are consistent once they share a basis.
- **The box itself is not decidable from these data.**
  - BOX (4-5 hauls per survey) gives -0.07 to -0.34 against a flat observed index.
  - The BOX - SKA50 spread (0.15-0.28) exceeds the 0.14 gap.
- **On the consistent basis the box is a high-turnover population:**
  - J/B 0.4-0.7;
  - P 1.1-1.6;
  - Z 1.1-1.5, with M2 0.7-1.0, mostly on the juveniles (SMS: cod cannibalism, saithe, whiting, grey
    seal, birds);
  - E 0.15-0.87;
  - I/B 0.07-0.51.

  The library is a low-turnover description assembled from mixed bases: J/B 0.15, P 0.74,
  M1 + M2 + F 0.69, E 0.31, I/B 0.12. Every one of its terms differs from the consistent set by 0.1-0.8,
  so a 0.14 non-closure is what mixing these bases produces. It is not one wrong term.
- **Why the J/B differs.** Walker's GOV catchability for small cod and haddock (0.012 below 11 cm
  against 0.12 for adults) and SMS's own survey catchability at age see different numbers of
  juveniles. The library takes Walker's q; SMS (whose P, M2, F and recruits the library also uses)
  implies many more juveniles. Which q is right is not settled here.

What this leaves for the user (replaces decision 1 of section 5):

- (a) **The whole set on the SMS basis.** J/B ~0.5, stage P, juvenile M2 ~1 /yr, E and I together.
  This is a large change: the model's predators of the benthivores book M2 0.25, and the juvenile M2
  comes largely from predators the model lacks or leaves unchecked (cannibalism, birds, grey seals).
- (b) **Keep the low-turnover description and derive its terms consistently from ONE basis.** The
  library's size stage with Walker q: P, Z = stock Z + E and I all read at that stage and J/B. Section
  3.1 shows that at J/B 0.15 this does not close either, so the basis would then be the open item, not
  a closure.
- (c) **Accept that the field data cannot fix the box's closure better than about +-0.15.** Then
  decide the fished benthivores' behaviour from the facit instead: the box index is flat, so its
  closure term is set to the observed stationarity. That is a choice against data (the box index), not
  a fit to model output. It must be stated as such, and it is the user's decision.
