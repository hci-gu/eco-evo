# Feast and famine in wild stomachs: meal arrival process from ICES stomach contents (2026-12-01)

**Question.** Wild fish eat on average about 0.4 of lab Cmax, yet single meals reach Cmax ("Cmax för vild fisk"/summary.md). Which of two explanations holds?
- Food arrives in pulses (feast and famine), with gaps longer than the stomach can bridge.
- Fish feed continuously at a low rate.

The two predict different distributions of stomach content at the same mean:
- Continuous feeding gives contents tightly around a steady fill and few empty stomachs.
- Pulsed meals give many empty stomachs and a long right tail.

Research only. The library, code, tests, AGENTS.md and mareld_resume.txt are untouched.

Grades:
- [D] derived here from data or a stated model.
- [J] judgement.
- [A] abstract read.
- [F] full text or a primary table used through the earlier notes' scripts.

## Answer in one paragraph [D/J]

The stomach contents fit **neither** pure picture.
- **Steady feeding alone fails.** A steady fill per fish, even one that varies between fish, cannot produce the empty stomachs. It is rejected in every gadoid stratum, by dAIC +36 to +288 in the North Sea, Skagerrak and Kattegat and +2 700 to +15 000 in the large Baltic cod set.
- **Satiation pulses fail too.** Across the three pulsed fits (PULSED, PULSED2 and the haul-aware PULSED+H), median meals are 0.04-1.1 % BW. The bootstrap goes no higher than 2.8 %. Satiation meals are 5-8 % BW. A typical meal empties in about **10-35 h**, not the 48-90 h of a satiation meal.
- **The feeding state is not resolved.** It is either near-continuous small meals (about 3-5 a day) or one 1-2 % BW meal every 1-2 days (0.4-0.8 meals a day in the haul-aware fits). Rate and size trade off, and only the ranges are reliable.
- **What fits is two states.** A share of fish (π) has not fed for longer than its last meal lasts, so it is empty:
  - cod 0.06-0.12;
  - whiting 0.03-0.20;
  - haddock 0.32;
  - plaice 0.38-0.49;
  - mackerel 0;
  - Baltic cod 0.02-0.51, highest in Q2.

  The rest feed on meals far below satiation size, below Cmax. For plaice in Q1 and Baltic cod in Q2 the empty share is mostly seasonal fasting (winter and spawning), not food arrival.
- **Split of the gap.** Time with an empty stomach (the "famine") explains about **one third** of the log gap between mean intake and lab Cmax. North Sea cod 0.25-0.34 (model) and 0.32-0.39 (data); whiting about 0.32; haddock 0.31; plaice about 0.35; mackerel 0; Baltic cod 0.31-0.59 (model) and 0.47-0.68 (data). The other two thirds come from feeding fish eating at only about 0.6-0.85 of Cmax (cod) or 0.36-0.45 of Wmax (whiting). The rate and size columns in the table below are PULSED2 values and must be read with the ranges in "What the fits say", point 3. They take many small meals and never fill to the satiation trajectory.
- **Feast-and-famine time scale.** It is shared within a haul (between-haul CV of meal rate 0.25-0.75 where hauls hold several fish). The empty spells are longer than the 10-35 h a typical meal lasts. The 2-5 day emptying time of a satiation meal is not the relevant scale.

## Data [D]

Source: ICES Stomach Content Database on disk ("Födonivå och mättnad i fält"/data/A_ices_stomach/all; untrusted input, read with `python3 -I`).

`scripts/B_prepare.py` builds `data/fish.csv`:
- Single fish only (Number == 1).
- North Sea, Skagerrak and Kattegat, plus Baltic cod as a large-n comparator. Region boxes are as in C_ices_daily_ration.py.
- Status per fish:
  - empty;
  - fed and weighed;
  - fed but not weighed (`fed_u`, censored in the fits);
  - regurgitated (dropped; sensitivity adds them back as fed).

Unit corrections, from the prey records:
- `UnitWgt` = mg: 1 013 records, NO 2024-26 uploads, divided by 1000.
- `GravMethod` = DRYWT: 105 haddock records, multiplied by 4.5 [J].

Filters:
- Contents above 20 % BW dropped, as a unit-error filter (1 009 fish, nearly all Baltic).
- Only uploads that code empty stomachs are used. The SE IBTS uploads never flag empties, and 95 % of their fish have no prey record, read as not analysed [J]. In the SE U3 SSS cod surveys, no prey record is read as empty [J]: their no-prey share of 0.20 matches the DK uploads that code empties explicitly.

Data checks: `tables/B2_uploads_stdout.txt`, `B3_units_stdout.txt`.

Usable sets:

| Set | n | Note |
|---|---|---|
| cod NS+Sk+Kat | 1 959 | |
| whiting | 1 184 | |
| plaice (2024) | 1 151 | |
| haddock | 206 | one NO cruise, Q1 2025 |
| mackerel | 910 | one DK cruise, Q2 2022 |
| Baltic cod | 107 488 | comparator |

Not fittable:
- Saithe: 45 fish with known content. Only P0 is usable: Q1 0.39 (n 51), Q3 0.21 (n 58). 75 of 261 saithe were regurgitated, so even P0 is weak.
- Long rough dab: 15 fish, no empties coded.
- Herring: absent.

## Method

**1. Descriptives** (`scripts/D_describe.py` -> `tables/D_describe_stdout.txt`) [D]. Per species, quarter and size class:
- share empty P0 (empty or below 0.03 % BW);
- mean, CV and quantiles of content (% BW);
- ration/lab Cmax;
- haul ICC;
- diel table.

**2. Observable without size or temperature** [D]. Under the square-root evacuation model dS/dt = -R' sqrt(S) (ICES WGSAM 2024 Table 3-7 via "Födonivå och mättnad i fält"/scripts/B_evacuation.py) [F]:
- Define x = sqrt(S/S_cap). This is the time to evacuate the content divided by t_cap, the time to evacuate a full stomach of S_cap.
- x falls at rate 1/t_cap.
- A meal y = sqrt(m/S_cap) sets x <- min(1, sqrt(x^2 + y^2)).

So the content distribution in x depends only on three things: lambda' = lambda t_cap (meals per full-stomach emptying time), the meal-size law and the arrival regularity. Fish size, temperature and evacuation constants enter only when lambda' is converted to meals per day (t_cap per fish from L, W and the quarter temperature).

Capacity S_cap = 10 % BW [J]: satiation meals of 5-8 % BW plus older content. Sensitivity runs use 6 and 15.

FB4 cod Cmax is reproduced by one full 10 % BW meal per emptying time [D]: C_empty / FB4 = 0.90-1.31 by size class. Jobling's Cmax (about 1.47x FB4) matches refeeding at 40 % fill (1.63x).

**3. Models** (`scripts/C_sim_table.py`, `scripts/E_fit_meals.py`) [D].

Simulation table:
- Stationary simulations of the pooled stomach, 8 640 grid points with 8 000 fish each.
- Arrivals: gamma-renewal, rate lambda' 0.01-30, shape alpha 0.5/1/2/8/50.
- Meal y: lognormal, median 0.05-1, sigma 0.25-1.2, capped by the room left.
- Check: the independent-meal variant matches the closed form P0 = exp(-lambda E[t_e]) to about 0.005.

Likelihood:
- Binned multinomial: an empty/trace bin below 0.03 % BW, 12 log bins, and a bin at x >= 0.9.
- Unweighed fed fish are censored, contributing P(x >= x_det).

Models compared:

| Model | Description | Parameters |
|---|---|---|
| PULSED | renewal process (above) | 4 |
| POISSON | alpha = 1 | 3 |
| INDEP | Poisson, each meal evacuated on its own | 3 |
| DAILY | one near-periodic meal per 24 h: a fixed daily window with overnight emptying, no famine | 2 |
| PULSED2 | share pi of fish in a fasting state long enough to be empty (slow switching), the rest PULSED | 5 |
| CONT | continuous feeding, a constant rate per fish, rates lognormal over fish | 2 |
| CONT0 | CONT plus a non-feeding share | 3 |
| PULSED+H | PULSED with the meal rate gamma-distributed over hauls (CV c); likelihood joint per haul | +1 |

Uncertainty: haul bootstrap, 200 replicates, PULSED2 refitted each time.

**4. Gap split** [D]. Pooled evacuation makes the ration proportional to sqrt(S), so I = (1 - P0) I_fed exactly. The log gap ln(Cmax/I) therefore splits into:
- an **empty-time (waiting) part**, ln(1/(1 - P0));
- a **fed part**, ln(Cmax/I_fed).

Two versions are computed:
- Model: P0 is the fitted true-empty share, against the reference C_empty (≈ FB4 for cod).
- Data, model-free (`scripts/F_modelfree.py`): observed P0 and ration/lab Cmax (FB4 cod; cod curve for haddock [J]; Andersen & Riis-Vestergaard Wmax for whiting, as in "Cmax för vild fisk").

Counterfactuals with the fitted meal law:
- `Inw_e`: each meal eaten the moment the stomach empties.
- `Inw_40`: each meal eaten when fill falls to 40 %, the fullness at which lab whiting resumed feeding (Rindorf 2002 [A], via "Krillintag och jaktsätt").

## Results

### Per predator (cap 10 % BW, detection 0.03 % BW; `tables/H_main_table.md`, full output `tables/E_fit_meals_cap10.txt`) [D]

How to read the columns:
- Derived columns come from the PULSED2 fit, which treats fish as independent. Its lambda, meal size and the 90 % intervals of the Baltic rows (n huge, misfit G/df 89-139, grid-edge solutions) are not reliable point values; see point 3 below. In the North Sea, Skagerrak and Kattegat it is the best fit or within dAIC 2.6 of it; the exceptions are plaice Q3 (4.0) and mackerel (86, where CONT0 is clearly better).
- "best model" is the minimum-AIC model.
- dAIC CONT is pure continuous minus the best model. Positive means worse.
- dAIC CONT0 / DAILY are against PULSED2.
- G/df is computed with independent fish. The haul design effect is about 2 here and about 8 in the Baltic, so G/df of 1-2 is an adequate fit.
- "overlap" is meals per meal-emptying time, the mean number of meals present in the stomach.
- "wait share" is the empty-time share of the log gap, from the model.

| stratum | n (hauls) | empty obs | best model | dAIC CONT | dAIC CONT0 / DAILY | G/df PULSED2 / CONT0 | lambda meals/d [90%] | mean gap d | meal % BW [90%] | t_empty of meal h | fasting share pi [90%] | overlap | P0 model | I/Cmax | wait share [90%] | haul CV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cod NS+Sk+Kat Q1 | 1413 (287) | 0.25 | PULSED2 | +288 | +61 / +51 | 1.7 / 8.5 | 3.1 [0.6-3.1] | 0.33 | 0.43 [0.42-1.79] | 19 | 0.10 [0.00-0.15] | 1.9 | 0.18 | 0.47 | 0.25 [0.21-0.30] | 0.25 |
| cod NS+Sk+Kat Q4 | 471 (110) | 0.17 | INDEP | +172 | +7 / +4 | 1.6 / 2.4 | 2.1 [2.1-8.2] | 0.48 | 1.06 [0.26-1.07] | 23 | 0.12 [0.03-0.18] | 1.8 | 0.14 | 0.57 | 0.26 [0.19-0.33] | 0.50 |
| cod NS+Sk+Kat Q3 | 75 (17) | 0.08 | POISSON | +36 | +3 / +3 | 2.1 / 2.6 | 2.0 [1.3-7.9] | 0.50 | 1.06 [0.26-1.75] | 30 | 0.07 [0.02-0.11] | 2.2 | 0.07 | 0.77 | 0.26 [0.10-0.37] | 0.05 |
| cod Q1 L<30 | 742 (146) | 0.27 | PULSED2 | +141 | +20 / +25 | 1.2 / 3.5 | 5.2 [0.7-5.2] | 0.19 | 0.26 [0.26-1.79] | 14 | 0.12 [0.00-0.20] | 2.2 | 0.20 | 0.38 | 0.26 [0.19-0.30] | 0.50 |
| cod Q1 L30-49 | 493 (142) | 0.26 | PULSED | +92 | +28 / +8 | 2.1 / 5.3 | 2.9 [0.6-2.9] | 0.34 | 0.43 [0.42-1.89] | 21 | 0.11 [0.00-0.14] | 1.9 | 0.19 | 0.49 | 0.27 [0.20-0.35] | 0.50 |
| cod Q1 L>=50 | 178 (123) | 0.18 | POISSON | +51 | +3 / +8 | 1.2 / 1.8 | 0.5 [0.5-6.0] | 2.06 | 2.84 [0.26-2.84] | 64 | 0.06 [0.00-0.17] | 1.2 | 0.14 | 0.84 | 0.34 [0.23-0.48] | 0.05 |
| whiting Q1 | 793 (123) | 0.39 | INDEP | +74 | -2 / +25 | 1.2 / 1.2 | 1.2 [1.2-2.9] | 0.86 | 0.70 [0.30-0.70] | 26 | 0.03 [0.00-0.27] | 1.0 | 0.25 | 0.20 | 0.26 [0.24-0.39] | 0.50 |
| whiting Q3 | 325 (67) | 0.31 | POISSON | +116 | +14 / +12 | 1.4 / 2.9 | 2.7 [0.7-4.3] | 0.38 | 0.68 [0.42-2.83] | 22 | 0.20 [0.00-0.28] | 1.9 | 0.27 | 0.31 | 0.48 [0.38-0.58] | 0.50 |
| haddock Q1 (1 cruise) | 206 (20) | 0.35 | CONT0 | +102 | -2 / +33 | 2.2 / 1.9 | 3.8 [1.0-6.0] | 0.26 | 0.21 [0.12-0.74] | 17 | 0.32 [0.18-0.40] | 2.4 | 0.33 | 0.23 | 0.31 [0.26-0.38] | 0.05 |
| plaice Q1 | 713 (126) | 0.78 | CONT0 | +4 | -2 / +11 | 4.1 / 2.9 | 2.0 [1.2-2.5] | 0.51 | 0.12 [0.09-0.21] | 10 | 0.38 [0.00-0.49] | 0.7 | 0.65 | - | 0.36 [0.24-0.42] | 1.00 |
| plaice Q3 | 438 (71) | 0.59 | CONT0 | +50 | -4 / +7 | 0.5 / 0.3 | 5.4 [1.7-5.5] | 0.18 | 0.12 [0.12-0.25] | 9 | 0.49 [0.06-0.58] | 1.9 | 0.51 | - | 0.34 [0.27-0.38] | 0.50 |
| mackerel Q2 (1 cruise) | 910 (16) | 0.01 | CONT0 | +15 | -86 / +268 | 14.2 / 3.0 | 3.4 [1.3-6.7] | 0.30 | 0.36 [0.15-0.74] | 21 | 0.00 [0.00-0.01] | 2.5 | 0.00 | - | 0.00 [0.00-0.01] | 0.25 |
| cod Baltic Q1 | 39336 (1016) | 0.33 | CONT0 | +15291 | -434 / +5915 | 89 / 27 | 5.5 | 0.18 | 0.26 | 17 | 0.31 [0.29-0.33] | 2.8 | 0.31 | 0.44 | 0.43 [0.42-0.45] | 0.50 |
| cod Baltic Q2 | 37098 (637) | 0.52 | CONT0 | +14558 | -690 / +4886 | 95 / 7 | 5.3 [1.4-5.3] | 0.19 | 0.26 [0.26-1.07] | 17 | 0.51 [0.48-0.52] | 2.8 | 0.51 | 0.32 | 0.59 [0.58-0.62] | 0.75 |
| cod Baltic Q3 | 8742 (187) | 0.22 | CONT0 | +2680 | -969 / +245 | 139 / 15 | 1.7 [1.7-8.2] | 0.60 | 1.06 [0.28-1.06] | 28 | 0.02 [0.01-0.21] | 1.6 | 0.17 | 0.67 | 0.39 [0.32-0.58] | 0.50 |
| cod Baltic Q4 | 22312 (667) | 0.21 | CONT0 | +7357 | -694 / +580 | 118 / 23 | 4.7 [4.7-7.4] | 0.21 | 0.42 [0.26-0.43] | 16 | 0.15 [0.14-0.18] | 2.3 | 0.17 | 0.60 | 0.31 [0.29-0.33] | 0.25 |

Notes on the table:
- **Whiting reference.** Its wait share is against the 10 % BW reference, C_empty, which equals 0.6 of ARV Wmax. Against ARV the data give 0.33 (Q1) and 0.32 (Q3) (`tables/F_modelfree_stdout.txt`).
- **Plaice and mackerel.** Their evacuation constants are a judgement (haddock and whiting rows) [J]. Rates per day and emptying times in hours scale with that guess. P0, lambda', the overlap index and the wait share do not.

### Model-free split (data only; `tables/F_modelfree_stdout.txt`) [D]

| stratum | P0 | P0 diel-balanced | I/Cmax | I_fed/Cmax | empty-time share of log gap | stomachs >= 5 % BW | >= 2 % BW |
|---|---|---|---|---|---|---|---|
| cod NS Q1 | 0.25 | 0.25 | 0.47 | 0.63 | 0.39 | 0.030 | 0.16 |
| cod NS Q4 | 0.17 | 0.17 | 0.56 | 0.68 | 0.32 | 0.031 | 0.21 |
| cod NS Q3 | 0.08 | 0.10 | 0.77 | 0.84 | 0.32 | 0.080 | 0.32 |
| whiting Q1 | 0.39 | 0.37 | 0.22 | 0.36 | 0.33 | 0.025 | 0.09 |
| whiting Q3 | 0.31 | 0.32 | 0.31 | 0.45 | 0.32 | 0.071 | 0.24 |
| haddock Q1 | 0.35 | 0.35 | 0.24 | 0.38 | 0.31 | 0.000 | 0.01 |
| cod Baltic Q1-Q4 | 0.21-0.52 | 0.22-0.49 | 0.35-0.67 | 0.67-0.86 | 0.47-0.68 | 0.03-0.11 | 0.11-0.24 |

Here I = (1 - P0) x I_fed, with P0 taken over all fish and I_fed over weighed fed fish.

### What the fits say

1. **Continuous feeding at a steady fill is rejected** [D].
   - CONT cannot produce the empty stomachs: dAIC +36 to +288 in the North Sea, Skagerrak and Kattegat, and +2 700 to +15 000 in the Baltic.
   - Plaice Q1 (+4) and mackerel (+15) are the exceptions:
     - Plaice: in Q1 the fish barely feed, contents are traces (median 0 % BW, P90 0.08 % BW), and the shape carries little information.
     - Mackerel is the only predator near a pure continuous feeder: 0.8 % empty, contents 0.27-0.87 % BW (P25-P75).
   - The empty share of the gadoids is 8-39 % in the North Sea, Skagerrak and Kattegat. In Baltic cod it is not diel (point 6).
2. **Satiation-meal pulses are rejected too** [D].
   - Fitted meals are 0.1-1.1 % BW at the best fit. The large-cod best fit is the exception at 2.8 %, but its 90 % interval runs from 0.26.
   - Only 3 % of cod stomachs and 2.5-7 % of whiting stomachs hold 5 % BW or more.
   - A typical meal empties in about 10-35 h.
   - Meals overlap: 1-3 meals are present at once while feeding.
   - DAILY (one meal per 24 h) is worse than PULSED2 by dAIC +4 to +51 for North Sea, Skagerrak and Kattegat cod, +33 for haddock, +245 to +5 900 in the Baltic and +268 for mackerel.
   - For cod this rejection holds, because Baltic cod P0 is flat by hour. For whiting (+12 to +25) it is not a valid rejection: the model samples a uniform phase, but whiting are sampled mostly at 04-16 h, when their P0 falls from 0.5 to 0.07 over the day. A daily dusk-feeding window remains possible for whiting.
3. **Two states describe the data best** [D].
   - With power (Baltic, n 107 000), every pulsed model that treats fish as independent, PULSED2 included, loses by dAIC 430-970 or more to CONT0: a non-feeding share plus a lognormal steady fill among the feeders. PULSED2's feeding state then runs to the many-small-meals corner of the grid (meal 0.26 % BW, lambda' about 24).
   - The haul-aware PULSED+H fits far better than PULSED2 at the same parameter count: +37 logL for cod Q1, about +2 700 for Baltic Q1. It puts the feeding state at about one 1.1 % BW (median) meal every 1-2 days: 0.8/d cod Q1, 0.6/d Baltic Q1, 0.4/d Baltic Q2, 0.9/d Baltic Q4. It finds smaller and more frequent meals for whiting (0.22 % BW, 1.5-2.1/d) and Baltic Q3 (2.6/d).
   - CONT0 was not compared with a haul-aware model. So the feeding state is unresolved between near-continuous small meals and moderate pulses of 1-2 % BW every 1-2 days. Both are far below satiation size.
   - In the North Sea, Skagerrak and Kattegat (n 200-1 400) PULSED2 and CONT0 are both adequate (G/df about 1-2 against a design effect of about 2). For cod Q1 the pulsed feeding state is preferred (CONT0 dAIC +61; the fed contents have a longer left tail than a lognormal steady fill).
   - Either way the picture is the same:
     - a share of fish (π) not feeding for longer than a meal lasts;
     - feeding fish taking about 1-5 small meals a day.
4. **Gap split** [D]. Empty-stomach time explains:
   - North Sea, Skagerrak and Kattegat cod: 25-34 % of the log gap (model) and 32-39 % (data);
   - whiting: 26-48 % (model, 10 % reference) and 32-33 % (data, ARV);
   - haddock: 31 %;
   - plaice: 34-36 % (relative to the 10 % BW reference);
   - mackerel: 0;
   - Baltic cod: 31-59 % (model) and 47-68 % (data), most in Q2, the spawning season.

   The remainder, about 2/3 for cod and whiting, is the fed fish eating below Cmax: cod I_fed 0.63-0.84 of FB4 Cmax, whiting 0.36-0.45 of ARV Wmax, haddock 0.38.
5. **"As often as the stomach allows" depends on the appetite rule** [D/J].
   - If each fitted (small) meal arrives only when the stomach is empty, intake is 0.16-0.59 of C_empty for the gadoids (Inw_e). That is *below* the observed 0.27-0.75 in every gadoid stratum except whiting Q1, where the two are about equal (0.35 against 0.33); plaice is the exception the other way (0.12 against 0.06-0.12). Field gadoids already eat more often than once per emptying, so removing gaps longer than the emptying time cannot close the gap.
   - If a meal may come whenever fill is at or below 40 % (Inw_40, the lab-whiting refeeding level), the same meals give 1.29-1.51 × C_empty, at or above FB4 and Jobling Cmax. In that reading, all of the gap is encounter-limited: fish below 40 % fill are hungry and waiting.

   The data fix only the empty-time share, about 1/3. Whether the fed fish's deficit is "waiting" or "low-rate feeding" depends on appetite, which stomach snapshots cannot see. The field evidence (Rindorf 2002 [A]: partly digested food lowers the chance of a new meal, while meal size is unchanged) points to encounter-limited small meals with a soft fullness brake.
6. **Haul clustering and diel timing** [D].
   - Clustering:
     - ICC of emptiness within hauls is 0.10-0.26.
     - The haul random effect (PULSED+H) improves logL by 11-3 600 where hauls hold several fish, with a between-haul CV of meal rate of 0.25-0.75. It finds nothing (CV 0.05) where hauls hold 1-2 fish (cod of 50 cm or more, cod Q3) and in the single haddock cruise.
     - Fish of one haul share their food state, so part of the "famine" is a place-and-time state, a patch missed or left, not individual luck.
   - Diel timing:
     - Baltic cod are sampled at all hours, and P0 is flat over the day (0.33-0.41 across 3-h bins). Cod empties are therefore multi-hour to multi-day gaps, not overnight emptying.
     - Whiting P0 falls from about 0.5 at night and morning to 0.07-0.13 in the evening (dusk feeding). Its North Sea, Skagerrak and Kattegat samples are mostly from 04-16 h, so part of whiting's empty share is a 24-h cycle and its multi-day share is overstated.

### Sensitivity (`tables/G_collect_stdout.txt`, `tables/E_fit_meals_sens_*.txt`) [D]

| Change | Effect |
|---|---|
| Regurgitated fish added as fed | No change above 0.01 in any number |
| Detection limit 0.01 or 0.1 % BW | P0_obs moves by -0.04 to +0.13. North Sea, Skagerrak and Kattegat cod wait share 0.15-0.30; whiting 0.25-0.50 |
| Capacity 6 or 15 % BW | Moves the reference C_empty (∝ sqrt(cap); 0.78x or 1.24x FB4) and therefore the model wait share. Cod Q1 0.18 (cap 15) to 0.28 (cap 6). Small, noisy strata swing much more (cod Q3 0.11-0.83 at cap 6; Baltic Q3 0.73 at cap 6). Fitted meals stay mostly 0.2-1.6 % BW (whiting Q3 4.2 at cap 6). CONT is rejected at every cap: dAIC +29 to +270 for the gadoids, +3.5 to +5.4 for plaice Q1 |
| Independent-meal evacuation (INDEP) instead of pooled | Fits as well or better in several strata (cod Q4, whiting Q1), with the same meal sizes |

The model-free shares (F table) do not depend on the cap at all; they are the anchor.

## Limits

- **Identifiability.** lambda and meal size trade off against π. "Fewer, larger meals" and "fasting share plus many small meals" give similar fits, which is why the bootstrap ranges are wide: cod Q1 lambda 0.6-3.1 per day, meal 0.42-1.8 % BW. P0, intake, the wait share and the small-meal verdict are stable across that range [D].
- **Snapshot data.** Stomachs give the state, not the history. Multi-day gap lengths come from the model, and π is a lower bound on the time spent fasting, because fasting fish that still hold the last meal count as fed [J].
- **Evacuation model.**
  - The square-root gadoid model [F] is used, with quarter temperatures from the project's at_50m series rather than haul temperatures [J].
  - Plaice and mackerel evacuation constants are borrowed (haddock row with E 3.5; whiting row) [J].
  - Armoured prey (crabs, brittle stars) evacuate about 2x slower [J, B_evacuation.py note]. For plaice and the epifauna part of cod diets this inflates the apparent meal rate.
- **Coding.** Labs code traces and empties differently. Uploads that never code empties are excluded, and the SE U3 no-prey records are read as empty [J]. Prey weight units are taken from the records, and haddock dry weights are multiplied by 4.5 [J].
- **Coverage.**
  - Haddock and mackerel are one cruise each, and plaice is one year (2024).
  - Plaice is low-confidence. The excluded SE IBTS Q3 2024 upload (no empty coding) holds contents 10-30x those of the included DE, NL, DK and NO labs: median 1.55 against 0.05-0.17 % BW. The unit columns do not explain this. Plaice meal sizes and rates may be biased low by lab practice (only identifiable fragments weighed?).
  - Plaice Q1 and Baltic cod Q2 empties are seasonal fasting (winter, spawning). Their "waiting" share is not about food arrival.
  - North Sea, Skagerrak and Kattegat cod is dominated by Kattegat DK HI 2024-25 and SE SSS small cod.
  - Saithe gives P0 only (0.21-0.39, weak).
  - Herring and long rough dab are absent.
  - Night sampling is thin outside the Baltic.
- **Sampling effects.** Trawl capture can cause regurgitation (excluded; the sensitivity shows no change) or feeding in the net. Net feeding would add fresh, small contents, and these cannot be separated: digestion-stage codes vary by lab.
- **Likelihood.** G tests treat fish as independent. The haul random-effect model shows the clustering matters, but the model comparisons (dAIC) are made without it. The verdict against CONT is large enough not to depend on this.

## Literature used

| Source | Grade | Content |
|---|---|---|
| Arrington, Winemiller, Loftus & Akin 2002, Ecology 83:2145 (USGS abstract) | [A] | 36 875 fish of 254 species: mean 16 % empty. Piscivores are "the only trophic group that regularly experience long periods of empty stomachs"; engulfers empty more often than biters. The cod, whiting and haddock 8-39 % sits in that piscivore range; mackerel's 1 % is the planktivore case. |
| Rindorf 2002, J Fish Biol 61:579 | [A], via "Krillintag och jaktsätt" | Fullness lowers the chance of a new meal, not meal size; lab whiting refed at about 40 % fullness, about 21 h apart. |
| Essington, Hodgson & Kitchell 2000 | [A] | Mean 0.4 of Cmax |
| Armstrong & Schindler 2011 | [A] | Median 0.43 of Cmax |
| WGSAM 2024 Table 3-7 evacuation; FB4 cod (Hansson et al. 1996); Jobling 1988; Andersen & Riis-Vestergaard 2003 | [F] | As in the earlier notes' scripts |

## Files

Folder shared with a parallel agent: `literature.md`, `ff_*` and `s0_*` are not from this analysis.

Scripts (run with `python3 -I`, paths as arguments):

| Script | Purpose |
|---|---|
| `A_inventory.py` | Data inventory |
| `B_prepare.py` | Writes `data/fish.csv` |
| `B2_uploads.py`, `B3_units.py` | Coding and unit QA |
| `common.py` | Evacuation and Cmax |
| `C_sim_table.py` | Writes `data/sim_table.npz`; about 40 min |
| `D_describe.py` | Descriptives |
| `E_fit_meals.py` | Fits; `CAP S_DET REGURG BOOT` arguments |
| `F_modelfree.py` | Model-free split |
| `G_collect.py` | Writes `tables/G_summary.csv` |
| `H_table.py` | Per-predator table |

Outputs are in `tables/` under the same letters. One fix in `H_main_table.md`: the plaice Q3 header line was lost when the warnings were filtered, so its meal emptying time of 9 h was computed by hand from t_cap 84 h.
