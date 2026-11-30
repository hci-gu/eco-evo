# Harbour porpoise: energy costs and foraging limits the model does not charge (2026-11-29)

Scope: wild harbour porpoises (*Phocoena phocoena*), North Sea assessment unit, eastern Skagerrak
box (58.1 N). This note asks which costs real porpoises carry that the model lacks, how large each is
as a population average, and when in the year it falls.

Tags:
- [F] read in the primary source (full text or the published table).
- [A] the primary source's abstract only.
- [S] via another paper, report, review or search snippet.
- [J] own arithmetic or judgement.

The earlier notes are not repeated here:
- `Vintermetabolism sill och tumlare/porpoise_winter.md`: captive seasonal intake, fasting, FMR, diet.
- `Svältgräns och startreserv/mammals_copepods.md`: the blubber cycle and starvation lines.
- `Bärförmåga för säl och tumlare/porpoises.md`: density, mean mass, r_max.
- `Litteraturbaserad growth rate per FG/mammals.md`: demography and the Leslie gross P/B.
- `Daggdjurens attackrater/summary.md`: the derived a and the T = 1 ration.

## 0. Model baseline and units

These values are as given in the assignment, checked against `fgconfig/fg_library.yaml`:
- rest 60 MJ/t/tick;
- eat 1.5 x rest;
- move 1.3 x rest;
- ME 2800;
- energy_content 8500;
- r_max 0.10;
- M1 0.10;
- derived g 1.504e-4/tick, which is a gross 0.20/yr at s* = 1, u = 0.089.

Units and baseline:
- 1 MJ/kg/day = 1000 MJ/t/day = 365 000 MJ/t/yr.
- Annual bill 130 000 MJ/t/yr = 0.356 MJ/kg/day, at 94 % eat and 6 % move.
- The model therefore charges every kilogram of the pool, calves included, ~0.356 MJ/kg/day.
- "% of bill" below is % of 130 000 MJ/t/yr, or of 10 833 MJ/t/month for monthly values.

New tissue in the model:
- One new tonne debits 8500 MJ from the reserve (`energy_balance.tonne_price`, growth_cost 0).
- The reserve itself is not raised with the tonne, so the fill is diluted by the new tonne. This is
  confirmed in `population_change.py`: "the diluted reserve ... stays in the store".
- Keeping the fill at 0.97 then costs another ~0.97 x 2800 = 2700 MJ/t later.
- Effective model price per kg of new tissue at constant fill: ~11.2 MJ/kg [J].

## 1. Summary

### 1.1 Ranked table of missing items (population average)

| # | Item | MJ/t/yr | % of 130 000 | Months | Confidence |
|---|---|---|---|---|---|
| 1 | Synthesis overhead on new tissue, postnatal (real 20-25 MJ/kg vs model ~11.2) | 1 200-2 800 | 0.9-2.2 | Calves Jun-Dec (fastest gain in the first months); juveniles through the year | medium |
| 2 | Calf metabolism above the pool's per-kg rate (calves 5-7 % of biomass) | 700-2 900 | 0.5-2.2 | All year, slightly higher Jul-Dec | low |
| 3 | Milk synthesis and transfer loss (sigma_L 0.86) | 440-900 | 0.3-0.7 | Jun-Jan; Aug-Oct ~0.7-1.3 % of each month's bill | medium on form, low on size |
| 4 | Juveniles (1-3 yr) per-kg FMR, net of adults below the anchor | ~80-380 (net) | ~0.06-0.3 (net); juvenile row alone 0.7-0.8 | All year | low-medium |
| 5 | Heat of gestation plus fetal tissue beyond the model price | 240-330 | 0.2-0.25 | Oct-Jun, peak Apr-May (0.5-0.7 % of May's bill) | medium |
| 6 | Winter thermoregulation (FMR seasonality) | ~0 net | ~0 net | Dec-Mar +5-7 % of the monthly bill, Jun-Sep -5-7 % | low-medium |
| 7 | Blubber-cycle build/yield loss (only if a seasonal reserve target is added) | 200-2 400 | 0.15-1.8 | Build Aug-Jan, draw-down Mar-Jul | low |
| 8 | Lactating female's own extra foraging activity | ~200-250 | ~0.15-0.2 | Jun-Oct | low |

Total of items 1-5 and 8:
- Range ~2-6 % of the annual bill, central ~3.5 % [J].
- Jul-Oct, as % of the monthly bill:
  - gestation, transfer loss and calf metabolism together: 1.2-3.7 % (section 7);
  - adding the synthesis overhead, which falls mostly Jun-Feb: ~2.5-6 %.
- Rows 2 and 4 partly overlap with row 1 for juveniles, because wild juvenile FMR already contains their synthesis heat.

### 1.2 Items that are not missing costs, but decide the verdict

- **Time budget.** Wild porpoises spend 62 % of their time in foraging dives [F]. The trained model
  porpoises eat in 94 % of ticks, so the model credits ~1.5x the field foraging time.
- **Diel structure.** 72 % of prey-capture attempts are at night [F]. At 58.1 N the night lasts
  ~6 h at midsummer and ~18 h at midwinter [J], and the porpoise pairs carry no light term.
- **FMR anchor uncertainty.** Wild FMR may be underestimated by up to 45 % [F]. This applies
  year-round and is larger than every missing cost above.

### 1.3 Verdict [J]

1. **Do the missing costs explain the field lean season?**
   - No item is both large and concentrated in summer.
   - The reproductive costs are large for one class, the lactating female:
     - about +6-8.5 MJ/day for ~4-6 months, Jun-Oct;
     - that is ~30-40 % of her FMR;
     - two independent energy-budget models converge on about +8 MJ/day.
   - Pooled over the population they are 1-3 % of the bill. A single pooled reserve cannot show
     the female's lean season.
   - The wild blubber cycle starts to thin in March-April, before births (June) and lactation. Its
     low is late summer to early autumn.
   - Wild juveniles, which carry no reproductive cost, show the strongest cycle.
   - Captive non-reproducing animals show it too. Their rations were keeper-set and tracked weight
     and temperature, so the captive cycle is supporting evidence only.
   - So the cycle is most likely mainly an insulation set point that follows water temperature, not
     a food-limitation signal.
2. **Would the missing costs make food limiting in the model? Not at the model's potential intake.**
   - Field-side headroom:
     - captive porpoises sustain 4-9.5 % BM/day;
     - after a fast they double their ration for two days;
     - break-even is ~5.3 % BM/day on clupeids.
   - Model-side headroom (attack-rate note, section 7.3):
     - the T = 1 ration at start densities is 13.9 % BM/day against a 14 % ceiling, ~2.6x break-even;
     - at the field foraging share of 0.62 it is still ~8.6 % BM/day, against a break-even of
       ~4.7 % BM/day with the rest of the time at rest cost (~1.8x).
   - The realised 17.6 t/t/yr is capped by the reserve room (fill 0.97). It says nothing about the
     margin.
   - The missing costs, at ~3-6 % of the bill, are 2-4x the model's current production spend
     (~1.2-1.7 %). They would remove the surplus that funds growth at r_max only if intake stayed
     fixed.
   - With ~1.8-2.6x headroom the porpoises would simply eat ~3-6 % more.
   - Food becomes limiting only where potential intake is cut, by lower prey densities in porpoise
     cells or by a time or diel limit. The costs alone do not do it.

## 2. Reproduction

### 2.1 Demography used

**Pregnancy rates** (proportion of mature females pregnant; IJsseldijk et al. 2021, Table 2) [F]:

| Area | Pregnancy rate | Age at sexual maturity (yr) | Prey energy density (kJ/g) |
|---|---|---|---|
| Kattegat and Skagerrak | 0.571 | 4.32 | 6.69 |
| German North Sea | 0.571 | 4.95 | — |
| Danish waters, "newest" | 0.727 | 3.63 | — |
| Dutch waters, new | 0.345 | 4.0 | — |
| English and Welsh waters | 0.286 | — | — |
| Range over 19 studies | 0.28-0.99 | — | — |

- Dutch healthy (trauma) females alone: 0.58. Dutch females with disease or emaciation: 0.24.
  The odds of pregnancy fall with debilitated health (OR 0.17) [F].
- Danish waters (Lockyer & Kinze 2003) [F]:
  - ovulation interval ~1.5 yr, so a reproductive interval of alternately 1 or 2 years;
  - conception mostly in August;
  - peak births in June after ~10 months' gestation;
  - neonates 65-75 cm and 4.5-6.7 kg;
  - first reproduction at ~143 cm, slightly over age 3.
- Lactation lasts 8-10 months (Sveegaard 2011 via `porpoise_winter.md`) [S]. Harwood et al. (2020)
  use 250-280 days [F].
- Pregnant and lactating at once: Lockyer (2003) gives a reproductive interval of 1.01-1.57 yr, and
  Winship (2009) estimates North Sea birth rates of 0.65-0.84. Both imply that some females are
  pregnant and lactating at once (Harwood et al. 2020) [F, citing them].

**Life table [J]:**
- Annual classes; one schedule for both sexes; sex ratio 1:1.
- Mean mass per class: age 0 from the calf curve below; ages 1+ from the repo schedule of
  start-of-age masses 5, 28, 38, 45, 50, 54, 57, then 58 kg.
- Scenario K-S:
  - pregnancy rate 0.571;
  - 35 % mature at age 4, all from age 5;
  - survival 0.80 / 0.85 / 0.88 (age 0 / 1-3 / 4+);
  - lambda 1.003, mean mass 45.8 kg;
  - 5.6 mature females and 3.2 births per tonne of population per year;
  - calves 5.0 % of biomass, ages 1-3 25.9 %;
  - gross P/B 0.127/yr.
- Scenario DK:
  - pregnancy rate 0.727;
  - 40 % mature at age 3, all from age 4;
  - survival 0.80 / 0.88 / 0.92;
  - lambda 1.085, mean mass 43.3 kg;
  - 5.9 mature females and 4.3 births per tonne per year;
  - calves 6.7 % of biomass, ages 1-3 31.0 %;
  - gross P/B 0.165/yr.
- The survival values are judgement within the ranges in `mammals.md`.

### 2.2 Gestation

- **Brody's heat of gestation** is Q = 4400 W_birth^1.2 kcal [S, via Harwood et al. 2020 and Hin et al. 2019].
  - For W_birth = 5.5 kg: 34 000 kcal = 142 MJ per pregnancy (fetal tissue included) [J].
  - That is 26 MJ per kg of neonate. Harwood et al. (2020) use sigma_G = 25 MJ/kg for porpoises [F].
- **Model price** for the same 5.5 kg is ~11.2 MJ/kg = 62 MJ, so ~76-80 MJ per pregnancy is missing [J].
- **Timing [J]:**
  - Fetal length is linear in time, mass ~ L^2.72 (Lockyer & Kinze 2003, W = 0.050 L^2.72 g) [F].
  - So fetal mass ~ t^2.72, and 62 % of the cost falls in the last three months (Mar-Jun).
  - Peak cost near term: ~1.2 MJ/day, ~5-6 % of a 20-22 MJ/day female's FMR.
- **Population:** 3.2-4.3 births/t/yr x ~77 MJ = 240-330 MJ/t/yr = 0.2-0.25 % of the bill.
- **Monthly share of the bill:** 0.2-0.3 % in Jan-Feb, 0.35-0.55 % in Mar-Apr, 0.5-0.7 % in May,
  then 0 in Jul-Sep [J].
- **Field evidence:**
  - Yasui & Gaskin (1986, Bay of Fundy energy budget): "the cost of pregnancy can be met from the
    calculated surplus of intake over energetic requirements without increase in the feeding rate" [A].
  - Captive Sif (Fjord&Baelt) "was pregnant in 2013 and 2014, increasing her average food intake
    between March and July", with "lower food intake at the beginning of pregnancy (September to
    February) and higher than usual at the end" (Rojano-Donate et al. 2018) [F, quoted via page fetch].
  - Captive Freja's intake, mass, girth and blubber "either increased or remained stable during the
    pregnancy" instead of following the usual seasonal fall (Blanchet et al. 2008) [A].

### 2.3 Lactation

**Measurements.** There is no measurement of porpoise milk yield. Reported milk fat is 46 %
(Merck/MSD veterinary manual [S]); the only composition analysis is a colostrum case report from
Otaru Aquarium, Japan (https://rakuno.repo.nii.ac.jp/record/6803/files/R-2021-173_kooriyama.pdf) [S].

**Bottom-up calf budget [J]:**
- Calf mass from Harwood's von Bertalanffy length, L = 160 - 90 exp(-0.0018 t) cm (t in days)
  [F], and Lockyer & Kinze's W = 0.000081 L^2.67 kg [F, via Harwood 2020].
  - This gives 6.8 / 10.9 / 19.0 / 24.8 kg at 0 / 90 / 250 / 365 days.
  - The curve starts at 6.8 kg, above the 5.5 kg birth mass used for gestation (Danish neonates are
    4.5-6.7 kg). The difference only shifts the first weeks.
- Calf FMR per kg = 0.35 x (M/62)^(b-1), with two exponents:
  - b = 0.9: the wild FMR scaling, 26-76 kg (Rojano-Donate et al. 2018 [S via abstract and the repo note]);
  - b = 0.75: Kleiber. No calf below 26 kg was measured.
  - Both give 0.42-0.59 MJ/kg/day for calves of 7-25 kg.
- Gain energy: 14.8 MJ/kg [J]. This assumes the gain is 35 % blubber at 85 % lipid and 39.3 MJ/kg
  lipid, plus lean tissue at 20 % protein and 23.6 MJ/kg protein. Calves are ~37 % blubber
  (McLellan et al. 2002) [S].
- Milk share of the calf's demand:
  - 1 up to day 91-120;
  - then linear to 0 at weaning, day 250-280.
  - This is the assumption of Harwood et al. (2020) and Gallagher et al. (2018) [F, Harwood], not a
    measurement.
  - Field data: solid food from ~8 weeks and "much solid food by five months" (Gaskin 1984 and
    Mohl-Hansen 1954, via Harwood 2020) [S]. Only solid food was found in stomachs of calves under
    110 cm in January-May (Learmonth et al. 2014, via Harwood 2020) [S].
- Mother's cost = milk energy / sigma_L, with sigma_L = 0.86 (milk assimilation 0.95 x mammary
  efficiency 0.90; Lockyer 1993 via Harwood 2020) [F, Harwood].

**Result per calf [J]:**
- Milk delivered 850-1 290 MJ.
- The mother's extra peaks at 6.1-8.4 MJ/day in months 1-3, i.e. Jul-Sep for a June birth.
- That is ~30-43 % of a 56 kg female's 19.6 MJ/day.

**Cross-check against two independent energy budgets, compared in MJ/day [J]:**
- Yasui & Gaskin (1986) [A]:
  - annual requirement of a non-lactating adult 902 250 kcal = 3 775 MJ, i.e. 10.3 MJ/day;
  - "Lactation (and post-partum pregnancies) ... require the female to increase food intake during
    the summer months by up to 80 %", i.e. ~+8.3 MJ/day;
  - "achieved by increasing the period of foraging each day by about 5 h and selecting prey of much
    larger than average individual length".
- Gallagher et al. (2018), a San Francisco Bay bioenergetic model [A]:
  - lactating females need 105 % more daily intake than non-reproductive females;
  - states span 79-186 W.
  - The abstract does not give the non-reproductive female's rate, but it can be bounded [J]. It lies
    between the male minimum (79 W) and 186 W / 2.05 = 91 W, because pregnant-plus-lactating is the
    maximum state. +105 % of 79-91 W is +83-95 W = +7.2-8.2 MJ/day.
- Both converge on about +8 MJ/day, close to the bottom-up 6-8.4. The percentages differ only because
  the baselines differ.
- Analogy: captive bottlenose dolphins eat 58-97 % more during lactation, with little increase in
  gestation [S, search snippet; not porpoise].

**Upper bound, not used in the table:**
- A stranded calf of 12.65 kg (6-8 weeks old) in rehabilitation was fed a mean 311 kcal/kg/day
  (1.30 MJ/kg/day) for 71 days. Its mass rose by 203 % (Vancouver Aquarium case report) [S, abstract
  via search snippet].
- This is gross intake during catch-up growth, so it is a weak upper bound for calves only.
- Even with growth removed (~1.0-1.1 MJ/kg/day) it would put the mother's extra well above the
  convergent +8 MJ/day.

**Population average [J]:**
- What is missing at population level is NOT the milk energy itself. Milk is a transfer inside the
  pool, and its energy ends as calf FMR and calf tissue, which the model already charges at the
  pool rate. What is missing is:
  - (a) the transfer loss: milk x (1/0.86 - 1) = 440-900 MJ/t/yr = 0.3-0.7 %;
  - (b) the calf's per-kg FMR above the model's 0.356: 700-2 900 MJ/t/yr = 0.5-2.2 % (b = 0.9 to 0.75);
  - (c) the synthesis overhead on calf tissue, which is in item 1.
- **Monthly, transfer loss**, as % of the monthly bill:

  | Month | Jun | Jul | Aug | Sep | Oct | Nov | Dec | Jan | Feb | Mar-May |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Transfer loss | 0.3-0.5 | 0.6-1.0 | 0.7-1.2 | 0.7-1.2 | 0.6-1.3 | 0.5-1.1 | 0.4-0.9 | 0.2-0.7 | 0-0.35 | ~0 |

- **Monthly, calf per-kg excess:** 0.5-0.6 % (b = 0.9) or 1.5-2.4 % (b = 0.75) in every month.
  It is slightly higher Jul-Dec, because the previous year's calves stay in age class 0 until May.
- **Activity:** the lactating female's extra ~5 h/day of foraging (Yasui & Gaskin) costs ~+0.6 MJ/day.
  Hunting raises FMR by < 17-22 % over non-feeding dives (Rojano-Donate et al. 2024) [F].
  Over ~120 days and ~3.5 females/t that is ~250 MJ/t/yr, ~0.15-0.2 % [J].

**At the level of the female [J]:**
- +6-8.5 MJ/day for ~3-4 months at full milk, then declining to weaning in Feb-Mar.
- Her mobilisable reserve in model terms is 0.056 t x 2800 = 157 MJ. Unmet, the extra would empty it
  in ~3 weeks, so a lactating female must raise intake by ~30-45 %.
- Field condition: in Bay of Fundy summer bycatch, calves and non-lactating mature females had the
  highest residual blubber mass. Lactating females were intermediate, and immatures and mature males
  were lowest (Read 1990, via search snippet) [S].
- The claim that "lactating females are thinnest" (Koopman 1998, cited via Kastelein 2018 in
  `mammals_copepods.md`) was not confirmed here.

## 3. Calves, juveniles and growth

### 3.1 Age structure of FMR per kg (net) [J]

The model charges all kilograms at 0.356 MJ/kg/day. The wild adult anchor is 21.7 MJ/day ~ 0.35 at
~62 kg. With the life tables above:

| Scaling | Calves | Juveniles 1-3 | Adults 4+ | Net |
|---|---|---|---|---|
| Wild M^0.9 | +0.54-0.73 % | +0.67-0.82 % | -0.53 to -0.62 % | +0.6-1.0 % of the bill |

- Adults come out negative because 0.35 < 0.356, and the 46-58 kg adults are near the anchor.
- Kleiber for calves only, M^0.9 for ages 1+: net +1.7-2.5 %.
- Kleiber for all ages: net +4.4-5.5 %. This contradicts the wild juvenile data:
  - the smallest wild FMR was 7.8 MJ/day in a 26-76 kg sample;
  - subadult M06 at ~30 kg ate 0.41-0.48 MJ/kg/day in SEAMARCO (`porpoise_winter.md`);
  - so this case is not used.
- Juveniles in captivity (Eigil and Freja, 1-2 yr, 31-57 kg) ate 7-9.5 % BM/day. That is
  16.4-31.6 and 19.1-35.5 MJ/day, ~0.47-0.70 MJ/kg/day gross (Lockyer et al. 2003) [F].
  These animals were growing and fattening on keeper-set rations, so this is an upper bound for
  juveniles, not an FMR.

### 3.2 Synthesis overhead on new tissue [J]

- Real price of a kilogram of postnatal gain:
  - Harwood et al. (2020) use sigma_G = 25 MJ/kg for structural growth [F].
  - A biochemical route gives ~20 MJ/kg: 11.7 MJ lipid at 1.1-1.4 MJ per MJ deposited, plus 3.1 MJ
    protein at ~2.3 MJ per MJ (Pullar & Webster 1977 [A/S]).
- Model price: ~11.2 MJ/kg (section 0). Missing: 9-14 MJ/kg.
- Gross production: 0.13-0.165/yr in the life tables, or the model's own 0.20.
- Missing at population level: ~1 200-2 800 MJ/t/yr = 0.9-2.2 %.
- The model's 0.2/yr does contain juvenile somatic growth as mass: 75-85 % of the Leslie gross P is
  juvenile growth (`mammals.md`). It charges that mass without its synthesis cost.
- Timing:
  - calves gain ~0.06 kg/day in their first 90 days and ~0.05 kg/day to day 250, so their growth
    falls in Jun-Feb;
  - juvenile timing is unknown, and was spread evenly here.
- Overlap: wild juvenile FMR (b = 0.9) already contains their synthesis heat. Rows 1 and 4 of the
  table overlap for ages 1-3.

## 4. Seasonal FMR, thermoregulation and the blubber cycle

**Measured:**
- Captive Freja's doubly-labelled-water FMR varied only 1-14 % between December, August and
  February. Captive respiration rates were 9-12 % lower in warm months (Rojano-Donate et al. 2018) [F].
- Wild tags covered March to November with no temporal pattern in FMR [F]. Dec-Feb is not measured
  in the wild.
- Intake is not FMR. Captive intake rises from mid-July, peaks in mid-November more than 50 % above
  the minimum, and is lowest in April [F]. Lockyer et al. (2003) [F]:
  - body weight rises from October, peaks in January and stays through winter;
  - it then "declin[es] rapidly in around April";
  - intake increases preceded weight gains.
- Rations at both captive sites were adjusted by keepers, so they are not voluntary [F].
- Wild adults are thinnest late summer to early autumn and thickest winter-spring. Juveniles show the
  same shape, more strongly (Siebert et al. 2022, via `mammals_copepods.md`) [F there].

**Winter thermoregulation [J]:**
- The measurements bound it to roughly +5-7 % of the monthly bill in Dec-Mar and -5-7 % in Jun-Sep.
- The annual net is about zero. The winter part falls in the fat season, so it has the wrong sign to
  produce a summer lean season.
- Gallagher et al. (2021, DEB-IBM, inner Danish waters) predict higher FMR in cold months. That is
  model output, not a measurement [F].

**Blubber cycle as a set point:**
- The captive summer-to-winter swing is +7 % (F05), +12 % (M06), 4-8 kg (Freja) and 1-3 kg (Eigil),
  with lean mass stable. That is ~70-120 kg blubber per tonne = ~2 300-4 000 MJ/t stored in
  Aug-Jan and released Mar-Jul [J].
- The loss of the round trip is not measured.
  - A lipid-to-lipid conversion of ~0.9-0.95 gives 0.15-0.3 %/yr [J].
  - Harwood et al.'s DEB values give 1.1-1.8 %/yr [J]: 55 MJ per kg of reserve built in the build
    period, 35 MJ/kg yielded in the spring draw-down, so ~20 MJ lost per kg cycled [F for the
    parameters]. These are model parameters, not measurements. Their 20 MJ/kg yield applies to
    fasting in the build period, not to the seasonal draw-down.
- This is a cost that comes with a seasonal reserve target, not a deficit. The model's flat fill of
  0.97 pays none of it.

**Calibration uncertainty, not a missing cost:**
- The wild FMR rests on a constant tidal volume. "Wild porpoises could potentially have FMRs that are
  up to 45 % higher" (Rojano-Donate et al. 2018) [F, quoted via page fetch]. The library comment
  says +30 %.
- A representative 40 kg porpoise has an FMR of 15 MJ/day = 0.375 MJ/kg/day (Rojano-Donate et
  al. 2024) [F].
- Wild adult variation was "partly explained ... particularly within adults by their reproductive
  status" [F]. So part of the reproductive overhead may already sit in the 21.7 MJ/day anchor
  (n = 5, reproductive states not given).

## 5. Time budget and diel limits

**Measured** (Rojano-Donate et al. 2024; 20 DTAGs, Kattegat and Belt seas, Apr-Nov; both sexes; 376 h) [F]:
- 65 % of time diving.
- 62 % of time in foraging dives (37 % pelagic, 25 % bottom), with the dive cycle as the unit.
- ~2000 prey-capture attempts per 24 h.
- Buzz rate 48/h by day and 142/h at night.
- 72-75 % of capture attempts at night.
- More bottom feeding in summer, "when nights are 6 to 7 hours long".
- Non-feeding dives are "likely related to traveling, nursing, or sleeping".
- Hunting raises FMR by < 17 % (post-dive respiration) or < 11 % (20-min bins) over non-feeding dives.
- Foraging efficiency ~9x the marginal cost.
- The authors' conclusion: hunting is cheap "but it requires porpoises to spend a large proportion
  (>60 %) of their time foraging".

**Flexibility:** lactating females in Yasui & Gaskin's budget extend foraging by ~5 h/day [A].
There is no measured upper limit on foraging time. 62 % is what animals do, not a proven ceiling.

**In the model [J]:**
- The eat share is the time budget, by the convention in `Daggdjurens attackrater/summary.md`.
- The trained porpoises eat in 94 % of ticks, ~1.5x the field share.
- Capping the eat share at ~0.6-0.7 would cut potential intake by ~25-35 %.
- It would also lower the bill by ~9-12 %, because the remaining time is billed at rest: 0.62 x 90 +
  0.38 x 60 = 78.6 MJ/t/tick against ~89.3 now.
- With the model's T = 1 ration of 13.9 % BM/day, that still leaves ~1.8x break-even.

**Diel:**
- Day length at 58.1 N is ~18 h at midsummer and ~6 h at midwinter [J].
- The porpoise pairs have no light term. The library a is the 0.5 day + 0.5 night mean of a pair
  whose night term is ~14x the day term (`Daggdjurens attackrater`) [J there].
- A day-length-weighted a would be lowest in May-July, the lactation months.
- At the box mean the pair is saturated (a h B >> 1), so this binds only in cells with low
  planktivore density (half-saturation ~0.03 t/km2 at the mean a).

## 6. Other candidates

- **Disease and parasites.** About two-thirds of infectious-disease deaths are in poor or emaciated
  animals (`mammals_and_seabirds.md`). No energetic cost per tonne was found. Not quantified.
- **Prey quality season.**
  - Herring and sprat are leanest in Q1, so the prey mass needed varies by up to ~10 % across
    quarters at a fixed energy need (Andreasen et al. 2017, via `porpoise_winter.md`).
  - In the model the planktivores' energy as prey follows their own reserve (prey_includes_reserve,
    set point 271). That is a prey-side seasonality already present, and was not re-checked here.
- **Ageing.** Captive annual caloric intake fell by 20 % over nine years in two old females
  ("potentially related to ageing"; Rojano-Donate et al. 2018) [F]. Not relevant at population scale.
- **Anthropogenic disturbance.** Excluded by design (no baseline cost).

## 7. Timing test [J]

- The wild cycle:
  - thinning from March-April;
  - low July-September (adults) or late summer to early autumn (Siebert);
  - fattening Oct-Jan.
- Missing reproductive costs by month, pooled:
  - gestation peaks Apr-May at < 0.7 % of the monthly bill;
  - lactation transfer and calf costs run Jun-Jan at ~1-3.7 %.
- So reproduction cannot start the March decline. It adds ~1-4 % to the pool's summer-autumn bill
  and ~30-40 % to a lactating female's.
- Juveniles, which have no reproductive costs, show the strongest cycle. Captive non-reproductive
  animals show it on keeper-set rations (supporting evidence only).
- Conclusion: the field lean season is mainly the low of an insulation set point (cf. Harwood et al.
  2020, who model a target body condition of 0.24 from 1 July to 15 September and 0.35 in
  December-February). Reproduction adds a female-specific draw on top.

## 8. Gaps

- No measurement of porpoise milk yield, of calf FMR below 26 kg, or of wild FMR in Dec-Feb.
- Full texts not obtained:
  - Gallagher et al. 2018 (no OA);
  - Yasui & Gaskin 1986 (abstract via OpenAlex);
  - Lockyer 2007, J. Mar. Biol. Assoc. UK 87: 1035, which likely holds porpoise energy budgets for
    pregnancy and lactation (no OA);
  - Blanchet et al. 2008 (no OA; abstract only);
  - Read 1990 body condition (snippet only);
  - Koopman 1998.
- The Rojano-Donate 2018 full text was read through a page fetch, not the PDF. Its Table 2
  (per-animal mass and FMR) is image-only, so the exact allometric coefficient was not obtained.
- The rehabilitated-calf intake (311 kcal/kg/day) rests on a search snippet of a conference abstract
  (vin.com, page did not load).
- The pregnancy rates in the IJsseldijk table are from mature-female samples of stranded and bycaught
  animals: Dutch rates are lowered by disease, and the Kattegat-Skagerrak value comes from older
  sampling.
- The life-table survivals are judgement.

## 9. References

- Andreasen, H., Ross, S.D., Siebert, U. et al. 2017. Diet composition and food consumption rate of harbor porpoises (*Phocoena phocoena*) in the western Baltic Sea. Mar. Mamm. Sci. 33: 1053-1079. https://repository.library.noaa.gov/view/noaa/52475 [S via `porpoise_winter.md`]
- Blanchet, M.-A., Nance, T., Ast, C., Wahlberg, M. & Acquarone, M. 2008. First case of a monitored pregnancy of a harbour porpoise (*Phocoena phocoena*) under human care. Aquat. Mamm. 34: 9-20. doi:10.1578/AM.34.1.2008.9 [A]
- Gallagher, C.A., Grimm, V., Kyhn, L.A., Kinze, C.C. & Nabe-Nielsen, J. 2021. Movement and seasonal energetics mediate vulnerability to disturbance in marine mammal populations. Am. Nat. 197: 296-311. doi:10.1086/712798 [F] (`papers/`)
- Gallagher, C.A., Stern, S.J. & Hines, E. 2018. The metabolic cost of swimming and reproduction in harbor porpoises (*Phocoena phocoena*) as predicted by a bioenergetic model. Mar. Mamm. Sci. 34: 875-900. doi:10.1111/mms.12487 [A]
- Harwood, J., Booth, C., Sinclair, R. & Hague, E. 2020. Developing marine mammal Dynamic Energy Budget models and their potential for integration into the iPCoD framework. Scottish Marine and Freshwater Science 11(11). https://tethys.pnnl.gov/sites/default/files/publications/Harwood_et_al_2020.pdf [F]
- Hin, V., Harwood, J. & de Roos, A.M. 2019. Bio-energetic modeling of medium-sized cetaceans shows high sensitivity to disturbance in seasons of low resource supply. Ecol. Appl. 29: e01903 [S via Harwood 2020; title and volume from memory, not verified]
- IJsseldijk, L.L., Hessing, S., Mairo, A. et al. 2021. Nutritional status and prey energy density govern reproductive success in a small cetacean. Sci. Rep. 11: 19201. doi:10.1038/s41598-021-98629-x [F] (`papers/`)
- Learmonth, J.A., Murphy, S., Luque, P.L. et al. 2014. Life history of harbor porpoises (*Phocoena phocoena*) in Scottish (UK) waters. Mar. Mamm. Sci. 30: 1427-1455. doi:10.1111/mms.12130 [S via Harwood 2020]
- Lockyer, C. & Kinze, C. 2003. Status, ecology and life history of harbour porpoise in Danish waters. NAMMCO Sci. Publ. 5: 143-175. doi:10.7557/3.2745 [F] (`papers/`)
- Lockyer, C. 2007. All creatures great and smaller: a study in cetacean life history energetics. J. Mar. Biol. Assoc. UK 87: 1035-1045. doi:10.1017/S0025315407054720 [A]
- Lockyer, C., Desportes, G., Hansen, K., Labberte, S. & Siebert, U. 2003. Monitoring growth and energy utilisation of the harbour porpoise in human care. NAMMCO Sci. Publ. 5: 107-120. doi:10.7557/3.2743 [F] (`papers/`)
- McLellan, W.A., Koopman, H.N., Rommel, S.A. et al. 2002. Ontogenetic allometry and body composition of harbour porpoises (*Phocoena phocoena*) from the western North Atlantic. J. Zool. 257: 457-471. [S via Harwood 2020 and `mammals_copepods.md`]
- Merck/MSD Veterinary Manual, Nutrition and nutritional diseases of marine mammals (milk fat 46 %). https://www.merckvetmanual.com/exotic-and-laboratory-animals/marine-mammals/nutrition-and-nutritional-diseases-of-marine-mammals [S, search snippet]
- Murphy, S. et al. 2015. Reproductive failure in UK harbour porpoises. PLoS ONE 10: e0131085. doi:10.1371/journal.pone.0131085 (downloaded to `papers/`; used only via `mammals_and_seabirds.md`)
- Pullar, J.D. & Webster, A.J.F. 1977. The energy cost of fat and protein deposition in the rat. Br. J. Nutr. 37: 355-363. doi:10.1079/BJN19770039 [A/S]
- Read, A.J. 1990. Estimation of body condition in harbour porpoises, *Phocoena phocoena*. Can. J. Zool. 68: 1962-1966. doi:10.1139/z90-276 [S]
- Rojano-Donate, L., McDonald, B.I., Wisniewska, D.M. et al. 2018. High field metabolic rates of wild harbour porpoises. J. Exp. Biol. 221: jeb185827. doi:10.1242/jeb.185827 [F via page fetch]
- Rojano-Donate, L., Teilmann, J., Wisniewska, D.M. et al. 2024. Low hunting costs in an expensive marine mammal predator. Sci. Adv. 10: eadj7132. doi:10.1126/sciadv.adj7132 [F] (`papers/`)
- Siebert, U. et al. 2022. Variation of blubber thickness for three marine mammal species in the southern Baltic Sea. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9726720/ [F via `mammals_copepods.md`]
- Sveegaard, S. 2011. Spatial and temporal distribution of harbour porpoises in relation to their prey. PhD thesis, Aarhus University / NERI. https://www2.dmu.dk/pub/phd_sign.pdf [S via `porpoise_winter.md`]
- Vancouver Aquarium harbour porpoise calf case report ("Daisy"), IAAAM proceedings. https://www.vin.com/doc/?id=4473858 [S, snippet only]
- Winship, A.J. 2009. Estimating the impact of bycatch and calculating bycatch limits to achieve conservation objectives as applied to harbour porpoise in the North Sea. PhD thesis, University of St Andrews. [S via Harwood 2020]
- Yasui, W.Y. & Gaskin, D.E. 1986. Energy budget of a small cetacean, the harbour porpoise, *Phocoena phocoena* (L.). Ophelia 25: 183-197. doi:10.1080/00785326.1986.10429749 [A]
