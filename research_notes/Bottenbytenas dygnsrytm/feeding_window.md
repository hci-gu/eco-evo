# Feeding window on bed prey: the predator side (B2, track 1; 2026-12-01)

Research only. Nothing in the library, code, tests, AGENTS.md or the resume was changed. Scripts in
`scripts/` (run with `python3 -I`), printed output in `tables/`, downloads in `papers/predator/`
(untrusted, not for commit; `papers/predator/README.txt` says where every full text lies).

Grades: [F] full text read; [A] abstract only; [S] secondary; [D] derived here (script or
arithmetic shown); [J] judgement. Lab or field, temperature and season are given with each number.

## Question

The model's benthivores and whiting are satiated all year. Their potential intake is 1.89x and 1.78x the
field ration. Wild fish eat 0.22-0.53 of lab Cmax.

Hypothesis: a FEEDING WINDOW, set by when bed prey are available, limits the daily ration. Gastric
evacuation runs all day and the stomach buffers 1-4 days of meals.

Questions:
- Does a window of W per day limit the ration below Cmax, and by how much?
- What does the predator-side field record say about windows, meal sizes, fill rates and how full
  stomachs get?

This note re-examines the claim in "Födonivå och mättnad i fält" that "a time window cannot explain
it because the stomach buffers 1-4 days of meals".

## Bottom line

1. **The buffer claim is right, but only conditionally.** A window lowers the ration only when the
   intake rate INSIDE the window is low.
   - Model [D]: with gastric evacuation all day and a satiation meal that takes T_e = 48-120 h to
     empty, a fish that can fill its stomach inside the window eats 0.8-1.0 of demand-feeding Cmax
     for any W from 0.1 to 0.6. This holds for square-root, power 0.37, linear and exponential
     evacuation.
   - The same model shows the converse. When r W < ~0.7, where r is the in-window intake rate in
     units of the Cmax rate, the ration is exactly r W. The stomach plays no role there.
   - Field shares of 0.22-0.53 therefore need r = 0.4-2.6 x the Cmax rate inside a window of 0.2-0.6
     (table 5). That is an encounter-limited rate, close to the gut's own rate. It is not a
     gut-limited one.
2. **Field data: in-window rates up to about twice the Cmax rate, and no series shown to be
   stomach-limited.**
   - Dense prey:
     - Whiting on a sandeel ground ate about two thirds of their food in a 10-h night window
       (Mergardt & Temming 1997 [F]) and reached 0.6-1.1 of the lab maximum [D]. The in-window rate
       was 1.1-1.6 x the Cmax rate, and 0.4-0.6 outside the window, so this was not a strict window.
     - At the Temming 2004 hotspot the rate was ~2.3x [D, partly J]. Here r W was about 0.5-0.8.
   - Both dense-prey series lie BELOW the stomach limit for their own W (~0.9/W = 2.1 and 2.9), so
     their rations are r W, not gut-limited.
   - Sparse prey:
     - whiting inside the Temming box: <= 0.31 of the lab maximum, r <= 1.0 [D];
     - Rindorf & Gislason 2005: 0.09-0.35 [F, prior note], r ~0.3-1.8 if eaten in dawn and dusk
       windows [D/J];
     - Gairloch whiting, dab and plaice: 0.38-0.47 of a fitted gut ceiling [D].
   - Field in-window rates therefore span ~0.3-2.3 x the Cmax rate [D/J]. The upper half, r > 1, is
     a rate that a per-tick ceiling with no gut cannot represent.
   - Field stomachs are seldom full. The 90th percentile is 2-4 % BW against satiation meals of 5-8 %
     BW on fish, and only 1-7 % of cod and whiting stomachs hold more than 5 % BW [D]. Kattegat dab
     average 0.2-0.6 % BW against a 1.7-2.8 % BW lab satiation meal [F].
   - One disputed record: sea-loch haddock feeding mainly at midnight reach 0.82-0.89 of a fitted
     linear gut ceiling (Dobby 1995 [D on F]). Other estimators on the same data give 0.13-0.65, and
     Hall 1987 gives 0.15-0.22 [A].
3. **Judgement [J].**
   - A prey-availability window does not by itself explain 0.22-0.53. What sets the level is the
     in-window encounter.
   - The window sets WHEN the fish feed (bed prey at night, fish prey at dawn and dusk). It sets HOW
     MUCH only together with an in-window rate near the gut rate.
4. **What this means for the engine [J].**
   - The engine has no gut, and its per-tick ceiling is the Cmax rate. A window implemented as in
     resume 329 (a and the ceiling both x (1 - r)) cuts a saturated pair to W x its ceiling. A real
     fish with the same saturating encounter would get 0.8-1.0.
   - At the group level the cut is diluted, because the uncut pairs compensate under shared handling.
     In 329.3 a 0.50 cut on the bed pairs moved the benthivore ration only from 6.8 to 5.6.
   - Such a window would hit the field number for the wrong reason, and only while the field
     in-window rate happens to be about 1x the ceiling rate.
   - A dark_ratio-type factor on a alone does almost nothing on a saturated pair: x = a h B >> 1, so
     the ceiling still binds.
   - The faithful route is a diel availability on the bed pairs' a (the timing), together with an
     in-window encounter level that is not saturated (x ~ 1; the exposure factor e of earlier notes).
   - Adding a gut, or raising the in-window ceiling to the stomach fill rate, would undo any window
     whose in-window encounter stays saturating.

## Key numbers

| # | Quantity | Value | Species, conditions | Grade | Source |
|---|---|---|---|---|---|
| 1 | Intake timing, whiting on sandeel | one peak 22:00-24:00, minimum 08:00-10:00; best fit 67 % of intake between 17:00 and 03:00 (normal times, SD 5 h); equally well fitted by two narrow peaks, 20:00 (75 %) and 02:00 (25 %) | 25-30 cm, N North Sea 57.5 N, 30 May-1 Jun 1992, 7.9 C, 23 hauls | F | Mergardt & Temming 1997 |
| 2 | Sandeels per whiting stomach | 0: 22.3 %; 1: 57.4 %; 2: 18.8 %; 3: 2.3 %; 4: 0.1 % (n 690); mean content 5-10.5 g, no diel trend | same | F | same, Table 2, Fig. 2 |
| 3 | One modal 14 cm sandeel | 12.9 g = 5.8 % BW (224 g lab fish) or 8.1 % BW (160 g, L-W fit) = 3.0 d of the lab maximum ration | same | D | eq. 7; `field_rates.py` A |
| 4 | Whiting ration on the sandeel ground | 0.59-0.74 Wmax (Mergardt b 0.37 model); 0.67-1.28 (Andersen model, sandeel E 4-6 kJ/g) | same | D | `field_rates.py` A |
| 5 | Implied in-window rate | 1.1-1.6 x Wmax/24 h inside 17:00-03:00; 0.4-0.6 outside | same | D | same |
| 6 | Whiting, buried 0-group sandeel | stomach contents rise all night to a maximum mean ~3 g before dawn; box mean 0.50 g vs 2.58 g outside | 25-30 cm, 54.9 N, 18-22 Jul 1996, 9.0 C | F | Temming et al. 2004 |
| 7 | Same, as rations | hotspot ~0.7 Wmax (night intake ~3.3 g, in-window rate 2.3 x Wmax/24 h; the 0.5 g start of the rise is the box's all-hours mean, J); inside the box <= 0.31 Wmax, r <= 1.0 | same | D, partly J | `field_rates.py` B |
| 7b | Rindorf & Gislason in-window rate | 0.26-1.84 x Wmax/24 h for intake 0.09-0.35 in a dawn + dusk window of 0.19-0.34 (window judged) | whiting, early Sep | D/J | `field_rates.py` B2 |
| 8 | Sea-loch feeding timing (fitted dynamic stomach model) | dab and plaice: by day, morning and 17-21 h peaks, very low at night; whiting: early morning only; haddock: low all day, short very high peak around midnight | Loch Gairloch, W Scotland, 27 Jul-7 Aug 1989, ~13 C | F | Dobby 1995 thesis (data of Hall et al. 1995) |
| 9 | Same, rations / gut ceiling (24 x fitted linear digestion rate) | dab 1.7 % BW/d = 0.38; plaice 4.5 = 0.45; whiting 1.7 = 0.47; haddock small 4.1 = 0.89, large 3.7 = 0.82. Other estimators on the same data (Table 8.3, negatives kept) give haddock 0.13-0.65: disputed | same | D on F | `field_rates.py` C |
| 10 | Wild haddock vs lab maximum (food always present in the lab) | 0.15-0.22; lab haddock ate ~75 % by day with a dusk peak; dab mainly at night | lab + literature field rations | A | Hall 1987 (via prior note) |
| 11 | Whiting intake / Wmax, by station | 0.09-0.35; fish prey eaten in dawn and dusk peaks, little at midday or in darkness | N North Sea, early Sep, 8-17 C | F | Rindorf & Gislason 2005 (prior note) |
| 12 | Whiting appetite return | feeding resumes at ~40 % stomach fill, about every 21 h on demand feeders; ad lib 3.41 % BW/d | lab | S | Seyhan, Grove & King 1998 (abstract via search) |
| 13 | Fresh-food probability vs fill | depressed when partly digested food is present; meal size unchanged | whiting, N North Sea, 1988-89 | S | Rindorf 2002 (abstract and citing text) |
| 14 | Dab satiation meal and emptying | single satiation meal 1.7-2.8 % BW; linear emptying, 49 h at 7.5 C and 30 h at 10.5 C; fed to satiety once per 24 h: 2.23 % BW/d mean (0-7.5), high days followed by low ones | lab, Sound (Oresund) dab 120-220 g | F | Bagge, Nielsen & Steffensen 1995 |
| 15 | Dab stomach content in the field | mean 0.2-0.6 % BW, about 0.1-0.3 of a satiation meal | S Kattegat 1987-91, Mar/May/Nov, 5928 stomachs | F | same, sec. 5.4 |
| 16 | T_e (hours to empty a satiation meal) | cod 40 cm, fish prey 2-5 % BW: 48-76 h; armoured benthos 82-130 h (7.5 C); whiting 30 cm 5 % BW: 80 h; whiting 7 g sandeel at 7.9 C: 79 h; whiting 21 h to 40 % fill: T_e ~57 h (square root); dab 49 h | lab models at 7.5-8 C | D on F/S | `../Födonivå och mättnad i fält/tables/B_evacuation_stdout.txt`; Mergardt Table 4; Seyhan [S]; Bagge |
| 17 | Field stomach upper tail (single fish, empty stomachs included) | 90th percentile, % BW: cod North Sea/Skagerrak Q1 2.8-4.1, Kattegat 2.5-3.6, Baltic Q1-Q2 1.9-3.1 (Q3 5-17); whiting North Sea 2.2-4.0. Share above 5 % BW: cod 2-6 % (Baltic Q3 10-20 %); whiting North Sea 1-7 % | ICES stomach database, 1963-2025 | D | `ices_diel_capacity.py` 1 |
| 18 | Lab satiation meals, 1-group cod | 2.8 % BW on crabs, 9.1 % on Crangon, 17.8 % on plaice | lab | F | Arnott & Pihl 2000 (via "Magtömning och energitak") |
| 19 | Diel stomach content, Baltic cod (ICES database) | Q3: 4.3-4.4 % BW in 18-24 h hauls vs 1.8-2.3 % by day; Q2 slightly higher at night (1.1-1.4 vs 0.8); Q1 flat (~1.0) | Baltic, ~110 000 single-fish records, mostly daytime survey hauls | D | `ices_diel_capacity.py` 2 |

## Diel series per species

Most records were compiled in "Mättnad året runt"/diel_feeding.md. Only the new and quantitative
points are added here.

**Whiting** (best documented).
- Bed prey and buried sandeel are taken at night, krill at dawn and dusk, and fish prey and shrimp by
  day. Sources: Rindorf 2003 [F]; Temming 2004 [F]; Pedersen 2000 [A], where pelagic whiting fed at
  night and demersal whiting by day.
- **New [F], Mergardt & Temming 1997, the one evacuation-corrected series.**
  - It back-calculates each sandeel's ingestion time from its digestion state.
  - Intake peaks at 22:00-24:00, with the minimum at 08:00-10:00. About two thirds of the food is
    eaten in a 10-h evening-to-night window.
  - Each meal is a whole sandeel of ~13 g, i.e. ~6-8 % BW and three days of the lab maximum. Most fish
    hold exactly one; 21 % hold 2-4.
  - Mean contents (5-10.5 g) are about the same as Rindorf's lab "maximum sustained" content (9.6 g at
    27.5 cm). The ration is 0.6-1.1 of the lab maximum [D].
  - This is the clearest demonstration in the region that a night window on dense prey does not hold
    the ration low.
- **Dobby 1995 (Loch Gairloch, July-August, ~13 C).** Whiting fed in the early morning only and reached
  0.47 of the gut ceiling [D].

**Haddock.**
- Feeding times: night on sandeel (Temming 2004 [F]; Hall et al. 1995 / Dobby 1995 [F], a short very
  high midnight peak); polychaetes and isopods in the morning and from noon to after sunset (Albert
  1995 [A]).
- Ration: the Gairloch haddock's ration, all but in that midnight peak, was 0.82-0.89 of the fitted
  linear gut ceiling [D]. This rests on a linear digestion model; other estimators on the same data
  differ x2-4 (Dobby Table 8.3 [F]).
- Hall 1987 [A] puts wild haddock at 0.15-0.22 of lab capacity. The two sources disagree, which says
  more about the evacuation model than about the window.

**Cod.**
- Invertebrates are eaten at night and fish by day (Adlerstein & Welleman 2000 [A/S]). Barents cod
  feed on capelin at dawn (Skaret 2020 [F]).
- ICES database, Baltic cod [D, supporting only]:
  - Q3 stomachs are about twice as full in evening and night hauls (18-24 h: 4.3-4.4 % BW) as in day
    hauls (1.8-2.3 %).
  - Q2 shows a weak night excess, and Q1 is flat.
  - Night hauls are few (n 44-450 per bin, against thousands by day). The database was not designed
    for diel work, and the time zone is unstated.
- No evacuation-corrected diel ration exists for cod in the region (gap).

**Plaice.**
- Feeding times:
  - Gairloch: day feeders with morning and 18-21 h peaks and very low night intake. Ration 4.5 % BW/d,
    0.45 of the fitted gut ceiling [D on F].
  - Thijssen et al. 1974 [A]: no feeding between dusk and dawn on a sandy beach.
  - Basimi 1978 thesis [A]: feeding "considerably synchronised", with clear feeding peaks and pauses
    in February, March and November.
- ICES database: North Sea plaice are 97 % empty in Q1 and 60-65 % in Q3 [D]. The winter gap is
  seasonal, not diel.

**Dab.**
- Feeding times disagree between settings: by day with morning and evening peaks in Gairloch
  (Dobby [F]), but mainly at night in Hall 1987's lab (with food always present) [A].
- Ration: Gairloch 1.7 % BW/d = 0.38 of the gut ceiling [D]. Kattegat field stomachs hold 0.1-0.3 of
  a lab satiation meal [F].

**Long rough dab.**
- Ntiba & Harding 1993 [A] report a diel feeding pattern, but the timing is not in the abstract. The
  year-round maximum is April-August, when over 85 % of fish are feeding.
- The ICES 1991 records are regurgitated in about half the cases [D, prior note], so they are not
  usable for diel work.
- Timing gap.

**Witch.** No diel series found (searched; gap). Witch eat mainly polychaetes in the NW Atlantic [S].

**Season.** Every evacuation-corrected or modelled diel series is from May-September. No winter diel
ration exists for any of these species (gap, as in diel_feeding.md).

## Stomach model [D]

`scripts/stomach_window.py`, output `tables/stomach_window_stdout.txt`.

**State.** S, in units of a full stomach (a satiation meal).

**Evacuation, all 24 h.** dS/dt = -k S^b, with b one of:
- 0.5, square root (Andersen gadoid model; Temming & Herrmann cod) [F/S];
- 0.37 (Mergardt & Temming whiting, total content, CI 0.18-0.55) [F];
- 0, linear (Bagge dab) [F];
- 1, exponential, matched to the same full-stomach rate.

k is set from T_e, the hours a full stomach takes to empty.

**Ingestion.**
- The fish eats at rate r only inside one contiguous window of W x 24 h, and only while hungry.
- It becomes hungry at S <= f_r and stops at S = 1.
- f_r = 0.4 is the whiting refeed threshold [S]; f_r = 1 is pure top-up.

**Denominators.**
- Cmax_cont: demand feeding with food always present (W = 1, instant fill).
- Cmax_bj: hand-fed to satiation once a day, 5 days in 7. This is a judged middle value of the
  protocol behind the library's gadoid ceilings (Björnsson 2001: 6 or 3 days a week).
- r is given in units of Cmax_cont / 24 h, so r = 1 is "eating at the lab maximum rate".

**Check.** At f_r = 1 and r = inf the square-root runs reproduce the closed form
F = 1 - (1 - W)^2 x 12 / T_e to three decimals. T_e 24 h, W 0.17 gives 0.655, as in the old
gut_buffer_window.py.

**Parameters.**
- Measured:
  - T_e: 48-80 h for gadoids and dab at 7.5-8 C on fish or soft prey; 82-130 h on armoured benthos.
  - b: the four model shapes above.
  - f_r = 0.4 (whiting; secondary).
- Judged:
  - Item size m relative to capacity. A sandeel is ~1.3 of Rindorf's Smax for 27.5 cm whiting [D],
    but that Smax is a sustained mean content, not a capacity.
  - The 5-of-7-day schedule. It is a middle value: Björnsson 2001 fed groups 6 or 3 days a week.
  - W: no field measurement exists for bed prey. Mergardt's 10-h window and the night lengths at 58 N
    (5.8-17.5 h) give the range.
  - r: the field rates are derived [D] from three series only.
  - Whether wild fish follow a strict refeed threshold.
  - The once-daily lab protocol, including how much fish eat after unfed days.

### Results (ration / Cmax_cont; ration / Cmax_bj in brackets)

Whiting, square root, T_e 57 h, f_r 0.4:

| r \ W | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
|---|---|---|---|---|---|
| inf (stomach-limited) | 0.97 [1.27] | 0.97 [1.27] | 0.97 [1.27] | 0.97 [1.27] | 0.97 [1.27] |
| 4 | 0.80 [1.05] | 0.96 [1.27] | 0.99 [1.30] | 1.01 [1.32] | 1.01 [1.33] |
| 2 | 0.40 [0.53] | 0.60 [0.79] | 0.80 [1.05] | 1.00 [1.31] | 1.01 [1.33] |
| 1 | 0.20 [0.26] | 0.30 [0.39] | 0.40 [0.53] | 0.50 [0.66] | 0.60 [0.79] |
| 0.5 | 0.10 [0.13] | 0.15 [0.20] | 0.20 [0.26] | 0.25 [0.33] | 0.30 [0.39] |

**Other parameter sets with r = inf** (the full tables are in the stdout file):

| Case | Ration / Cmax_cont for W 0.1-0.6 |
|---|---|
| Pure top-up, T_e 57 h | 0.83-0.97 |
| Mergardt b 0.37, T_e 80 h | 0.93-1.00 |
| Cod 2 % BW meal, T_e 48 h, top-up | 0.80-0.96 |
| Cod 5 % meal, T_e 76 h | 0.84-0.98 |
| Dab, linear, T_e 49 h | 1.00 |
| Exponential | 0.86-0.98 |
| Lower bound, T_e 24 h (small meals or warm water) | 0.61-0.90 |

In every set, finite r gives r W until the stomach limit is reached.

**In-window rate needed** (table 5). It equals target / W to two decimals, which is the no-gut answer:

| Target | r needed at W 0.2 / 0.3 / 0.4 / 0.5 / 0.6 |
|---|---|
| 0.22 | 1.10 / 0.73 / 0.55 / 0.44 / 0.37 |
| 0.53 | 2.64 / 1.77 / 1.32 / 1.06 / 0.88 |

**Two windows.** A dawn and a dusk window of W/2 each give the same ration as one window of W
(table 4).

**Lab protocols** (table 2).
- Once-daily satiation feeding reaches 0.86-0.98 of demand feeding at T_e 48-120 h with f_r 0.4.
- Björnsson-type 5-of-7-day feeding reaches 0.70-0.93.
- So the library's lab Cmax is itself a ration eaten in a window of minutes. A field fish with a
  window and a high in-window rate could exceed it by 1.05-1.3x (the bracketed values).
- Caveat [J]: the model has no hyperphagia after unfed days, so this gap is an upper bound.

**Discrete items** (table 6; Poisson captures, f_r 0.4, Monte Carlo noise about +-0.03).
- Small items (m <= 0.5 of capacity, i.e. bed prey) give r W up to the stomach limit.
- Whole-meal items (m 1-1.3, a sandeel) cut the ration at high rates. At r 2-4 and W 0.3-0.4 it is
  0.41-0.73, against 0.6-1.0 for continuous intake.
- This "one big meal then wait" effect is a real limit for piscivorous meals. It does not apply to
  polychaetes, small crustaceans or brittle-star arms.

### Re-examination of "a time window cannot explain it because the stomach buffers 1-4 days"

- **What holds.**
  - The arithmetic of gut_buffer_window.py is correct and is reproduced here.
  - Its conclusion is right for the case it framed: an encounter-theory rate 44-266x the ceiling
    rate, i.e. the engine's saturated bed pairs.
  - Armour lengthens T_e (82-130 h on crabs), so bed prey buffer MORE, not less.
- **What needs qualifying.**
  - The buffer is irrelevant whenever the in-window rate is low (r W < ~0.7). The old table's
    "field-implied" rows already showed this (F = r W) but did not state it.
  - The capacity there was expressed as "Smax in days of Cmax". Rindorf's Smax is a mean sustained
    content at ad lib, not a physical capacity. The capacity is the satiation meal (5-8 % BW in
    gadoids on fish; 1.7-2.8 % in dab).
- **The question that actually decides it.**
  - Is the field in-window rate above or below ~0.9/W x Cmax?
  - Every derived series lies below that line: Mergardt 1.1-1.6 at W 0.42, where the line is 2.1;
    the Temming hotspot 2.3 at W 0.31, where it is 2.9; sparse ground 0.3-1.8. So no field series is
    shown to be stomach-limited, and the field rations are r W.
  - What the data do show is r above 1 on dense prey. A fish then eats 0.5-0.8 (whiting, sandeel) in
    a 7-10 h window, which a gut-less per-tick ceiling would cap at W.
  - On average ground r ~0.3-1. There the window and the in-window encounter together set a ration of
    ~0.1-0.4, and the stomach is irrelevant.

## Judgement [J]

1. **A prey-availability window cannot explain 0.22-0.53 on its own.**
   - With the measured evacuation times (T_e 48-120 h), any window from 2.4 to 14 h lets a fish that
     can fill its stomach eat 0.8-1.0 of Cmax.
   - In the field the one well-resolved dense-prey case points the same way. Whiting reached 0.6-1.1
     of the lab maximum while taking two thirds of their food in a 10-h night window (Mergardt &
     Temming 1997). That came from an in-window rate of 1.1-1.6x, not from the gut buffer.
   - No field series is shown to be stomach-limited, so the buffer itself is not yet observed in the
     field.
2. **It can explain the level together with an encounter-limited in-window rate of ~0.4-2.6x the
   Cmax rate.** That is where most field fish sit:
   - stomachs mostly far from full (90th percentile 2-4 % BW, against meals of 5-8 % BW);
   - Kattegat dab at 0.1-0.3 of a satiation meal;
   - whiting at 0.1-0.35 of Wmax at most stations.
   In that regime the ration is r W, and the window and the in-window rate are interchangeable. The
   field data cannot separate a short window at a high rate from a long window at a low rate.
3. **What the model would need.**
   - (a) A diel availability term on the bed pairs: a multiplier on a by light or time, like the
     visual pairs' dark_ratio, with the bed prey's own timing (the prey-side track). This places the
     feeding in time.
   - (b) An in-window encounter that is NOT saturated (x = a h B ~ 1, not 44-266), which sets the
     level. Without (b), (a) does nothing on a saturated pair, because the ceiling binds in every
     tick in which a is above ~1/(h B).
   - (c) Do not cut the ceiling with the window (resume 329's form). In a gut-less engine that makes
     the window act as a time cut on the whole response. It gives W x ceiling regardless of
     encounter, which matches a real fish only when its in-window rate happens to be ~1x the ceiling
     rate.
   - A gut state is not needed while (b) holds. With x ~ 1 the in-window rate is below the ceiling,
     the stomach would not bind, and per-tick intake ≈ the realised encounter.
4. **Effect size [J].** On its own, a diel availability on the bed pairs changes nothing about the
   1.89x / 1.78x potential while those pairs stay saturated. The lever is (b). It is the same lever as
   P1 in "Födonivå och mättnad i fält" (exposure e on a), now with a time structure.

## Gaps

- No evacuation-corrected 24-h ration series for cod, plaice, dab, long rough dab or witch in the
  North Sea, Skagerrak or Kattegat. No winter (Nov-Feb) diel series for any species.
- Not seen in full:
  - Hall 1987 (haddock and dab lab maxima, 0.15-0.22);
  - Hall et al. 1995 (the paper behind Dobby's thesis);
  - Seyhan et al. 1998 (whiting appetite return);
  - Rindorf 2002 (fullness and fresh food; CORE and DTU block automated download);
  - Pedersen 2000 (whiting in situ evacuation, rations 4-10 % BW/d vs 0.4-1.75 % with Andersen's
    model);
  - Adlerstein & Welleman 2000 (cod GAM);
  - Ntiba & Harding 1993 (long rough dab timing);
  - Basimi 1978 thesis (plaice, 3-hourly 24-h series; a 13.6 MB scan, not fetched);
  - Albert 1995 (haddock; OUP blocked).
- No direct field measurement of a feeding-window LENGTH for bed prey. Mergardt's 10 h is for sandeel.
- No field measurement of in-window intake rate other than the three series used here.
- Gadoid stomach capacity has no single measured value. Satiation meals depend on prey type (cod
  2.8-17.8 % BW).

## Files

- `scripts/stomach_window.py` -> `tables/stomach_window_stdout.txt`: closed-form check, lab
  denominators, ration/Cmax vs W and r for seven parameter sets, two windows, r needed for each target,
  discrete items.
- `scripts/field_rates.py` -> `tables/field_rates_stdout.txt`: rations and in-window rates from
  Mergardt & Temming 1997, Temming 2004, Dobby 1995 and Bagge 1995.
- `scripts/ices_diel_capacity.py` (argument: the ICES download directory in "Födonivå och mättnad i
  fält"/data/A_ices_stomach/all) -> `tables/ices_diel_capacity_stdout.txt`: upper tail of stomach
  content and diel content by haul time.
- `papers/predator/`: Unpaywall records, Rindorf 2003 PDF, Dobby 1995 thesis (PDF and text),
  README.txt.

## Sources

- Mergardt N, Temming A 1997. ICES J Mar Sci 54:226-242, doi:10.1006/jmsc.1996.0190 [F] (local copy:
  "../Krillintag och jaktsätt/data/q2_mergardt1997/").
- Temming A, Götz S, Mergardt N, Ehrich S 2004. J Fish Biol 64:1351-1372,
  doi:10.1111/j.0022-1112.2004.00400.x [F] ("../Mättnad året runt/papers/temming2004/").
- Dobby H 1995. PhD thesis, University of Strathclyde (Loch Gairloch data of Hall SJ et al. 1995 J Anim
  Ecol 64:39-62) [F] (papers/predator/dobby1995/).
- Bagge O, Nielsen E, Steffensen JF 1995. ICES CM 1995/I:6 [F] ("../Födonivå och mättnad i
  fält/data/B_vliz275364/").
- Rindorf A, Gislason H 2005. J Exp Mar Biol Ecol 324:1-19, doi:10.1016/j.jembe.2005.04.013 [F, prior
  note].
- Rindorf A 2003. Mar Ecol Prog Ser 249:265-276, doi:10.3354/meps249265 [F, prior note; PDF here].
- Rindorf A 2002. J Fish Biol 61:579-593, doi:10.1111/j.1095-8649.2002.tb00897.x [S].
- Seyhan K, Grove DJ, King J 1998. Fish Res 34:39-45 [S].
- Hall SJ 1987. J Fish Biol 31:479 [A, prior note].
- Pedersen J 2000. J Fish Biol 57:402-416, doi:10.1111/j.1095-8649.2000.tb02180.x [A].
- Ntiba MJ, Harding D 1993. Neth J Sea Res 31:189-199, doi:10.1016/0077-7579(93)90009-H [A].
- Thijssen R, Lever AJ, Lever J 1974. Neth J Sea Res 8 (plaice, sandy beach) [A, marineinfo
  13874].
- Basimi RA 1978. PhD thesis, Bangor (plaice) [A].
- Arnott SA, Pihl L 2000 [F, via "Magtömning och energitak"].
- ICES Stomach Content Database, https://stomachdata.ices.dk, download of 2026-10-26 (ICES data licence)
  [D].
