# Feast and famine: does pulsed food explain wild fish feeding at ~0.4 of Cmax? (2026-12-01)

Research subagent. Research only: nothing in the library, code, tests, AGENTS.md or the resume was changed.
`stomach_meals.md` and its scripts in this folder belong to another agent and were not touched.

**Files.**
- Downloads are in `papers/lit/`, one directory per source (untrusted). Text was extracted with pdftotext only.
- Scripts are in `scripts/`, their stdout in `tables/`:
  - `s0_derivation.py`: the stomach constants;
  - `ff_stomach_sim.py`: pulse structure -> mean intake and the stomach snapshot;
  - `ff_nested_variance.py`: within- vs between-haul variance under regional famine;
  - `ff_sensitivity_extra.py`: whiting without gorging, cod with small frequent meals;
  - `ff_fulltext_numbers.py`: derived numbers for section 8 (the four papers read in full on 2026-12-01).
- No script reads downloaded data.

**Grades.**
- [F] full text read here;
- [F*] full text read in an earlier note (named);
- [A] abstract, or a search engine's abstract snippet;
- [S] secondary (source named);
- [D] derived here;
- [J] judgement.

PROXY marks a non-model species.

**Builds on.**
- `../Cmax för vild fisk/` (summary.md, literature.md, `tables/C_ices_daily_ration_stdout.txt`): the ICES
  single-stomach statistics used as targets below.
- `../Intag under födosök/summary.md`.
- Resume 293 ("Krillens fläckighet") and 331-335.
- `../Mättnad året runt/plateaus.md`, and the Temming 2004 full text in `../Mättnad året runt/papers/temming2004/`.

## Short answer [D/J]

**The answer has two parts.**
- **(a) Wild gadoids wait for food. They do not run on wasted feasts.**
  - Under the brief's definition (food met at gaps longer than the stomach can bridge), cod and whiting do
    feast and fast. Whiting fit ~1 Cmax-day meals every 3-5 days with 46 % empty stomachs. On a rich
    sandeel patch, whiting took one 7 % BW sandeel (~2.7-3.5 Cmax-days) about every 4 days, at
    0.7-0.85 of Cmax (Temming & Mergardt 2002 [F], section 8). That is a rich-patch case, not a
    measurement of the pooled-sample regime.
  - But the meals are not satiating feasts with surplus food left uneaten. Even the large patch meals
    come at about the time the previous one is emptied.
  - The Jensen (variance) loss is therefore ~0-10 % of the gap for cod. For whiting the open branch
    (never gorging) is contradicted by field whiting holding > 10 % BW, up to 19 % BW, on the patch
    (section 8). Whiting therefore joins cod at ~0-10 % [D/J].
- **(b) The gap is mostly low mean availability.** The rate a fish would eat with an unlimited gut,
  averaged over its days, is ~0.2-0.5 Cmax. As the model's quantity, the field per-fish
  X = mean / (1 - mean) is **~0.25-0.6** (large cod ~1.5). The model's cells have X 30-128.

1. **Poisson meal arrival does not lower the mean.**
   - Holling's disc equation is already the renewal-theory mean of Poisson search plus handling (Jeschke et
     al. 2002; Beyer 1998 [A] builds the renewal theory for stomachs; its exact form was not seen).
   - A gadoid stomach makes the cost of meal-level randomness even smaller. It holds G = 4-6 days of Cmax
     when gorged (13-18 % BW) and processes up to phi = 1.6-2.0 x Cmax.
   - Simulated with that stomach, for meals <= 2 Cmax-days: at a mean availability of <= 0.66 Cmax,
     realised intake equals availability within 0-6 %. At availability 1.0 the loss is 5-15 %
     (`ff_stomach_sim`, block 2).
   - With meals of 4 Cmax-days (a gut-filling meal), intake is 0.41 against an availability of 0.50.
2. **Feast and famine lowers the mean only through gaps longer than the stomach can bridge.** It needs
   satiating feasts separated by long empty spells.
   - With in-feast availability equal to the model's X = 30 and feasts of 6 h, a mean of 0.4 needs gaps
     of ~7 days.
   - With feasts of 1-3 days, it needs gaps of ~14 days. The range over the stomach constants is 5-14 days
     (block 3 and the sensitivity block 5).
3. **The field stomach snapshots reject that regime for cod and whiting.** At a field mean of 0.2-0.5,
   satiating feasts separated by week-long famines predict:

   | Statistic | Feast and famine predicts | Field cod | Field whiting |
   |---|---|---|---|
   | Empty stomachs | 0.5-0.75 | 0.165 | 0.46 |
   | P95 of x = evacuation / Cmax | 1.3-1.9 | 0.94 | 0.82 |
   | P(x > 1) | 0.11-0.31 | 0.045 | 0.026 |

   - Regional famines shared by the fish in an area predict a between-haul variance share of 0.34-0.67.
     The field share is 0.12-0.17 (`ff_nested_variance`).
   - The snapshots fit modest meals arriving at multi-day intervals, with no wasted feasts:
     - cod (pooled sample, median ~100 g): roughly daily small meals (~0.25 Cmax-day, ~0.7 % BW) plus
       occasional larger ones. Small meals alone give empty 0.15 but P95 only 0.65; 0.5-1 Cmax-day meals
       every 1.4-2.8 days give P95 0.8-1.0 but empty 0.28-0.41. Untested at the group's ~1.2 kg size,
       where cod >= 50 cm show P(x > 1) 0.19;
     - whiting: about 1 Cmax-day (~3 % BW) every 3-5 days. Temming & Mergardt's 4-day interval
       (2002 [F]) does NOT corroborate this. It belongs to 7 % BW meals (2.7-3.5 Cmax-days) on a
       rich sandeel patch at 0.7-0.85 of Cmax, a meal about 3 times larger in Cmax-days
       (2.3 times in % BW) at about the same interval (section 8).
   - In those regimes realised intake equals mean availability. **The share of the mean-vs-Cmax gap that
     wasted surplus (the Jensen loss) explains is ~0-10 % for cod [D].** The rest is low mean
     availability, as in (b).
   - **Whiting (was undetermined; closed by the update below).** A whiting that meets satiating feasts but never gorges beyond the
     sustained fill S0 (deficit cap 0) matches the snapshot about as well as single meals do. With feasts
     of 6 h at X 30 every ~7 days it gives mean 0.21, empty 0.65, CV 1.57, P95 0.94, P(x > 1) 0
     (`tables/ff_sensitivity_extra_stdout.txt`). In that regime ~80 % of the availability is wasted.
     - Against it: whiting do gorge, with an episodic factor of 1.3-1.9 (Andersen et al. 2021). On a
       sandeel patch they ate 0.6-1.1 of the lab maximum (Temming 2004, via resume 331.3).
     - The field P(x > 1) of 0.026 says gorging occurs but rarely.
     - The whiting share is therefore 0-10 % if feasts are eaten, and up to most of the gap if they are
       not.
     - **Update (full text, section 8): feasts are eaten.**
       - On Temming & Mergardt's sandeel patch, 21 % of whiting held two or more sandeels. Fish with
         two held > 10 % BW, and the maximum was 19 % BW.
       - Against this note's stomach at 28 cm and 7.9 C (S0 5.0 % BW, G 11.7 % BW), that is > 2 S0
         and up to 1.6 G.
       - So the never-gorging branch is contradicted, and whiting joins cod at ~0-10 % [D/J]. The
         gorging is seen on one patch in one season.
4. **The other groups.**
   - Planktivores and mackerel carry food on 85-100 % of fish in the feeding season (Bachiller et al. 2016
     [F]). Their famine is seasonal (months), not days.
   - Bed prey varies most at scales a forager crosses within minutes to hours. In Botany Bay, 75 % of
     the core-to-core variance in total numbers lies at 100 m or less, and 5 % (not significant) between
     locations 1 km apart (Morrisey et al. 1992 [F], PROXY, section 8). Benthic invertivores have few
     empty stomachs. No source shows multi-day famines for benthivores on bed prey.
   - The water column has no data.
5. **For the model [J].**
   - At 1 km x 6 h, mean-field X 30-128 gives realised intake 1.0 (block 1).
   - Pulsing the same availability at the scales the field shows (meals hours apart, km-scale patches,
     regional krill over 10-50 km and weeks) would not bring it to 0.4. The stomach bridges the gaps, and
     the snapshot statistics say the field does not run on wasted feasts.
   - **Feast and famine in the wasted-surplus sense is not the B2 mechanism** (cod; whiting
     too since the full-text update, section 8). What is left is the level of availability per fish-day (encounter, access, time with prey
     present), as the earlier notes found from other directions. In the waiting-for-meals sense, fish do
     feast and fast. That is low availability seen through a stomach.
   - **Caveat on the evidence.** This rests on (i) one appetite rule and the gadoid evacuation model, and
     (ii) ICES samples: mostly small cod, daytime Q1/Q4 hauls, regurgitated stomachs excluded.
     - The excluded regurgitated stomachs bias P95 and P(x > 1) low.
     - The empty share does not have that problem: everted and regurgitated stomachs are excluded rather
       than counted as empty. It is the robust discriminator.

## 1. Measured meal intervals and feeding events

| # | Source | Species, place | Method | Numbers | Grade |
|---|---|---|---|---|---|
| 1.1 | Temming & Mergardt 2002, ICES J Mar Sci 59:782, doi:10.1006/jmsc.2002.1181 (`papers/lit/temming2002/`) | whiting 25-29.9 cm (mean 171.8 g) feeding only on sandeel (mean **12 g = 7 % BW**; the age is not given), small area off the Scottish coast, May-June 1992, 7.9 C; 690 stomachs, 694 sandeels, 24-h fishing (p. 783-785) | double-meal evacuation experiments (Table 2) applied to field stomachs; IBM of 690 fish, 2-h step, 3 wk, one sandeel offered per night (midnight +- 5 h) with encounter probability p, stomach cap 19 % BW (p. 785-786) | Fish with two sandeels: interval **46.5 h mean, 49.4 h median** (< 10 to > 90 h; Fig. 3, p. 787). Whole population, best fit at **p = 0.3 d^-1** (SSQ 5 467; 29 139 at p 0.1 and 36 549 at p 0.7 by the text, p. 787; Table 3 prints 3654 for p 0.7, apparently a dropped digit): mean interval **3.9 d** (SD 1.65; distribution 2-30 d; Table 3 run 3, Fig. 4). Field sandeel counts 0/1/2/3/4: **22/57/19/2/0 %** (p. 787). Appetite-only runs (p 1, refeed below 1-8 % BW) fail: best SSQ 13 106, mean content 56 % of field (Table 3 runs 11-15, p. 788, 792). Intake 3 g/d = **1.7 % BW/d, ~85 % of Cmax** (Andersen pers. comm. ~2 % BW/d; 0.70 of ARV 2003 Wmax on the sandeel basis [D]). Field max **19 % BW**; fish with two sandeels **> 10 % BW**. Site mean content ~4 % BW vs ~1.5 % BW North Sea-wide (Daan 1989; Hislop et al. 1997) (p. 791). The interval equals the evacuation time of one sandeel (p. 789; this note's model: 4.6 d [D]). Total evacuation is not accelerated by a second meal (p. 787) | [F] |
| 1.2 | Mergardt & Temming 1997, ICES J Mar Sci 54:226, doi:10.1006/jmsc.1996.0190 | same whiting | partly digested particles | One feeding peak 22-24 h, minimum 08-10 h | [A] |
| 1.3 | Temming, Götz, Mergardt & Ehrich 2004, J Fish Biol 64:1351, doi:10.1111/j.0022-1112.2004.00400.x (`../Mättnad året runt/papers/temming2004/`) | whiting and haddock on sandeel, 15 x 20 nmi area, northern North Sea, July 1996, 5 days | GOV + grab | Sandeel on a restricted coarse-sand patch; whiting aggregate on it. Empty stomachs by station: whiting **1.6-79.2 %** (stations on the sandeel feeding ground outside the box, mean 10.5 %, vs 49.4 % inside the box); haddock 0-44.8 % (5.3 vs 10.9 %). On the patch, empties fall from > 15 % in the evening to < 3 % by early morning. "The encounter of prey patches would then be the main determinant of the average predator stomach content composition at the meso-macro spatial scale" | [F] |
| 1.4 | Beyer 1998, Ecol Model 114:71, doi:10.1016/S0304-3800(98)00128-8 | > 4000 North Sea whiting, 20-30 cm | Poisson meal encounters, search restarts when the stomach is empty, renewal theory | Reproduces the high frequency of empty stomachs together with a relatively high mean content. Variable (log-normal) meal sizes "substantially reduce" estimated search time, meal size and consumption. Numbers not available | [A] |
| 1.5 | Magnússon & Aspelund 1997, CJFAS 54:876, doi:10.1139/f96-341 | cod on capelin, E Iceland, six length groups | Poisson school encounters; prey per encounter Poisson or negative binomial; ML on capelin counts per stomach | Negative binomial meal size fits, Poisson does not (clumped intake per encounter: one school = one multi-prey meal). Capelin in stomachs tracks local capelin biomass. Meal frequency estimated. Via Temming & Mergardt 2002 p. 791: the mean time between meals is **~80 % of the time needed to digest the meal** | [A]; 80 % [S] |
| 1.6 | Rindorf 2002, J Fish Biol 61:579, doi:10.1111/j.1095-8649.2002.tb00897.x | whiting, 5 North Sea locations | fresh vs digested food | Partly digested food lowers P(fresh food) even when an average meal still fits. Meal size is independent of fullness. ~15 % of fish had severely reduced feeding probability | [A] |
| 1.7 | Seyhan, Grove & King 1998, Fish Res 34:39 (via Rindorf 2002 and Temming & Mergardt 2002 p. 789-791) | 300 g whiting; sprat 1.8 g; demand feeders | lab | Rhythmic feeding ~ every **21 h**; feeding resumes at ~40 % of maximum content. Satiation meal 12 g (**3.9 % BW**); refed 4 h later, taking about the amount evacuated since. Demand-feeder meals averaged 0.8 % BW (pellets). Dab resumes only when empty | [S] |
| 1.8 | Rindorf 2003, MEPS 249:265, doi:10.3354/meps249265 (`papers/lit/upw1/`) | whiting, > 7500 stomachs, 5 locations | round-the-clock prey occurrence | Bed prey eaten mainly at night (4 of 5 locations); free-swimming prey by day. No diel pattern for larger fish prey ("longer digestion time") | [F] |
| 1.9 | Andersen et al. 2021, ICES JMS 78:3615 (via `../Cmax för vild fisk/literature.md`) | Barents cod, 121 877 stomachs; whiting | 99.9th percentile content | "Episodes of gorging and fasting and long periods of empty stomachs on a regular basis". Episodic factor 1.45-2.7 (cod), 1.28-1.92 (whiting). Hyperphagic fish 4-16 % | [F*] |
| 1.10 | Fall & Fiksen 2020, Fish Fish 21:63, doi:10.1111/faf.12415 (`papers/lit/fall2020/`) | Barents cod on capelin | foraging model vs stomachs | Empty stomachs 6.6 % (low-capelin year) and 6.1 % (high). Model stomachs fuller than observed. A heterogeneous prey field "violates the model assumption of simultaneous search". Cited: Icelandic fjord empties whiting 28-47 %, cod 23-30 %, haddock 10-23 % (Jónsdóttir 2017); off Iceland cod 10-13 %; Cape Cod 3 of > 2000 cod empty | [F] (cited values [S]) |
| 1.11 | ICES stomach DB, this project (`../Cmax för vild fisk/tables/C_ices_daily_ration_stdout.txt`) | North Sea + Skagerrak + Kattegat | single stomachs, square-root evacuation | Empty share: cod 0.165 (Baltic 0.37), whiting 0.46 (Baltic 0.74). Haddock n 74 (0.97 empty, unusable). Statistics of x = evacuation rate / lab Cmax in section 3 | [F*/D] |
| 1.12 | Arrington, Winemiller, Loftus & Akin 2002, Ecology 83:2145 (`papers/lit/arrington2002/`) | 254 species, 36 875 fish (mostly tropical and freshwater) | empty stomachs | Mean 16.2 % empty. Diurnal piscivores **35.2 %**, diurnal invertivores **10.5 %**. "Piscivorous fishes seem to be the only trophic group that regularly experience long periods of empty stomachs" | [F] (PROXY) |
| 1.13 | Bachiller, Skaret, Nøttestad & Slotte 2016, PLoS ONE 11:e0149238 (`papers/lit/bachiller2016/`) | Norwegian Sea herring, mackerel, blue whiting, May and July 2005-10 (place PROXY for the box) | feeding incidence FI (% non-empty), stations | Herring FI 69-100 % (mostly 89-100). Mackerel 84-100 %. Blue whiting 15-100 % (Coastal water 15-44 %). No empty herring in cold Arctic water except July 2009. SFD SD/mean ~0.5-1.6 | [F] |
| 1.14 | Bestley et al. 2008, J Anim Ecol 77:1223, doi:10.1111/j.1365-2656.2008.01437.x (`papers/lit/bestley2008/`) | 19 age-3 southern bluefin tuna, FL 99 cm (93-111), south Indian Ocean, 1998-2000 (PROXY for mackerel; endotherm) | visceral-warming archival tags, 4-min sampling, 6221 fish-days; meal size from time to peak warming, pilchard calibration, so intake is a **relative index** (p. 1224-1225) | 5194 feeding events. Feeding on **76.3 ± 5.8 % of days** (63.5-84.9); 0.89 feeds/d; 1.17 per feeding day; distinct multiple feeds on 12.7 % of days. Mean feed 0.85 kg (~4.3 % BW [D]); intake 0.75 kg/d = **3.8 ± 0.5 % BW/d** (Table 1, p. 1226, 1230). A warming event lasts 18.5 h, about the gastric evacuation time. Median between feeds 18.7-24.1 h; minimum 40 min. Dawn 58.2 %, day 26.0 %, night 5.7 % (p. 1226). Non-feeding days 24.0 %; 30.5 % of these lie in fasts of **5-24 d** (428 d, 54 fasts, 17 of 19 fish; 7.2 % of all days [D]). **99.5 %** of fasting days at SST > 15 C; 87.8 % on tortuous track sections, i.e. residency (p. 1229). Authors: "a predator aiming to fill its stomach once per day, and feeding rapidly to satiation when the opportunity arises" (p. 1230-1231); the fasts "may indicate alternative motivations for residency". Time in a 2-10 degree square does not predict feeding success (Table 4). No Cmax is given | [F] (PROXY) |
| 1.15 | Hall 1987, J Fish Biol 31:479 (via `../Vilans avkastning/lit_activity_budgets.md` [A] and a search snippet) | haddock, dab (Loch Gairloch) | demand feeding + field stomachs | Haddock ~75 % of food by day, dusk peak; wild haddock at "15-22 % of their maximum capacity"; dab mainly at night | [S] |
| 1.16 | Fish feeding telemetry | cod, haddock, flatfish, whiting, saithe, herring, mackerel | jaw / acceleration / stomach-temperature or pH tags | **None found** for a model species. The only fish-feeding tag series found are tuna (endothermic, #1.14). Accelerometer feeding signatures exist in the lab (great sculpin) and in pinnipeds | gap |

## 2. Theory: stochastic encounter and a finite gut

| # | Source | Content | Grade |
|---|---|---|---|
| 2.1 | Holling 1959 disc equation; Jeschke, Kopp & Tollrian 2002, Ecol Monogr 72:95 (via `../Intag under födosök/`) | Type II is the long-run mean of Poisson search plus handling. Under the SSS (steady-state satiation) derivation, digestion acts as the handling time. **So Poisson randomness at the encounter level is already inside the model's Holling mean** | [F*] |
| 2.2 | Beyer 1998 (#1.4) | Renewal theory for Poisson meals with a stomach. Average consumption and the functional response follow from the meal-size distribution and evacuation | [A] |
| 2.3 | Armstrong & Schindler 2011 (via `../Cmax för vild fisk/`) | Daily gamma opportunity with a Type I cap at Cmax and no storage. An optimal load:capacity ~0.4 needs CV 70-150 % of daily opportunity. **This is an optimality argument, not a partition of the gap** | [F*] |
| 2.4 | Jensen's inequality | For a concave response, the mean of f(rate) is below f(mean rate). The loss exists only for variance at time scales LONGER than the buffer (gut) time, and only when the pulses exceed what the gut can take | [J], textbook |
| 2.5 | Fall & Fiksen 2020 (#1.10), citing Strand & Huse 2007 | When capelin schools were present, cod became satiated "within the first hours of feeding". A gut-limited predator need not track prey (weak predator-prey spatial correlation). Fall & Fiksen cite Strand & Huse 2007 for the stochastic capelin model, but the 2007 Strand & Huse paper found by search is on cod vertical migration, so the reference is unverified. Fall et al. 2021 (p. 804) cite Strand & Huse 2007 for cod vertical movements, which fits the paper found | [F] / [S] |
| 2.6 | Ahrens, Walters & Christensen 2012, Fish Fish 13:41 (foraging arena theory) | Prey are split into vulnerable and invulnerable pools by space and time. Predation is set by the exchange rate, not by total prey density. An availability-limit framing, the alternative to feast and famine | [A] |
| 2.7 | This note, `ff_stomach_sim.py` [D] | See below | [D] |

**The stomach model [D] (`scripts/s0_derivation.py`, `tables/s0_derivation_stdout.txt`).**

- Square-root evacuation, from the WGSAM 2024 constants already used in `../Cmax för vild fisk/`.
- Lab Cmax: Jobling 1988 for cod, Andersen & Riis-Vestergaard 2003 for whiting.
- S0 is the content that sustains Cmax. G = phi^2 S0 is the gorged content, with Andersen et al. 2021's
  phi interpolated by length.
- At 7 C:
  - cod 47 cm: S0 1.47 Cmax-days (4 % BW), phi 2.0, G 6.0 Cmax-days (16 % BW);
  - whiting 30 cm: S0 1.58, phi 1.6, G 4.0 (13 % BW).
- A full stomach empties in 5-7 days. 2 % and 5 % BW meals empty in 44-55 h and 70-86 h, which checks the
  48-90 h of the brief. At 10 C: S0 1.1-1.3, G 2.7-6.3.
- Appetite is a lipostat. A deficit D grows at 1 - processing. The fish eats up to min(G, S0 + D) when food
  is there. Ad lib, this gives exactly Cmax; after a fast it gorges.

**Simulation results** (`tables/ff_stomach_sim_stdout.txt`; cod stomach unless stated; whiting within a
few hundredths).

| Pulse structure | Mean availability (Cmax) | Realised mean / Cmax | Empty | P95 x | P(x > 1) |
|---|---|---|---|---|---|
| Mean-field cell, X >= 1 (the model) | >= 1 | 1.00 | 0 | 1.0 | 0 |
| Poisson meals 0.5 Cmax-d every 1 d | 0.49 | 0.49 | 0.14 | 0.93 | 0.03 |
| Poisson meals 1 every 2-3 d | 0.33-0.50 | 0.33-0.49 | 0.25-0.43 | 0.93-1.10 | 0.03-0.09 |
| Poisson meals 2 every 5 d | 0.40 | 0.39 | 0.48 | 1.20 | 0.14 |
| Poisson meals, availability ~1 (m 0.5-4) | 0.96-0.99 | 0.85-0.95 | 0.01-0.13 | 1.35-1.73 | 0.43-0.49 |
| Feasts 6 h at X 30, gaps 4 / 7 / 14 d | 1.76 / 1.03 / 0.53 | 0.66 / 0.43 / 0.23 | 0.32 / 0.53 / 0.73 | 1.5-1.6 | 0.34 / 0.21 / 0.11 |
| Feasts 1 d at X 30, gaps 7 / 14 d | 3.75 / 2.0 | 0.58 / 0.33 | 0.45 / 0.67 | 1.59 | 0.31 / 0.17 |
| Feasts 3 d at X 30, gaps 14 / 30 d | 5.3 / 2.7 | 0.48 / 0.26 | 0.59 / 0.78 | 1.59 | 0.27 / 0.14 |
| Regional on/off 7-30 d, meals 1 Cmax-d daily inside | 0.50 | 0.47-0.48 | 0.43-0.49 | 1.33-1.37 | 0.19-0.22 |

**Sensitivity** (feasts of 6 h, gap 7 d). The mean is 0.43 at the central constants and spans 0.33-0.73
over S0 1.1-1.7, phi 1.45-2.7 and a deficit cap from 1 S0 to 10 G. A gap of 7-14 days is the feast-famine
scale that gives 0.4.

**Closed form [D].** With exponential gaps of mean mu between gut-filling feasts, short feasts, and a bridge
time T_b over which a full gut keeps processing at ~Cmax:

- mean ≈ [T_on + mu (1 - exp(-T_b/mu))] / (T_on + mu).
- With T_b = 3.5 days and T_on = 0.25 days this gives 0.61 / 0.41 / 0.24 at mu = 4 / 7 / 14 days. The
  simulation gives 0.66 / 0.43 / 0.23.
- A mean of 0.4 needs mu ≈ 6-9 days for T_b 3-4 days.

## 3. Which pulse structure do the field stomachs show? [D]

**Targets** (ICES single stomachs, North Sea + Skagerrak + Kattegat; x = evacuation rate / lab Cmax):

| Species | Reference Cmax | Mean | Empty | CV | P95 | P(x > 1) | Between-haul share of variance |
|---|---|---|---|---|---|---|---|
| Cod | Jobling | 0.36 | 0.165 | 0.87 | 0.94 | 0.045 | 0.12 |
| Whiting | ARV 2003 | 0.20 | 0.46 | 1.47 | 0.82 | 0.026 | 0.15 |

**Cod** (`ff_nested_variance`).
- Poisson meals, no regions:
  - m 0.5 Cmax-d every 1.4 d: mean 0.35, empty 0.28, CV 0.79, P95 0.79, P(x > 1) 0.005;
  - m 1 every 2.8 d: 0.35 / 0.41 / 1.03 / 0.98 / 0.044.
  - Small meals of 0.25 Cmax-d every 0.7 d: mean 0.35, empty 0.15, CV 0.59, P95 0.65, P(x > 1) 0
    (`tables/ff_sensitivity_extra_stdout.txt`).
  - No single meal size fits all the statistics. The field (empty 0.165 with P95 0.94) needs roughly daily
    small items plus occasional larger meals (a mixed diet).
- Regional famines (on/off 7-30 d), at the same mean: empty 0.52-0.63, P95 1.16-1.42, P(x > 1) 0.10-0.18,
  and a **between-state variance share of 0.34-0.65**. The field's between-haul share is 0.12, and the
  between-state share is a lower bound on the between-haul share. **Rejected.**
- Satiating feasts at weekly gaps (block 3): empty 0.53, P95 1.5. **Rejected.**

**Whiting** (mean 0.20).
- Poisson meals of 1 Cmax-d (~3 % BW, about one 14 g sandeel for a ~450 g whiting) every 5 d: empty 0.62,
  CV 1.46, P95 0.77, P(x > 1) 0.008.
- Meals of 0.5 every 2.5 d: 0.51 / 1.18 / 0.61 / 0.
- The field (0.46 / 1.47 / 0.82 / 0.026) sits between them. (An earlier reading called this close to
  Temming & Mergardt's 4-day interval, #1.1. The full text shows that interval with 7 % BW meals at
  0.7-0.85 of Cmax on a rich patch, so it does not corroborate a 1 Cmax-d meal at mean 0.20; section 8.)
- Weekly or longer feast-famine WITH gorging (0.73 empty, P95 1.34) is rejected.
- Without gorging (fill only to S0), weekly feasts fit about as well as single meals: mean 0.21, empty
  0.65, CV 1.57, P95 0.94. The whiting verdict was therefore open (short answer, point 3).
  - Full text (section 8): field whiting on a sandeel patch hold > 10 % BW (two sandeels, 21 % of fish),
    up to 19 % BW. That is > 2 S0, so the never-gorging branch is contradicted.

**Larger cod** (>= 50 cm vs Jobling: mean 0.60, P95 1.27, P(x > 1) 0.19) do gorge more: piscivory, fish
prey met as schools or single large items. That is a feast-famine component, but at a mean of 0.6, not
0.4.

**Caveats.**
- Snapshot data cannot separate the meal size from the gap, only their combination.
- The ICES samples are dominated by small cod and Q1 daytime hauls, with regurgitated fish excluded, which
  lowers the upper tail.
- Hauls are not regions: a haul covers 3-6 km and ~10 fish (median), so its state is a mix.
- **Shared km-scale contrasts exist.** Temming et al. 2004 found whiting empties of 10.5 % on the
  sandeel ground against 49.4 % in the box 15-20 nmi away. The field's between-haul share of 0.12-0.17
  leaves room for such patch contrasts. What is rejected is regional famine as the main cause of the low
  mean, which needs a between-haul share of 0.34-0.67.
- The appetite rule is one choice. A dab-like rule (refeed only when empty) raises the empties at the same
  mean, which pushes the fitted regimes toward smaller and more frequent meals, away from feast and famine.

## 4. Scale of the pulses per prey type

| Prey type | Spatial scale | Temporal scale | Evidence | Grade |
|---|---|---|---|---|
| Infauna, bed epifauna | No significant differences between samples 0.5 m-500 m apart in fine sand. In bioturbated sandy mud, composition differs beyond ~50 m. Botany Bay (PROXY: 6 m depth, counts, not biomass; nested cores 1 m / plots 10 m / sites 100 m / locations 1 km / sides 3.5 km): significant variation at every scale ACROSS taxa, but **total individuals are significant only among plots (10 m) and sites (100 m)**. Variance shares of total individuals: 1 m 0.21, 10 m 0.34, 100 m 0.20, 1 km 0.05 (n.s.), 3.5 km 0.20 (n.s., 1 df). So 0.75 lies at <= 100 m (Table 1b, Table 3; `tables/ff_fulltext_numbers_stdout.txt`) | stable over months (bed). Diel emergence of single taxa, but the model groups pool opposite phases (night/day 1.1-1.3, resume 331) | Kendall & Widdicombe 1999, JEMBE 237:127 (`papers/lit/vliz70503/`); Morrisey et al. 1992, MEPS 81:197 (`papers/lit/morrisey1992/`) | [F]; [F] |
| Sandeel (bed-buried) | restricted coarse-sand patches inside a 15 x 20 nmi box; whiting aggregate on them | night feeding; 5 days observed. Whiting on a patch: one 12 g (7 % BW) sandeel per ~3.9 d at an encounter probability of 0.3 per night. The authors read this as whiting unable to hold a patch for days, with access only in the dusk / dawn vertical overlap (p. 792) | Temming et al. 2004; Temming & Mergardt 2002 | [F]; [F] |
| Herring schools (prey for cod, saithe, seals) | NW North Sea July: **0.40-0.83 schools per nmi** of acoustic transect (816 schools / 2052 EDSU in 1995; 1863 / 2239 in 1997), over-dispersed, clustered. Counts peak in late morning | survey weeks | Beare, Reid & Petitgas 2002, ICES JMS 59:469 (`papers/lit/archimer7347/`) | [F] |
| Herring schools: encounter [D/J] | A searcher with a swath of ~30-60 m (detection plus school width, close to the acoustic sampling width) meets ~0.2-0.45 schools per km swum. At 10-25 km/day of searching that is ~2-10 schools/day in the herring core area, fewer in the box. Capture success per school is unmeasured (resume 270: q 0.8, one meal per school) | - | geometry on Beare 2002 | [D/J] |
| Capelin (proxy prey) | patches 1.25-15 km, variance from 10 km down to 200 m (log-log slope -0.40); episodic. Cod "virtually certain" to meet capelin within a 38 km swim; no cod-capelin association at 20 m-10 km. Barents cod (30-70 cm, 1944 non-empty stomachs, 455 stations ~65 km apart, Aug-Oct 2004-2015; capelin acoustics at 1.9 km x 10 m): capelin in **38 %** of stomachs, 59 % of prey mass. In capelin-fed cod the median capelin content is 22 g, and the median rate **0.73 % BW/d** (0.04-2.6). The authors illustrate: if 'half digested' means a 44 g meal (3.4 % BW for a 1300 g cod at 0.7 C), it took ~54 h to reach the median. Capelin in stomachs "generally exceeded the amount that cod can digest in a day". Consumption rises only at very low capelin density (below the median). It depends on capelin distance to the seafloor (peak on 150-200 m banks), not on cod density. The GAM explains 40 % of deviance (p. 808). High within-station variability (p. 805-811) | hours (capelin diel migration); digestion days | Horne 1994, J Northw Atl Fish Sci 17:33 (`papers/lit/horne_nafo1994/`); Horne & Schneider 1994, J Fish Biol 45:191 and 1997, Phil Trans B 352:633; Fall et al. 2021, Ecography 44:802, doi:10.1111/ecog.05473 (`papers/lit/fall2021/`) | [F]; [A]; [A]; [F] |
| Krill | sub-cell swarms 50-120 m in a continuous day layer. Cell-scale (1-2 km) CV 0.35-0.54; persistence r 0.62-0.85 over 6-12 h. Stomachs: regional (ICES-rectangle ~55 km) clustering; hauls with krill 0.35-0.52; the top 10 % of hauls hold 0.84-0.91 of the krill | patches hours; regions weeks | resume 293, `../Krillens fläckighet/` | [S] |
| Zooplankton (copepods) for planktivores and mackerel | km-scale patches (not quantified here). Feeding incidence 85-100 % in the season (#1.13) | daily feeding in season; months of fasting in winter and at spawning | Bachiller 2016 | [F]; scale [J] |

**Reading [J].**
- **Bed prey.** Patchy at metres to hundreds of metres in composition, and in total numbers (Botany Bay:
  0.75 of the variance at <= 100 m). A forager crosses such patches within hours. The variance is averaged long before the stomach (2-5 days) could feel it. No source shows
  feast and famine in benthivores on bed prey.
  - Invertivores have few empty stomachs (10.5 % in Arrington; haddock 5.3 % on the sandeel feeding
    ground and 10.9 % in the box (Temming 2004);
    Icelandic haddock 10-23 %).
  - Plaice and dab hold constant fullness across trawl-depleted prey (`../Bottenbytenas funktionella
    respons/`, Hiddink et al. 2016).
- **Fish prey.** Met as discrete items and schools, so the encounter itself is clumped (Magnússon &
  Aspelund: negative-binomial meals). The model already carries that clumping as the schooling factor F
  ("one meal per school met", section 270).
- **Krill.** Its pulses are regional (10-50 km, weeks). Regional famine shared by local fish is
  inconsistent with the small between-haul variance (section 3), unless the fish also have other prey.

## 5. Per model group

| Group | Pulse scale (space; time) | Meal interval (field) | Stomach shape | Feast-famine-predicted mean / Cmax | Share of gap from feast and famine |
|---|---|---|---|---|---|
| Benthivores (haddock 0.39, cod, flatfish) on bed prey + fish | Bed prey: m-100 m, averaged within hours. Fish prey: schools and patches at km; sandeel and egg pulses for weeks-months; seasons | cod (fit, pooled ~100 g fish): roughly daily small meals (~0.25 Cmax-d) plus occasional 0.5-1 Cmax-d meals [D]; untested at ~1.2 kg. Haddock and flatfish: none (dab refeeds only when empty [S]) | cod: few empties (0.165), low P95 (0.94): modest frequent meals | bed prey: ~1.0 at any realistic patch scale (gaps < bridge time). Fish-prey part: 0.4 only with >= 7-14 d gaps, rejected by the snapshot | ~0-10 % (cod) [D]; flatfish and haddock unknown, no sign of multi-day famine [J] |
| Whiting (krill, fish, epifauna) | sandeel patches (km; days); krill regional (10-50 km; weeks); fish schools | on a rich sandeel patch, one 7 % BW sandeel per **3.9 d** at 0.7-0.85 Cmax; 46.5 h in fish with two [F]; lab 21 h | ICES: empty 0.46, P95 0.82: ~1 Cmax-d meals every 3-5 d. Patch: 22 % empty, up to 19 % BW | weekly-plus famines with gorging rejected; the without-gorging alternative is contradicted by the patch stomachs (> 2 S0) | ~0-10 % [D/J] (was undetermined; section 8) |
| Water column (saithe, hake, spurdog) | herring schools 0.4-0.8 per nmi (NW North Sea core); krill regional | none | no North Sea data (ICES saithe have no weights) | unknown | unknown (gap) |
| Planktivores (herring, pout, sprat) | zooplankton patches (km, unquantified); season | daily in season (FI 85-100 %) | few empties in season | within season ~ availability. The gut bridges < 1 day [J]: herring evacuate about twice as fast as mackerel ([S] `../Vilans avkastning/lit_activity_budgets.md`); no hours value sourced. So day-scale gaps would matter, but FI shows few | small within season; the annual mean is set by the feeding season (months), which is not feast and famine at the stomach scale [J] |
| Mackerel | zooplankton; schools of small fish | daily in season (FI 84-100 %). Bluefin proxy [F]: about one satiation-type feed per day on 76 % of days. 7 % of days lie in fasts of 5-24 d, almost all in warm-water residency | few empties | ~ availability | small within season [J] |

## 6. Has anyone partitioned the gap?

**No.** No study found splits mean vs Cmax into a feast-and-famine share and an availability or ceiling
share.

- Armstrong & Schindler infer variability from optimality.
- Essington et al. 2000 show excursions above Cmax at p 0.4 (bass), without a split.
- Andersen et al. 2021 document gorging, without a split.
- Beyer 1998 and Magnússon & Aspelund 1997 have the machinery (renewal and stomach-count likelihoods) but
  report consumption, not a split.

The estimate here [D] (section 3) is ~0-10 % for cod and whiting. It is conditional on the evacuation
model, the lipostat appetite and the ICES samples.

## 7. Gaps and papers needing a user fetch

- **Bot-checked (CORE / Cloudflare, Anubis) or paywalled; not circumvented** (Temming & Mergardt 2002, Fall et al.
  2021, Bestley et al. 2008 and Morrisey et al. 1992 were supplied later and are read in section 8):
  - Beyer 1998 (doi 10.1016/S0304-3800(98)00128-8): meal frequency and the empty-stomach fit for whiting;
  - Magnússon & Aspelund 1997 (10.1139/f96-341): cod meal frequency on capelin;
  - Rindorf 2002 (10.1111/j.1095-8649.2002.tb00897.x; DTU Orbit record, CORE PDF blocked) and the Rindorf
    2003 PhD thesis (CORE 13707348);
  - Mergardt & Temming 1997 (OUP);
  - Horne & Schneider 1994 (10.1111/j.1095-8649.1994.tb01093.x);
  - Hall 1987, J Fish Biol 31:479 (haddock 15-22 % of maximum; abstract only, in `../Vilans avkastning/`).
- **Not found:**
  - feeding-event telemetry for any gadoid, flatfish, clupeid or Scomber;
  - North Sea saithe, hake and spurdog stomach fullness or meal-interval series;
  - herring and sprat meal intervals at the day scale;
  - a direct measure of benthos patchiness in TOTAL biomass at 10 m-1 km in the Skagerrak (Morrisey et al.
    1992 give counts at 6 m in an Australian bay only);
  - capture success per herring school for gadoids.
- **Settling datum.** Repeated stomach sampling of the same local group over 3-7 days (as Temming et al.
  2004) with prey mapped at 1 km: it fixes the meal interval and whether gaps are shared (regional) or
  individual.
  - The ICES DB could also give the empty share and the x tail by haul for haddock and saithe if weighted
    samples exist. That is left to `stomach_meals.md`.

## 8. Full-text update (4 papers) (2026-12-01)

The four papers listed in section 7 as needing a user fetch were supplied as PDFs in `papers/lit/`
(`temming2002/`, `fall2021/`, `bestley2008/`, `morrisey1992/`) and read in full, methods and results
included. Rows 1.1, 1.14 and the section 4 rows now carry the numbers with page and table references and
are graded [F]. Rows 1.5 and 1.7 get [S] values via Temming & Mergardt. Derived numbers:
`scripts/ff_fulltext_numbers.py` -> `tables/ff_fulltext_numbers_stdout.txt`.

### 8.1 What the full texts correct or add

- **Temming & Mergardt 2002.**
  - *Correction.* The prey are 12 g sandeel (7 % BW), not "2-yr, ~14 g". The site is rich: intake was
    1.7 % BW/d, ~0.85 of the authors' Cmax and 0.70 of ARV Wmax [D]. Mean content was ~4 % BW,
    against ~1.5 % BW North Sea-wide (p. 791).
  - The 3.9-d interval therefore belongs to meals of 2.7-3.5 Cmax-days at 0.7-0.85 Cmax. It does not
    corroborate "~1 Cmax-d every 3-5 d at mean 0.20" for the pooled ICES whiting. Corrected in the short
    answer, section 3 and section 5.
  - *Added.* Field empties were 22 % while the population fed near Cmax (p. 791).
  - Two-sandeel fish held > 10 % BW, and the maximum was 19 % BW. Against this note's stomach (28 cm,
    7.9 C: S0 5.0 %, G 11.7 % BW) that is > 2 S0 and up to 1.6 G [D].
  - The interval equals one sandeel's evacuation time. This note's constants give 4.6 d [D], an
    independent check of `s0_derivation.py`.
  - Appetite-only runs fail (Table 3 runs 11-15). An encounter probability of 0.3 per night is needed.
    The authors read it as whiting failing to hold the patch, with access only at the dusk / dawn overlap
    (p. 792).
- **Fall et al. 2021.**
  - *Confirmed.* Capelin distance to the seafloor sets cod consumption; capelin density matters only
    below its median (Fig. 4a, 5); cod density has no effect.
  - *Added.* Capelin was in only 38 % of the non-empty stomachs. The median rate in capelin-fed cod is
    0.73 % BW/d.
  - Contents "generally exceeded the amount that cod can digest in a day", so feeding is
    digestion-limited once capelin is accessible (p. 811; the supporting information is not in the folder).
  - The 44 g (3.4 % BW) meal is the authors' illustration for a 1300 g fish, not a measured meal size.
- **Bestley et al. 2008.**
  - *Confirmed.* The abstract numbers stand.
  - *Added.* About one satiation-type feed per feeding day (~4.3 % BW; relative index). 7.2 % of days lie
    in 5-24 d fasts, 99.5 % of them at SST > 15 C during residency. The authors suggest non-foraging
    motives for the fasts.
  - No Cmax is given, so no gap fraction can be formed.
- **Morrisey et al. 1992.**
  - *Correction.* Variation "at all scales" holds across taxa. For total individuals only the 10 m and
    100 m scales are significant.
  - *Added.* 0.75 of the variance lies at <= 100 m (1 m 0.21, 10 m 0.34, 100 m 0.20, 1 km 0.05,
    3.5 km 0.20; Table 3).
  - This corrects this note's "little sub-km structure in total amount" to "most structure at <= 100 m,
    crossed in minutes to hours".
  - PROXY: counts, 6 m, Botany Bay. The Skagerrak biomass gap stays.

### 8.2 Bearing on feast-and-famine vs encounter-limited feeding

- **Satiation-sized meals occur where large prey is met.** Whiting on a sandeel patch take 7 % BW
  meals, against 0.04-1.1 % BW in the pooled ICES fits. There, 2.5-7 % of whiting and 3 % of cod
  stomachs hold >= 5 % BW (`stomach_meals.md`). Both hold: the large meal is the patch case, a minority
  in pooled daytime samples.
- **On the patch the large meals are eaten, not wasted.**
  - The next meal comes at about the emptying time, and the stomach holds up to 19 % BW.
  - With gut-filling meals, 22 % empty stomachs coexist with ~0.7-0.85 Cmax. An empty stomach is not
    famine there.
- **Access sets the rate in both piscivore studies.** In Temming & Mergardt it is the encounter
  probability per night; in Fall et al. it is capelin coming within reach of the bed, not its density.
  Neither is gut overflow.
- **Bed prey.** Morrisey puts the benthos variance at scales the stomach averages away.

### 8.3 Do the conclusions in summary.md change?

**Yes, in three findings and the ledger; the central result does not.** summary.md is not edited here
(instruction); proposed changes:

1. **Findings 3 / Result.**
   - Current: "Whiting with weekly feasts it never gorges on stays open".
   - Proposed: closed. Field whiting on a patch hold > 2 S0, up to 19 % BW, so they gorge. The Jensen
     (wasted-surplus) share is ~0-10 % for whiting as for cod [D/J].
   - The gorging is seen on one patch (Scotland, May-June 1992).
2. **Findings 1.**
   - Current: "Satiation-sized feasts are rejected".
   - Proposed: rejected as the TYPICAL meal in the pooled ICES samples. Whiting on a sandeel patch take
     7 % BW meals at about the emptying interval, and these are not wasted.
3. **Findings 2.**
   - Current: time empty explains ~1/3 of the log gap.
   - Proposed: this is conditional on the small meals of the pooled fits. With gut-filling meals,
     22 % empty coexists with 0.7-0.85 Cmax (Temming & Mergardt).
4. **Ledger.**
   - The four papers leave the user-fetch list.
   - Fall et al. give an adult field response, but on a pelagic prey (capelin) in the Barents Sea. It
     saturates below the median prey density and is then set by vertical access. The ledger item
     "field functional response over density (no adult bound)" concerns bed prey and stays as it is.

**Unchanged.**
- The field gap is not feast and famine in the overflow sense.
- It is the level of availability per fish-day: encounter and access, with a gut that bridges the gaps.
- All four papers fit this.
- No paper partitions the gap. The mackerel and water-column gaps remain.
