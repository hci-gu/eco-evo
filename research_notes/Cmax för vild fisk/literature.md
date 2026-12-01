# Cmax of wild fish: a lower field ceiling, or feast and famine? (2026-12-01)

Research subagent. Research only: nothing in the library, code, tests, AGENTS.md or the resume was changed.
Downloads are in `papers/` (one directory per source, untrusted; text extracted with pdftotext only).
Scripts are in `scripts/` and their stdout in `tables/`; every script that reads downloaded data was run
with `python3 -I`.

Grades:
- [F] full text read;
- [F*] full text read through a fetch summary, not by eye;
- [A] abstract;
- [S] secondary (named);
- [D] derived here;
- [J] judgement.

PROXY marks a non-model species.

## Question

The model's fish groups can eat 1.4-4.8x their field ration and stay satiated all year. Their ceilings
are lab Cmax values:
- gadoids: Björnsson et al. 2001 cod ad lib, x1.30 for whiting and the water column;
- mackerel: field-anchored.

Wild fish feed at about 0.1-0.5 of lab Cmax. Two readings are possible:
- **(H1)** a physiological FIELD ceiling sits below lab Cmax;
- **(H2)** wild fish can reach lab Cmax but feed lower on average because food comes in pulses
  (feast and famine).

### Not repeated here (read and cited)

- `../Vila och återhämtning/digestion_recovery.md` and `summary.md`:
  - digestion and SDA are already inside lab Cmax;
  - at Cmax with field activity the benthivores would use 0.62-0.79 of aerobic scope;
  - a field ceiling below Cmax needs a long-term scope cap q ~0.6-0.7, and q was unmeasured;
  - wild whiting maxima reach 3.1-6.2 % BW/d;
  - farm saithe eat 1.5-2.3x wild saithe.
- `../Födonivå och mättnad i fält/summary.md`: field feeding levels.
- `../Bottenbytenas dygnsrytm/feeding_window.md`: field P90 stomach fullness is 2-4 % BW, against
  satiation meals of 5-8 % BW.
- `../Mättnad året runt/plateaus.md`: single-prey plateaus, haddock on a sandeel patch, cod on capelin.
- `../Fältmetabolism kolja och plattfisk/`: otolith field metabolic rates (FMR).

### Correction to the brief

Essington, Kitchell & Walters 2001 (CJFAS 58:2129, doi:10.1139/f01-151) is about consumption derived
from the von Bertalanffy growth function. Its abstract [A] has no distribution of consumption over Cmax.

The papers that give the "p-value" distributions are:
- **Essington, Hodgson & Kitchell 2000**, CJFAS 57:548, doi:10.1139/f99-289 [A];
- **Armstrong & Schindler 2011**, read here in its thesis version [F]; see section 3.

## Short answer [J]

1. **A ceiling below lab Cmax at the stomach (1-3 day) scale is refuted for cod and whiting.** Wild single
   stomachs hold more than the fill that sustains lab Cmax. How often depends on which lab Cmax is used:
   - North Sea, Skagerrak and Kattegat cod against Björnsson 2001 (the library's anchor): 4.5 % of
     stomachs, P95 0.94 [D]. Here Björnsson is represented by Jobling 1988, which matches Björnsson's
     satiation rations within 3-5 % at 0.45-0.9 kg.
   - Against Björnsson for cod >= 40 cm (0.8-2 kg): 7.5-19 %, P95 1.10-1.27 [D].
   - Against FB4 Cmax, which is 1.45x lower: 16 %, P95 1.41 [D].
   - Barents cod: 4-16 % of stomachs, and episodic processing 1.45-2.7x the sustained (Jobling) Cmax
     (Andersen et al. 2021 [F*]).
   - Whiting: 2.6 % of stomachs, P99 1.23 [D]; episodic processing 1.3-1.9x (Andersen 2021).
2. **A ceiling on the long-term mean through aerobic scope (q) is undetermined for cod and unmeasured for
   the other groups. Plaice may be scope-limited in peak months.**
   - Wild Barents cod already use q 0.54-0.79 of their own scope (MMR/SMR 3.8) at their field ration
     [D].
   - Going to Cmax would raise that to 0.64-1.01. Scope may therefore bind for the most active cod, not
     for the average one.
   - Haddock 0.33-0.45 and plaice 0.20-0.37 (annual) at field ration [D].
   - Plaice authors (272 fish) state that maximum FMR in high-FMR years "approach laboratory inferred
     maximum metabolic rates, implying maximum feeding rates are limited by respiratory capacity" (Jones
     et al. 2025 [A]).
3. **Feast and famine is the documented reading of the gap, but no study partitions the gap.**
   - Armstrong & Schindler's median p 0.43 (66 populations) is an optimality argument. Their required
     temporal CV of daily opportunity, 70-150 %, is of the same order as the cross-sectional CV of
     single-stomach rates here (cod 0.86-1.14, whiting 1.47; [J] consistency only).
   - About 80 % of that variance is among fish in the same haul [D].
   - Local group means (one haul, ~10 fish) reach lab Cmax rarely: cod hauls P95 0.92-0.98 against FB4,
     whiting at most 0.71 [D].
   - Those haul means cannot tell a group ceiling at 1.0 from one at ~0.9. The case against a lower
     ceiling rests on the single stomachs and Andersen et al.
   - The gap is mostly acquisition (food found, when and by whom). Evidence for a lower ceiling exists only
     for plaice in its peak season.

## Evidence table

| # | Source | Species / place | Lab or wild | Finding (numbers) | Grade |
|---|---|---|---|---|---|
| 1 | Armstrong & Schindler 2011, Nature 476:84, doi:10.1038/nature10240. Thesis version: J.B. Armstrong, University of Washington PhD thesis (year not verified), ch. 1 (`papers/armstrong_thesis/`) | 38 species, 66 populations, 639 estimates (marine n 11, lake 49, stream 6) | wild C, lab Cmax | p = C/Cmax from Wisconsin bioenergetics fitted to growth over a mean 208 d (SD 143). Median p 0.43 (SD 0.16); "less than 5 % of populations exhibited load:capacity ratios greater than 0.8"; right-skewed; no difference between marine, lake and stream (KW P 0.10). Model: daily gamma opportunity with a Type I cap at Cmax; optimal load:capacity ~0.4 needs CV 70-150 %; "the median population would actually spend 18-53 % of days feeding at levels that are lower than a typical maintenance ration (~20 % of Cmax)". Lab Cmax "corresponds well to the consumption rates of wild fish in conditions where food is unlimited" (citing Kitchell et al. 1994) | [F] thesis; [A] Nature |
| 2 | Essington, Hodgson & Kitchell 2000, CJFAS 57:548, doi:10.1139/f99-289 | largemouth bass, 4 lakes, 16 yr (PROXY) | wild | Bioenergetic p "low (mode = 0.3, mean = 0.4)"; stomach fullness relative to the Cmax-sustaining fill "highly variable, and 13 % of all bass diets had s > 1"; satiation "a rare component" | [A] |
| 3 | Andersen, Neuenfeldt, Bogstad, Andersen & Beyer 2021, ICES J Mar Sci 78:3615, doi:10.1093/icesjms/fsab197 (corrigendum fsab229 moves phi in Eq. 6 outside the root; no numbers change) | Barents cod, 121 877 stomachs, 20-80 cm; whiting North Sea (7 526) and W Baltic (1 469) | wild vs lab | Episodic capacity from the 99.9th-percentile stomach content and square-root gastric evacuation: "typically twice the size of the sustained capacity". Factorial hyperphagic scope cod 1.45 (1.55) -> 2.71 (2.86) with size; whiting 1.28 (1.42) -> 1.92 (2.11). Scales ~M^0.95 against ~M^0.75 for Cmax. Hyperphagic cod (S at least halfway from Smax to SMAX) 4 % (5 %) -> 16 % (21 %) with size. Liver index of hyperphagic cod (n 710) no different from the rest (n 27 074). Pre-starved lab cod (~30 cm) scope 1.63 vs field 1.71. Sustained Cmax: cod Jobling 1988, whiting Andersen & Riis-Vestergaard 2003. "Predatory fish are experiencing episodes of gorging and fasting and long periods of empty stomachs on a regular basis" | [F*] |
| 4 | Furey, Hinch, Mesa & Beauchamp 2016, J Anim Ecol 85:1307, doi:10.1111/1365-2656.12565 | bull trout on sockeye smolts (PROXY) | lab + wild | 1-day intake after fasting exceeded bioenergetically sustainable rates 12-87-fold at 3 C and ~1.3-fold at 20 C. Field binge "slightly reduced but largely in agreement". Binge capacity raised cumulative consumption 16-32 % and growth 19-110 % over a ~1-month pulse. "limited primarily by gut volume, then mediated by temperature" | [A] |
| 5 | Chung, Trueman, Godiksen, Holmstrup & Grønkjær 2019, Commun Biol 2:24, doi:10.1038/s42003-018-0266-5 (`papers/chung2019/`) | wild juvenile cod | wild FMR vs lab MMR | FMR_oto/SMR 3.5 -> 1.9 as O2 uptake rises, "consistently lower than the MMR factorial scope (MMR/SMR) observed from literature (2.3-3.5)"; "individuals maintained excess metabolic capacity in the natural environment"; activity 0.73-2.0x SMR | [F] |
| 6 | Jones, Hunter & Trueman 2025, Fish Res 289:107476, doi:10.1016/j.fishres.2025.107476 (CC BY; publisher refused) | North Sea plaice, 272 fish | wild FMR vs lab MMR | FMR peaks in early summer before spawning, decoupled from temperature. "Maximum observed FMR estimates in years characterised by high metabolic rates, approach laboratory inferred maximum metabolic rates, implying maximum feeding rates are limited by respiratory capacity rather than prey availability" | [A] via `../Fältmetabolism kolja och plattfisk/evidence.md` E4 |
| 7 | Otolith FMR compilation, `../Fältmetabolism kolja och plattfisk/` (Alewijnse 2023 data; Jones et al. 2023) | Barents cod and haddock; North Sea plaice | wild | Cod 2.5-3.2x SMR at 7.5 C; haddock 79-91 mg O2/kg/h (Tytler SMR 44); plaice 54 (SMR 31-39); benthivore group 2.27 (2.02-2.54)x SMR | [S] (F there) |
| 8 | This note, `scripts/D_q_from_fmr.py` | as #5-#7 | wild/lab | q_obs = (FMR - SMR)/(MMR - SMR) at field ration: Barents cod 0.54-0.79 (own MMR/SMR 3.8; 0.62-0.92 with haddock's 3.4); at Cmax with their own activity 0.64-1.01. Juvenile cod: ranges not matched (Chung: FMR consistently below MMR). Haddock 0.33-0.45, plaice 0.20-0.37 (annual), benthivore group 0.36-0.64 | [D] |
| 9 | Lucas, Priede, Armstrong, Gindy & De Vera 1991, J Fish Biol 39:325, doi:10.1111/j.1095-8649.1991.tb04366.x | pike, Scottish lochs, heart-rate telemetry up to 5 d (PROXY) | wild | Mean metabolism 1.5x SMR; "The fish rarely worked near their metabolic limits"; SDA 15-25 % of metabolism; intake 1.5 % BW/d | [A] |
| 10 | Norin & Clark 2017, Biol Lett 13:20170298, doi:10.1098/rsbl.2017.0298 | barramundi, meals 0.6-3.4 % BW (PROXY) | lab | After a large meal "SDA processes occupied up to 77 % of the available AS" | [A] |
| 11 | Jutfelt, Norin, Åsheim et al. 2021, Funct Ecol 35:1397, doi:10.1111/1365-2435.13811 | fishes (hypothesis) | review | "Aerobic scope protection": fish cut meal size to protect postprandial residual scope when warm. A hypothesis "consistent with the published literature", with predictions. Its trigger is a compressed SDA peak in warm water | [A] |
| 12 | Stieglitz et al. 2018 (mahi-mahi; DOI not verified) | mahi-mahi (PROXY, pelagic) | lab | MMR and swimming "not impacted significantly in satiation fed fish compared to unfed fish" | [S] search snippet |
| 13 | Alsop & Wood 1997; Fu et al. 2009; Jourdan-Pineau 2010 | trout, Yangtze fishes, sea bass (PROXY) | lab | Ucrit -15 % when satiation-fed (trout); none in active foragers or sea bass | [S] via digestion_recovery.md |
| 14 | Claireaux, Webber, Kerr & Boutilier 1995, J Exp Biol 198:61, doi:10.1242/jeb.198.1.61 | cod, heart-rate telemetry in a 125 m3 tower tank | mesocosm | Bursts of activity gave tachycardia. No long-term scope share was reported | [A] |
| 15 | Whitlock et al. 2015, Sci Adv 1:e1400270, doi:10.1126/sciadv.1400270 | Pacific bluefin tuna (PROXY for mackerel) | wild, heat-increment tags | Mean daily intake 1034 +- 669 kcal (Baja, summer) and 944 +- 579 (autumn), SD/mean ~0.6. Whether the SD is among days or among fish is not stated in the abstract. The authors hypothesise that bluefin "optimize energy intake within a range of optimal aerobic performance" (temperature-limited) | [A] |
| 16 | Bachiller et al. 2018, PLoS ONE (PMC5749802) | NE Atlantic mackerel, herring | wild | Feeding-season rations: mackerel 0.08 g/g/d (~8 % BW/d), herring 0.05 (~6 %); seasons 3.5 and 5.5 months. No Cmax or p values reported (the model solves the energy budget) | [F*] |
| 17 | ICES stomach database, this note (`scripts/C_ices_daily_ration.py`, `C_variance_components.py`) | cod, whiting: North Sea + Skagerrak + Kattegat; Baltic as comparator | wild vs lab | Section 2.2 | [D] |
| 18 | Richardson, Hare, Fogarty & Link 2011, PNAS 108:13606, doi:10.1073/pnas.1015400108 | Georges Bank haddock on herring eggs | wild | Eggs are 28.3 % by weight of haddock stomach contents (1969-72, all seasons) and are available "for about 2 mo". No per-fish rations | [F*] |
| 19 | Coblentz, Novak & DeLong 2025 preprint, doi:10.1101/2024.07.26.605380 (`papers/nsf_10578133/`) | theory | - | "many fishes have excess digestive capacities to achieve feeding rates up to three times their average despite the high cost of maintaining that capacity" (on Armstrong & Schindler); saturation should sit near the highest prey densities a predator meets | [F] |

## 1. q: the long-term share of aerobic scope used in the wild

**What exists.** No study measures q for a gadoid, flatfish, clupeid or mackerel the way doubly
labelled water does for birds and mammals. The fish routes are these.

1. **Otolith-carbon FMR (weeks to months; cod-calibrated).**
   - Juvenile wild cod: FMR/SMR 1.9-3.5, which the authors call consistently below MMR/SMR 2.3-3.5
     (#5 [F]).
   - Derived here (#8, `tables/D_q_from_fmr_stdout.txt`) as q_obs = (FMR - SMR)/(MMR - SMR):

     | Population | q_obs |
     |---|---|
     | Barents cod, 7.5 C, own MMR/SMR 3.8 | 0.54-0.79 |
     | Barents cod, haddock's MMR/SMR 3.4 | 0.62-0.92 |
     | Juvenile cod | not derived: Chung's ranges are not matched by fish; they state FMR stayed below MMR |
     | Haddock | 0.33-0.45 |
     | Plaice, annual | 0.20-0.37 |
     | Benthivore group | 0.36-0.64 |

   - These are FLOORS on what wild fish tolerate, measured at their field ration (0.36-0.53 of the
     ceiling), not ceilings.
   - The plaice values rest on the cod calibration; their authors call the plaice FMR "similar to standard
     metabolic rates ... lower than expected" (#7).
2. **Seasonal maxima in plaice (#6 [A]).** FMR peaks before spawning in early summer. In high-FMR years
   the maxima approach lab MMR, and the authors read this as respiratory capacity limiting maximum feeding.
   - This is the only model-species claim found for H1.
   - It is about a peak season, not the annual mean. It is an inference from otolith FMR against a lab
     MMR, with no Cmax comparison.
   - The full text (monthly values, which MMR) was not obtained.
3. **Heart rate and accelerometry.**
   - No wild data for a model species. Claireaux 1995 cod (#14) is a tank study.
   - Proxies point to low q in the wild: wild pike 1.5x SMR over up to 5 days, "rarely worked near their
     metabolic limits" (#9 [A]); free-swimming sockeye ~1.5x SMR (search snippet, Clark et al. 2010,
     doi:10.1007/s00360-009-0442-5, not read).
   - Short bursts approach MMR. Wild perch exceeded 90 % of scope in 0.7 % of observations (snippet, not
     verified).
4. **Days near MMR.** No evidence was found that any wild fish sustains near-MMR for days. The highest
   sustained values are the otolith months above (cod q up to ~0.9) and plaice's pre-spawning peak.
5. **Fed vs fasted MMR / Ucrit.**
   - Still no gadoid or flatfish study. Proxies:
     - trout: Ucrit -15 %, MMR unchanged (#13);
     - mahi-mahi: no effect (#12);
     - active foragers: none (#13);
     - barramundi: SDA up to 77 % of scope after a 3.4 % BW meal (#10).
   - Juvenile cod: SDA "> 98 % of relative scope" in 1-8 g fish (von Herbing & White 2002, via
     digestion_recovery.md).
   - Jutfelt et al. 2021 (#11) make scope protection a hypothesis for WARM water (compressed SDA peaks).
     It is not shown for cold-water gadoids at 7-8 C.

**What the q numbers do to the ceiling [D].** With the benthivore arithmetic of digestion_recovery.md
(F 3.4-3.8, field activity A 0.77-0.92 SMR, time-averaged SDA at Cmax S_C 0.6-1.0 SMR):

- q 0.6: x_max 0.52-1.52 of the ceiling;
- q 0.7: x_max 0.76-1.98;
- q 0.8: x_max 1.00-2.45;
- q 0.9: x_max 1.24-2.92.

With S_C fixed at 0.97 these reproduce that note's 0.78-1.23 at q 0.7. That table uses the GROUP's
activity (0.77-0.92 SMR).

**Wild cod with their own activity.** Wild Barents cod at FMR 2.5-3.2 SMR imply an activity of roughly
1.0-2.0 SMR, so a headroom check fits them better (`tables/D_q_from_fmr_stdout.txt`):
- Headroom MMR - FMR is 0.6-1.3 SMR at MMR/SMR 3.8.
- The extra SDA to go from the field ration to the ceiling is 0.29-0.64 SMR.
- So q at Cmax would be:
  - 0.64-0.76 for a cod at FMR 2.5;
  - 0.76-0.89 at 2.85;
  - 0.89-1.01 at 3.2 (1.04-1.18 if MMR/SMR is only 3.4).

**Verdict [D/J].**
- For cod the scope route is undetermined. It does not bind for cod of average field activity unless they
  protect 25-35 % of their scope (q 0.64-0.76). It may bind for the most active cod.
- This is the conclusion of digestion_recovery.md, now with cod's own FMR. It is not a refutation.
- No measured q cap exists to settle it.
- For haddock and plaice the observed q is lower (0.2-0.45). That is consistent with either a low cap or
  simply low food; it cannot tell the two apart.

## 2. Field maxima against lab Cmax

### 2.1 Literature

- **Cod.**
  - Barents Sea (#3): episodic processing 1.45-2.7x the sustained Jobling Cmax; 4-16 % of fish
    hyperphagic at sampling.
  - Lab cod starved 2-3 days then fed reach the same scope (1.63 vs 1.71). Wild cod do reach and exceed
    lab Cmax in single meals.
  - Cod on capelin stays unresolved as a sustained plateau (`../Mättnad året runt/plateaus.md`).
- **Whiting.**
  - Episodic scope 1.3-1.9x Wmax (#3).
  - Field maxima 3.1-6.2 % BW/d (Rindorf & Gislason 2005, via digestion_recovery.md).
  - On a sandeel patch, ~0.5-0.7 Wmax from one prey (Temming et al. 2004, via plateaus.md).
- **Haddock.**
  - Stomach content x6 on herring spawn (Høines 1992, via plateaus.md).
  - 3.3x the surrounding box on a sandeel patch (Temming 2004).
  - Eggs are a ~2-month pulse on Georges Bank (#18).
  - No ration-vs-Cmax number for a pulse. No haddock Cmax exists.
- **Saithe, hake, spurdog.**
  - Farm saithe eat 1.5-2.3x wild saithe.
  - Hake on krill 0.56-1.1 of a cod-proxy Cmax (plateaus.md).
  - Spurdog: nothing.
- **Herring, mackerel.**
  - Feeding-season rations of 6 and 8 % BW/d (#16). These ARE the field anchors of the model's ceilings
    (Wisconsin herring Cmax; mackerel field-anchored).
  - No episodic-maximum study was found for clupeids or Scomber.
  - Bluefin tuna (proxy) day-to-day intake CV ~0.6 (#15).
- **Proxies.**
  - Bull trout on smolts reach 1.3-87x the sustainable rate for a day (#4).
  - 13 % of bass stomachs are above the Cmax fill (#2).

### 2.2 ICES stomach database (this note)

`scripts/C_ices_daily_ration.py` and `scripts/C_variance_components.py`; stdout in
`tables/C_ices_daily_ration_stdout.txt` and `tables/C_variance_components_stdout.txt`.

**Data.**
- Single fish (Number 1), weighed, not regurgitated.
- Cod 1 212 fish in the North Sea + Skagerrak + Kattegat (1981-2025, mostly Q1/Q4, <30 cm 65 %), and
  98 225 in the Baltic.
- Whiting 569 (Q1/Q3) and 280.
- Haddock only 74, 97 % empty; not usable.
- Saithe: no weights.

**Rate.**
- Instantaneous evacuation rate r = 24 R' sqrt(S): WGSAM 2024 square-root model, prey E 4.2 kJ/g,
  quarter temperatures from the manifest's at_50m series.
- Ratio x = r / lab Cmax. Cod: FB4 Hansson, and Jobling 1988 as used by Andersen. Whiting: Andersen &
  Riis-Vestergaard 2003.
- Also against the library ceilings (104.7 and 125.4 kJ/kg/d).

**Calibration.** The all-fish mean reproduces the known feeding levels: cod 0.53 (FB4; field
0.5-0.65), whiting 0.20 (0.25-0.30 known, Q1-weighted here).

**Which lab Cmax.** The lab Cmax bracket matters more than any other choice
(`scripts/E_cmax_bracket.py`, `tables/E_cmax_bracket_stdout.txt`):
- Jobling 1988 is 1.45x FB4 at every size.
- Björnsson et al. 2001's satiation rations (the library's cod anchor; `../Tillväxt mot ranson/`) are
  0.95-0.97x Jobling at 0.45-0.9 kg, but 0.65x Jobling at 2.2 kg.
- So below ~1 kg the Jobling column IS the Björnsson-equivalent. For the largest cod it is conservative:
  against Björnsson more of their stomachs would exceed 1.

**Single fish, cod, North Sea + Skagerrak + Kattegat (content <= 20 % BW, n 1 212, median W ~100 g).**

| Measure | vs Jobling 1988 (~Björnsson) | vs FB4 Cmax | vs library ceiling |
|---|---|---|---|
| Mean | 0.36 | 0.53 | 0.60 |
| CV | 0.87 | 0.86 | 0.85 |
| P50 | 0.31 | 0.47 | 0.51 |
| P90 | 0.78 | 1.16 | 1.30 |
| P95 | 0.94 | 1.41 | 1.54 |
| P99 | 1.26 | 1.85 | 2.12 |
| Max | 1.94 | 2.80 | 3.09 |
| Share above 1 | 0.045 | 0.157 | 0.198 |

**By size** (`scripts/F_by_size.py`, `tables/F_by_size_stdout.txt`). The library column is meaningful
only near the group's size, ~1.2 kg biomass-weighted. Small cod dominate the samples, and the group
ceiling is below their own Cmax. Each cell is mean / P95 / share above 1:

| Area | Size (median W) | vs Jobling | vs FB4 | vs library |
|---|---|---|---|---|
| NS+Sk+Kat | 40-49 cm (847 g), n 67 | 0.45 / 1.10 / 0.075 | 0.67 / 1.62 / 0.27 | 0.56 / 1.36 / 0.18 |
| NS+Sk+Kat | >= 50 cm (2 088 g), n 125 | 0.60 / 1.27 / 0.19 | 0.87 / 1.86 / 0.35 | 0.57 / 1.28 / 0.15 |
| Baltic | 40-49 cm (817 g), n 28 096 | 0.33 / 1.10 / 0.065 | 0.48 / 1.61 / 0.16 | 0.41 / 1.38 / 0.11 |
| Baltic | >= 50 cm (1 729 g), n 18 461 | 0.31 / 1.26 / 0.087 | 0.46 / 1.85 / 0.17 | 0.33 / 1.33 / 0.10 |

- Larger cod exceed their lab Cmax more often, as Andersen et al. found for Barents cod.
- By quarter (FB4): Q3 0.24 above 1, Q1 0.14.
- **Baltic, all sizes** (n 98 225): FB4 mean 0.48, CV 1.14, P95 1.54, 0.139 above 1. Against Jobling:
  P95 1.04, 0.056 above 1. This brackets Andersen's Barents 4-16 %.
- **Whiting**, North Sea + Skagerrak + Kattegat: mean 0.20, CV 1.47, P95 0.82, P99 1.23, max 2.02, 0.026
  above 1. Against the library: 0.065 above 1, P95 1.13. Baltic 0.029 above 1.
- **Prey energy E 5.5:** ratios +3-6 %.
- **Content cap at 10 % BW:** negligible change outside the Baltic.

**Who eats the energy [D]** (against FB4, the lowest bracket; against Jobling/Björnsson the shares are
smaller).
- Cod stomachs above the sustained fill are 16 % of fish (Baltic 14 %) and carry 40 % (44 %) of the
  energy eaten.
- Whiting: 2.6 % of fish carry 17 %.
- A Type I cap at lab Cmax per FISH would cut mean cod intake by 10-15 % (0.53 -> 0.48; Baltic
  0.48 -> 0.41).

**Haul level (hauls with >= 5 fish; a local group over hours, the closest analogue of a model cell; against
FB4 unless named).**
- **Cod, North Sea + Skagerrak + Kattegat** (79 hauls, median 10 fish): mean 0.52, P90 0.82, P95 0.92,
  max 1.10; 2.5 % of hauls above 1.
- **Baltic** (2 104 hauls, median 48 fish): P95 0.98, P99 1.25; 4.5 % above 1.
- **Whiting** (55 hauls): P95 0.50, max 0.71; none above 1.
- **Against the library ceiling:** cod hauls 11 % above 1, P95 1.11. The library's group ceiling sits
  below FB4 Cmax for the < 30 cm cod that dominate these samples; it is set for the group's ~1.2 kg
  biomass-weighted size.
- A cap at lab Cmax per HAUL therefore costs < ~1-2 % of the mean [D].
- Haul means average only ~10 fish (median), so they cannot separate a group ceiling at 1.0 from one at
  ~0.9. They show that a group rarely reaches Cmax; they do not show where its ceiling is.

**Where the variance sits [D].** Method-of-moments components of x:

| Component | Cod NS+Sk+Kat | Cod Baltic | Whiting |
|---|---|---|---|
| Fish within haul | 0.82 | 0.79 | 0.83 |
| Haul within quarter | 0.12 | 0.17 | 0.15 |
| Quarter | 0.06 | 0.05 | 0.01 |

The feast-and-famine variability is mostly between individuals at one place and time (encounter luck,
meal timing), not between places or seasons.

**Caveats.**
- r is an episodic rate. A stomach above the sustained fill is one large meal being processed, not a
  sustained day at that rate.
- Excluding regurgitated stomachs biases the tail LOW.
- The samples are dominated by daytime survey hauls in Q1 and Q4. The temperature is a quarter mean,
  but ratios to the lab formulas are nearly temperature-free.
- North Sea n is small.
- E 4.2 is a single assumed prey energy.

## 3. Feast and famine

**Armstrong & Schindler 2011 (#1, thesis [F]).**
- The p values are bioenergetic back-calculations from growth over ~7 months. They depend on each model's
  Cmax and activity multiplier, and integrate over seasons.
- The feast-and-famine reading comes from an OPTIMALITY model, not from a measured partition:
  - daily gamma-distributed opportunity, Type I cap, no gut storage;
  - gut maintenance cost r 4-12 % of Cmax per day;
  - optimal load:capacity ~0.4 at CV 70-150 %;
  - with a Poisson-like CV of 32 %, excess capacity does not pay.
- The authors do not estimate how much of the gap is temporal variability, as opposed to a lower
  ceiling. Their inference is that p ~0.43 is evolutionarily sensible only if daily opportunity is very
  variable.
- They state (citing Kitchell et al. 1994) that lab Cmax matches wild consumption where food is
  unlimited.
- Fewer than 5 % of populations exceed p 0.8 over a growth period.

**Essington et al. 2000 (#2).** Bass are at p 0.4 on average, yet 13 % of stomachs hold more than the
Cmax-sustaining fill: the gap with excursions above Cmax. Satiation "a rare component" of predation.

**Andersen et al. 2021 (#3).**
- Gorging and fasting are regular in Barents cod.
- The predisposition to hyperphagia is general: hyperphagic fish are in no better condition.
- The sustained lab Cmax is the intake of well-fed, fat fish. In the authors' reading, wild fish with
  depleted reserves can process up to ~2x it.

**Time scale [D/J].**
- The stomach smooths pulses shorter than its emptying time. At 7.5 C a 2-5 % BW fish meal takes 48-90 h
  to empty in a 30-60 cm gadoid (`../Födonivå och mättnad i fält/tables/B_evacuation_stdout.txt`).
- The stomach can hold 2.1-7.3x the sustained fill: (1.45-2.7)^2 from #3.
- So pulses and gaps of < ~1 day are absorbed. Gaps of ~2-5 days or longer drive the mean down, and
  single-meal pulses of hours can be stored and processed for days.
- Documented pulses:

  | Pulse | Duration |
  |---|---|
  | Bull trout on smolts | ~1 month (#4) |
  | Haddock on herring eggs | ~2 months (#18) |
  | Sandeel patch | 5 days observed |
  | Large sandeel meal interval | ~4 days (Mergardt & Temming 1997, via plateaus.md) |
  | Herring and mackerel feeding seasons | 3.5-5.5 months (#16) |
  | Quarterly cycle | cod Q1 mean 0.48 vs Q3 0.82; whiting 0.15 vs 0.25 [D] |

**Share of the gap [D/J].**
- At the 1-3 day scale, no ceiling below lab Cmax is visible in cod or whiting. Their gap at that scale is
  therefore all intake opportunity (encounter, meal timing, season).
- The realised cross-sectional CV of single-stomach rates (cod 0.86-1.14, whiting 1.47) is of the same
  order as Armstrong & Schindler's required temporal CV of opportunity (70-150 %).
  - This is a [J] consistency, not a test: their CV is of daily opportunity within a fish, and ours is
    realised intake across fish.
  - Their optimum is an evolutionary argument and is not used here to predict any group's mean.
- Over the whole fish-level distribution, the part of mean intake above lab Cmax (FB4) is 10-15 % for cod
  and ~4 % for whiting. Episodic capacity matters, but it is not where the gap is.
- At the group (haul) scale, the variability that produces feast and famine is ~80 % within-group and is
  averaged away. A group's local feeding level stays below lab Cmax in 95-98 % of hauls.
- Whether a long-term (seasonal) scope cap adds to this cannot be judged from stomachs (section 1).

## 4. Per group

| Group | Wild ceiling below lab Cmax? | Wild maxima reach Cmax? | Share of the mean-vs-Cmax gap from feast and famine |
|---|---|---|---|
| Benthivores (cod, haddock, flatfish) | Cod: no at the stomach scale (#3, ICES). Long-term mean through scope: undetermined; q at field ration 0.54-0.79, at Cmax 0.64-1.01, so it may bind only for the most active cod. Haddock: unmeasured (q_obs 0.33-0.45 at field ration; no Cmax). Plaice: possibly yes in the pre-spawning peak (#6 [A], respiratory limit claimed); annual q_obs 0.2-0.37 | Cod: yes. 4.5-6 % of stomachs against Björnsson/Jobling (7.5-19 % at >= 40 cm), 14-16 % against FB4; up to 2.7x episodically. Haddock: fills on egg and sandeel pulses (no ratio). Flatfish: no data (plaice Q1 97-99 % empty) | Cod: the 1-3 day scale shows no lower ceiling, so the gap there is opportunity [D/J]. Season: Q1 vs Q3 0.48 vs 0.82 (FB4). Not partitioned. Others: unknown |
| Whiting | No at the stomach scale (#3, 1.3-1.9x episodic). Long-term scope unmeasured (no whiting MMR) | Yes, rarely: 2.6 % of stomachs > Wmax; field maxima 3.1-6.2 % BW/d | No lower ceiling visible at the stomach scale. Low mean 0.20: season (Q1 0.15) and the capture window on fish prey (acquisition) [J] |
| Water column (saithe, hake, spurdog) | Not measured. Farm saithe eat 1.5-2.3x wild saithe, so no appetite cap at wild levels | Hake on krill 0.56-1.1 of cod-proxy Cmax; saithe unknown | Unknown |
| Planktivores (herring, pout, sprat) | Not measured; the ceiling is the Wisconsin herring Cmax, already at summer field rations | Herring summer ration ~6 % BW/d = the ceiling | Season dominates (5.5-month feeding season); no stomach-tail data analysed |
| Mackerel | Ceiling is field-anchored (8 % BW/d) | By construction | Season (3.5 months); bluefin proxy: intake SD/mean ~0.6 (type of SD not stated), temperature-scope limited (#15) |

## 5. What this means for the model question [J]

- Lowering the ceilings toward the field mean would contradict the evidence for cod and whiting.
  - Wild fish exceed lab Cmax in single meals.
  - At the local-group scale wild cod reach ~lab Cmax only in the top 2-5 % of hauls (FB4). A group-level
    ceiling at lab Cmax is consistent with this, but the haul data alone cannot reject one at ~0.9.
  - The case against a clearly lower ceiling rests on the single stomachs and Andersen et al. Its
    exceptions are plaice in peak season and, possibly, the most active cod (scope).
- The field mean sits low because food arrives unevenly between individuals, days and seasons, and
  because finding it costs time.
  - The model's satiation all year says its groups find food far more evenly and easily than wild fish.
  - That points to the acquisition side (encounter, a, search time, the capture window), as the earlier
    notes concluded.
- One caveat cuts the other way: lab Cmax may be measured on fat, well-fed fish.
  - The lab protocols are long-run means with pauses ("Vila och återhämtning"). Andersen et al. read
    sustained Cmax as the well-fed state.
  - A model fish held at a full reserve by its reserve-room cap would, by that reading, sit near the
    sustained Cmax, not the episodic one. That is consistent with the current ceiling.
- Plaice are the only group with a stated respiratory limit on maximum feeding (peak season). If the
  benthivore ceiling were ever revisited for flatfish, the Jones et al. 2025 full text (monthly FMR, which
  MMR) is the source to read first.

## 6. Gaps

- **Missing measurements:**
  - q (long-term share of aerobic scope) from tags in any gadoid, flatfish, clupeid or Scomber;
  - wild heart-rate or accelerometer data with feeding for a model species;
  - MMR of whiting, saithe, herring or Norway pout at North Sea temperatures;
  - fed-vs-fasted MMR/Ucrit in a gadoid or flatfish;
  - haddock Cmax;
  - single-fish weighed stomachs of haddock, saithe and flatfish in the box region (the ICES database
    has 74 haddock, none weighed for saithe);
  - clupeid or mackerel stomach-tail analyses against Cmax (not attempted here).
- **No direct partition anywhere** of the mean-vs-Cmax gap into variability vs ceiling. Armstrong &
  Schindler is optimality, not measurement.
- **Full texts needing a user fetch:**
  - Jones, Hunter & Trueman 2025, Fish Res 289:107476, doi:10.1016/j.fishres.2025.107476 (CC BY;
    ScienceDirect HTTP 403; also the Southampton PhD thesis, eprints.soton.ac.uk/495298, 403);
  - Armstrong & Schindler 2011 Supplementary Table S1 (species list, marine p values);
  - Essington, Hodgson & Kitchell 2000, doi:10.1139/f99-289 (s distribution);
  - Furey et al. 2016, doi:10.1111/1365-2656.12565;
  - Clark et al. 2010, doi:10.1007/s00360-009-0442-5 (sockeye heart rate vs scope);
  - Treberg et al. 2016, doi:10.1016/j.cbpa.2016.04.022 (review of field metabolism; Unpaywall lists a
    zenodo copy, not fetched);
  - Andersen et al. 2021 Supplementary S2 (Cmax formulas);
  - Norin & Clark 2016, doi:10.1111/jfb.12796 (publisher bot wall).
- **Not verified:** Stieglitz et al. 2018 (mahi-mahi) and the perch accelerometer figure are search
  snippets only.

## Files

- `scripts/C_ices_daily_ration.py`: single-fish and haul-level rates against lab Cmax and the library
  ceilings. Stdout: `tables/C_ices_daily_ration_stdout.txt`.
- `scripts/C_variance_components.py`: variance shares and the energy carried by stomachs above the
  sustained fill. Stdout: `tables/C_variance_components_stdout.txt`.
- `scripts/D_q_from_fmr.py`: q_obs and the x_max table. Stdout: `tables/D_q_from_fmr_stdout.txt`.
- `scripts/E_cmax_bracket.py`: FB4 vs Jobling 1988 vs Björnsson 2001 at 7 C. Stdout:
  `tables/E_cmax_bracket_stdout.txt`.
- `scripts/F_by_size.py`: cod ratios by size class and denominator. Stdout: `tables/F_by_size_stdout.txt`.
- `scripts/epmc_abstracts.py`: Europe PMC abstract fetcher.
- `papers/armstrong_thesis/` (UW thesis; ch. 1 = the Nature paper), `papers/chung2019/`,
  `papers/nsf_10578133/` (Coblentz et al. preprint), and `papers/*` JSON records (Unpaywall, Crossref,
  Europe PMC). None of these is to be committed.
