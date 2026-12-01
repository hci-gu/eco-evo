# Field functional response on bed prey: ICES stomachs x NSBS 1986 benthos

This is a research note only. It changes no library, code, resume or AGENTS.md. Scripts are in `scripts/` (coverage.py, nsbs_rect.py, build_fish.py,
fit_fr.py, plateau.py, fr_common.py), outputs in `tables/` (*_stdout.txt, fish_records.csv) and the download in
`data/nsbs1986/`. Grades: [F] full text read, [A] abstract only, [D] derived from data here, [J] judgement.

## Question

Does a fish's TOTAL bed-prey stomach content rise with the local TOTAL bed-prey biomass? Under the shared multi-prey
Holling II form, d ln I / d ln B_total = 1/(1 + X), with X = sum a_j h_j B_j.

## Headline [D]

1. Coverage is adequate. Stomachs with weighed bed prey overlap the NSBS 1986 grab biomass (stations within 35 km)
   in 25-103 ICES rectangles per predator.
2. In every predator the total bed-prey content and ration are flat in ln B (table below). With a cruise fixed
   effect (lab x survey x year; main model) the ration elasticity is:
   - cod -0.005 [-0.11, 0.10]
   - whiting 0.11 [-0.09, 0.32]
   - plaice 0.01 [-0.12, 0.14]
   - long rough dab -0.12 [-0.33, 0.09]
   - haddock -0.05 [-0.11, 0.00]

   Taken at face value, the CI tops would exclude X below about 2 (whiting), 6 (plaice), 9 (cod), 10 (long rough
   dab) and 290 (haddock, 25 rectangles). These naive bounds are INVALID; see 3.
3. **Those bounds do not hold.** The positive control fails: diet COMPOSITION should track the relative biomass of
   the grab groups with slope 1 at any X, but it does not.
   - The composition slope is 0.19 [-0.04, 0.43] (cod), 0.11 [-0.08, 0.30] (plaice), 0.19 [-0.19, 0.57] (haddock),
     -0.07 (whiting) and -0.38 (long rough dab).
   - Per-group content against its own group's B is null or negative, e.g. plaice polychaetes -0.38 [-0.62, -0.13].
   - So the 1986 grab map holds almost no information about the prey a fish meets at the haul: roughly 0.1-0.2 of it
     survives (classical attenuation).
   - The controls' own CIs include 0, so the disattenuated elasticity interval is UNBOUNDED: no X is excluded.
     Composition reliability is also not the same as total-B reliability; the point is only that the B axis
     carries no demonstrable signal.
   - **Verdict: this data pair does not identify X**, flat or otherwise. It neither supports nor contradicts the
     saturation conclusions of `../Mättnad hos bottenbyten/summary.md`.
4. Plateau (BED prey only): the content is far below a satiation meal at every B.
   - Bed-prey content is 0.05-0.48 % BW in the top B quartile, against a 5-8 % BW gadoid satiation meal. The
     top and bottom quartiles are equal.
   - Through gastric evacuation, the bed-prey ration is 0.29-0.32 of FB4 Cmax for cod and haddock (soft prey;
     0.15 if armoured) and 0.11 for whiting.
   - So the bed-prey ration sits at 0.1-0.3 of Cmax at high and low B alike.
   - The ALL-food ration is 0.30 (haddock), 0.43 (whiting) and 0.74-0.81 (cod) of Cmax. The cod value is biased
     upward: sqrt(mean S) on pooled records, and cruises whose unrecorded empties were dropped. It sits above the
     field feeding levels 0.22-0.53 of `../Födonivå och mättnad i fält/`.

## Data and methods

- **Stomachs.** The ICES Stomach Content Database public subset (`../Födonivå och mättnad i fält/data/A_ices_stomach/all/`), restricted to North Sea, Skagerrak and Kattegat hauls.
  - Bed prey are classified by WoRMS lineage (fr_common.classify): polychaetes, molluscs, echinoderms,
    small crustaceans, shrimps, crabs and hermits, Nephrops.
  - Pooled records: content per fish = record prey mass / (Number - Regurgitated), with empties counted as zero.
    Single fish with Regurgitated >= 1 are dropped.
  - Prey rows without an AphiaID are either unidentified remains (OtherWgt) or the placeholder row of an empty
    stomach.
  - A record is used only if every identified prey row is weighed, or if all its fish are declared empty.
  - That rule removes every 1981 and 1986 whiting record, the Swedish IBTS 2022-2024 uploads (0-8 % valid, mostly
    records without prey rows and without StomachEmpty), and parts of other cruises
    (tables/build_fish_stdout.txt).
  - Weight comes from length-weight relations fitted on the file's own IndWgt (IndWgt units are mixed). Long rough
    dab uses 0.0105 L^3.08 [J], which only affects its level.
- **Benthos.** NSBS 1986 (ICES Benthos Ecology WG; EurOBIS IPT resource `nsbs`, CC BY-SA). It has 266 stations,
  Apr-May 1986 (61 sampled Jan 1985), Van Veen or corer.
  - Biomass is AFDW per major group (P01 SDBIOL03): Polychaeta, Mollusca, Echinodermata, Crustacea, other.
    Converted to wet weight with AFDW/WW 0.155 / 0.06 (shell on) / 0.08 / 0.16 / 0.10 [J] (Ricciardi & Bourget 1998,
    Brey 2001 order of magnitude).
  - Median station biomass is 48 g WW/m2 (p10 9, p90 196).
  - 130 of 266 stations sit exactly on a rectangle corner, so B is assigned per haul (mean of the stations within
    35 km), not per rectangle. 60 and 100 km radii are run as a sensitivity.
  - "Eaten taxa" = the grab groups that make up >= 10 % of the predator's infauna-type content. Only whole groups
    are possible: species-level biomass is not in the archive.
- **Consumer density.** NS-IBTS GOV CPUE-at-age (`../Beståndsreglering/data/cpue_age_all.csv.gz`, 1991-2025),
  numbers/h at ages 1+.
  - Two measures: own species, and cod + haddock + whiting + plaice, each as the mean per rectangle x year x quarter.
  - There is no density for 1981-1989 or for long rough dab itself.
- **Model.** Per-record GLM, Tweedie (power 1.5) with log link, so zeros stay in. var_weights = fish per record; SEs
  clustered on ICES rectangle.
  - Covariates: ln L, sin/cos of hour, ln depth, quarter factor, and an era factor. The era factor is CruiseID
    (nation x survey x year: labs record remains and empties differently; mean content differs 10-20x between
    cruises) in the main model, `fit_fr_cruise_stdout.txt`, and year in `fit_fr_stdout.txt`.
  - Content response: S/W. Ration response: sqrt(S)/W, from square-root evacuation, so the coefficient on ln B is
    the RATION elasticity. The length dependence of R' is absorbed by ln L.
  - Composition control: haul x group content ~ haul FE + group FE + b ln B_group (b = 1 expected at the true B
    under any multi-prey Type II with fixed a).

## Coverage [D] (tables/coverage_stdout.txt, build_fish_stdout.txt)

| Predator | Stomach data, NS/Sk/Kt (bed-prey stomachs) | Used after validity + NSBS match: fish / hauls / rects / years |
|---|---|---|
| cod | 1981-91 YoS, 2021-25 (SE, DK, DE, NL); 127 rects with bed prey | 1340 / 390 / 89 / 1981, 1989, 2023 |
| whiting | 1981-91 YoS, 2022-23; 123 rects | 805 / 151 / 71 / 1991, 2022, 2023 (1981 prey unweighed) |
| plaice | 2024 Q1+Q3 (IBTS, all nations); 111 rects | 1188 / 208 / 103 / 2024 |
| long rough dab | 1991 (GB-SCT, pooled); 48 rects | 323 / 73 / 50 / 1991 |
| haddock | 2025 Q1 (NO), 1982; 37 rects | 385 / 34 / 25 / 1982, 2025 |
| dab, witch, lemon sole | none in the subset | - |

- Kattegat and Skagerrak have stomachs (cod 2021-25, plaice 2024, whiting) but only one rectangle overlaps NSBS.
  SHARK zoobenthos would cover them and was not fetched (time).
- Baltic: 59 600 cod stomachs with bed prey in 74 rectangles, a different system, not analysed.
- The time gap between 1986 benthos and 1981-2025 stomachs assumes a persistent spatial pattern [J]. The gap is not
  shown to be the cause of the failed control below: long rough dab 1991, five years from the grabs, fails as badly
  as plaice 2024. Better-supported causes are the weak spatial correlation of station B (0.26 at 35-60 km) and group
  biomass dominated by large, uneaten animals.

## Results [D] (tables/fit_fr_stdout.txt)

Ration elasticity (sqrt-content) on ln B_total (35 km), main model with the cruise fixed effect
(tables/fit_fr_cruise_stdout.txt). The year-effect version is in parentheses (tables/fit_fr_stdout.txt).
"X naive" = 1/b - 1 at the CI top: a lower bound on X only if B were measured without error, which the control
says it is not (INVALID as a bound).

| Predator | fish / rects | B p90/p10 | ration b [95 % CI] (year FE) | content b [95 % CI] | X naive | composition control b [95 % CI] |
|---|---|---|---|---|---|---|
| cod | 1340 / 89 | 10.9 | -0.005 [-0.112, 0.103] (0.021) | -0.035 [-0.175, 0.106] | > 8.7 | 0.193 [-0.042, 0.429] |
| whiting | 805 / 71 | 10.7 | 0.113 [-0.091, 0.317] (-0.006) | 0.092 [-0.199, 0.382] | > 2.2 | -0.069 [-0.501, 0.362] |
| plaice | 1188 / 103 | 12.6 | 0.011 [-0.122, 0.143] (-0.099) | 0.036 [-0.128, 0.199] | > 6.0 | 0.110 [-0.084, 0.304] |
| long rough dab | 323 / 50 | 13.7 | -0.121 [-0.334, 0.091] (same, one cruise) | -0.039 [-0.289, 0.210] | > 9.9 | -0.380 [-0.960, 0.199] |
| haddock | 385 / 25 | 52.9 | -0.052 [-0.107, 0.003] (same) | -0.079 [-0.171, 0.014] | > 290 | 0.190 [-0.191, 0.570] |

The composition control has haul fixed effects, so the era term does not enter it.

Sensitivities (cruise FE unless stated):
- "Eaten taxa" B changes nothing: cod 0.07 [-0.09, 0.22], plaice -0.01 [-0.13, 0.11], whiting 0.04 [-0.18, 0.27].
- Dropping depth changes nothing (year-FE file). Depth strata are noisier, with no consistent sign.
- Radii 60 / 100 km:
  - cod -0.05 / -0.06
  - plaice 0.15 / 0.23 (n.s.)
  - haddock -0.09 / -0.17
  - whiting 0.45 / 0.64 [0.10, 1.17]
  - long rough dab 0.29 / 0.86 [0.29, 1.43]
  - The positive slopes at 60-100 km for whiting and long rough dab are regional contrasts (south vs north),
    confounded with everything else that varies at that scale [J].
- For plaice, bed + unidentified remains gave -0.35 [-0.48, -0.21] with the year effect but -0.04 [-0.19, 0.11]
  with the cruise effect. It was a lab effect (nations record remains differently).
- Pooled records hold totals: the slope of ln(record prey mass) on ln(Number) is 1.05 (cod), 1.09 (haddock) and
  1.03 (whiting). For long rough dab (GB-SCT 1991) it is 0.53, ambiguous, so its content level is uncertain by up
  to the pool size.
- The ln B signal is mostly small-scale. Its semivariance is already 1.23 at 35-60 km against a total variance of
  1.67, so stations 35-60 km apart correlate about 0.26 [D]. NSBS has no station pairs closer than 35 km, so the
  nugget (grab noise + patchiness) cannot be separated.

Ratio form: ln C = bB ln B + bP ln P. Because B is uninformative here, B vs B/P collapses to a test of P alone. The
data CANNOT say which form explains more (deviance differences < 1.3).
- **Plaice (four-species density, cruise FE):** bP -0.17 (z -2.8).
- **Haddock (one cruise):** bP -0.08 / -0.13 (z -2.2).
- **Whiting:** bP is -0.12 (z -2.1) with the year effect and vanishes with the cruise effect (0.00 / -0.06).
- **Cod and long rough dab:** null.
- Out of about ten tests, two or three reach |z| of about 2-3. That is suggestive at most: plaice and haddock
  intake may fall about 0.1-0.2 per e-fold of consumer CPUE (local competition or depletion, or a density-correlated
  region effect) [J].

Plateau (tables/plateau_stdout.txt), for the top B quartile against the bottom quartile:

| Predator | Bed content % BW (top / bottom) | All food % BW | Bed ration / Cmax (soft; armoured M 0.5) | All food ration / Cmax |
|---|---|---|---|---|
| cod | 0.44 / 0.38 | 1.19 / 1.02 | 0.32 / 0.24 (0.16) | 0.74 / 0.79 |
| haddock | 0.31 / 0.32 | 0.31 / 0.36 | 0.29 / 0.28 (0.15) | 0.30 / 0.32 |
| whiting | 0.48 / 0.41 | 1.31 / 1.18 | 0.11 / 0.11 (0.06) | 0.43 / 0.32 |
| long rough dab | 0.19 / 0.14 | 0.62 / 0.43 | no evacuation parameters | - |
| plaice | 0.05 / 0.08 | 0.06 / 0.13 | no evacuation parameters (Q1 winter fast, J) | - |

- Year-effect data, descriptive (no model).
- Ration = 24 R' sqrt(S), with the WGSAM 2024 gadoid parameters. Cmax is the cod FB4 value used for all three
  gadoids [J].
- T is 7 / 10 C for Q1 / Q3 [J]. Pooled records use sqrt(mean S), which gives an upper bound.
- Bed contents are 1-10 % of a satiation meal. Nothing here locates the knee of the response, because the B axis is
  uninformative. The cod all-food value is an upper bound (pooled sqrt(mean S); dropped unrecorded empties).

## Implications for the model [J]

- This test gives no field value for X_bed. The library's shared-form X (123 for the benthivores, per the earlier
  note) is neither confirmed nor refuted.
- The plateau check supports one point already made: realised BED-prey intake sits at 0.1-0.3 of Cmax wherever B
  is high or low. Because B is uninformative at the haul scale, this does not show that density does not set it.
- A usable test needs benthos sampled at the stomach hauls, at the same time and scale. Candidates:
  - The Kattegat Hinz 2017 stations (done: flat over B).
  - SHARK grabs with Swedish U3/IBTS stomachs in the Kattegat/Skagerrak 2021-25. Ideal spatially, but the SE IBTS
    stomach uploads are mostly unusable, and the U3 cod set covers about 1 rectangle.
  - Beam-trawl epibenthos taken with IBTS Q3 hauls (Callaway 2002 design), for the crab/shrimp part that grabs miss.

## Limits

- Station B correlates only 0.26 between stations 35-60 km apart, and no closer pairs exist to separate grab noise
  from patchiness.
- Grab biomass includes large, inaccessible animals (Echinocardium, Arctica, deep burrowers) and misses the crabs,
  shrimps and Nephrops that make up 50-80 % of cod/whiting bed prey.
- The 1986 grabs are matched to 1981-2025 stomachs. That is not shown to be the main problem: the 1991 set fails
  the control too.
- AFDW-to-wet factors are judgement.
- The sample is a small public subset (whiting 1981 and SE IBTS lost to unweighed or unrecorded prey).
- No gastric evacuation parameters for flatfish. Haddock has 25 rectangles and two eras.
- Hour enters only as a covariate; samples are daytime IBTS mostly.
- Cod and whiting also eat fish, so any bed-prey X measured on them is X_bed/(1 + X_fish).

## Sources

- NSBS 1986 DwC-A: https://ipt.vliz.be/eurobis/resource?r=nsbs (OBIS dataset 82c51e92-e66f-44ca-a02a-b6071c7e188f;
  Craeymeersch, Kingston, Rachor, Duineveld, Heip, Vanden Berghe; Künitzer et al. 1992, ICES J. Mar. Sci. 49:127).
  [D]
- NERC P01 SDBIOL03 = AFDW biomass per unit area of bed (vocab.nerc.ac.uk). [F]
- ICES WGSAM 2024 Table 3-7 evacuation, Hansson et al. 1996 FB4 cod Cmax, via `../Födonivå och mättnad i fält/scripts/B_evacuation.py`. [F as cited there]
- NSBP 2000 (vliz.be/vmdcdata/nsbp) exists split by laboratory with mixed biomass conventions. Not used.
