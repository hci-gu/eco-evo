# Functional-response shape per pair: mammals and plankton

Scope: the evidence on Holling Type II vs Type III, feeding thresholds and prey switching for
(A) harbour seals and harbour porpoises on fish, and (B) mesozooplankton (copepods) and
microzooplankton on their food. Every item is classified by the spatial and temporal scale at which
it was measured. Date: 2026-11-26. **Research only. Nothing in the model was changed.**

## Tags

- **[F]**: full text read with text tools (pdftotext, or raw HTML).
- **[F-WF]**: full text read through a WebFetch summary. Quotes are as WebFetch returned them and
  are not checked against the PDF.
- **[A]**: abstract only. **[S]**: secondary source. **[D]**: my derivation. **[J]**: judgement.
- **PROXY**: not the model species or not the model region.

## Scale classes

| Class | Meaning |
|---|---|
| **LAB** | Tank or bottle, fixed prey concentrations, hours to days. Measures the *behavioural* (instantaneous) response. |
| **LOCAL** | Field, patch, dive or single-layer scale, hours to about 2 days, at or below a few km. This is about the scale of one model cell and tick (1 km2, 6 h). |
| **REGIONAL** | Field availability averaged over a foraging range of tens to about 100 km and days to a quarter (survey index x accessibility or buffer), against diet composition. |
| **COLUMN** | Plankton: the whole euphotic or mixed column, integrated over layers with different food. |
| **COMMUNITY** | Many grazer species measured together (for example dilution experiments), giving an emergent response. |

## Why scale decides the verdict (the engine, restated)

- The engine computes intake per 1 km2 cell per 6 h with a shared-handling multi-prey disc:
  - lambda_j = a_j B_j (Type II) or a_j B_j^2 (Type III);
  - intake_j = p_j lambda_j / (1 + sum_k p_k h_k lambda_k + w B_pred).
- Mammals and zooplankton choose p_j through the policy. Predator placement between cells is also
  learned.
- In Gentleman et al. 2003's terms [F]:
  - the engine with constant a_j and p = 1 is **Class 1 (no switching)**;
  - Type III terms make it **Class 2 (passive switching)**;
  - a learned p_j that depends on relative prey densities makes it **Class 3 (active switching)**.
- A Type III fitted at REGIONAL scale bundles three things in one exponent: the behavioural
  response, the aggregative response (where predators go), and diet averaging over individuals.
  Asseburg 2006 [F] says this in so many words (quoted below).
- The engine resolves predator placement explicitly and gives mammals and zooplankton a learned p.
  A regional m > 1 written onto a per-cell pair can therefore count the same switching twice [J].

---

## A. Mammals

### A1. Evidence table

| Source | Predator (member / proxy) | Prey | Scale class | Fitted form / exponent / threshold | Short verbatim quote | Tag |
|---|---|---|---|---|---|---|
| Middlemas, Barton, Armstrong & Thompson 2006 (Proc R Soc B 273:193) | Harbour seal, Cromarty Firth / River Conon, NE Scotland | Adult salmonids (one prey group) | REGIONAL / estuary, **one year (2000)**. Monthly diet from 295 scats (Table 1 lists Feb-Aug) against a monthly river angling-catch index (% of the series maximum). Seals here "typically travel 40–60 km out to sea on foraging trips of several days". | Generalised Michaelis-Menten on **% salmonid by weight in the diet**: diet = F N^x/(G^x + N^x). Fit: **x = 15**, F = 0.59 (the July diet share is 59.0 %, so the fit is in fractions), printed "0.42 15" (that is G^15). The step therefore sits near 42 % of the peak catch index [D]; the unit of G is not stated. AIC: type 3 48.7, type 1 52.4, type 2 54.5. Akaike weights 0.83 / 0.12 / 0.04. Aggregative response "relatively weak". | "the functional response was a sigmoid shape type 3 ( x =15; figure 1 )" | [F] raw PMC HTML; PROXY (prey) |
| Smout, Rindorf, Hammond, Harwood & Matthiopoulos 2014 (ICES JMS 71:81) | Grey seal, UK North Sea (4 haul-out groups) | 12 prey types (cod, whiting, saithe, haddock, Norway pout, plaice, herring, sole, sprat, dragonet, sea scorpion, sandeel) + other | REGIONAL: IBTS CPUE on a 5 km grid, weighted by a telemetry accessibility surface around haul-outs; quarters of 1985 and 2002; 11 diet estimates from 1370 scats; sandeel partly imputed with prior N(50, 20). | Diet-composition MSFR. **m fixed**: 1 (model 1) vs **1.5** (model 2). DIC 760 vs 706; Bayes factor 5.4e11. m = 1.5 "based on ... experiments with captive seals" (Gallon 2008). | "the Type 3 model was clearly favoured during model selection" (abstract) | [F-WF] text; abstract [A]; PROXY (grey seal) |
| Ransijn 2023, PhD thesis, St Andrews, "Marine mammal predator-prey interactions in the North Sea", ch. 4 | Grey and **harbour seal**, North Sea (Orkney, Moray, central, southern) | Harbour seal main prey: cod, dragonet, herring, ling, mackerel, plaice, saithe, sandeel, scorpion fish, sole, whiting | REGIONAL: Tweedie GAM prey maps (IBTS/BTS, quarter) x accessibility decaying with distance from haul-out (166 tagged harbour seals). Trips truncated to 3 d (harbour) / 4 d (grey) to match otolith passage. Availability rescaled to max = 100. 1316 harbour seal scats. | Models: m = 1; m = 1.5; one common m estimated; species-specific m. Harbour seal best is common m, **m = 2.78 (95 % CI 2.31-3.37)**. Grey seal m = 2.15 (1.84-2.52). Species-specific m fitted worse for harbour seals (dELPD -13.6). Type II worst (dELPD -31.3, SE 8.1). Relative a (sandeel = 1): herring 0.68, ling 0.70, saithe 0.59, cod 0.47, whiting 0.03. | "a type III functional response is clearly preferred over a type II functional response for both grey and harbour seals" | [F] |
| Ransijn 2023, same, method caveat | as above | as above | REGIONAL | The exponent is identified from **diet shares** against availability *rescaled per species*, not from absolute intake. a and m are confounded. | "the functional response was modelled on a population level assuming that broad scale variation in prey availability is linked to changes in diet composition"; "an increase in a has a similar effect on the shape as a decrease in m" | [F] |
| Ransijn, Hammond, Leopold, Sveegaard & Smout 2021 (Ecol Evol 11:17458) | Harbour porpoise, southern North Sea (Dutch strandings) | Sandeel, sprat, whiting, herring, cod, gobies, other | REGIONAL: NS-IBTS BPUE (< 40 cm) inside a circular buffer around each stranding. Buffer radius = the telemetry minimum-enclosing-circle diameter (Table 1, by quarter, age and sex): **26-42 km (2 d), 50-66 km (4 d, the DIC window), 73-89 km (6 d), 97-113 km (8 d)**. | m = 1 vs **m = 1.5 fixed**. DIC 117 216 vs 97 202 (4-day window). | "prey switching behavior was confirmed by the favored type III functional response model" | [F] (project copy) |
| Smout & Lindstrom 2007 (MEPS 341:277) | Minke whale, Barents Sea (PROXY cetacean) | Capelin, herring, krill | **LOCAL**: undigested stomach contents of 26 whales (single recent feeding event), acoustic survey of the same area **within 2 d**, prey sampled with a Gaussian movement kernel of **1.83 n mile**. | Shape m *estimated* per prey. Gamma prior: capelin 1.69, herring 1.61, krill 3.98. **Uniform prior: capelin 1.06**, herring 1.57, krill 3.95. Sensitivity: "At high values of theta, m tended to be close to 1." Wide-scale study (Tjelmeland & Lindstrom 2005) differed. | "parameter estimates of the MSFR depend crucially on the spatial scale over which a whale is assumed to have foraged" | [F]; PROXY |
| Asseburg 2006, PhD thesis, St Andrews (sec. 2.4.3, 6.2) | Generalist predators (hen harrier, harp seal) | - | Theory / method | Type III can come from (i) learning or search image, (ii) prey refuges, (iii) density-dependent foraging effort, (iv) averaging step-like individual responses, (v) spatial processes. The population functional response "combines both the behavioural, instantaneous functional response and the predator's aggregative response". | "one should not expect the two approaches to give similar estimates of the functional response" | [F] |
| Gallon 2008, PhD thesis, St Andrews (ch. 6) | Grey seal, captive (temporarily captive wild animals, SMRU pool) | Herring, sprat, haddock, whiting, mackerel offered in paired tubes, proportions 10-90 % | **LAB** | No functional response fitted: the term occurs only in the closing discussion; no Type II/III and no exponent. Seals maximised perceived weight gain in 84.9 % of trials. One adult switched from herring (week 1) to haddock (weeks 2-3), with > 80 % haddock eaten. Individual preferences. | "This behaviour could be attributed to the evolution of either the search image or of the nutrient requirements"; "Choices exhibited by the seals during the trials could have been influenced by learning." | [F] |
| Tollit, Thompson & Greenstreet 1997 (Can J Zool 75:1508) | Harbour seal, Moray Firth | Pelagic schooling fish vs demersal / benthic fish | REGIONAL / firth: diet vs dedicated fishery surveys, Jan 1992, Jan 1994, Jun 1992 | No fit. Diet is all-or-nothing by the relative abundance of pelagic schooling prey (a switching signature). | "Diet composition was almost totally dominated by either pelagic species or species dwelling on or strongly associated with the seabed, depending upon the relative abundance of pelagic schooling prey." | [A] |
| de la Vega et al. 2016 (PLoS ONE 11:e0155727) | Harbour seal, Sylt-Romo Bight | Pelagic vs benthic fish | REGIONAL / seasonal: vibrissa stable isotopes vs bight fish surveys | Diet follows seasonal availability. No fit. | "opportunistic behavior of harbor seals foraging on one of the most abundant prey species in the sea, but not necessarily on the most abundant one" | [F] |
| Vance et al. 2021 (Sci Rep 11:6514) | Harbour seal, German Wadden Sea, offshore trips into the North Sea | Unknown fish | **LOCAL**: accelerometer prey-capture attempts per dive and per day | Rates only, no prey density: "Typically, 15-25 large prey captures were detected per day". Median 44 m between capture attempts. | (as given) | [F] |
| Iorio-Merlo, Graham, Hewitt, Aarts, Pirotta, Hastie & Thompson 2022 (Proc R Soc B 289:20212261) | Harbour seal (29 GPS, 5 accelerometer) | - | **LOCAL** (dives, ARS bouts) | No functional response. Area-restricted search starts from memory and from recent catch attempts: patch use is a learned decision. | "both spatial memory and prey encounters increased the probability of seals initiating ARS" | [A] |
| Wisniewska et al. 2016 (Curr Biol 26:1441) | Harbour porpoise, Danish waters (DTAG) | 3-10 cm fish | **LOCAL** (buzz level, hours) | Capture success **0.91-0.97**; encounter (buzz) rates 0-200 /h by day and 50-550 /h after dusk. Prey density not measured, so no functional-response shape. | "Porpoises hunt up to 550 small fish prey per hour with a >90% capture success rate" | [F] (author proof) |
| Smout et al. 2010 (PLoS ONE 5:e10761) | Hen harrier (PROXY method) | 3 prey | REGIONAL | MSFR method; a "predator pit" for one prey only when alternatives are scarce. | "a 'predator pit' for one prey species only occurs when the availability of other prey species is low" | [F]; PROXY |
| Matthiopoulos et al. 2008 (Mammal Review 38:167) | Grey seal, Steller sea lion | - | Review | Preferences vary with prey composition. Spatial heterogeneity and individual variation change management predictions. | "the way in which individual competitors' preferences for particular prey or target species vary in response to variations in the population composition of these prey" | [A] (OpenAlex abstract) |
| Neuenhoff et al. 2019 (via project note "Täthetsberoendets styrka per grupp") | Grey seal, Baltic cod | Cod | REGIONAL / stock model | Type II used. Fine-scale switching may not show at larger scales "because of the aggregative behavior of cod". | (quoted in the project note) | [S] |

### A2. Notes on the table

- **Middlemas.** DOI 10.1098/rspb.2005.3215 (Crossref by title). Earlier project notes linked
  PMC1560021, which is the paper read here.
  - x = 15 on a 0-100 % index with G = 0.42 makes the response almost a step [D]. As a
    **diet-share** response, that means seals take salmonids only in the months when salmonids
    run.
  - It is one prey group at estuary scale and monthly resolution. It cannot be separated from where
    seals forage that month; the authors themselves say "Switching between prey types may result
    from seals adopting different foraging locations, or foraging strategies" [F].
- **What a diet-composition MSFR identifies.** Smout 2014 and Ransijn 2021 and 2023 fit
  c_i / sum c_j = a_i N_i^m / sum a_j N_j^m, with N rescaled per species. That is the switching
  (relative-preference) exponent [D].
  - It does not measure the low-density shape of *absolute* intake, because total intake is never
    observed.
  - In two of the three fits m was **fixed at 1.5**, not estimated.
  - The quantity m measures is what the engine's learned p_j already produces when the policy
    shifts its attack weights with relative prey density [J].
- **Smout & Lindstrom 2007** is the only mammal MSFR at near-cell scale (1.8 n mile kernel, about
  3.4 km; within 2 d). It is a PROXY (baleen whale, schooling pelagic prey).
  - It also finds m > 1, which argues **against** "Type III is purely a regional artefact".
  - But m rises as the kernel narrows, and capelin is m = 1.06 under a uniform prior. So the local
    exponent is prior-dependent for the main fish prey. Krill, the most patchy prey, carries the
    strongest m.
- **Seal pair specificity.**
  - In Ransijn 2023 one common m serves every harbour seal prey, and species-specific m fitted worse.
    Nothing in the fits singles out planktivores for Type III and the demersal prey for Type II.
  - The only pelagic-specific hint is Tollit 1997 [A]: an all-or-nothing switch between pelagic and
    benthic diets with the relative abundance of pelagic schooling fish. That is a REGIONAL,
    seasonal pattern.
- **Is switching a decision?**
  - The direct evidence that pinniped switching is a choice is LAB (Gallon 2008: preference shifts
    over weeks, attributed to search image, nutrients or learning) and LOCAL (memory- and
    encounter-driven patch use, RSPB 2022).
  - None of the regional fits can tell behaviour from aggregation.
  - No source gives a harbour seal or porpoise intake rate against measured **local** prey density.

---

## B. Plankton

Unit conversions used below [D]:
- 1 umol N/l = 6.625 x 12.01 = 79.6 ug C/l (Redfield). 1 mmol C/m3 = 12.01 ug C/l.
- The library's own factor: 1 t WW/km2 in a 10 m layer = 10 ug C/l (C:WW 0.1, stated in the
  `zooplankton_preys_on_phytoplankton` comment).
- The sibling note `Mikrozooplankton/microzooplankton.md` uses phytoplankton C:WW 0.042. At that
  factor the same t/km2 would be 0.42x the ug C/l given here. All literature values are therefore
  kept in ug C/l.

Model values in those units [D, factor 0.1]:

| Pair | Form | Value |
|---|---|---|
| zoo -> mixed-layer phyto | Type III | half-saturation 1/sqrt(a h) = 1/sqrt(0.03 x 4) = 2.9 t/km2 = **29 ug C/l** |
| zoo -> subsurface phyto | Type II | half-saturation **50 ug C/l** |
| zoo -> microzooplankton | Type III | 1/sqrt(0.1 x 4) = 1.58 t/km2 = **16 ug C/l** |
| microzooplankton -> phyto | Type II on F^2/(F + F0) | F0 = **12 ug C/l**; half-saturation **70 ug C/l** |

### B1. Copepods on phytoplankton: thresholds and sigmoid clearance

| Source | Predator | Prey | Scale | Form / value | Short verbatim quote | Tag |
|---|---|---|---|---|---|---|
| Frost 1975 (L&O 20:263) | *Calanus pacificus* females (PROXY for *C. finmarchicus/helgolandicus*) | Diatom *Thalassiosira fluviatilis* | LAB | Threshold: filtering is constant down to an ingestion of ~15 % of the maximum hourly ration, then depressed. Threshold concentration depends on particle size. Value in ug C/l **not obtained**. | "copepods filtered at a constant maximal rate until their ingestion rate fell below about 15% of the maximal hourly ration" | [A]; PROXY |
| Mullin, Stewart & Fuglister 1975 (L&O 20:259) | Copepods (reanalysis) | Phytoplankton | LAB (compilation) | Rectilinear preferred, hyperbolic not rejected. Listed by Gentleman 2003 under both Type 2 and Type 3 threshold. | "The choice of a model was particularly crucial at very low concentrations of food." | [A] |
| Kiorboe, Saiz & Viitasalo 1996 (MEPS 143:65) | *Acartia tonsa* (Skagerrak/Kattegat member genus; PROXY species) | Diatom *T. weissflogii*; ciliate *Strombidium sulcatum* | LAB, calm water, 24 h | **Sigmoid (Type III) on diatoms alone**: ingestion saturates above 500 cells/ml, clearance peaks at ~250 cells/ml. At ~90 pg C/cell (Gismervik & Andersen 1997 Table 4) that is a clearance peak at **~23 ug C/l** and saturation at **~45 ug C/l** [D]. Ciliates at 12 /ml depress diatom feeding. | "Acartia tonsa shows a sigmoid functional response (Holling type III) in diatom ingestion rate" | [F] |
| Gismervik & Andersen 1997 (MEPS 157:247), discussion summary | *Acartia* spp. | Diatoms; small flagellates | LAB (literature) | Diatom clearance falls below ~100-500 cells/ml, "~4 to 40 ug C/l". Flagellates: maximum clearance at higher concentration (*Rhodomonas baltica*, 150 ug C/l). Calanus thresholds cited (Parsons et al. 1969; Frost 1975). | "For diatoms, the clearance rate decreases when the abundance is below ~100 to 500 cells ml-1, or ~4 to 40 ug C l-1." (OCR "pg" read as ug) | [F] |
| Kiorboe, Saiz, Tiselius & Andersen 2018 (L&O 63:308) | *Acartia tonsa* (two modes), *Oithona davisae* (ambush), *Temora longicornis*, *Centropages typicus* (feeding current) | Small phytoplankton; motile prey | LAB + literature survey | Ambush feeders: Type II with invariant effort. Feeding-current feeders: Type II or III. *Acartia* feeding-current mode is Type III, with effort reduced at low prey. **Temora and Centropages: Type II** at ~100 % and ~50 % effort, independent of prey. Literature tally **88 Type II, 30 Type III** (slides). Theory: a metabolic cost of feeding gives a threshold and Type III; predation risk alone gives Type II. | "Passive ambushing copepods have invariant foraging behavior and a type II functional response"; "The obligate active feeders, however, follow a type II response inconsistent with the theoretical prediction." | [A] + ICES ZP6 2016 slides [F] |
| Chenillat, Riviere & Ohman 2021 (PLoS ONE 16:e0252033) | Copepods, other crustaceans, ciliates, HDs (compilation, refs 55-69) | Phytoplankton | LAB (compilation) | Ingestion threshold mean 1.6 (0.2-2.6) mmol C/m3 = **19 (2.4-31) ug C/l**. Clearance-decline threshold mean 2.4 (0.4-5.0) mmol C/m3 = **29 (4.8-60) ug C/l** [D]. Recommends a size-dependent threshold refuge. | "a mean of 1.6, minimum of 0.2 and maximum of 2.6 mmol C m-3 for copepods and other crustaceans, ciliates, and heterotrophic dinoflagellates" | [F] |
| Meyer-Harms, Irigoien, Head & Harris 1999 (L&O 44:154) | *C. finmarchicus* females, Norwegian Sea Sta. M | Natural phytoplankton | LOCAL field (bottle incubations, pre-bloom to post-bloom) | No fit. Pre-bloom (0.32 ug chl/l) clearance 22-100 ml/cop/d, against 75-92 in the bloom (2.1 ug chl/l). That is not a strong collapse of clearance at low food [J]. Selects diatoms and dinoflagellates at low concentration. | "C. finmarchicus showed a selection for diatoms throughout the study period and for dinoflagellates, before and after the spring bloom, despite the low concentration of both groups" | [A] |

### B2. Copepods on microzooplankton: switching

| Source | Predator | Prey | Scale | Form / value | Short verbatim quote | Tag |
|---|---|---|---|---|---|---|
| Kiorboe, Saiz & Viitasalo 1996 | *A. tonsa* | Ciliate *S. sulcatum* + diatom | LAB | **Clearance of the ciliate was near-constant whatever the diatoms.** With diatoms, ciliate ingestion is unsaturated up to ~20 /ml; alone it saturates below 20 /ml. Switching shows as **lower diatom clearance when ciliates are abundant** (time shifts to ambush feeding). The authors flag this ciliate as atypical: it cannot escape a feeding current. | "clearing of ciliates was almost constant and independent of the availability of the alternative prey (diatoms)" | [F] |
| Saiz & Kiorboe 1995 (MEPS 122:147) | *A. tonsa* | *S. sulcatum* alone | LAB | **Type II** fitted. Saturation above 20 ciliates/ml = **~35 ug C/l** [D: 14 663 um3 x 0.12 pg C/um3 = 1.76 ng C/cell]. Maximum clearance 137-183 ml/d. | "This response resembles a Holling type II response (Holling 1959)" | [F] |
| Gismervik & Andersen 1997 (MEPS 157:247) | *Acartia clausi* (Oslofjord-region species) | Ciliate *Strobilidium undinum* + diatom *T. weissflogii* | LAB, 14C, 11 C | **Type 3 on ciliates with algae present, and on algae with ciliates present.** Switching exponent **n = 2.1**, significantly > 1 (p < 0.05). Incipient limiting concentrations: algae 0.7 uM N (**~56 ug C/l**), ciliates 0.3 uM N (**~24 ug C/l**) [D, Redfield]. The model needed Type 3 for copepod-ciliate coexistence. Ciliate feeding threshold of *A. tonsa* on *S. reticulatum* 0.3 ug C/l (Jonsson & Tiselius 1990, cited). | "A. clausi displayed a Holling type 3 functional response (which differed significantly from a type 2 response, p < 0.05) for ciliates when there was a constant abundance of algae present" | [F] |
| Tiselius 1989; Calbet & Saiz 2005 (via `Mikrozooplankton/microzooplankton.md`) | *A. clausi*, *Centropages hamatus*; global | Ciliates | LOCAL field / review | Ciliates are over-represented in copepod diets relative to their abundance. Ciliate share 49 % below 50 ug C/l phytoplankton, 22 % above 500. | (see sibling note) | [F] of sibling note |
| Landry 1981, via Kiorboe et al. 1996 | *C. pacificus* | Diatom + nauplii | LAB | Calanus fed disproportionately on the more abundant of 2 prey. Response to relative vs absolute concentration not separated. | "it is likely that prey switching in C. finmarchicus, like that in A. tonsa, is caused by a change in the time allocated to different feeding behaviours" | [S] |

### B3. Microzooplankton on phytoplankton

| Source | Predator | Prey | Scale | Form / value | Short verbatim quote | Tag |
|---|---|---|---|---|---|---|
| Strom, Miller & Frost 2000 (MEPS 193:19) | Protist grazers (lab compilation, Fig. 4: tintinnids, *Strobilidium*, *Gymnodinium*, *Oblea*, *Gyrodinium*) | Algae | LAB (compilation) | **No direct evidence of feeding thresholds in protists.** Clearance tends to rise as food falls. Reported thresholds were inferred from growth thresholds. Model thresholds of ~10 ug C/l match observed HNLC minima. | "there is no convincing evidence for feeding thresholds in studies of protist functional responses"; "in no case does clearance drop to low, near-zero levels" | [F] |
| Lessard & Murrell 1998 (AME 16:173) | Natural microzooplankton community, Sargasso Sea | Phytoplankton | COMMUNITY (dilution experiments vs ambient chl) | Michaelis-Menten **with a threshold**, C0 = **0.035 (0.030-0.040) ug chl/l**, or 0.024 when null slopes are excluded. At C:chl 50 that is ~1.2-1.8 ug C/l [D, C:chl assumed]. | "A threshold chlorophyll level was apparent" | [F] |
| Strom 1991 (MEPS 78:103) | *Gymnodinium* sp. (HD), subarctic Pacific | *Synechococcus*; *Isochrysis* | LAB | Asymptotic (Type II) on both. Apparent threshold on *Synechococcus* below ~20 ug C/l (OCR "pgC"), with clearance rising with food on that prey only. | "There was apparently a grazing threshold for ingestion of Synechococcus" | [A] |
| Hansen, Bjornsen & Hansen 1997 (L&O 42:687), via sibling note | Ciliates, HDs | Various | LAB (compilation) | Hyperbolic. Mean K ~2 ppm (~240 ug C/l); ciliates lower. | (sibling note) | [F] of sibling note |
| Jonsson 1986; Verity 1985; Montagnes 1996 (via sibling note) | Oligotrich ciliates, tintinnids | Flagellates | LAB | Hyperbolic, "no apparent feeding threshold" (Jonsson). The **growth** threshold is 10-100 ug C/l (Montagnes), which is a numerical-response threshold, not a feeding one. | (sibling note) | [A]/[F] of sibling note |
| Chen, Laws, Liu & Huang 2014 (L&O 59:639) (via sibling note) | Field communities, 96 dilution experiments | Phytoplankton | COMMUNITY | Type II, Type III and rectilinear "perform equally well". A pooled Type III K of 0.2 ug chl/l was reported [S]. | (sibling note) | [A] |

### B4. Column-scale emergence (Morozov)

| Source | Predator | Scale | Finding | Short verbatim quote | Tag |
|---|---|---|---|---|---|
| Morozov 2010 (J Theor Biol 265:45) | Herbivorous zooplankton, literature in situ data | COLUMN | Column intake against **total** column food is often sigmoid even when each layer is non-sigmoid, because zooplankton feed mostly in the layers with high algal density. The cause is not learning, alternative food or refuges. | "the rate of food intake by the whole zooplankton population in the column, as a function of total amount of food, often exhibits a sigmoid behaviour"; "this concerns plankton models without vertical resolution" | [A] (Europe PMC abstract) |
| Morozov & Arashkevich 2008 (Math Model Nat Phenom 3:131) | Model | COLUMN, layered | Local (per-layer) response non-sigmoid; the overall response becomes sigmoid through food-dependent migration, with light attenuation by phytoplankton important. | "In each layer, the functional response (local response) is suggested to be non-sigmoid." | [A] |
| Morozov, Arashkevich, Reigstad & Falk-Petersen 2008 (DSR II 55:2285) | *Calanus glacialis*, Barents Sea (PROXY), 3 cruises 2003-05 | COLUMN, field | Average algal intake was Type III, against Type I/II in the lab. Attributed to vertical heterogeneity and active vertical movement. | (no abstract text obtained) | [S] (search summaries only) |

**Applies to the model?** [J]
- The between-layer mechanism is partly resolved: zooplankton has separate pairs on the mixed-layer
  and the subsurface (chlorophyll-maximum) phytoplankton, and a learned eat/rest choice and p_j
  across them.
- So the part of a column-sigmoid that comes from feeding in the richer of these two layers is
  already in the engine.
- What is **not** resolved is heterogeneity inside each layer: thin layers within the mixed layer,
  and the structure of the 30 m chlorophyll-maximum slab, which the engine dilutes uniformly over
  H(t).
- Morozov's mechanism therefore supports some Type III on the mixed-layer pair only as a
  stand-in for within-layer patchiness. It is weaker justification for a pair whose layer is
  explicitly modelled than for a one-box model.

### B5. How biogeochemical models choose the form

| Model | Mesozooplankton form | Microzooplankton form | Source | Tag |
|---|---|---|---|---|
| ERSEM 15.06 (Z4 mesozooplankton) | Type II on total prey F with **dynamic preference**: s_i = suprey_i x P_i/(P_i + minfood). Every prey's term is therefore P_i^2/(P_i + minfood) at low food, a perception sigmoid. **minfood 12, chuc 36 mg C/m3**, sum 1.0 /d. Overwintering below 300 mg C/m2. | Z5 microzooplankton: the same form, minfood 12, chuc 32, sum 1.25 | GitHub `pmlmodelling/ersem` `src/mesozooplankton.F90` (comment: "prey preferences are dynamically adapted so that more abundant prey types are preferred") and the 15.06 testcase yaml | [F] code |
| ECOSMO (FABM `nersc/ecosmo/ecosmo_operational.F90`) | **Type II** multi-prey with fixed preferences, Zl on flagellates, diatoms and microzooplankton. Rg 0.5 mmol N/m3 = **~40 ug C/l** [D]. Type III (`**2`) and ERSEM-style perception variants are present but **commented out** as "EXPERIMENT". | Zs Type II, same Rg | code | [F] code |
| Fasham et al. 1990 | Proportion-based (Class 3 active switching): preference p_i N_i / sum p_r N_r, then Type II on the weighted food. Gentleman 2003 shows it gives sub-optimal feeding at low density. | - | Gentleman et al. 2003 Table 4a | [F] of Gentleman |
| NEMURO (Kishi et al. 2007) | Not verified here (no code or full text read). | - | - | gap |
| HNLC models (Frost 1993; Fasham 1995) | Thresholds included to stabilise; Strom et al. 2000 argue the lab protist data do not show them. | - | Strom et al. 2000 | [F] |

Gentleman et al. 2003 (DSR II 50:2847) [F]:
- They define the no / passive / active switching classes.
- They warn that most passive-switching forms force every prey to the same Type.
- They note that single-resource responses "are generally resource-dependent".
- They advise using the implied single-resource response to choose a form. In their words: "The
  implied single resource response, Ii^imp, is perhaps the most important diagnostic for this
  assessment."

Gentleman & Neuheimer 2008 (J Plankton Res, doi 10.1093/plankt/fbn078) [A]: "it is shown that
these results are not due to zooplankton satiation versus non-satiation". Stability hinges on
food-limited clearance rates, and acclimation lags change the outcome.

---

## Verdict per pair (local scale, one cell, one 6 h tick)

### Seals -> benthivores, whiting, water column (Type II today)

- **Verdict: no local evidence of shape.** The Type III support is regional diet-switching.
  Keeping Type II is a modelling choice [J], not a measured local shape.
- All the Type III support (Ransijn 2023, m = 2.78; Smout 2014; Middlemas) is REGIONAL
  diet-composition switching on rescaled availability, and it applies to all prey alike, the
  demersal ones included.
- What is local is learned: LAB preference shifts (Gallon) and LOCAL memory- and encounter-driven
  patch use. That is what the policy's p_j and movement already carry.
- No local intake-vs-density data exist. The one near-local MSFR, a PROXY (Smout & Lindstrom
  2007, minke whale), finds m > 1, so Type II is not proven locally either.

### Seals -> planktivores (the only Type III fish pair)

- **Verdict: no local evidence of shape**, the same evidence as the demersal pairs. Nothing
  supports Type III on this pair alone.
- Keeping Type III here, or moving it to Type II, is a modelling choice [J]. Type II would make it
  consistent with the other seal pairs.
- The regional fits give no pelagic-only exponent; a common m fits best and species-specific m
  fits worse.
- Tollit 1997's pelagic/benthic all-or-nothing diet is REGIONAL and seasonal, a switching or
  aggregation signal that p_j and placement can produce.
- Keeping Type III here adds a stock-scale switching term on top of the learned p
  (double-counting risk) [J].
- A defensible reason to keep it would be a **local** one: schooling prey that are rarely
  encountered at low density, a patchiness effect inside the cell. No source measured that for
  seals.

### Porpoises -> planktivores, benthivores, whiting, water column (Type II today)

- **Verdict: no local evidence of shape.** The Type III support is regional diet-switching.
  Keeping Type II is a modelling choice [J].
- Ransijn 2021's Type III is REGIONAL. For the 4-day window that the DIC refers to, the buffer
  radius is ~50-66 km. The m was fixed at 1.5.
- The local data (Wisniewska 2016: capture success > 0.9, buzz rates up to 550 /h) show no density
  dependence, because prey density was not measured.
- The one near-local cetacean MSFR (Smout & Lindstrom 2007, PROXY) finds m > 1. Its main fish prey
  (capelin) is m ~1.06 under an uninformative prior, while krill, the most patchy prey, is m ~4.
- **A residual patch-scale Type III cannot be excluded** [J].

### Zooplankton -> mixed-layer phytoplankton (Type III today)

- **Verdict: mixed. Threshold / Type III is plausible.** Moderate strength.
- The LAB support is behavioural and species-dependent. *Acartia* (Kiorboe 1996, and the 2018
  feeding-current mode) and *Calanus pacificus* (Frost 1975, PROXY) show depressed clearance at low
  food. *Temora* and *Centropages*, active feeders, are Type II at constant effort. The literature
  tally is 88 Type II to 30 Type III.
- No *C. finmarchicus/helgolandicus* functional-response fit was found (gap). The field Calanus
  data (Meyer-Harms 1999) show no strong collapse of clearance at ~0.3 ug chl/l.
- The Type III mechanism, reduced foraging effort, overlaps with the engine's learned eat/rest
  choice [J].
- Column-scale sigmoidality (Morozov) applies only to within-layer heterogeneity.
- The literature threshold / half-saturation range: clearance drops below **~4-60 ug C/l** (mean
  ~29 in Chenillat's compilation; diatoms ~4-40 per Gismervik). The model's 29 ug C/l Type III
  half-saturation sits inside it.

### Zooplankton -> subsurface phytoplankton (Type II today)

- **Verdict: Type II is consistent** with the same evidence, given that this layer is resolved
  explicitly. Weak to moderate.
- Using Type II here and Type III on the mixed layer is not supported by any pair-specific source
  [J]. The animals are the same and only layer thickness differs.

### Zooplankton -> microzooplankton (Type III today)

- **Verdict: Type III / switching is supported at LAB scale** by Gismervik & Andersen 1997 (*A.
  clausi*, n = 2.1 on ciliates when algae are present). Moderate strength.
- The library comment's source is **misattributed**. Kiorboe, Saiz & Viitasalo 1996 found ciliate
  clearance near-constant (no Type III on ciliates); their switching shows up in *diatom* clearance.
  Saiz & Kiorboe 1995 fitted Type II on ciliates alone.
- The switching is a behavioural mode choice (ambush vs feeding current). In the engine that is
  what the learned p_j between phytoplankton and microzooplankton represents. A Type III exponent
  on top of it is partly double-counted [J].
- Literature limiting concentrations are ~24 ug C/l (*A. clausi*) and ~35 ug C/l (*A. tonsa*
  saturation). The model's half-saturation is 16 ug C/l.

### Microzooplankton -> phytoplankton, both layers (Type II on F^2/(F + F0), F0 = 12 ug C/l)

- **Verdict: Type II at LAB scale.** Strong; there is no lab feeding threshold (Strom 2000; Jonsson
  1986).
- A threshold appears only at COMMUNITY scale (Lessard & Murrell 1998: 0.024-0.035 ug chl/l, about
  1-2 ug C/l), far below the model's 12 ug C/l.
- The ERSEM-style perception term is a modelling choice (ERSEM, ECOSMO-experimental), not a measured
  protist trait. That agrees with the sibling note's conclusion.

## Gaps (honest list)

- No harbour seal or porpoise intake measured against **local** prey density. Captive harbour seal
  functional-response experiments were not found, and Gallon 2008 fits none.
- Smout 2014's m = 1.5 rests on Gallon 2008, which reports no functional-response exponent. The link
  is unexplained.
- Middlemas 2006: the number of monthly points behind the fit was not verified beyond Table 1
  (Feb-Aug).
- No *C. finmarchicus/helgolandicus* lab functional-response fit. Frost 1975's threshold in ug C/l
  was not obtained (abstract only).
- Kiorboe et al. 2018 full text (Wiley, DTU Orbit, Digital.CSIC) was blocked; the ICES 2016 slides
  were read instead.
- Morozov 2010 and Morozov et al. 2008 full texts were blocked (HAL bot wall, Elsevier).
- NEMURO grazing form not verified. ERSEM, ECOSMO and Fasham were checked.
- Tollit 1997 and Thompson et al. 1991: abstracts only.

## Sources (DOIs from OpenAlex or Crossref)

| # | Source | DOI / location | Tag |
|---|---|---|---|
| 1 | Middlemas SJ, Barton TR, Armstrong JD, Thompson PM 2006. Functional and aggregative responses of harbour seals to changes in salmonid abundance. Proc R Soc B 273:193-198 | 10.1098/rspb.2005.3215 (PMC1560021) | [F] |
| 2 | Smout S, Rindorf A, Hammond PS, Harwood J, Matthiopoulos J 2014. Modelling prey consumption and switching by UK grey seals. ICES JMS 71:81-89 | 10.1093/icesjms/fst109 | [F-WF] |
| 3 | Ransijn JM 2023. Marine mammal predator-prey interactions in the North Sea. PhD thesis, Univ. St Andrews | 10.17630/sta/346; hdl 10023/27182 | [F] |
| 4 | Ransijn JM, Hammond PS, Leopold MF, Sveegaard S, Smout SC 2021. Integrating disparate datasets to model the functional response of a marine predator. Ecol Evol 11:17458 | 10.1002/ece3.8380 | [F] |
| 5 | Smout S, Lindstrom U 2007. Multispecies functional response of the minke whale based on small-scale foraging studies. MEPS 341:277-291 | 10.3354/meps341277 | [F] |
| 6 | Asseburg C 2006. A Bayesian approach to modelling field data on multi-species predator prey-interactions. PhD thesis, St Andrews | hdl 10023/174 | [F] |
| 7 | Gallon SL 2008. Foraging strategies in grey seals: foraging effort and prey selection. PhD thesis, St Andrews | hdl 10023/704 | [F] |
| 8 | Smout S, Asseburg C, Matthiopoulos J et al. 2010. The functional response of a generalist predator. PLoS ONE 5:e10761 | 10.1371/journal.pone.0010761 | [F] |
| 9 | Matthiopoulos J, Smout S, Winship AJ et al. 2008. Getting beneath the surface of marine mammal-fisheries competition. Mammal Rev 38:167 | 10.1111/j.1365-2907.2008.00123.x | [A] |
| 10 | Tollit DJ, Thompson PM, Greenstreet SPR 1997. Prey selection by harbour seals in relation to variations in prey abundance. Can J Zool 75:1508 | 10.1139/z97-774 | [A] |
| 11 | de la Vega C et al. 2016. Seasonal variation of harbor seal's diet from the Wadden Sea in relation to prey availability. PLoS ONE 11:e0155727 | 10.1371/journal.pone.0155727 | [F] |
| 12 | Vance H et al. 2021. Drivers and constraints on offshore foraging in harbour seals. Sci Rep 11:6514 | 10.1038/s41598-021-85376-2 | [F] |
| 13 | Iorio-Merlo V, Graham IM, Hewitt RC, Aarts GM, Pirotta E, Hastie GD, Thompson PM 2022. Prey encounters and spatial memory influence use of foraging patches in a marine central place forager. Proc R Soc B 289:20212261 | 10.1098/rspb.2021.2261 | [A] |
| 14 | Wisniewska DM et al. 2016. Ultra-high foraging rates of harbor porpoises make them vulnerable to anthropogenic disturbance. Curr Biol 26:1441 | 10.1016/j.cub.2016.03.069 (proof: ecos.au.dk) | [F] |
| 15 | Neuenhoff et al. 2019 (via project note "Täthetsberoendets styrka per grupp/theory_and_syntheses.md") | - | [S] |
| 16 | Frost BW 1975. A threshold feeding behavior in Calanus pacificus. L&O 20:263 | 10.4319/lo.1975.20.2.0263 | [A] |
| 17 | Mullin MM, Stewart EF, Fuglister FJ 1975. Ingestion by planktonic grazers as a function of concentration of food. L&O 20:259 | 10.4319/lo.1975.20.2.0259 | [A] |
| 18 | Kiorboe T, Saiz E, Viitasalo M 1996. Prey switching behaviour in the planktonic copepod Acartia tonsa. MEPS 143:65-75 | 10.3354/meps143065 | [F] |
| 19 | Saiz E, Kiorboe T 1995. Predatory and suspension feeding of the copepod Acartia tonsa in turbulent environments. MEPS 122:147 | 10.3354/meps122147 | [F] |
| 20 | Gismervik I, Andersen T 1997. Prey switching by Acartia clausi. MEPS 157:247-259 | 10.3354/meps157247 | [F] |
| 21 | Kiorboe T, Saiz E, Tiselius P, Andersen KH 2018. Adaptive feeding behavior and functional responses in zooplankton. L&O 63:308 | 10.1002/lno.10632; slides: ICES ZP6 2016 S6 Kiorboe | [A] + slides [F] |
| 22 | Chenillat F, Riviere P, Ohman MD 2021. On the sensitivity of plankton ecosystem models to the formulation of zooplankton grazing. PLoS ONE 16:e0252033 | 10.1371/journal.pone.0252033 | [F] |
| 23 | Meyer-Harms B, Irigoien X, Head R, Harris R 1999. Selective feeding on natural phytoplankton by Calanus finmarchicus ... Norwegian Sea. L&O 44:154 | 10.4319/lo.1999.44.1.0154 | [A] |
| 24 | Gentleman W, Leising A, Frost B, Strom S, Murray J 2003. Functional responses for zooplankton feeding on multiple resources. DSR II 50:2847 | 10.1016/j.dsr2.2003.07.001 | [F] |
| 25 | Gentleman WC, Neuheimer AB 2008. Functional responses and ecosystem dynamics: how clearance rates explain the influence of satiation, food-limitation and acclimation. J Plankton Res 30:1215-1231 | 10.1093/plankt/fbn078 | [A] |
| 26 | Morozov AY 2010. Emergence of Holling type III zooplankton functional response. J Theor Biol 265:45-54 | 10.1016/j.jtbi.2010.04.016 | [A] |
| 27 | Morozov AY, Arashkevich EG 2008. Patterns of zooplankton functional response in communities with vertical heterogeneity. Math Model Nat Phenom 3:131 | 10.1051/mmnp:2008061 | [A] |
| 28 | Morozov A, Arashkevich E, Reigstad M, Falk-Petersen S 2008. Influence of spatial heterogeneity on the type of zooplankton functional response: a study based on field observations. DSR II 55:2285-2291 | 10.1016/j.dsr2.2008.05.008 | [S] |
| 29 | Strom SL, Miller CB, Frost BW 2000. What sets lower limits to phytoplankton stocks in HNLC regions? MEPS 193:19-31 | 10.3354/meps193019 | [F] |
| 30 | Lessard EJ, Murrell MC 1998. Microzooplankton herbivory and phytoplankton growth in the northwestern Sargasso Sea. AME 16:173 | 10.3354/ame016173 | [F] |
| 31 | Strom SL 1991. Growth and grazing rates of the herbivorous dinoflagellate Gymnodinium sp. MEPS 78:103 | 10.3354/meps078103 | [A] |
| 32 | Hansen PJ, Bjornsen PK, Hansen BW 1997. L&O 42:687 (via `Mikrozooplankton/microzooplankton.md`) | 10.4319/lo.1997.42.4.0687 | [F] of sibling |
| 33 | Leising AW, Gentleman WC, Frost BW 2003. The threshold feeding response of microzooplankton within Pacific HNLC ecosystem models. DSR II | 10.1016/j.dsr2.2003.07.002 | title only |
| 34 | ERSEM source code, `src/mesozooplankton.F90` and `testcases/ersem-15.06/fabm-ersem-15.06-L4-ben-docdyn-iop.yaml` | github.com/pmlmodelling/ersem (master, fetched 2026-11-26) | [F] code |
| 35 | ECOSMO operational, FABM `src/models/nersc/ecosmo/ecosmo_operational.F90` | github.com/fabm-model/fabm (master, fetched 2026-11-26) | [F] code |

Downloaded copies (untrusted data, not in the repo) were left in the session scratchpad.
