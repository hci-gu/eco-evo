# Functional-response shape for the fish predator groups, by pair and by scale

Literature note, 2026-11-26. Research only: nothing in the model, library, manifest, code, resume or
AGENTS.md was changed.

Scope: evidence on the SHAPE of the functional response (Holling II vs III, sigmoid, feeding thresholds,
dome/Type IV, prey switching) for `benthivorous_fish`, `whiting`, `predatory_fish` (water column),
`mackerel` and `planktivorous_fish` on each of their prey, sorted by the spatial/temporal scale at
which it was measured.

## 0. How to read this note

Why scale matters. The engine applies the response per 1 km2 cell per 6 h tick, with shared handling
(lambda_j = a_j B_j or a_j B_j^2; fish groups attack every prey met, p = 1). A Type III on a pair
therefore means a switching exponent b = 2 for that prey at the cell scale. Predator-prey overlap
(learned movement), prey refuges (infauna refuge, Nephrops burrows, hiding, schooling factor, depth
tables) and light are already explicit. A Type III fitted at stock scale, where it comes from overlap
or aggregation, would be counted twice if put on the per-cell pair. The question per pair is whether
there is a LOCAL (patch / haul, <= ~1 km, hours) sigmoid, switching or threshold.

Scale classes: **Lab** = tank or arena (m2); **Encl** = enclosure or mesocosm; **Local** = patch, haul or
station series (<= a few km, hours to days); **Regional** = survey strata, ICES rectangles, stock areas,
annual or quarterly means.

What a row measures: **Shape** = single-prey curve (II vs III); **Switch** = between-prey switching
exponent b (b = 1 none, b > 1 positive, b < 1 negative); **Mode** = feeding-mode threshold or switch
(filter vs particulate); **Dome** = Type IV / confusion.

Mechanism behind a sigmoid, where one is reported: **O** overlap or aggregation; **R** refuge or habitat
structure; **B** behavioural (learning, search image, active switching); **F** feeding-mode threshold;
**C** confusion or swarm; **G** gut or satiation. O and R are already explicit in the model.

Tags: [F] full text read, [P] parts of the full text read (in an earlier note), [A] abstract only, [S] secondary (another source or a search-engine summary,
no verbatim text held), [D] my derivation, [J] judgement. "WebFetch extract" = full text read through
the WebFetch summariser; quotes in those rows are as it returned them. **PROXY** = not a model member
species, not the member's life stage, or not the North Sea/Skagerrak region.

Sources already worked up in earlier notes are cited, not re-read, except Rindorf & Gislason 2005, whose
fitted exponents I read from the cached postprint for this note.

## 1. Benthic prey (infauna, epifauna, Nephrops)

| Source | Species (member / proxy) | Prey | Scale | Measures | Fitted form / value | Quote (verbatim, short) | Tag |
|---|---|---|---|---|---|---|---|
| Persson et al. 2012, MEPS 456:245 | juvenile cod (member species, PROXY stage), W Baltic / Sound | Neomysis, Crangon, Palaemon | Lab: 150 l tanks, 5 densities 12-430 prey m-2, sand / artificial eelgrass / bladderwrack | Shape | Type II for all 9 prey x habitat cases; Type III with exponent k tested and rejected, **even in structured habitat** | "The sums of squares were larger or < 5% lower with a type III model compared to a type II, i.e. a type III model generally did not improve the model fit to the data" | [F] |
| Ljungberg, Nilsson & Persson 2012, MEPS 466:215 | juvenile cod (PROXY stage) | Crangon vs Palaemon together | Lab, same tanks | Switch (prediction test) | Multi-prey shared-handling Type II (same form as the engine) predicted the mix; matched in eelgrass and bladderwrack by day; less Palaemon than predicted in sand and in the dark | "Cod selected both prey species in accordance with our predictions in eelgrass and in bladderwrack under light conditions, but a lower than predicted consumption of grass shrimp was found in sand and in bladderwrack under dark conditions" | [F] (methods), [A] (results) |
| Mattila & Bonsdorff 1998, JEMBE 227:221 | juvenile flounder Platichthys flesus (PROXY: not a member; Baltic) | juvenile Macoma balthica, amphipod Bathyporeia | Lab | Shape + Switch | Type III on both prey; slight preference for Macoma; no switching (as summarised) | none held | [S] (search summary of the abstract) |
| Smith & Smith 2020, Fish Fish 21:891 | haddock (all sizes), small cod, **witch flounder**, yellowtail flounder (member species, NW Atlantic) | benthic amphipods, bivalves, echinoderms, isopods | Regional: benthos = regional means 1956-65, "time invariant"; stomachs per region-season | Shape (multispecies, exponent 1 vs 2) | "a mix of Holling type III and type IV"; the type IV feeders (cod, haddock, yellowtail) "ate predominantly small benthic invertebrates"; large witch flounder type IV | "it was assumed benthos abundance was time invariant" | [F] |
| Smith & Smith 2020 (same) | as above | - | - | caveat | the prey field the authors call their main limit | "the absence of annual benthic macroinvertebrate surveys for this NW Atlantic region was the greatest limitation" | [F] |
| Johnson et al. 2015; Hinz et al. 2017; Hiddink et al. 2016 (in `Mättnad hos bottenbyten/summary.md`) | plaice, dab, long rough dab (members), Irish Sea / Kattegat | infauna, Amphiura | Local: 15 stations along trawling gradients | Shape (indirect) | prey x0.45 between stations, stomach fullness flat: on the plateau, no lower limb seen | see that note | [F] there |
| Hvingel & Kingsley 2006 (in the same note) | cod (member), West Greenland | Pandalus | Regional, stock model | Shape | Holling III, P50 set by the prior | see that note | [F] there (WebFetch extract) |
| Smith, Collie & Lengyel 2013; Berenboim et al. 2000 (in the same note) | haddock, cod | epifauna, shrimp | Local sites / regional | Switch (diet tracks prey) | diets track local prey over 5-250x contrasts, total intake flat | see that note | [F] there |
| Temming et al. 2004, J Fish Biol 64:1351 | haddock, whiting (members), N North Sea | sandeel (buried; nearest model analogue is epifauna "small demersal fish") | Local-to-regional: one box c. 15 x 20 nmi (~28 x 37 km), 5 days, GOV hauls | Aggregation, not shape | whiting aggregate on the sandeel patch; both eat almost only sandeel there; stomach contents rise at night | "a pronounced aggregation of whiting in the south-west part of the area, where sandeel catches were also highest" | [A] |
| Nephrops: ICES CM 1980/G:43 (Outer Silver Pit cod stomachs) and UWTV emergence work | cod | Nephrops | Regional | - | stomach occurrence rises with cod length and in summer; no functional response found anywhere | none held | [S] |

Reading [J]. The only local, controlled fits for a member species (juvenile cod on shrimps and mysids) are
Type II, including in structured habitat, which is where a refuge-driven Type III should have appeared.
The one Type III on benthic prey (juvenile flounder) is a proxy, lab, abstract-only result with no
switching, so it is most likely a refuge or burial effect (R), and the model has that as an explicit
infauna refuge. The regional NW Atlantic fits are Type III/IV against a benthos field with no time
variation, so the prey axis is regions and seasons and cannot carry a cell-scale shape. The lowest
lab density (12 prey m-2 = 1.2e7 km-2) is well above anything a low-density refuge would need to show,
so the juvenile-cod Type II is weak evidence against a Type III at very low densities.

## 2. Krill and mysids

| Source | Species | Prey | Scale | Measures | Form / value | Quote | Tag |
|---|---|---|---|---|---|---|---|
| Onsrud et al. 2004, ICES JMS 61:1278 | whiting, Norway pout, herring, sprat (members), Oslofjord | Meganyctiphanes | Local: one 120 m site, day/night acoustics + trawls | no density axis | whiting krill ~82 % of stomach weight, day and night; pout day and night; herring krill well digested; sprat none. Schools above / in the upper krill layer by day | "krill constituted up to 99% of the stomach content by weight, on average ~82%" (whiting) | [A] + WebFetch extract |
| Persson et al. 2012 | juvenile cod (PROXY stage) | Neomysis integer (mysid) | Lab | Shape | Type II (see section 1); highest attack rate of the three prey | as section 1 | [F] |
| Smith & Smith 2020 | herring, mackerel, the smaller-sized pollock (= saithe, Pollachius virens; the small <= 20 cm class itself was excluded), spiny dogfish (= spurdog, Squalus acanthias), silver and white hake (member species except the hakes) | zooplankton incl. Euphausiidae, Mysida, Copepoda, Hyperiidae | Regional: bongo stations 8-35 km apart, annual means per season | Shape | "type IV (primary) and Holling type III"; Type II the poorest fit for all but one planktivore; confusion offered as the reason | "small, dense aggregations of planktonic invertebrate prey (1,000 s-100,000 s individuals per 100 m3) may disorient or confuse many of these planktivores" | [F] |
| Jeschke & Tollrian 2007, Anim Behav 74:387 | review of 25 systems (no krill or mysid system with a fish predator) | swarming prey | Lab / field | Dome mechanism | confusion in 64 % of systems; visual predators mainly when prey are highly agile (79 % for highly agile prey) | "Tactile predators appear to be generally susceptible, whereas visual predators are susceptible mainly when their prey is highly agile" | [F] |
| Jeschke & Tollrian 2005, Oikos 111:547 | model + Odonata/Chaoborus on Daphnia (PROXY) | Daphnia swarms | Lab | Dome | confusion need not give a dome; ~10 % of >800 published responses are dome-shaped | "confusion does not necessarily lead to a dome-shaped functional response" | [F] |
| Foster et al. 2001, JEMBE 261:93 | Australian salmon Arripis trutta (PROXY) | mysid swarms | Lab | Confusion vs predator group size | groups of 6 fish attacked more successfully than single fish; no change in success with prey number per fish (as summarised) | none held | [S] |
| Fall & Fiksen 2020, Fish Fish 21:63-79 | adult cod (member), Barents / North / Baltic | 12 prey incl. krill, amphipods, capelin | Model + survey means (2 km hauls, 65 km apart) | G | cod intake gut-limited at ecologically relevant prey densities; the data scale is far coarser than the foraging scale | "the scale at which the data are sampled (trawling: approximately 2-km-long hauls and 65 km interstation distance ...) is large compared to the scale of the individual foraging process" | [F] |
| `Aptit eller fångst i krillskiktet/summary.md` (earlier note) | gadoids | krill | - | - | no gadoid ration vs in-layer krill density exists; mysid-swarm capture proxy 0.39-0.73 | see that note | - |

Reading [J]. There is no functional-response fit, at any scale, of a member species on krill alone.
The only shapes are regional (Smith & Smith: Type IV/III for zooplanktivores on a pooled zooplankton
field that includes euphausiids). The confusion mechanism they offer is a conjecture there, and the
confusion review finds visual fish predators confused mainly by highly agile prey (fish), which krill
are not relative to a gadoid strike. Onsrud's local data show day-and-night krill feeding by whiting,
pout and herring without a density axis.

## 3. Copepods (and the filter / particulate switch)

| Source | Species | Prey | Scale | Measures | Form / value | Quote | Tag |
|---|---|---|---|---|---|---|---|
| Macy, Sutherland & Durbin 1998, MEPS 172:89 | Atlantic mackerel (member) | Calanus finmarchicus C4-6 and smaller copepods | Lab tank | Mode + threshold + dome in clearance | feeding started at 4.4-14.7 copepods l-1 and stopped at 0.4 l-1 (hysteresis); ingestion = Ivlev curve with threshold 0.4 l-1, 90 % of max at 37.3 l-1; clearance peaks at 3.7 l-1 then falls (particulate -> filter) | "The mackerel initiated feeding between 4.4 and 14.7 copepods l-1"; "terminated feeding was 0.4 copepods l-1 ... an order of magnitude lower than the concentration at which they initiated feeding" | [F] |
| Macy et al. 1998 (same), discussion | - | field Calanus | Regional means vs lab thresholds | reachability | Georges Bank May-June mean C. finmarchicus 143-1430 m-3 is "too low to stimulate feeding"; only patches (12.3 l-1 locally, up to 331 l-1 nearby) reach the thresholds | "a concentration too low to stimulate feeding by mackerel according to our data" | [F] |
| Pepin, Koslow & Pearre 1988, CJFAS 45:879 | mackerel | natural zooplankton | Lab | Mode | filter-feeding activity and swimming speed rise with prey concentration; cannot satiate at 0.1 g WW m-3 in daylight | "Filter-feeding activity and swimming speed increase with increasing prey concentration" | [A] |
| Herring studies (in `Sillens vinterföda/herring_functional_response.md`): Arrhenius & Hansson 1999 (field YOY, Baltic, layer 3-30 m), Bernreuther 2007 (lab juveniles), Gibson & Ezzi 1985/1990/1992 | herring (member) | copepods, Artemia | Local field (Arrhenius & Hansson), Lab | Shape + Mode | field: Type II or linear, no accelerating limb; lab: Michaelis-Menten snatch rate, half-saturation 77.6 copepods l-1; filter feeding from >= 900 copepods l-1 (Bernreuther), 50 % of fish filter at 18 C. finmarchicus l-1 (Gibson & Ezzi 1990, via Bernreuther); the mode switch is an UPTURN above the biting plateau, not a low-density refuge | Gibson & Ezzi 1992: "above a critical prey concentration its capture rate exceeds that of biting" | [F]/[A]/[S] there |
| Bernreuther 2007 (thesis, via the herring note and a search summary) | sprat (member) | copepods | - | Mode | sprat is regarded as an obligate particulate feeder; no lab test of this exists | none held here | [S] |
| Smith & Smith 2020 | herring, mackerel (members, NW Atlantic) | Copepoda and other zooplankton | Regional | Shape | Type IV (primary) or III; Type II poorest | as section 2 | [F] |
| Prokopchuk & Sentyabov 2006; Bachiller et al. 2016 (search summaries only) | mackerel, herring, blue whiting, Norwegian Sea | Calanus, krill, amphipods | Regional diet surveys | diet only | mackerel diet 53-98 % C. finmarchicus by weight in summer; blue whiting mostly amphipods, appendicularians, euphausiids; no ration-vs-density fit | none held | [S] |

### [D] Are the lab thresholds reachable in the box?

A17 (Skagerrak) densities from SHARK 2007-23, already in the project notes:
- C. finmarchicus C5, 0-25 m: Apr 329, May 141, Jun 83, Jul 131, Aug 71, Sep 25 ind m-3
  (`Djurplanktonets diapaus/evidence.md`, line 22) = **0.025-0.33 ind l-1**. C5 only, so a LOWER bound
  on the large copepods (C4 and adults not included).
- All Calanus stages in winter: ~26 ind m-3 in January (`Zooplankton vinterdödlighet/winter_stock.md`,
  row 8) = 0.026 l-1.
- All resident copepods: 2,440 (Jan) to 18,069 (Mar) ind m-3 (same file, row 7) = 2.4-18 l-1, mostly
  small (Oithona 0.9-1.9 l-1 in winter).

Against the thresholds:
- Mackerel initiation 4.4-14.7 l-1 (large copepods): 13-590x above the A17 C5 means (a lower bound, so
  the true factor is somewhat smaller). The termination level 0.4 l-1 is at or above the C5 means (April
  0.33). Macy et al. say the same of Georges Bank means.
- Herring, 50 % of fish filtering at 18 Calanus l-1: 55-720x above. Juvenile herring filtering at
  >= 900 small copepods l-1: 50-370x above the A17 total-copepod means.
- So at cell-mean densities these planktivores are in particulate (biting) mode, on a saturating
  Type II-like biting curve. The filter-mode upturn is reachable only in patches or thin layers, and the
  model resolves neither below 1 km2 and the mixed layer.
- Two readings of the mackerel threshold [J]. (a) Field mackerel diets are mostly Calanus (Norwegian
  Sea diet surveys, search summaries with no density attached), so the tank's "no feeding below
  0.4 l-1" may not transfer. (b) Macy et al.'s own reading: mackerel feed in patches dense enough to
  pass the threshold. Reading (b) is SUB-CELL structure (patches, thin layers) that the model does not
  resolve, so the double-counting argument of section 0 does not dispose of it: it is an open sub-grid
  question, not a reason for a B^2 on the cell mean.

A feeding-mode threshold is not lambda = a B^2. It is a step in clearance that sets in above a
concentration, with hysteresis. It should not be read as Type III on the pair.

## 4. Fish prey (piscivory)

| Source | Species | Prey | Scale | Measures | Form / value | Quote | Tag |
|---|---|---|---|---|---|---|---|
| Rindorf & Gislason 2005, JEMBE 324:1 | whiting 20-35 cm (member), North Sea | herring, sprat, whiting, total clupeids, total gadoids | **Local**: each data point = one location's 48 h mean (hauls every 4 h over 48-72 h; the spatial extent of a location is not given), the curve is fitted ACROSS 5 locations (44-137 m); prey density = the same hauls' catch | Shape | Type II generally. Type III fits (exponent 1.3-1.8) only marginally better: herring 25-30 cm 1.5 (r2 0.92 vs 0.87), 30-35 cm 1.8 (0.98 vs 0.88); clupeids 1.4-1.8; gadoids 1.5-1.7 (same r2 as II for 20-25 cm). Residual df never > 2, so II vs III untestable. Saturation far below digestive maximum | "The intake of most prey types was well described by a type II (decelerating) response, although in some cases a type III (sigmoid) response provided a slightly better fit"; "the residual degrees of freedom never exceeded 2 and this is likely to render the results of any test of the fit of a type II relative to a type III questionable" | [F] (cached postprint) |
| same | - | - | - | strongest pro-sigmoid result | total clupeids: Type II missed some 95 % limits, Type III did not | "whereas the type II response did not fall within the 95% confidence limits of all data points, the type III did" | [F] |
| same | - | "gadoids" = whiting (cannibalism), haddock, Norway pout, <= 11 cm; haddock and pout eaten at one location only | - | composition | the gadoid fits are mostly whiting on juvenile whiting | "As the species haddock and Norway pout were only consumed at one location, they were joined with whiting in a gadoid prey group" | [F] |
| same | - | - | - | mechanism | schooling prey should give II, not III | "Schooling should hence lead to a decrease in vulnerability of the individual prey with prey density and a type II rather than a type III response" | [F] |
| Fall et al. 2021, Ecography (DOI 10.1111/ecog.05473); Fall 2019 thesis | adult cod (member), Barents Sea | capelin (PROXY prey: a schooling planktivore) | **Local**: GAMs at 2 km resolution, ~2000 stomachs, 12 years | Shape (saturation) | capelin abundance had small effects; the response saturates quickly; vertical overlap (capelin near the bed) drives intake | "Capelin abundance had small effects on consumption, while capelin depth distribution was important"; thesis: "cod's functional response to capelin quickly reaches saturation" | [A] |
| Rindorf, Gislason & Lewy 2006, MEPS 325:243 (in `Vitlingens uteblivna predation/evidence.md`) | cod 30-100 cm, whiting 20-40 cm | haddock, herring, pout, sprat, whiting | Regional: 60 x 60 nmi areas, quarterly | Switch | b = 0.15-0.35 (negative switching); "the scale was far greater than the perceptive abilities of the predators" | see that note | [F] there |
| Kempf, Floeter & Temming 2008, MEPS 367:295 | cod 30-50 cm, whiting 25-40 cm | cod, whiting, haddock, pout, clupeids | Regional: ICES rectangles (30 x 30 nmi), overlap index | Switch / shape with overlap | Type III-like refuge at low prey abundance, "to a large extent" from overlap (O); saturation above | "The refuge was not only caused by an active prey switching behaviour of the predators. It was also caused by a passive change in the availability of prey due to changes in predator-prey overlap" | [A] here, [P] there |
| Smith & Smith 2020, Fish Fish 21:891 | large cod, pollock (= saithe), spiny dogfish (= spurdog), goosefish (Lophius americanus, PROXY for anglerfish), silver / red / white hake (PROXY for hake); NW Atlantic | herring, mackerel, butterfish, squid, sand lance, silver hake | **Regional**: annual stratified survey means, shelf > 290,000 km2 | Shape (multispecies, exponent 2) | nearly all piscivores Type III; extra-large pollock Type II; the form is the same shared-handling Holling form as the engine with exponent 2 | "For piscivores, nearly all responses were Holling type III with the exception of one being Holling type II"; "Annual mean prey densities of fishes and squid were estimated by weighting the number of individuals caught in the swept area of the tow (0.01 nm2) by the area (nm2) of the stratum" | [F] |
| Moustahfid et al. 2010, Oecologia 163:1059 | 7 NW Atlantic piscivores (incl. cod, spiny dogfish, silver hake, goosefish) | 4 prey (herring, mackerel, ...) | Regional, 30 years of field data | Shape | II and III both common; predator-specific | "for cruising, actively attacking predators, a type II functional response is slightly preferable; for a sedentary, ambush predator, a type III functional response is slightly preferable" | [A] (PubMed) |
| Moustahfid et al. 2010 as read by Smith & Smith 2020 | - | - | - | - | different summary: III for predators of demersal fish, II for pelagic fish | "implied Holling type III responses for predators of demersal fishes, Holling type II responses for pelagic fishes" | [S] (verbatim from Smith & Smith) |
| Temming, Floeter & Ehrich 2007, Ecosystems (in the Vitlingen note) | juvenile cod aggregation | - | Local hot spot (18 km2) | O | local aggregations dominate population-scale predation | see that note | [S] there |
| Buckel & Stoner 2000, JEMBE 245:25 | YOY bluefish (PROXY) | striped bass, silversides; eelgrass refuge | Lab | Shape + Switch | I or II, no Type III; no switching in any treatment (as summarised) | none held | [S] |
| Pepin, Pearre & Koslow 1987, CJFAS 44:2012 | mackerel (member) | fish larvae 3-10 mm in natural zooplankton (PROXY prey stage) | Lab | Shape + Switch | no density effect, no switching, no saturation | "there was no evidence of either switching or saturation of the predator's functional feeding response with changes in alternative prey abundance" | [A] |
| Jeschke & Tollrian 2007 | perch, pike, bass, zander, cichlid (PROXY) | schooling fish | Lab / field | Dome | visual fish predators are often confused by schooling fish prey | Table A1: of 10 fish systems, 6 confused, 2 unclear, 2 not confused | [F] |
| Rose & Leggett 1990, Ecology 71:33 (in the Vitlingen note) | cod | capelin | Regional, multi-scale | O | predator-prey correlation depends on scale | see that note | [A] there |
| Fall & Fiksen 2020 | adult cod | capelin and other fish | Model | G | gut limitation can make satiation set in at low prey density, weakening the need to track dense prey | "predators may reach satiation at low prey densities, thus reducing or even eliminating the need to actively track the highest prey densities" | [F] |

Reading [J]. The two LOCAL field studies of member gadoids on schooling fish prey (whiting on
herring/sprat/gadoids at 5 locations; cod on capelin at 2 km) both find a saturating response:
Type II, at most a weak sigmoid exponent <= 1.8 that the data cannot separate from 1. Every clear
Type III on fish prey is REGIONAL (Kempf: ICES rectangles; Smith & Smith: annual shelf means;
Moustahfid: 30-year shelf series), and Kempf shows that the low-density refuge comes largely from
overlap. The regional negative switching (Rindorf 2006) is, per Kempf, partly early saturation at
low overlap. In the engine, overlap is learned movement and schooling is a separate factor, so these
regional Type IIIs are the double-counting case the brief warns about.

## 5. Meta-analyses and reviews

| Source | Scope | Result relevant here | Quote | Tag |
|---|---|---|---|---|
| Dunn & Hovel 2020, Biol Lett 16:20190758 | 189 fits from 68 papers on benthic marine predators: 83 fish, 106 crustacean | fish: 75 % Type II, 20 % Type III; crustaceans 37 % III. **Fish Type II mostly lab (82 %); fish Type III mostly field (65 %).** Habitat refuge shifts crustacean responses II -> III (blue crab mud vs sand; mud crabs on oyster reef) | "crustaceans exhibiting nearly double the proportion of sigmoidal, density-dependent functional responses (Holling type III) as predatory fishes" (abstract); "most type II responses for predatory fish were recorded in laboratory experiments (82%)"; "type III responses were more commonly demonstrated in field-based studies (65%)" | [A] + WebFetch extract (PMC7013479) |
| Kalinkat, Rall, Uiterwaal & Uszko 2023, Front Ecol Evol 11:1033818 | review of H3 studies over ~20 years | earlier reviews put H3 below ~15 %; 82 % of H3 studies lab; field studies report prey switching disproportionately, but single-prey field curves cannot separate switching from a true H3 | "the proportion of H3 is generally below ~15%"; "it is nearly impossible to measure single-resource functional responses in the field without alternative prey, it is also unclear if prey switching was the mechanism causing H3" | [F] |
| Jeschke, Kopp & Tollrian 2004 (via Jeschke & Tollrian 2005) | > 800 functional responses | ~10 % dome-shaped | "found about 10% to be dome-shaped" | [S] (verbatim from 2005) |
| Uiterwaal et al. 2022, Ecology (FoRAGE) | 2598 functional responses | refitted all with Type II, so it cannot tally II vs III (as summarised) | none held | [S] |
| Hunsicker et al. 2011, Ecol Lett 14:1288 | marine fish predator-prey review | scaling of responses from individual to population; full text not obtained (host refused) | "the 'scaling up' of predator-prey interactions to the population, community, and ecosystem level" | [A] |
| Smith & Smith 2020 | 17 NW Atlantic fishes, 48 predator-size classes | Type III dominant for piscivores, Type IV/III for planktivores and benthivores, all at regional scale | as above | [F] |

The scale pattern has two readings, and the model already carries both mechanisms:
1. Field Type III reflects refuges and habitat structure that bare lab arenas lack (R). The model has
   explicit refuges (infauna refuge, burrows, hiding, schooling factor, depth tables).
2. Field and survey fits integrate aggregation and overlap over space and time (O; Kempf 2008;
   Fall & Fiksen 2020 on the coarse sampling scale). The model resolves overlap by learned movement
   at 1 km and 6 h.

A lab Type II with few low-density points is weak evidence against a cell-scale Type III. A regional
Type III is no evidence for one.

## 6. Verdict per pair (local scale)

Strength: **moderate** = local field or lab data on a member species; **weak** = proxy species or
stage, or a lab fit with few low densities; **none** = no evidence at any local scale. "Stock-only III"
= a Type III exists only at regional scale (overlap, aggregation or a pooled prey field).

| # | Pair | Local verdict | Strength | Type III support? |
|---|---|---|---|---|
| 1 | benthivores -> infauna | no local evidence for members; proxy lab Type III (juvenile flounder, likely refuge/burial, R) | none (member) / weak (proxy) | lab proxy only (R, explicit in the model); regional III/IV on a time-invariant benthos |
| 2 | benthivores -> epifauna | **Type II** (juvenile cod on Crangon / Palaemon / mysids, including in structured habitat; shared-handling Type II predicts the two-prey mix) | weak-moderate (member species, juvenile stage) | regional only (cod on Pandalus, prior-driven) |
| 3 | benthivores -> Nephrops | no evidence | none | none |
| 4 | benthivores -> krill | no evidence (regional Type IV for small cod and haddock on pooled invertebrates) | none | none |
| 5 | benthivores -> planktivores | saturating, II vs III not tested (cod on capelin at 2 km, GAM: quick saturation, small density effect) | weak (member predator, proxy prey, abstract only) | stock-only III (Kempf: overlap; Smith & Smith: annual shelf means) |
| 6 | benthivores -> whiting (juveniles) | Type II by ANALOGY with whiting on (mostly) juvenile whiting (Rindorf & Gislason 2005); regional negative switching (b 0.15-0.22 with whiting as reference) | weak [J] | stock-only III (Kempf, overlap) |
| 7 | whiting -> epifauna | no shape evidence; local aggregative response to a sandeel patch (O, explicit in the model) | none | none |
| 8 | whiting -> krill | no evidence (local: krill eaten day and night, no density axis) | none | none |
| 9 | whiting -> zooplankton | no evidence | none | none |
| 10 | whiting -> planktivores | Type II, weak sigmoid (exponent 1.4-1.8 on herring and total clupeids) not excluded; 5 locations cannot separate it from 1; sprat Type II | moderate (local, member, North Sea) | weak local hint for herring only; regional negative switching (b ~0.3) |
| 11 | whiting -> benthivores (juveniles) | Type II by ANALOGY: the local gadoid fits (exponent 1.5-1.7 no better) are mostly whiting on juvenile whiting; haddock eaten at one location only | weak [J] | stock-only III (Kempf) |
| 12 | water column -> zooplankton | no local evidence; regional Type IV / III for smaller-sized pollock (saithe) and spurdog on pooled zooplankton | none (local) | regional only (C conjectured) |
| 13 | water column -> krill | as row 12 | none (local) | regional only |
| 14 | water column -> planktivores | Type II by ANALOGY with the local gadoid data (rows 5, 10); proxy lab piscivore (bluefish) II with no switching | weak [J] | stock-only III (saithe/pollock L and spurdog in Smith & Smith; extra-large pollock II) |
| 15 | water column -> benthivores (juveniles) | as row 14 (analogy) | weak [J] | stock-only III |
| 16 | water column -> whiting | as row 14 (analogy) | weak [J] | stock-only III |
| 17 | water column -> mackerel | no evidence (mackerel as prey: regional III in Smith & Smith) | none | stock-only III |
| 18 | mackerel -> zooplankton | **Type III-like threshold / feeding-mode switch** in the lab (start 4.4-14.7 l-1, stop 0.4 l-1, hysteresis; clearance domed). Thresholds lie 13-590x above A17 mean C5 (a lower bound on large copepods), so at cell-mean densities: particulate, Type II-like; the threshold may still act inside sub-cell patches (Macy's reading), which the model does not resolve | moderate (lab, member) for the threshold; field relevance is judgement [J] | F (mode), not a B^2; regional Type IV / III |
| 19 | mackerel -> krill | no evidence | none | none |
| 20 | mackerel -> planktivores | no switching, no saturation on larval fish in the lab (proxy prey stage); nothing on juvenile herring or sprat | weak | none |
| 21 | planktivores -> zooplankton | **Type II** (herring: field YOY Type II or linear; lab Michaelis-Menten); filter-mode upturn only at 18-900 l-1, 50-720x above A17 means; sprat untested (said to be obligate particulate); pout and blue whiting no evidence | moderate (herring) / none (pout, sprat, blue whiting) | F (an upturn above the plateau, not a refuge); regional Type IV for herring |
| 22 | planktivores -> krill | no evidence (local: herring and pout eat krill day and night) | none | none |

Bottom line [J]. No pair has LOCAL evidence for a sigmoid of the a B^2 kind. Where member species were
measured at haul or patch scale (whiting on fish; cod on capelin; herring on copepods) or in the lab
(juvenile cod on shrimps and mysids), the response is Type II or saturating, sometimes with a weak
sigmoid exponent (<= 1.8) that the data cannot test. Rows 6, 11 and 14-16 rest on analogy with those
gadoid data, not on data for the pair. Every clear Type III on these predators is regional and,
where examined (Kempf 2008), largely produced by overlap, which the engine resolves explicitly. The
only real local non-Type II shapes are feeding-mode thresholds of the copepod feeders (mackerel,
herring). Their thresholds lie far above mean Skagerrak Calanus densities, and may act only inside
sub-cell patches, an open sub-grid question rather than a cell-scale Type III. The local switching
exponent for fish prey is not measured. The regional estimates are b < 1 (negative switching), the
opposite of the b = 2 a per-pair Type III would impose.

## 7. Gaps

- No local functional response of ANY adult benthivore member (cod, haddock, plaice, dab, long rough
  dab, witch) on infauna, epifauna or Nephrops. Juvenile cod in tanks is the only member evidence.
- Nothing on Nephrops, and nothing on krill or copepods for saithe, spurdog, hake, anglerfish, ling,
  whiting, Norway pout or blue whiting.
- No local switching exponent between benthic prey types, or between krill and copepods, for any member.
- Not obtained: Hunsicker et al. 2011 (full text), Fall et al. 2021 (full text), Mattila & Bonsdorff
  1998 and Buckel & Stoner 2000 (abstracts not retrievable: search-summary level only), Magnússon &
  Aspelund 1997 (cod on capelin meal model, not read), Moustahfid 2010 full text (pair-level types not
  seen).

## 8. Sources (DOIs)

Read or abstracted for this note:
- Buckel JA, Stoner AW 2000. Functional response and switching behavior of young-of-the-year piscivorous bluefish. JEMBE 245:25-41. doi:10.1016/S0022-0981(99)00155-0 [S]
- Dunn RP, Hovel KA 2020. Predator type influences the frequency of functional responses to prey in marine habitats. Biol Lett 16:20190758. doi:10.1098/rsbl.2019.0758 [A + WebFetch extract]
- Fall J, Fiksen Ø 2020. No room for dessert: a mechanistic model of prey selection in gut-limited predatory fish. Fish Fish 21:63-79. doi:10.1111/faf.12415 [F]
- Fall J, Johannesen E, Englund G, Johansen GO, Fiksen Ø 2021. Predator-prey overlap in three dimensions: cod benefit from capelin coming near the seafloor. Ecography. doi:10.1111/ecog.05473 [A]
- Fall J 2019. Drivers of variation in the predator-prey interaction between cod and capelin in the Barents Sea. PhD thesis, Univ. Bergen. hdl:1956/20890 [A]
- Foster EG, Ritz DA, Osborn JE, Swadling KM 2001. Schooling affects the feeding success of Australian salmon (Arripis trutta) when preying on mysid swarms. JEMBE 261:93-106. doi:10.1016/S0022-0981(01)00265-9 [S]
- Hunsicker ME, Ciannelli L, Bailey KM, Buckel JA, et al. 2011. Functional responses and scaling in predator-prey interactions of marine fishes. Ecol Lett 14:1288-1299. doi:10.1111/j.1461-0248.2011.01696.x [A]
- Jeschke JM, Tollrian R 2005. Effects of predator confusion on functional responses. Oikos 111:547-555. doi:10.1111/j.1600-0706.2005.14118.x [F]
- Jeschke JM, Tollrian R 2007. Prey swarming: which predators become confused and why? Anim Behav 74:387-393. doi:10.1016/j.anbehav.2006.08.020 [F]
- Kalinkat G, Rall BC, Uiterwaal SF, Uszko W 2023. Empirical evidence of type III functional responses and why it remains rare. Front Ecol Evol 11:1033818. doi:10.3389/fevo.2023.1033818 [F]
- Kempf A, Floeter J, Temming A 2008. Predator-prey overlap induced Holling type III functional response in the North Sea fish assemblage. MEPS 367:295-308. doi:10.3354/meps07555 [A]
- Ljungberg P, Nilsson PA, Persson A 2012. Prey selectivity by juvenile Atlantic cod Gadus morhua in three coastal habitat types. MEPS 466:215-223. doi:10.3354/meps09932 [F]
- Macy WK, Sutherland SJ, Durbin EG 1998. Effects of zooplankton size and concentration and light intensity on the feeding behavior of Atlantic mackerel Scomber scombrus. MEPS 172:89-100. doi:10.3354/meps172089 [F]
- Mattila J, Bonsdorff E 1998. Predation by juvenile flounder (Platichthys flesus L.): a test of prey vulnerability, predator preference, switching behaviour and functional response. JEMBE 227:221-236. doi:10.1016/S0022-0981(97)00272-4 [S]
- Moustahfid H, Tyrrell MC, Link JS, Nye JA, Smith BE, Gamble RJ 2010. Functional feeding responses of piscivorous fishes from the northeast US continental shelf. Oecologia 163:1059-1067. doi:10.1007/s00442-010-1596-2 [A]
- Onsrud MSR, Kaartvedt S, Røstad A, Klevjer TA 2004. Vertical distribution and feeding patterns in fish foraging on the krill Meganyctiphanes norvegica. ICES JMS 61:1278-1290. doi:10.1016/j.icesjms.2004.09.005 [A + WebFetch extract]
- Pepin P, Pearre S, Koslow JA 1987. Predation on larval fish by Atlantic mackerel, Scomber scombrus, with a comparison of predation by zooplankton. CJFAS 44:2012-2018. doi:10.1139/f87-247 [A]
- Pepin P, Koslow JA, Pearre S 1988. Laboratory study of foraging by Atlantic mackerel, Scomber scombrus, on natural zooplankton assemblages. CJFAS 45:879-887. doi:10.1139/f88-106 [A]
- Persson A, Ljungberg P, Andersson M, Götzman E, Nilsson PA 2012. Foraging performance of juvenile Atlantic cod Gadus morhua and profitability of coastal habitats. MEPS 456:245-253. doi:10.3354/meps09705 [F]
- Rindorf A, Gislason H 2005. Functional and aggregative response of North Sea whiting. JEMBE 324:1-19. doi:10.1016/j.jembe.2005.04.013 [F] (cached postprint, `research_notes/Attackrater ur mötesteori/data/gap_validation/rindorf2005/postprint.txt`)
- Smith BE, Smith LA 2020. Multispecies functional responses reveal reduced predation at high prey densities and varied responses among and within trophic groups. Fish Fish 21:891-905. doi:10.1111/faf.12468 [F]
- Temming A, Götz S, Mergardt N, Ehrich S 2004. Predation of whiting and haddock on sandeel: aggregative response, competition and diel periodicity. J Fish Biol 64:1351-1372. doi:10.1111/j.0022-1112.2004.00400.x [A]
- Uiterwaal SF, Lagerstrom IT, Lyon SR, DeLong JP 2022. FoRAGE database: a compilation of functional responses for consumers and parasitoids. Ecology 103:e3706. doi:10.1002/ecy.3706 [S]
- Prokopchuk I, Sentyabov E 2006. Diets of herring, mackerel, and blue whiting in the Norwegian Sea in relation to Calanus finmarchicus distribution and temperature conditions. ICES JMS 63:117-127. doi:10.1016/j.icesjms.2005.08.005 [S]

Cited from earlier project notes (not re-read):
- Rindorf A, Gislason H, Lewy P 2006. MEPS 325:243-253. doi:10.3354/meps325243 (`Vitlingens uteblivna predation/evidence.md`)
- Rose GA, Leggett WC 1990. Ecology 71:33-43. doi:10.2307/1940245 (same note)
- Temming A, Floeter J, Ehrich S 2007. Ecosystems 10:865-876. doi:10.1007/s10021-007-9066-3 (same note)
- Hvingel C, Kingsley MCS 2006. ICES JMS 63:68-82. doi:10.1016/j.icesjms.2005.09.002 (`Mättnad hos bottenbyten/`)
- Johnson et al. 2015; Hinz et al. 2017; Hiddink et al. 2016; Smith, Collie & Lengyel 2013; Berenboim et al. 2000 (`Mättnad hos bottenbyten/summary.md`)
- Arrhenius F, Hansson S 1999. MEPS 191:295-299. doi:10.3354/meps191295; Bernreuther M 2007 (thesis, Univ. Hamburg); Gibson RN, Ezzi IA 1985 Mar Biol 88:109, doi:10.1007/BF00397157; Gibson RN, Ezzi IA 1992 J Fish Biol 40:577, doi:10.1111/j.1095-8649.1992.tb02607.x (`Sillens vinterföda/herring_functional_response.md`)
- A17 copepod densities: `Djurplanktonets diapaus/evidence.md` line 22; `Zooplankton vinterdödlighet/winter_stock.md` rows 7-8.
