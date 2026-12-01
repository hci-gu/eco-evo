# Field functional response of demersal fish on bed prey: total intake vs total bed density (2026-12-01)

Research subagent. Literature only: no change to the library, code, tests, AGENTS.md or resume.
Scripts are in `scripts/` and their stdout in `tables/`. Downloads are in `papers/<source>/`; they are untrusted
and must not be committed.

**Grades.** [F] full text read here. [A] abstract (Europe PMC or the publisher). [S] secondary (a search-engine
summary of an abstract, or a citation in another paper). [D] derived here from numbers in a paper. [J] judgement.

**Prior notes** (cited, not repeated): "Mättnad hos bottenbyten" (summary.md and tables/Q1_notes.txt, Q2Q3_notes.txt),
"Födonivå och mättnad i fält" (summary.md) and "Mättnad året runt" (plateaus.md).

**The quantity.** Under shared-handling Holling II on the bed menu, the elasticity is e = d ln I / d ln B_bed =
1/(1 + X), with X = sum of a h B over the bed prey. The model sits at X ~ 130 (e = 0.008), so a x10 drop in bed
prey cuts intake by 6 % (`tables/elasticities_stdout.txt`, section 4).

## 1. Evidence table (new sources first, prior sources at the end for context)

| # | Study | Fish, stage, area | Bed-prey measure and contrast | Intake measure | Result | Consumer control | Plateau vs maximum | Grade |
|---|---|---|---|---|---|---|---|---|
| 1 | van der Veer & Witte 1993, MEPS 101:81 | 0-group plaice (4 -> 8-10 cm), W Wadden Sea, 1986, 12 stations | Macrofauna minus mussels and mud snails, g AFDW m-2. Intertidal 4.9-48.2 (x10); sublittoral 7.9-58.4 (x7) | Length gain 1 Jun-1 Oct, converted here to DEB feeding level f | Growth rises with food: GLM +0.385 +- 0.117 mm per g AFDW m-2 (p 0.011, n 12); Spearman rs 0.99 intertidal (n 7), 0.30 sublittoral. Derived here: e(f on B) = 0.150 (95 % CI 0.083-0.216) intertidal, so X_slope = 5.7 (3.6-11.0). Sublittoral 0.11 (-0.20 to 0.42), so X is unbounded | Plaice density in the GLM: -0.005 +- 0.007 (p 0.51) | f 0.33-0.48 (female) or 0.49-0.73 (male) of the DEB ad-lib maximum | [F][D] |
| 2 | Freitas et al. 2016, J Sea Res 111:65 | Same stations, 2009 | "Potential food" (whole prey plus siphon and tail tips) 4-10 g AFDM m-2 (x2.5). Total macrofauna up to 150 | Length gain 1 May-15 Jul (29-64 mm) | No relation (p > 0.05). 1986 re-analysed: rs 0.93 (n 6). An e of 0.1-0.3 predicts only x1.1-1.35 over a x2.5 contrast, which is undetectable here [D] | Densities reported, not tested | Realised growth (RG) falls through the season in every habitat | [F] |
| 3 | van der Veer et al. 2016, J Sea Res 111:97 | 0- to II-group plaice, Balgzand | No biomass contrast measured; cites a seasonal biomass pattern in step with primary production (Beukema 1974) | Stomach content | Summer growth falls with stomach content, mainly the regenerating parts. The authors HYPOTHESISE reduced prey activity (exposure) and say a test needs underwater observation | Intra- and interspecific competition and crowding: "could not explain" | Growth below maximum from ~day 180 | [F] |
| 4 | Poiesz et al. 2020, ECSS 235:106570 | 0-group sole, Balgzand | Potential food 10-20 g AFDM m-2 against a population demand of "a few" g AFDM m-2 per month | Otolith growth vs DEB maximum | Strong summer growth reduction. Biomass "not lower in summer" is cited (de Vlas 1979, van der Veer 2016; not obtained here), not measured. Flounder, a more epibenthic feeder, shows none (Poiesz 2019) | Not tested | Below maximum in summer | [F] |
| 5 | van der Veer et al. 2010, MEPS 416:215 | 0-group plaice, Balgzand, 20 years 1975-2007 | None measured | Growth vs DEB maximum (ratio) | No density-dependent growth in any period | Density in the model: n.s. | Ratio below 1 all season, falling to ~day 240, then flat | [F] |
| 6 | Freitas et al. 2012, MEPS 471:203 | 0-group plaice, flounder and sole, European nurseries | "No clear gradients in benthic prey biomass" across latitude (citing Beukema 2002 and others) | RG = observed / DEB-maximum growth | RG < 1 nearly everywhere; ~0.7 at Balgzand. RG falls southwards, at similar benthic biomass | None | Plateau below maximum and not set by biomass (authors: competition or interference) | [F] |
| 7 | Teal et al. 2008, MEPS 358:219 | 0-group plaice and sole, SE North Sea, 1970-2004 | None | Growth vs lab maximum at ambient temperature | Close to maximum until mid-June, "much lower" July-September | Local density in the model | Summer level well below maximum | [F] |
| 8 | Ciotti et al. 2013, MEPS 475:213 | YOY plaice, 22 W Scotland beaches x 3 years | No prey density measured. Lugworm casts and chlorophyll as proxies (n.s., negative coefficients) | RNA-predicted growth, mid-August | Growth falls with plaice density: -0.00266 +- 0.00087 d-1 per SD of log10 density (p 0.004). A x10 density is worth ~0.007-0.011 d-1 against a mean of 0.006 d-1 [D]. Authors: interference or a non-food resource | Yes (it is the effect) | Ad-lib rates reached in only 3 of 63 beach-years | [F] |
| 9 | Trevallion et al. 1970 (via Ciotti 2013) | 0-group plaice, Firemore Bay mesocosms | Plaice:prey ratio manipulated | Growth | Growth depended on the plaice:prey ratio, not on plaice density alone (ratio dependence) | Design | - | [S] |
| 10 | Modin & Pihl 1994, Neth J Sea Res 32:331 | 0-group plaice, Gullmar Fjord bay | None | Size at age | Smaller late in the extreme settlement year (density-dependent growth at several fish m-2) | Yes | - | [S] |
| 11 | Tableau et al. 2019, MEPS 629:117 | Juvenile benthivorous fish, Bay of Vilaine | Benthic production, total and "accessible" | Consumption / production | 2-6 % of total production, 18-50 % of accessible production. Food limitation is likely through accessibility | Community | - | [F] |
| 12 | Collie 1987, MEPS 36:205 | Adult yellowtail flounder (Limanda ferruginea), Georges Bank and S New England, 3 sites | Production of 6 prey species per site (no total-bed contrast) | Stomach content x evacuation; bioenergetic need | Stomach ration 0.48-0.82 kg fish-1 yr-1 against a bioenergetic need of 1.37-1.60 (0.31-0.51). Among-site difference n.s. Consumption 1-34 % of prey production | Density per site; length-at-age vs abundance "consistent with" density dependence, with much unexplained | Field ration ~0.31-0.51 of need (method bias likely) | [F] |
| 13 | Hiddink et al. 2011, J Appl Ecol 48:1441 | Plaice, dab and whiting (adult), Irish Sea trawling gradient | Infaunal production | Condition | Plaice condition falls with trawling, explained by infaunal production. Dab and whiting no effect | "Density-dependent changes in competition could not explain" | - | [A] (Europe PMC) |
| 14 | Hiddink et al. 2016, J Appl Ecol (doi 10.1111/1365-2664.12697) | Plaice, long rough dab, dab and Nephrops, Kattegat | Prey biomass and prey per fish along trawling | Condition and stomach content | Food per plaice rose, then fell above ~5 passes yr-1, "mirrored" in plaice and long rough dab stomach content and condition. Dab no effect. Nephrops condition rose as its biomass fell | Prey:consumer ratio is the variable | - | [A] (Europe PMC). Full text NEEDS USER FETCH |
| 15 | Eggleton et al. 2018, J Sea Res 142:132 | 7 demersal species, S and C North Sea | Grab and beam-trawl benthos (traits) | Stomach prey biomass and traits | Trawling reduced the prey biomass in plaice stomachs (not trait composition). Plaice, sole and dab diets match infaunal traits. Cod, haddock, whiting and long rough dab do not track the benthos | Not stated | - | [A] (marineinfo summary) |
| 16 | Hinz, Kröncke & Ehrich 2005, J Fish Biol 67B:125 | Dab, S North Sea box, 2 years | Prey availability in the environment | Stomach content and condition | Winter 2000-01: prey availability fell while dab abundance rose. Dab in poor condition, prey "only rarely found in stomachs". Feeding opportunistic; buried fauna avoided | Dab abundance rose at the same time (winter migration) | - | [S] |
| 17 | Shephard et al. 2010, Mar Biol 157:2375 | Plaice, Celtic Sea trawling gradient | Habitat (gravel vs sand) | Length-at-age | Declines with trawling on gravel (fragile echinoderms and bivalves), rises on sand (polychaetes) | - | - | [S] |
| 18 | Rijnsdorp & Vingerhoed 2001, J Sea Res 45:219 | Plaice and sole, Plaice Box vs outside | Trawling intensity | Diet | No diet difference between trawling intensities | - | - | [S] |
| 19 | Hislop 1996 (via search) | Juvenile haddock (and whiting?), North Sea | None | Growth of strong year classes | Strong 1962 and 1967 year classes grew slowly early; food short at peak density | Cohort density | - | [S] |
| 20 | Mattila & Bonsdorff 1998, JEMBE (doi 10.1016/S0022-0981(97)00272-4) | Juvenile flounder ~8 cm, lab | Macoma and Bathyporeia density | Consumption | Type III on both, no switching; night intake lower. Half-saturation not obtained | Lab | - | [S] |
| 21 | Cramer & Daan 1986, ICES CM 1986/G:56 | North Sea cod and haddock | Benthic production (literature) | Stomach-based consumption | Consumption 0.5-0.8 g C m-2 yr-1, S to N, high against production. Their MSVPA assumes "a constant quantity of available benthic food" (an assumption, not a test) | VPA stock | - | [F] |
| 22 | Teal et al. 2010, ICES CM 2010/L:06 | North Sea plaice DEB | ERSEM benthos | Model | Half-saturation Xh borrowed from Persson 1998 perch: a model assumption, not evidence | - | - | [F] |
| P | Prior: Johnson 2015 (Irish Sea, plaice and dab fullness flat over prey x0.45 at fish x0.46); Hinz 2017 (Kattegat prey:consumer ratio domed); Smith 2013 (Georges Bank haddock total intake no sign over 5-250x epifauna); Berenboim 2000; Hvingel & Kingsley 2006 (cod on Pandalus, x ~0.25-0.5, Type III); Neuenfeldt 2020 and Lindmark 2024 (Baltic cod) | | | | | | | See "Mättnad hos bottenbyten" |

## 2. Derived numbers (row 1; `scripts/deb_feeding_level.py`, `tables/deb_feeding_level_stdout.txt`)

**Method.**
- Constant-f DEB growth (von Bertalanffy form), with the plaice parameters of van der Veer et al. 2010 Table 1. The
  check reproduces the paper's ad-lib 0.061 / 0.043 cm d-1 at 10 C (paper 0.065 / 0.048).
- Wadden Sea temperatures were read from the paper's Fig. 6, which shows 1988 while the growth is 1986 [J].
- In DEB, assimilation is proportional to f L^2, so e(f on B) is the intake elasticity at a given size.

**Results.** The results do not depend on L0 (3.5-4.5 cm), sex or a +-1.5 C temperature shift.

| | intertidal (n 7) | sublittoral (n 5) |
|---|---|---|
| e(f on B), 95 % CI | 0.150 (0.083 to 0.216) | 0.111 (-0.20 to 0.42) |
| X_slope = 1/e - 1 | 5.7 (3.6 to 11.0) | 8.0 (1.4 to unbounded) |
| X at the low / high food end | 1.8 / 18 | 3.1 / 23 |
| f at mid food: female, male | 0.38, 0.57 | 0.28, 0.42 |
| X_level = f/(1 - f), if the ceiling is ad lib | 0.6, 1.3 | 0.4, 0.7 |
| Implied plateau f/(1 - e), fraction of ad lib | 0.45, 0.67 | 0.31, 0.47 |
| B50, total macrofauna | 2.7 g AFDW m-2, = 13 / 21 / 40 t WW km-2 at WW:AFDW 5 / 8 / 15 [J] | 2.5 g AFDW m-2 |

**Reading.**
- X_slope is larger than X_level. A Holling II with the ad-lib maximum as its ceiling cannot give both the level and the
  slope. The response flattens BELOW ad lib, at ~0.45-0.67 of it (intertidal).
- Denominator: van der Veer 2010 says the lab ad-lib growth (Fonds et al. 1992) matches the MALE DEB curve. So ~0.67
  is the value comparable with "fraction of lab ad lib (Cmax)". The female 0.45 is against a theoretical individual
  maximum.
- This agrees with Freitas 2012 (RG ~0.7 at Balgzand), Teal 2008 and van der Veer 2010 (row 5).
- The sublittoral sits lower at the same food. The paper attributes the area difference to Arenicola tail tips, which
  exist only on the intertidal.

**Confounds, listed beside the number.**
- "Food abundance" is total macrofauna minus mussels, not harvestable parts. Potential food is about an order of
  magnitude lower (Freitas 2016). X is dimensionless and does not change with this, but B50 in model units depends on
  what B counts.
- Food and plaice density are collinear (the paper's own caveat on its Fig. 7).
- The data are one year, from length-mode growth.
- The 2009 repeat found no relation, but over only a x2.5 contrast (row 2).
- Growth stands in for intake: f is the DEB intake ratio only if the DEB parameters hold in the field.

## 3. What the evidence supports

**0-group flatfish on bed prey at nursery densities.** This is the only stage with a number.
- X ~ 6 (95 % CI ~4-11) at mid-range total macrofauna. This is intertidal only (n 7, one year, 1986); the sublittoral
  (n 5) leaves X unbounded, and the 2009 repeat had too small a contrast to test.
- X runs from ~2 at 5 g AFDW m-2 to ~20 at 50 g AFDW m-2. The response is rising, not saturated.
- The ceiling the response approaches is ~0.67 of lab ad lib (male DEB curve; 0.45 against the female curve).
- Within a season, growth and stomach content fall in summer (rows 3-7), but no row measured seasonal bed biomass
  alongside. The prey-activity (exposure) explanation is the authors' hypothesis, untested by them. Exposure (prey side,
  a falls) and a predator-side time or risk ceiling are therefore NOT separated, even for juveniles.
- Consumer density: no effect at Balgzand densities (rows 1, 5). An effect at beach-scale or extreme densities
  (rows 8 and 10), with ratio dependence in mesocosms (row 9). Mechanism unresolved: interference vs exploitation.

**Adult flatfish (plaice, long rough dab, dab, yellowtail).** No study gives total intake against total measured bed
density with a slope. The signs split by species:
- Plaice and long rough dab respond, but to prey PER CONSUMER or to prey QUALITY:
  - Kattegat (row 14, [A]): stomach content and condition follow prey per fish. The prior note found the prey biomass
    itself changed only x0.90 along that gradient, while fish fell x0.46-0.62, and that a response to B alone fails at
    any X. This is ratio dependence (or consumer-side competition), not a bound on X.
  - Irish Sea (row 13 [A] and Johnson 2015): one gradient, not two cases. Condition fell while fullness and gut
    energy content stayed flat and the diet shifted to energy-poor prey. That is a quality effect, not total intake.
  - Trawling lowers the prey biomass in plaice stomachs (row 15, [A]); the abstract gives no prey-density slope.
- Dab does not respond in the Kattegat or Irish Sea comparisons. Its one negative case (row 16) coincides with a
  winter influx of dab.
- Taken together [J]: the adult evidence is about prey per consumer or prey quality. It does not constrain X in the
  prey-dependent form, and no adult X can be derived. It does say that, if the engine has no consumer-density term,
  it cannot reproduce the Kattegat result at any X (prior note).

**Gadoids (cod, haddock, whiting) on bed prey.** Nothing new that measures total intake against total bed density.
- Eggleton 2018 [A]: their diets do not track benthic traits.
- Haddock: strong year classes grow slowly (consumer density, [S]).
- Georges Bank haddock show a flat total over large epifaunal contrasts (prior, Smith 2013; switching).
- Cod on Pandalus is a stock-scale Type III on the lower limb (prior). That is one prey, not the bed total.
- The gadoid X is unconstrained by field data. Do not carry the juvenile flatfish range over to the benthivore group [J].

**Plateau.**
- Juvenile flatfish: below ad lib (DEB f, or RG, 0.25-0.75; plateau ~0.45-0.7 from the slope-level gap), and not set by
  biomass. The adult field feeding level of 0.22-0.53 of Cmax ("Födonivå och mättnad i fält") is the same order.
- Collie 1987 gives a stomach ration ~0.3-0.55 of bioenergetic need in adult yellowtail, with no site difference.
  Method bias is likely (formalin loss, the evacuation rate); the author calls the stomach estimates "too low".
- Mechanism unresolved. The juvenile authors hypothesise prey exposure (row 3) and an "accessible" production 18-50 %
  used (row 11), but neither separates exposure from a predator-side time or risk ceiling. What the data do show: the
  plateau is approached through a response still rising at X ~ 2-20, not a flat one.

## 4. Gaps

- **Hiddink et al. 2016, full text and stomach data: NEEDS USER FETCH.** Bangor is behind Cloudflare and the IEO copy
  behind Anubis. Unpaywall was tried once, with no other copy. No further attempt was made.
- Also behind publisher bot checks, abstracts only: Hiddink 2011 (Wiley), Rijnsdorp & van Leeuwen 1996 (OUP), Collie
  et al. 2017 Fish Fish (Bangor and URI copies behind Cloudflare). Shephard 2010, Rijnsdorp & Vingerhoed 2001,
  Eggleton 2018 and Hinz 2005 have no OA copy. The Haase 2020 repository copy returned HTML.
- Not obtained: de Vlas 1979 (plaice consumption of regenerating parts), Mattila & Bonsdorff 1998 half-saturations,
  and Ludwig et al. 2024 MEPS 739:173 (trait preferences; not fetched after an int-res 429).
- No adult gadoid or flatfish study with total intake (ration, fullness or growth-based f) against total measured bed
  density over sites or years.
- No field separation of the two candidate plateaus (prey exposure vs predator time or risk) for adults.
- No Skagerrak or Kattegat ration series against benthic monitoring.
- Search terms used for the adult pass: haddock stomach vs benthos biomass; cod condition vs shrimp or benthos; plaice
  or dab fullness vs North Sea infauna; flounder vs Baltic macrozoobenthos; haddock density-dependent growth; Crossref
  queries for Hinz 2005, Haase 2020, Mattila 1998 and MEPS 739.
