# Predation risk and food intake: literature (2026-12-01)

**Question.** Can predation risk explain why wild demersal fish feed at only about 0.1-0.5 of their lab maximum
consumption (Cmax)? In other words, do they forgo food to stay safe, by how much, and CHRONICALLY (days to seasons)
rather than in the minutes after a cue?

**How this note was made.**
- Research only: one main agent and three literature subagents (lab, field, theory and meta-analysis).
- Nothing was changed in the library, code, tests, AGENTS.md or the resume, and nothing was committed.

**Files.**
- `scripts/risk_feeding_optimum.py`, output in `tables/risk_feeding_optimum_stdout.txt`: the theory arithmetic,
  forms [J] and outputs [D].
- `papers/<doi>/`: Unpaywall records and the open-access PDFs obtained (Ryer & Hurst 2008, Killen & Brown 2006).
  These are untrusted downloads and should not be committed.

**Tags.**
- [F] full text read; [A] abstract only; [S] secondary (the citing source is named) or a search-engine summary;
  [D] derived here; [J] judgement.
- PROXY = not a model species, not marine, or not the model's life stage.

**Prior notes cited, not repeated.**
- research_notes/"Vilans avkastning" (summary.md, lit_activity_risk.md, lit_mammals.md): the activity-risk ratio r.
- research_notes/"Lukt och rovdjursundvikande"/summary.md: predator odour; habituation E13/E14; risk allocation E26.
- research_notes/"Mättnad hos bottenbyten"/summary.md: Persson et al. 2012.
- research_notes/"Tillväxt mot ranson"/summary.md: the linear growth-ration line.

## 0. Persson et al. 2012 re-graded: an ACUTE measurement

Persson, Ljungberg, Andersson, Götzman & Nilsson 2012, MEPS 456:245-253, doi:10.3354/meps09705 [F]. The text is in
"Mättnad hos bottenbyten"/data/Q1_persson2012.

**Set-up (p. 247).**
- Fish: 1-yr-old cod, 15-20 cm, "starved and acclimatized ... for 48 h".
- Prey: Neomysis only, at 40 and 160 ind/m2.
- Cue: 250 ml of water from a 60 cm cod that had eaten three 1-yr cod, added at the start of each trial.
- Measure: "The time between first and fifth prey consumed was recorded".
- Sample: about 7 fish (individual effect F6,71).

**Result (p. 248).** "consumption reduced to 22%" on sand and "to 44%" in eelgrass and bladderwrack.

**Reading [J].**
- This is an intake RATE over the first minutes after a cue pulse, in starved fish.
- It is neither a daily ration nor a chronic level, and compensation was not measured.
- The earlier note set 0.22-0.44 beside the field feeding level of 0.22-0.53. That match is a coincidence of
  numbers, not evidence that risk sets the field level.

## 1. Evidence table

**Only rows marked CHRONIC with a daily-ration or growth measure bear on the question.** "Measure" says what was
recorded: bite, strike or lunge rate during exposure, ration, growth, condition, or distribution.

### Chronic (days or longer)

| # | Source | Species, stage | Predator / cue | Measure | Exposure | Compensation tested | Effect (treated / control) | Grade |
|---|---|---|---|---|---|---|---|---|
| C1 | Norin, Roche & Clark 2021, BES 75:14, doi:10.1007/s00265-020-02947-5 | corkwing wrasse juv. 4 g | live Atlantic cod behind a transparent box (sight + smell) | daily meal near satiation; growth (SGR) | 11 d | habituation seen (more active and closer to the cod later) | meal 4.4 vs 5.5 % BW = **0.80, n.s.** (p 0.20); SGR n.s. (p 0.63) | [F] via subagent; PROXY prey, model predator |
| C2 | Ryer & Hurst 2008, MEPS 357:207, doi:10.3354/meps07303 | northern rock sole age 0, 66 mm, 3.5 g | 2 walleye pollock per 2.9 m arena (~0.3 m-2), satiated before feeding | growth (SGR), 2 x 3 wk | 6 wk; food 3x/wk, edible ~2 h | no acclimation in 3 wk ("did not rapidly acclimate"); rebound "not statistically demonstrable" | SGR %/d read off Fig. 1 by eye [D]. Wk 1-3: daylight 0.52 absent vs **-0.11** present; dusk 0.73 vs 0.50 (**0.68**); predator effect p 0.039. Wk 4-6: daylight 0.41 vs 0.12 (**0.29**); dusk 0.74 vs 0.35 (**0.47**); p 0.13 with n 3 tanks (low power, not compensation). Mortality 8 % over 6 wk | [F]; PROXY (flatfish juv.; gadoid predator); restricted food window and dense predators |
| C3 | Killen & Brown 2006, MEPS 321:255, doi:10.3354/meps321255 | ocean pout, newly hatched, 8 wk | juvenile cod, visual, 6 h/d during the feeding period | lunge rate; length growth; HSI; lipid | 8 wk | not measured; authors suggest catch-up at 8 C | lunges 5.62/8.86 = **0.63** (3 C), 10.57/14.55 = **0.73** (8 C); growth 1.06/1.41 = **0.75** (3 C, p < 0.0001), 1.60/1.80 = **0.89** (8 C, n.s.); HSI ~0.55 and lipid 0.70 at 3 C, n.s. at 8 C | [F]; PROXY (zoarcid larva; cod predator) |
| C4 | Killen, Gamperl & Brown 2007, Mar Biol 152:1249, doi:10.1007/s00227-007-0772-3 | shorthorn sculpin larvae, 3 C | juvenile cod, 6 h/d | foraging; size; lipid; mortality | 7 wk | - | no response in week 1, then lower foraging; smaller, less lipid (no ratio in the abstract) | [A]; PROXY |
| C5 | Werner, Gilliam, Hall & Mittelbach 1983, Ecology 64:1540, doi:10.2307/1937508 | bluegill, small size class | largemouth bass, pond | seasonal growth | one season | - | **0.73** growth for the vulnerable size only; larger classes grew faster; habitat shift to vegetation with ~1/3 of the foraging return | [S/A]; PROXY freshwater |
| C6 | Diehl & Eklöv 1995, Ecology 76:1712, doi:10.2307/1940705; Persson & Eklöv 1995, Ecology 76:70, doi:10.2307/1940632 | perch YOY and 1+, roach | pike / piscivorous perch, enclosures | growth | season | - | growth lower through refuge use and crowding in the refuge; perch confined to refuges showed no effect, roach did | [S]; PROXY freshwater |
| C7 | Fraser & Gilliam 1992, Ecology 73:959, doi:10.2307/1940172 | Rivulus, stream | Hoplias invasion (before / after) | growth | field, chronic | - | adult growth lower, juvenile growth not; shift to riffles | [S]; PROXY tropical freshwater |
| C8 | Blanchet, Loot & Dodson 2008, Oecologia 157:93, doi:10.1007/s00442-008-1044-8 | Atlantic salmon juv. | adult trout odour, semi-natural channels | activity; growth | weeks | "behavioral compensation probably limits the effects on growth" | activity lower; growth **~1.0** | [A]; PROXY |
| C9 | Bell et al. 2011, J Evol Biol 24:943, doi:10.1111/j.1420-9101.2011.02247.x | three-spined stickleback | trout cues, fixed ration fully eaten | growth | 6 d | - | allocation shifts at equal intake (not an intake test) | [F] via subagent; PROXY |
| C10 | Swain, Benoît & Hammill 2015, J Anim Ecol 84:1286, doi:10.1111/1365-2656.12391 | cod, white hake, thorny skate (adults) | grey seals, sGSL survey 1971-2012 | distribution; condition | decades | - | moved into lower-risk areas as risk rose (non-prey did not); low-risk areas "less profitable" by condition; **feeding not measured** | [A]; model species cod |
| C11 | Swain et al. 2019, DFO CSAS ResDoc 2019/038 | sGSL cod | grey seals | September condition | decades | - | lowest condition in 48 yr "may reflect the high risk of predation by grey seals" (deep habitat, hiding); adult M 0.81-0.85; **feeding not measured** | [F] via subagent; model species, inferred mechanism |
| C12 | Harvey & Hammill 2010, DFO CSAS ResDoc 2010/132 | cod, hake, herring, haddock | grey seals, Sable Island | distribution | 1970s vs 2000s | - | farther from Sable Island; no feeding or condition data | [F] via subagent |
| C13 | Neuenfeldt et al. 2020, ICES JMS 77:624, doi:10.1093/icesjms/fsz224 | E Baltic cod 20-30 cm | (none) | stomach-based feeding level | 5 decades | - | 2005-2014 "among the lowest on record"; attributed to hypoxia, prey and density; **seals and fear not discussed** | [F] via subagent (values only in Fig. 4) |
| C14 | Ryberg et al. 2020, Conserv Physiol 8:coaa093, doi:10.1093/conphys/coaa093 | E Baltic cod | seal-borne liver worm (Contracaecum) | condition; SMR | field | - | condition 0.77, SMR 0.79 (high infection / uninfected) [D]; a parasite, not fear; causality open | [F] via subagent |

### Acute (under a day)

| # | Source | Species | Predator / cue | Measure | Effect | Grade |
|---|---|---|---|---|---|---|
| A1 | Persson et al. 2012 (section 0) | cod 15-20 cm | cannibal odour pulse | rate, 1st-5th prey, starved | 0.22 (sand), 0.44 (vegetation) | [F] |
| A2 | Ryer & Olla 1998, MEPS 167:215 | walleye pollock juv. | sablefish | foraging behaviour | on clumped food slowed and schooled; on dispersed food **no change** | [S]; PROXY |
| A3 | Ryer, Boersma & Hurst 2012, MEPS 460:183 | English sole, Pacific halibut, rock sole | 2 min predator exposure, then an 18 min trial | feeding | species-specific: rock sole risk-averse, English sole risk-prone; no ratio retrieved | [S]; PROXY |
| A4 | Catano et al. 2016, J Anim Ecol 85:146, doi:10.1111/1365-2656.12440 | reef herbivores | grouper decoy | food taken near the decoy | **~0.10**, but bite rate x1.26 when they did feed; metres and hours | [A]; PROXY tropical |
| A5 | Rasher, Hoey & Hay 2017, Sci Rep 7:15684, doi:10.1038/s41598-017-15679-w | reef grazers | sharks ~4.5 h around high tide | foraging in the window | 42-98 % less in the window; shifted in time and space; daily loss not quantified | [F] via subagent; PROXY |
| A6 | DiFiore et al. 2019, MEPS 627:71, doi:10.3354/meps13074 | reef grazers | predator density | grazing per area | -29 % per doubling of predators (per area, not per fish) | [A]; PROXY |
| A7 | Madin, Gaines, Madin & Warner 2010, Am Nat 176:785, doi:10.1086/657039 | reef grazers | fished vs unfished islands | excursion area; bite rate | excursions shrink with risk; bite rate "does not scale with foraging area" | [F] via subagent; PROXY |
| A8 | Burrows 1994, MEPS 115:31 | plaice, small juveniles | single Crangon in a 24 h infrared arena | activity, diel and tidal | "The presence of single C. crangon in the tank had no discernible effect on behaviour" | [A]; model species, juvenile |

### Meta-analyses

| Source | Scope | Feeding | Growth | Grade |
|---|---|---|---|---|
| Preisser & Bolnick 2008, PLoS ONE 3:e2465, doi:10.1371/journal.pone.0002465 | 230 papers, 92 % aquatic; ln response ratio; mostly invertebrates and larvae; **no fish subset**; durations not reported | aquatic feeding rate **-57 %**, activity -42 % | aquatic growth **-8 %** (CI 6-10 %, n 491) | [F] via subagent |
| Buchanan et al. 2017, Oikos 126:1233, doi:10.1111/oik.04384 | arthropods, 62 studies | -40 % | -10 % | [F] via subagent; PROXY |
| Peacor et al. 2022, Ecol Lett 25:2048, doi:10.1111/ele.14075 | 3945 risk-effect papers | 26 of 349 NCE papers (7 %) link risk to unmanipulated field patterns; 1 on growth rate | - | [F] via subagent |
| Sheriff et al. 2020, J Anim Ecol 89:1302, doi:10.1111/1365-2656.13213 | NCEs on population size | "only 10 studies", all mesocosm or lab | - | [A] |
| Verdolin 2006, BES 60:457 | giving-up densities, terrestrial only | "large" decrease in foraging effort | - | [A]; not fish |

### Theory and models

| Source | Content | Grade |
|---|---|---|
| Werner & Anholt 1993, Am Nat 142:242, doi:10.1086/285537 | min mu/g; growth and mortality both linear in activity -> "either maximal or minimal" activity; an interior optimum needs decelerating gain | [A] |
| Gilliam & Fraser 1987, Ecology 68:1856, doi:10.2307/1939877 | min mu/f tested in the field (creek chub), habitat choice | [A]; PROXY |
| Houston, McNamara & Hutchinson 1993, Phil Trans B 341:375, doi:10.1098/rstb.1993.0123 | generalises Gilliam; reasons to lower intake over time | [A] |
| Clark 1994, Behav Ecol 5:159, doi:10.1093/beheco/5.2.159 | asset protection: large reproductive value -> more risk-averse | [A/S] |
| Lima & Bednekoff 1999, Am Nat 153:649, doi:10.1086/303202 | risk allocation: frequent or lengthy risk -> less antipredator effort per episode | [J]; "Lukt" E26 |
| Jørgensen & Fiksen 2006, CJFAS 63:186, doi:10.1139/f05-209 | NEA cod model: feeding level chi = 0.75 of farmed satiation is an INPUT, not an output | [F] via subagent |
| Jørgensen & Fiksen 2010, CJFAS 67:1086, doi:10.1139/f10-049 | growth-linked mortality phi M_pred; mortality parameters "manually tuned" to thirds of M = 0.2 | [F] via subagent |
| Holt & Jørgensen 2014, Conserv Physiol 2:cou050, doi:10.1093/conphys/cou050 | foraging mortality ~ phi^3; age 10 at 4 C: 0.07 of M 0.23 /yr; tuned; no Cmax ratio | [F] via subagent |
| Hartvig, Andersen & Beyer 2011, J Theor Biol 272:113, doi:10.1016/j.jtbi.2010.12.006 | fc ~0.2; field f ~0.4 inferred from growth (f0 0.6); NOT from risk | [F] via subagent |
| Armstrong & Schindler 2011, Nature 476:84, doi:10.1038/nature10240 | 38 wild fish species: digestive capacity 2-3x average intake; explained by feast and famine, not risk | [S] |

## 2. Theory arithmetic [D on J forms]

Source: `tables/risk_feeding_optimum_stdout.txt`. The model-payoff side is already in "Vilans avkastning" Q3; this
section adds only the fitness-optimum frame.

**Inputs.**
- Decision: the foraging time share A.
- Feeding level: f = min(1, sA). Here s is the intake rate while foraging, in Cmax units, scanned over 0.75-3.
  - s is NOT the model's potential/need of 1.5-2.3. At a need of ~0.3-0.5 Cmax, that corresponds to s ~0.5-1.1 [J].
- Production: g(f) above the maintenance level fc 0.2, with P 0.7 /yr at f 0.4.
- Mortality: mu = M_other 0.2 + Mp (1 + (r - 1)A)/(1 + (r - 1)0.5), with Mp 0.1-0.5 /yr and r 1.13-100.

**1. Linear growth-ration line.** This is the measured shape in cod >= 30 g, haddock and plaice ("Tillväxt mot
ranson": linear from maintenance to satiation).
- Risk never lowers the feeding level below min(1, s). This holds for every Mp and r, under both rules (max g/mu and
  max g - mu), and does not depend on s.
- Analytically, d ln(g/mu)/dA = s/(sA - fc) - mu'/mu > 1/A - mu'/mu >= 0 for any mortality linear in time.
- If s > 1, the fish forages just long enough to fill the gut (A = 1/s) and rests the remainder: risk shortens
  foraging TIME, not the feeding level.
- If s <= 1, the fish forages all the time (A = 1).
- This matches Werner & Anholt's bang-bang result.

**2. Concave growth-ration curve (rule g/mu).** The f* values are fractions of the attainable min(1, s).
- Shape b 3: production at f 0.5 is 65 % of that at f 1. This is the small juvenile-cod Brett end (cod of 1-7 g give
  1.24-1.62x the straight line at mid-ration).
  - With r <= 2, f* = 0.92-1.00.
  - With r 5, f* = 0.72-1.00.
  - With r 100 (rest perfectly safe), f* = 0.62-1.00.
- Shape b 6-10: production at f 0.5 is 84-95 % of maximum. Here f* reaches 0.40-0.8. No measured adult gadoid or
  flatfish curve is this flat.

**3. Diminishing intake per foraging time.** Variant f = 1 - exp(-cA), the gut filling or local depletion, with
linear g. The values are relative to the attainable f(1) = 1 - exp(-c).
- At r <= 2, f* = f(1) to 0.93 f(1).
- At r 100, f* = 0.80-0.93 f(1).
- At c 2 (f(1) = 0.86) the 0.86 is the cap at A = 1, not a risk cut.

**4. Mortality accelerating in the feeding level.**
- The form is mu = M0 + Mf (f/f*)^n (Holt & Jørgensen use n 3). Then f* = n q fc/(n q - 1), with q = the
  foraging-induced share of TOTAL mortality at the optimum.
  - At n 3: f* 0.6 needs q 0.5, f* 0.45 needs q 0.6, and f* 0.4 needs q 0.67.
  - At n 2, f* 0.4 needs q 1.
  - Linear risk (n 1) never gives an interior optimum.
- Box q, from library values (`box_q` in the script). Inputs: booked M2 from "Vilans avkastning"; adult M1, or
  natural_mortality x 1460; F = today's baseline fishing, which training runs without.

| Group | q_all, fished / unfished | f* at n 3 |
|---|---|---|
| planktivores | 0.58 / 0.67 | 0.47 / 0.40 |
| whiting | 0.62 / 0.68 | 0.43 / 0.39 |
| benthivores | 0.35 / 0.45 | 1.00 / 0.76 |
| water column | 0.03 / 0.06 | 1.00 |
| mackerel | 0.11 / 0.12 | 1.00 |

- q_all is the extreme bound: every tonne of predation counted as caused by feeding intensity, with a cubic form. On
  that bound, whiting and the planktivores land inside the field range 0.22-0.53, and the benthivores, unfished, near
  its top.
- Counting only the part of M2 that rest avoids (r 2 at A 0.5: one third of M2) gives q_rest 0.12-0.23 and f* = 1 for
  every group.
- Nothing measures which of the two applies. Booked benthivore M2 also falls mostly on juveniles, so the adult q is
  lower.
- Holt & Jørgensen's own numbers (foraging mortality 0.07 of M 0.23 /yr, q 0.30, n 3) would give f* = 1 under this
  rule. Their criterion (lifetime reproduction with size-dependent risk and maturation) differs, so their model is not
  support for this form either way.

**Reading.**
- Under the measured linear growth-ration line, theory predicts no chronic cut of the feeding level when risk rises
  linearly with foraging time, only a shorter foraging time.
- A level of 0.1-0.5 of Cmax from risk needs one of two things:
  - most of total mortality caused by feeding intensity, in an accelerating form (possible on paper for whiting and
    the planktivores, with no measurement of that form or share); or
  - a growth curve nearly flat above half of Cmax (not seen in adult gadoids or flatfish).
- The cod models that do trade risk against feeding (Jørgensen & Fiksen 2010, Holt & Jørgensen 2014) tune their risk
  parameters to patterns and report no Cmax ratio.

**Converting a growth effect to an intake effect [D].**
- On the linear line, Δf/f = Δg/g × (f - fc)/f.
- The factor (f - fc)/f is 0.5 at f 0.4 and 0.75-0.8 near satiation, where most experiments feed. With fc 0.2-0.25:
  - Meta-analytic -8 % growth means about -4 to -6 % intake.
  - Bluegill's -27 % (C5) means -13 to -22 % intake; it is a habitat shift with a third of the return.
  - Rock sole C2 means intake about 0.60-0.76 of control in the dusk arms (growth 0.47-0.68). In the daylight arms it
    is about 0.47 (growth 0.29), and below maintenance in weeks 1-3.
  - Ocean pout C3 means about 0.8 at 3 C.

## 3. What size of CHRONIC intake reduction the evidence supports, per group

**Units.** "Cut" means 1 - (intake under risk / intake without risk) of the fish's own intake. For a fish otherwise
at Cmax, a cut of x moves the feeding level from 1 to 1 - x.

**Yardsticks.**
- Field feeding levels are 0.22-0.53 of Cmax (whiting 0.25, haddock 0.30), i.e. cuts of 0.47-0.78 from Cmax.
- The model needs a non-foraging share of 0.29-0.79 (resume 330.1).

**Pattern across the evidence.**
- **Acute suppression is large:** rate 0.1-0.7 of control (A1, A4, A5; meta feeding -57 %).
- **Chronic effects range from weight loss to none:**
  - C2 rock sole: growth below zero to 0.68 of control over 6 weeks, no demonstrable acclimation. This is with dense
    predators (0.3 m-2) and food available only about 2 h, 3 times a week.
  - C3 ocean pout: 0.75 (3 C) to 0.89 n.s. (8 C).
  - C5 bluegill: 0.73.
  - C1 wrasse: 0.80 n.s. with habituation.
  - C8 salmon: 1.0.
  - Meta growth: -8 %.
- **Where a strong chronic growth cost exists, the fish could not shift its feeding.** It was a fixed food window (C2)
  or a refuge with poorer food (C5, C6). Where the fish could feed at dusk (C2 dusk arms) the cost was smaller. Where
  it fed near satiation with free time (C1, C8) there was little or none.
- **No chronic ration measurement under risk exists for any model species at any stage.** Every chronic number above
  is a PROXY prey, juvenile or larval. Three use a gadoid predator (C1-C3).

**Per group [J].** "Evidence" lists measured items only; the rest is a PROXY or theory range.

| Group (biomass-weighted members) | Evidence on model members | Theory (section 2) | Chronic cut, PROXY range [J] |
|---|---|---|---|
| benthivores (haddock 0.39, cod 0.31, long rough dab 0.13, dab, plaice, witch, lemon sole) | Cod juveniles, acute only (A1). Flatfish juveniles: rock sole PROXY (C2). Plaice: one shrimp had "no discernible effect" on behaviour (A8). Haddock and all adults: none. | q_all 0.35-0.45: f* 0.76-1; q_rest: 1 | Juveniles 0-0.4 (C2 dusk 0.24-0.40, C3 0.2); adults no evidence, 0-0.1 [J] |
| whiting | none | q_all 0.62-0.68: f* 0.39-0.43 (extreme); q_rest: 1 | no evidence; 0-0.25 by the juvenile PROXIES [J] |
| planktivores (herring 0.55, Norway pout 0.35, sprat) | none; herring and sprat schools never stop ("Vilans avkastning") | q_all 0.58-0.67: f* 0.40-0.47 (extreme); q_rest: 1 | no evidence; 0-0.1 for schools, pout open [J] |
| water column (saithe, hake, spurdog) | none | q 0.03-0.06: f* 1 | no evidence; no optimal-foraging rationale at the box's booked mortality |
| mackerel | none | q 0.11-0.12: f* 1 | no evidence; no optimal-foraging rationale at the box's booked mortality |

Booked M2 is model accounting. It bounds the optimal-foraging payoff, not whether real saithe or mackerel show
fear: risk effects "can exist even when the direct rate of predation is zero" (Creel & Christianson 2008 [A]).

**Verdict [J].**
- **Chronic evidence (PROXY only) supports cuts of about 0-0.25 of intake where fish can shift when and where they
  feed.** That is up to about a third to a half of the 0.47-0.78 gap, if the control were at Cmax.
- **Up to about 0.4, and to below maintenance, where they cannot.** This rests on juvenile rock sole with a restricted
  food window and dense predators.
- **Nothing measured shows risk holding an adult demersal fish at 0.1-0.5 of Cmax for weeks.**
- **Theory reaches the field level only on the extreme bound.** That means all predation driven by feeding intensity
  in a cubic form, which only the predation-heavy groups (whiting, planktivores) could meet. With risk proportional
  to foraging time, as the activity-risk evidence of "Vilans avkastning" suggests, it predicts no cut of the feeding
  level, only shorter foraging.
- **For the water column and mackerel there is no optimal-foraging rationale at the box's booked mortality, and no
  data**, yet their gap is similar. So the gap needs a cause that does not depend on predation.
- **Risk is best supported as a modifier of WHEN and WHERE fish feed** (dusk, depth, habitat, time share), with
  partial compensation over days to weeks. It is not supported as a general chronic intake ceiling.
- **Other candidates** for the bulk of the gap:
  - prey encounter, feast and famine (Armstrong & Schindler 2011 [S]);
  - gut limitation (Fall & Fiksen 2020, doi:10.1111/faf.12415 [A], a model);
  - the field encounter level itself (resume 331-333).

## 4. Gaps

**Not found.**
- A ration or stomach-fullness measurement under sustained predator presence or odour for any gadoid, North Sea
  flatfish, clupeid or mackerel, at any stage.
- A field study relating temperate demersal fish feeding to predator density (seals, porpoises or piscivorous fish),
  as opposed to distribution or condition.
- Any measured slope of mortality against feeding intensity for adult marine fish.
- Giving-up densities in temperate marine fish.

**Leads that are only partly read or unverified.**
- Swain et al. 2015 full text, for the effect sizes; Wiley returned 403 and there is no OA copy.
- Neuenfeldt 2020 Fig. 4 values; the OA copy at cris.unibo.it returned 403.
- Preisser et al. 2005 and Preisser et al. 2007: no OA copy.
- Killen et al. 2007: abstract only.
- Ryer & Olla 1998 and Ryer et al. 2012: DOIs not confirmed.
- Foam et al. and Brown et al. 2006 on risk allocation in fish (only via secondary sources).
- Dionne & Dodson 2002 (salmon feeding -25 to -39 % under an avian threat): unverified.
- Armstrong & Schindler 2011 and Essington et al. 2001 consumption/Cmax distributions: paywalled.
- Holt & Jørgensen 2015 supplement S3c.

**User fetch would help.**
- doi:10.1111/1365-2656.12391 (Swain 2015).
- doi:10.1038/nature10240 (Armstrong & Schindler).
- doi:10.1890/04-0719 (Preisser 2005).
- doi:10.1139/f01-151 (Essington 2001).
- doi:10.1007/s00227-007-0772-3 (Killen 2007).

**Not checked.**
- Leads from the brief that were not found or not relevant: Brown & Laland (no intake number found); Kotta (nothing
  relevant found); Laurel & Brown 2006, Gregory & Anderson, Meager (cod work found concerns habitat or turbidity, not
  intake under a predator); Heithaus (not searched).
- Ahrens, Walters & Christensen 2012: the abstract does not say that fish forage only a small fraction of time, so
  that premise is NOT confirmed.
