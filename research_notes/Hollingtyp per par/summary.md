# Holling type per predation pair under shared handling (2026-11-26)

Research only (main agent with three literature subagents). Nothing in the library, manifest, code, tests,
or AGENTS.md was changed (the review is resume section 309); nothing was committed. No value was chosen from model output: the
engine table only sizes where the type can matter.

- **Trails:** `lit_fish.md` (fish predators, ~30 sources, 22-pair verdict table), `lit_mammals_plankton.md`
  (seals, porpoises, copepods, microzooplankton; 35 sources), `lit_theory.md` (multi-prey theory, forms,
  scale, diet choice, confusion, stability, other models; ~45 sources).
- **Scripts:** `scripts/holling_types.py` (today's type per pair, read from the engine's mask),
  `scripts/pair_table.py` (policy-free sizing). Output in `tables/`.

Tags: [F] full text, [A] abstract, [S] secondary, [D] derived, [J] judgement. PROXY = not a member species or
not the region.

## 1. The question in this engine

Per 1 km2 cell and 6 h tick (`interactions.multi_prey_rate`):

    lambda_j = a_j B_vis,j  (Type II)   or   a_j B_vis,j^2  (Type III)
    intake_j = p_j lambda_j / (1 + sum_k p_k h_k lambda_k + w B_pred)

Under the shared denominator the diet ratio is f_i/f_j = lambda_i/lambda_j, so a pair's type is a statement
about switching: Type II on both prey is Murdoch's b = 1 (no switching), Type III on both is b = 2 (the
strongest positive switching), a mixed pair has no single b, and negative switching (b < 1) cannot be
expressed at all [D, `lit_theory.md` Q1]. The prey-side elasticity of per-capita mortality to the prey's own
density is (q - 1) - q X_j/D (X_j = h_j lambda_j, D the denominator): Type II is only depensatory where the
pair dominates the predator's handling time; for a minor ("bycatch") prey the shape is irrelevant [D].

Fish (`attack_choice: fixed`) attack every prey they meet, so per pair they are pure Type II unless the mask
says otherwise. Zooplankton and the mammals learn p. With equal energy per handling time across prey the
optimal p is "attack everything" (Charnov's zero-one rule), so learned p switches only where E/h differs
[D, Q4]. Today: seals equal (180-187 MJ/t per unit h), zooplankton close (microzooplankton 900, phytoplankton
780), porpoises not (planktivores 204, benthivores 132, whiting 141, water column 149): the porpoise policy
can drop lean prey when planktivores are dense, the seal policy has no rate reason to switch.

## 2. Today's types (`tables/holling_types_stdout.txt`)

Type II on every pair except three: seals -> planktivores (166), zooplankton -> mixed-layer phytoplankton
(202), zooplankton -> microzooplankton (178), all forced by `functional_response: 3`. No DM has a single
prey, so `state.py`'s specialist rule never fires; its comment ("generalists retain Type II because their
policy already handles prey switching") is stale for the fish since 265.1. The microzooplankton grazers sit
outside the mask (Type II on perceived food F^2/(F + F0), F0 1.2 t/km2 at 10 m = 12 ug C/l).

## 3. Where the type can matter (`tables/pair_table_stdout.txt`) [D]

Inference-start densities, the predator at its field bed-depth spread where one exists (whiting, water
column, benthivore adults; else equal cells), krill by month, T = 1, every prey attacked, the month's light
and Q10, interference. X/D = share of the tick spent handling that prey; r = per-capita mortality at 0.1 x
the prey (others fixed) over today's, under Type II and under a Type III calibrated to equal intake at the
present density.

| predator | ceiling share | main pairs (diet share, X/D) | r(0.1) II / III on the main pair |
|---|---|---|---|
| benthivores | 0.99 | infauna 0.55 / 0.36, epifauna 0.30 / 0.44 | 1.48-1.67 / 0.16-0.18 |
| whiting | 0.86 | krill 0.73 / 0.62, planktivores 0.16 / 0.17 | 2.87 / 0.38 (krill) |
| planktivores | 0.73 | zooplankton 0.67 / 0.48, krill 0.33 / 0.25 | 1.91 / 0.21 (zooplankton) |
| mackerel | 0.67 | krill 0.62 / 0.42, zooplankton 0.30 / 0.18 | 1.67 / 0.18 (krill) |
| water column | 0.52 | planktivores 0.48 / 0.29, krill 0.41 / 0.19 | 1.38 / 0.14 |
| seals | 0.76 | benthivores 0.55 / 0.36, planktivores (III) 0.35 / 0.33 | 1.61 / 0.17 (benthivores) |
| porpoises | 0.99 | planktivores 0.96 / 0.96 | 7.44 / 2.49 |

Prey side, weighted by the booked M2 (elasticity today; with every pair Type III):

| prey | booked M2 /yr | elasticity today | all III | dynamics class |
|---|---|---|---|---|
| mobile epifauna | 0.616 (r_max 1.14) | -0.39 | +0.21 | closed, logistic; benthivores 0.88 of its M2 |
| benthic infauna | 0.040 (r_max 1.0) | -0.36 | +0.28 | closed with a refuge (exchange 2.5 /yr) |
| zooplankton | 1.71 (gross 58) | -0.48 | +0.04 | DM, plankton chain; planktivores 0.94 of its fish M2 |
| planktivores | 0.42 | -0.32 | +0.34 | open population, migrating adults (k 36.5 /yr) |
| krill | 2.54 | -0.37 | +0.26 | open pool, k 20 /yr per cell: shape irrelevant for the prey |
| whiting | 0.49 | -0.05 | +0.90 | open population; bycatch for every predator |
| benthivores | 0.25 | -0.10 | +0.81 | open population; bycatch |
| Nephrops, water column, mackerel | 0.02 | ~0 | ~+0.9-1.0 | bycatch |

Reading [D/J]:
- The type moves a PREY's dynamics in one place with weight: mobile epifauna, a closed, depletable prey whose
  booked predation is half its r_max and 0.88 of it from the benthivores, who spend 0.44 of their time on
  it. Infauna has the same depensatory elasticity, but a small M2 and its own refuge.
- Zooplankton and planktivores have elasticities of -0.3 to -0.5, but the zooplankton's fish M2 is ~3 % of
  its gross production and the planktivore adults are pinned by migration at box scale.
- Every fish prey of a piscivore is bycatch (elasticity -0.1 to 0): the shape cannot matter for it.
- For PREDATORS the type matters where one pair carries the ration: porpoises -> planktivores (0.96 of the
  handling time), whiting -> krill (0.62), planktivores -> zooplankton (0.48), mackerel -> krill (0.42).
- Convexity [J]: under a B^2 the cell-mean encounter of a clumped prey is the Lloyd index times the even
  value while the pair is unsaturated. Trained whiting reached Lloyd 64-164 and benthivores 19-22 (fix109,
  fix110), so a Type III calibrated at the box mean would act very differently in trained worlds than here.

## 4. Literature verdict per pair

The literature has one pattern throughout: local measurements (lab, haul, patch) are Type II or saturating;
clear Type III fits are regional, from survey availability over ICES rectangles, foraging buffers of tens of
km or shelf-wide annual means, and where examined they arise mostly from predator-prey overlap (Kempf et al.
2008 [P]; Asseburg 2006 [F]: a population-scale Type III bundles the behavioural and the aggregative
response). Meta-analysis: fish 75 % Type II, 20 % Type III; fish Type II fits 82 % lab, fish Type III fits
65 % field (Dunn & Hovel 2020 [A, PMC extract]); Type III < ~15 % across reviews (Kalinkat et al. 2023 [F]). The engine
resolves overlap explicitly (learned movement between 1 km cells) and carries the refuges as their own terms,
so a regional Type III on a per-cell pair counts the same process twice [J; `lit_theory.md` Q3].

| pair | local evidence | verdict [J] |
|---|---|---|
| benthivores -> epifauna | juvenile cod on Crangon, Palaemon, mysids: Type II in all 9 prey x habitat cases, Type III tested and rejected, also in structured habitat (Persson et al. 2012 [F]); the shared-handling Type II predicts the two-prey mix (Ljungberg et al. 2012) | **II** (weak-moderate) |
| benthivores -> infauna | members none; juvenile flounder lab Type III (Mattila & Bonsdorff 1998 [S], PROXY, likely burial = the explicit refuge); member plateau along trawling gradients | **II** + the refuge |
| benthivores -> Nephrops, krill | none | **II** (default) |
| benthivores, whiting, water column -> fish | whiting at five North Sea sites: Type II, a weak exponent 1.4-1.8 not excluded (Rindorf & Gislason 2005 [F]); cod on capelin at 2 km saturating (Fall et al. 2021 [A]); regional switching negative, b 0.15-0.35 (Rindorf et al. 2006 [F]); Type III only regional (Kempf 2008; Smith & Smith 2020 [F]) | **II** (moderate for whiting -> planktivores, analogy elsewhere) |
| whiting, water column, mackerel, planktivores -> krill | none at any local scale; eaten day and night | **II** (default); confusion, if ever measured, is a per-encounter factor on a, never an exponent (Jeschke & Tollrian 2005; `lit_theory.md` Q5) |
| planktivores -> zooplankton | herring Type II or linear (field YOY, lab); the filter-mode upturn only at 18-900 ind/l, 50-720x above A17 means; pout, sprat, blue whiting untested | **II** (moderate for herring) |
| mackerel -> zooplankton | feeding-mode threshold and hysteresis (Macy et al. 1998 [F]: start 4.4-14.7 /l, stop 0.4 /l), 13-590x above A17 mean C5 | **II** at cell means; the threshold is a sub-cell patch question, not a B^2 |
| water column -> zooplankton, mackerel | regional only | **II** |
| seals -> benthivores, whiting, water column | regional MSFRs only: harbour seals one common m = 2.78 (2.31-3.37), species-specific m fitted worse (Ransijn 2023 thesis ch. 4 [F]); grey seals m fixed at 1.5 (Smout et al. 2014), no local intake-vs-density study | **II** (a modelling choice, not a measured shape) |
| seals -> planktivores (III today) | the same evidence; nothing supports Type III on this pair alone; seals have no rate reason to switch (equal E/h) | **II on the evidence**; today's III is the 166/168 calibration |
| porpoises -> all | Ransijn et al. 2021 [F]: m = 1.5 (fixed) at a 50-66 km buffer over 4 days, regional; no local data (Wisniewska 2016 capture rates have no density axis) | **II**; switching on profitability is the policy's (E/h differs) |
| zooplankton -> mixed-layer phytoplankton (III today) | species-dependent: Acartia and C. pacificus depress clearance at low food (Kiorboe, Saiz & Viitasalo 1996 [F]: Type III on diatoms; Frost 1975), Temora and Centropages Type II; tally 88 II : 30 III; clearance falls below ~4-60 ug C/l; the model's half-saturation 29 ug C/l (2.9 t/km2 at 10 m) sits inside | **III / threshold plausible** (moderate, lab) |
| zooplankton -> subsurface phytoplankton (II today) | the same animals and algae; no source supports II here and III in the mixed layer | **inconsistent with the mixed-layer pair** |
| zooplankton -> microzooplankton (III today) | Acartia clausi: Type III on ciliates with algae present, switching exponent n = 2.1, significant (Gismervik & Andersen 1997 [F]); A. tonsa cleared the ciliate at a near-constant rate (Kiorboe et al. 1996 [F]); Saiz & Kiorboe 1995 Type II on ciliates alone | **III supported in the lab**; the library cites the wrong paper |
| microzooplankton -> phytoplankton | Type II in the lab, no protist feeding threshold (Strom et al. 2000 [F]); a community threshold only at ~1-2 ug C/l (Lessard & Murrell 1998 [F]) | **II**; F0 12 ug C/l is a modelling choice ~6-12x above the only measurement |

## 5. Engine findings [D]

1. **Type III squares every share.** Refuge exposure, `accessible_fraction`, `stage_access` and the hide
   floors all scale B_vis before it is squared (`predation.py` -> `multi_prey_rate`); the depth tables
   multiply a and stay linear. A pair share f derived mechanistically therefore enters a Type III pair as
   f^2, an explicit refuge counted again at low density. Today this touches seals -> planktivores (the
   planktivores' species floor 0.35 for seals, squared) and would touch any new Type III pair.
2. **Pure a B^2 has no reference density.** a_III has units per (t/km2)^2 and cannot come from encounter
   theory; above B* = 1/sqrt(a h) it exceeds the encounter clearance; splitting or lumping a prey group
   changes the response (Morozov's prey-splitting rule). The form that keeps the encounter-derived a at
   high density and puts the sigmoid in one interpretable number is lambda = a B (B/(B + B0)) - Gentleman's
   "sigmoidal II", ERSEM's perception term, the form the microzooplankton grazers already use [F/D,
   `lit_theory.md` Q2]. B0 must be measured, on the same visible, accessible tonnes the pair sees.
3. **Two plankton inconsistencies:** zooplankton -> subsurface phytoplankton stayed Type II in 202 without
   a stated reason while the mixed-layer pair went Type III; and the zooplankton -> microzooplankton comment
   attributes the switching to Kiorboe, Saiz & Viitasalo 1996, whose switching is on the diatoms (the
   ciliate support is Gismervik & Andersen 1997).
4. **Stale comment** in `state.py` on the specialist rule (fish no longer learn p; no DM has one prey).

## 6. Recommendations (none applied) [J]

Rules (from `lit_theory.md`, adopted here): Type II by default; Type III only with LOCAL evidence of a
mechanism the engine does not already carry (overlap, refuges, floors, schooling, depth access, learned T
and movement); the prey resident and depletable within the cell and a large share of the predator's ration;
the threshold form with a measured B0; never chosen to make a run persist; confusion as a factor on a;
regional switching coefficients only as a diagnostic.

1. **All fish pairs (22), porpoise pairs, seals -> benthivores / whiting / water column: keep Type II.**
   Local evidence is Type II or saturating; the Type III literature is regional overlap, which the engine
   resolves. The one pair with weight on its prey, benthivores -> epifauna, has the best local evidence
   (juvenile cod, Type II with Type III rejected).
2. **Seals -> planktivores: the evidence says Type II.** Changing it reopens open point 4 of
   "Daggdjurens attackrater": the encounter a 0.086 as Type II gives a derived seal diet of 0.83
   planktivores against a booking of 0.25. On the prey side it is ~1 % of the planktivores' booked M2, so it
   is a seal-diet question, not a planktivore one. The user decides; the f^2 floor (finding 1) is a reason
   not to keep it as an unexamined Type III.
3. **Zooplankton -> phytoplankton (both layers): make the two layers consistent.** The evidence supports a
   threshold / Type III on the copepod-phytoplankton pair (species-dependent, lab), and gives no reason to
   treat the subsurface layer differently. Either both carry it or neither. The 202 Type III was chosen
   against an outcome (the summer mixed layer grazed to ~0.01 ug chl/l), so it is an open item under the
   rules; its half-saturation happens to sit inside the measured 4-60 ug C/l.
4. **Zooplankton -> microzooplankton: keep Type III, correct the citation** to Gismervik & Andersen 1997
   (n = 2.1, A. clausi, Oslofjord-region species), Kiorboe et al. 1996 as the mechanism (time shifted to
   ambush feeding). Part of it overlaps the learned p (E/h 900 vs 780).
5. **Engine, if any Type III stays or is added:** the threshold form lambda = a B^2/(B + B0) with a measured
   B0, and the shares applied once (not squared). Today's three pairs would need their B0: the copepod pairs
   have lab values (~24 ug C/l ciliates, ~23-56 ug C/l diatoms and algae); seals -> planktivores has none.
6. **Microzooplankton F0 (12 ug C/l):** flag only. The sole measured threshold is community-scale ~1-2 ug
   C/l; the lab has none.
7. **Diagnostic after training:** pool the trained per-cell diets to ICES-rectangle scale and fit Rindorf's
   b for whiting and cod on fish prey; the field gives 0.15-0.35. A b near 1 or above would say the emergent
   (overlap) response is too weak, which is a movement question, not a pair type.

## 7. Effect sizes of the open items

- Recommendations 1 and 7 change nothing today.
- 2 moves the seals' diet (0.35 planktivores today) and ~1 % of the planktivores' M2; checkpoints keep their
  shapes but the seals' payoff changes (retrain seals).
- 3 and 4 act on the plankton chain, where 178 and 202 showed large effects (spring microzooplankton
  extinction, summer mixed-layer chlorophyll); any change needs the A17 score (`tools/probes/a17_score.py`)
  and a retrained zooplankton.
- 5 is an engine change on both engines plus tests; inert until a pair carries B0.

## 8. Gaps

- No local functional response for any adult benthivore on benthos, for any member on krill, or for any
  member predator on Nephrops.
- No local intake-versus-density study for harbour seals or porpoises; Gallon 2008, on which Smout 2014's
  m = 1.5 rests, fits no functional response.
- No functional-response fit for C. finmarchicus or C. helgolandicus; Frost 1975's threshold in ug C/l not
  obtained; Kiorboe 2018 and Morozov 2008/2010 full texts blocked.
- No magnitude for the confusion effect of fish on krill or mysid swarms.
- Not read: Williams & Martinez 2004 (the "Hill exponent 1.2 stabilises food webs" claim is unverified),
  Hunsicker 2011, Fall 2021 and Moustahfid 2010 full texts.
