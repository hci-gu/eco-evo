# Tag data against the model's chain: porpoises and seals (2026-11-30)

User: "Gör genomgången av sändardata för tumlare och säl" - the B2 question of summary.md 4: is there an
independently measured version of the step the chain takes as 1 (search effort, encounter
realisation), from animal-borne tags? Review only: library, engine and tests untouched.
Files: model/mammal_rate.py (+ mammal_rate_skip{0,90,180,270}.txt), tags.md (literature agent, seals and
porpoise gaps; untrusted papers in papers/tags/, not for commit). Earlier field compilations used:
"Daggdjurens attackrater" summary.md (the chain for every mammal pair), "Däggdjurens saknade kostnader"
porpoises.md / seals.md / seals_at_sea.md.

Grades: [F] measured, full text; [A] abstract / snippet / tool summary; [S] secondary; [D] derived here;
[J] judgement.

## 1. What a tag can and cannot measure

The chain is a = cross-section x speed x dive cycle x capture p / layer. The dive cycle and capture p are
already in a from tags ("Daggdjurens attackrater" 3); the field foraging time share is deliberately left
OUT of a, because the policy's eat share is the time budget. The step the chain takes as 1 needs the
prey density where the animal fed, and no porpoise or seal tag study in the compilations measured it
(every porpoise DTAG fed in 13-23 m Danish water, median buzz depth 7 m [F, Rojano-Donate et al. 2024,
doi 10.1126/sciadv.adj7132, PMC11318689]). So a tag cannot give the encounter realisation directly.
What it gives is (i) the foraging time share and (ii) the capture rate while foraging, which together
split the model's surplus into TIME and RATE.

Two numbers must be kept apart:
- Rojano-Donate's "17 MJ/d ingested" is NOT tag-measured: it is their respirometric FMR 15 MJ/d (40 kg)
  over a 0.9 assimilation [A, web-fetch summary of PMC11318689: "Assuming this adult porpoise ingests 17
  MJ day-1 (90% food assimilation efficiency)"]. Using it as the rate is B1 under another name.
- A tag-derived intake would be attempts x success x prey mass x energy: median 2396 buzzes/d (497-3784)
  [A, same], success > 0.9 [F, Wisniewska et al. 2016, doi 10.1016/j.cub.2016.03.069]. The prey mass is
  the problem. The "~2 g" in "Daggdjurens attackrater" 3 is not measured: it is back-calculated, 17 MJ /
  2000 prey / 4.2 kJ/g = 2.0 g, i.e. from the FMR again. The tags' lengths are MAXIMUM lengths 3-10 cm from
  tail-beat echo modulation (30 echograms each of 4 animals released from pound nets [F, Wisniewska 2016],
  ~0.3-10 g at W ~ 0.01 L^3 [J]); the authors themselves call them smaller than stomach prey (stomachs:
  "primarily <25 cm and frequently <5 cm" [F, their ref. 11]) and list detection bias in stomachs, a diet
  shift or the study area. Stomach MASS is dominated by larger prey (Belt Sea:
  cod 34 %, herring 28 %, whiting 9 %, gobies 7 % [S, "Vintermetabolism sill och tumlare"
  porpoise_winter.md]; box: herring ~26 cm [S]). So no tag-independent porpoise intake exists; buzz counts
  are prey NUMBERS of mostly small fish, not the energy flow.

## 2. Model side (frozen fix114, current library with 323 + 324; 60x60, seed 123, fished)

model/mammal_rate.py: CPU engine, four 20-day windows (starting ~22 Jun, 20 Sep, 19 Dec, 19 Mar),
biomass-weighted over cells. "Potential" = the assimilated energy the response would deliver before the
reserve-room cap; "ceiling" = the saturated response on the tick's diet at the tick's energy per tonne.

| | eat share T | potential per foraging tick, MJ/t | / ceiling | room cap removes | potential x T / eat cost |
|---|---|---|---|---|---|
| porpoises | 0.92-0.97 | 258-287 (1030-1150 MJ/t per foraging day) | 1.02-1.07 | 0.61-0.67 | 2.6-3.1 |
| seals | 0.91-0.94 | 193-201 | 0.87-0.95 | 0.50-0.52 | 2.0-2.1 |

No diel structure in either (each quarter of the day within 5 %), and little seasonal change. Porpoises
sit exactly at the ceiling everywhere (a h B ~150 at the box mean, "Daggdjurens attackrater" 7.1); seals
just below it. The reserve room, not the food, ends each tick's meal for half (seals) to two thirds
(porpoises) of the potential.

## 3. Porpoises: field against model [D unless graded]

| quantity | field | model | model / field |
|---|---|---|---|
| foraging time share | 0.62 of time in foraging dives [F/A: 37 % pelagic + 25 % bottom]; 65 % of feeding dives at night, night 49 % of the time [A] | 0.92-0.97 | 1.5-1.6 |
| capture rate by day / night | 48 / 142 buzzes per h [F/A] (x3 at night) | no diel difference | - |
| intake per foraging day | not measurable from tags (prey mass, section 1); the FMR route gives 375 MJ/t/d / 0.62 ~ 600 MJ/t (circular) | 1030-1150 | (1.7, circular) |
| potential over need | small: lost foraging "may be difficult to recoup ... because of time constraints" [A] | 2.6-3.1 | ~2-3 |

Readings:
1. Only the TIME part is tag-measured: the model forages 1.5-1.6x the field's time share. The RATE part
   (rate while foraging) has no tag-independent field value: the only one goes through the FMR, which is
   B1 under another name. (A first draft of this note used ~2 g per buzz and called it tag-derived; that
   2 g is itself back-calculated from the FMR, so it was withdrawn.)
2. Nothing here identifies the step the chain takes as 1. Any rate gap could be encounter realisation,
   or simply the difference between 13-23 m Danish water with 3-10 cm prey and the box's 26 cm herring
   at night (the chain's open point 1: herring dispersing within reach at night carries 93 % of the pair).
   Without the prey density at the tag sites it cannot be told apart.
3. The time part is real and tag-measured, but in the model the time share is the policy's choice: the
   38 % non-foraging time of the field (travel, nursing, sleep [F/A]) has no counterpart that forces it.
   A cap on the eat share is predator_share (removed in 221) and collides with the learned-behaviour rule.
3b. The chain's own cross-check, corrected ("Daggdjurens attackrater" 7.3.5, 2026-11-30): one buzz per
   ~30 m of path with the 452 m2 cross-section needs only ~1000-1700 fish per km2 (0.3-17 kg/km2 at
   the tags' 0.3-10 g; even 150-g herring would be only 0.15-0.26 t/km2), not the "2-5 t/km2" first written (a unit slip of 1000, on the FMR-derived 2 g). So if the
   small fish at the tag sites stood at t/km2, the chain meets 10^2-10^3x more prey than the porpoises
   attack: the only hint in the tag data that the chain's realised encounter (or attack share) could be
   far below 1. It is not a measurement: the prey density at the tag sites is unknown.
4. The field's 3x night/day capture rate has no engine form (no dark_ratio > 1; "Daggdjurens attackrater"
   open point 8). In the field the day is the poor half.

## 4. Seals: field against model [D unless graded; field numbers from tags.md]

Model tonnes are animals at sea (324), so the model's T is a share of AT-SEA time.

| quantity | field | model | model / field |
|---|---|---|---|
| foraging share of at-sea time | ~0.59 (Russell et al. 2015, doi 10.1111/oik.01810 [F]: 0.47 foraging, 0.20 travel, 0.11 rest at sea, 0.20 hauled out; foraging a movement-inferred state); offshore trips ~0.86 non-resting, travel included (Vance 2021 [D on F]) | 0.91-0.94 | ~1.6 |
| diel / season | no day/night or seasonal attempt series found; female rest at sea 0.34 (Jan) -> 0.76 (pupping) [F]; the moult uncovered | flat | - |
| intake per foraging minute, per tonne | 120-310 kJ/t/min on 15-cm prey (Bowen 2002 video: attempts x success x prey energy incl. search, 109-kg males, sand lance / flounder [D on F]; x1.65 on 20-cm), i.e. 43-113 MJ/t per 6 h (71-187 on 20-cm) | 193-201 MJ/t per foraging tick | 1.0-4.6 (prey size) |
| potential over need | ~1: on the camera rates the field seal needs about its observed foraging time for 5.1 % BM/d (12-18 h/d on 15-cm prey, 7-11 h on 20-cm, against ~11 h/d foraging), +- ~2x on prey size (tags.md 3) | 2.0-2.1 | ~2 |
| functional response from tags | none found; Thomas 2011 (doi 10.3354/meps09370 [F]) 20 % fewer dives/h on easy juvenile herring; Womble 2014 [S] deeper, longer dives where prey sparser (two sites) | - | - |

The seal camera rate is the only tag-based rate for either mammal that does not go through the FMR,
and it still needs an assumed prey size. Vance's ~800 attempts/d only meet the ration at a mean prey of
5-11 g; at 25-50 g they would give 2-8x it (tags.md 3), so the accelerometer cannot tell spare capacity
either.

## 5. Verdict for B2

1. **No tag study measures the step the chain takes as 1.** Neither species has a field functional
   response (rate against concurrent prey density); the prey density where tagged animals fed is
   unmeasured everywhere (tags.md gaps). B2 is therefore not available from tags today.
2. **What the tags do measure is time.** Both mammals forage ~0.6 of their (at-sea) time in the field
   (porpoises 0.62 [F], seals ~0.59 [F, inferred state]); the model's forage 0.92-0.97. About 1.5-1.6x
   of the model's 2-3x potential over need is time.
3. **The rest is rate, and it is not pinned.** At the field time share the model would still have
   1.3x (seals: 2.0 x 0.59 / 0.92) to 1.9x (porpoises: 3.0 x 0.62 / 0.97) over need. For seals that is
   inside the prey-size uncertainty of the camera rate (model 1.0-4.6x it). For porpoises there is no
   tag-independent rate at all (section 1). The corrected chain cross-check (3b) is a hint that the
   realised encounter or attack share could be far below 1 in shallow water, not a measurement.
4. **The time finding has no clean model form.** The field's non-foraging time (seals: travel 0.20,
   rest at sea 0.11; porpoises: travel, nursing, sleep) is in the model a free policy choice that costs
   no need. A cap on the eat share is predator_share (removed in 221) and collides with the learned-
   behaviour rule; a mechanism would need its own data (e.g. a rest or sleep need, travel forced by
   prey patches). The user decides; nothing is proposed here.
5. Diel: the porpoises' 3x night/day capture rate is measured [F] and has no engine form (dark_ratio
   > 1); the seals have no diel attempt data.

Other notes from tags.md: Booth 2020 (doi 10.1111/mms.12632 [A]) finds porpoise tag-derived intake
spans a broad range, not a knife edge; drone video (Stedt 2024 [A]) found "little evidence ...
supporting such ultrahigh foraging rates"; scientific echosounders cut porpoise detections by 65-79 %
(Hubert 2025 preprint [F]), a caveat for any future prey-density pairing.
