# Exercise and burst recovery as a time cost on foraging (2026-12-01)

Research subagent, literature only. Nothing in the library, manifest, code, tests, AGENTS.md or the resume was
changed. No value is set from model output; the potential/field ratios below are the yardstick only.

Builds on (not redone):
- research_notes/"Intag under födosök" summary.md and evidence.md E1: pursuit and handling seconds per item;
  digestion as a background process (Jeschke SSS).
- research_notes/"Mättnad året runt" sleep.md section 5: no sleep-like state found in the model's fish.
- research_notes/"Fangstsannolikhet for fiskbyten": per-strike vs per-encounter capture, q, r.

Grades:
- **[F]** full text read here (pdftotext, file in `papers/exercise/`).
- **[F\*]** full text read through the web-fetch tool's machine summary. Its quotes were returned by the tool;
  the PDF is not saved.
- **[A]** abstract or publisher/lab-page summary only.
- **[S]** secondary: a search-engine summary or a citing paper.
- **[D]** derived here, with the arithmetic shown.
- **[J]** judgement.

PROXY marks a species that is not a model member. Lab/wild and temperature are given wherever the source states
them.

Files in `papers/exercise/` are untrusted downloads and are not to be committed:
- PDFs: Hardewig 1998, Marras 2010, Turner & Wood 1983, Cooke 2003, Kawabata 2014;
- Unpaywall records (JSON) for 7 DOIs. Only doi:10.1242/jeb.00538 had an open copy, and it was behind a bot wall.
  Its identity was not checked and it is not used.

The arithmetic script was run in the session scratchpad with `python3 -I`; every line is reproduced in section 4.

## Question

The model's fish could eat 1.41-4.76x their field ration. The hypothesis to test: recovery after exertion takes
time from foraging. Exertion here means chases, strikes, escapes and burst swimming; recovery means EPOC,
lactate, PCr and glycogen.

The time share recovery would have to remove is G = 1 - 1/x:

| group | x | G |
|---|---|---|
| water column (saithe, spurdog, hake) | 1.41 | 0.29 |
| whiting | 1.78 | 0.44 |
| benthivores (cod, haddock, flatfish) | 1.89 | 0.47 |
| planktivores (herring, Norway pout, sprat) | 3.18 | 0.69 |
| mackerel | 4.76 | 0.79 |

The earlier note found pursuit and handling negligible (seconds per item). This note asks whether the recovery
AFTER the exertion is long enough, and whether it excludes foraging.

## Key numbers

| # | quantity | value | species | lab/wild | T | grade | source |
|---|---|---|---|---|---|---|---|
| 1 | white-muscle lactate back to control after exhaustion | 8 h at 5 C; 24 h at 10 C; 8 h at 18 C | rainbow trout (PROXY) | lab | 5-18 C | [S via F] | Hardewig et al. 1998 Table (refs 26, 37 therein), doi:10.1152/ajpregu.1998.274.6.R1789 |
| 2 | same | 12 h | starry flounder (PROXY, flatfish) | lab | 11 C | [S via F] | same table |
| 3 | same; tuna for contrast | 1.3-1.7 h | skipjack (PROXY) | lab | 25 C | [S via F] | same table |
| 4 | PCr depletion at exhaustion; PCr back | 84-91 %; "within the first few hours" | eelpouts (PROXY) | lab | 0 C | [F] | Hardewig et al. 1998 |
| 5 | muscle lactate still elevated | at 12 h (blood pH back in 8 h); exhaustion took 10 min of chasing | flathead sole (PROXY flatfish) | lab | not given (Bamfield, August) | [F] | Turner, Wood & Hobe 1983, J Exp Biol 104:269 |
| 6 | muscle lactate high 1 h, back by 8 h; glycogen still low at 8 h | | Atlantic cod | lab | ? | [S] | Beamish 1968, J Fish Res Bd Can, doi:10.1139/f68-079 |
| 7 | muscle pH back within 4 h; plasma lactate and cortisol "recovered steadily" (sampled 2-10 h) | | wild-caught cod, 1.9 kg, swim tunnel | lab | not given | [A] | Svalheim et al. 2017, Fish Res 193:158, doi:10.1016/j.fishres.2017.04.008 |
| 8 | blood lactate and glucose still elevated at 6 h (last sample) | Ucrit 1.25 BL/s | wild haddock, 45-60 cm | lab | not given | [A] | Karlsson-Drangsholt et al. 2018, Fish Res 197:96, doi:10.1016/j.fishres.2017.09.006 |
| 9 | blood lactate back after trawl capture | 12 h | haddock | trawl | ? | [S] | Beamish 1966, cited in #8 |
| 10 | EPOC phases after exhaustive chase | rapid 0.7 h (16 % of EPOC), plateau 3.4 h (53 %), then a slow phase (31 %) | Atlantic salmon parr (PROXY) | lab | ? | [S] | Zhang et al. 2018, J Fish Biol 92:1385, doi:10.1111/jfb.13593 |
| 11 | EPOC per burst; EPOC duration of a whole swim protocol | 0.53 mg O2/kg per burst; 7.8 +- 1.1 h (1.0-20.9 h) | gilthead sea bream (PROXY), 80 g | lab | 10 C | [F\*] | Svendsen et al. 2015, Front Physiol 6:43, doi:10.3389/fphys.2015.00043 |
| 12 | repeat burst capacity after 5 min rest | U_CAT 170 -> 134 cm/s (-21 %), then repeatable; gait-transition (aerobic) speed not reduced | European sea bass (PROXY), wild-caught | lab | 23 C | [F] | Marras et al. 2010, J Exp Biol 213:26, doi:10.1242/jeb.032136 |
| 13 | time to 50 % MO2 recovery after 4 consecutive exhaustive tests; full recovery | about 40 or about 180 min (bimodal); > 3.5 h | same | lab | 23 C | [F] | same |
| 14 | glycogen and lactate restored | 2 h when swimming at 0.9 BL/s vs > 6 h in still water | rainbow trout (PROXY) | lab | ? | [A] | Milligan, Hooke & Johnson 2000, J Exp Biol 203:921 |
| 15 | repeat Ucrit possible after | 40-45 min | salmonids (PROXY) | lab | various | [S] | Jain et al. 1997; Farrell et al. 1998 (cited) |
| 16 | PCr and ATP back; lactate and glycogen back | 30 min; 60 min (after 3 min of repeated escapes; "hard to fatigue") | herring LARVAE (PROXY stage) | lab | 5 and 12 C | [A] | Franklin et al. 1996, J Fish Biol 48:207 |
| 17 | cruising speed regained after hook capture (15-120 min hooked) | 6.6 +- 2.5 h; regular behaviour (yo-yo dives, short bursts) resumed DURING it | sharks, bluefin tuna (PROXY obligate swimmers) | wild | ~15 C ref | [F\*] | Iosilevskii et al. 2022, R Soc Open Sci 9:211869, doi:10.1098/rsos.211869 |
| 18 | max sustained (200 min) speed | herring 4.06 BL/s (25 cm, 13.5 C); mackerel 3.5 BL/s (33 cm, 11.7 C); saithe 3.5 (25 cm) and 2.2 BL/s (50 cm) (14.4 C) | model species | lab | 11.7-14.4 C | [S] | He & Wardle 1988, J Fish Biol 33:255 |
| 19 | cardiac recovery of PREY after one 30-s simulated avian attack | 30-40 min (heron: 20 min for large, 40 min for small fish) | largemouth bass (PROXY), 200-425 mm | lab | 24 C | [F] | Cooke et al. 2003, Can J Zool 81:699, doi:10.1139/z03-044 |
| 20 | time to first interest and first attack on prey after catch-and-release | "significantly delayed"; no values in the abstract | pike (PROXY) | mesocosm | ? | [A] | Stålhammar et al. 2012, Fish Res 125:51, doi:10.1016/j.fishres.2012.01.017 |
| 21 | physiology back to baseline after catch-and-release, except glucose | 6 h | pike (PROXY) | lab + field | ? | [S] | Arlinghaus et al. 2009, Fish Res |
| 22 | threshold bursts in free-swimming fish | 9 per fish over deployments of 18-45 h, i.e. roughly 5-12 per day [D, deployments not matched to fish] | yellowtail kingfish (PROXY piscivore) | wild | ? | [F\*] | Nishiumi et al. 2017 bioRxiv 10.1101/203828 (JEB 2018) |
| 23 | particulate feeding: respiration rises linearly with voluntary speed and feeding intensity; the most costly state | aerobic | Cape pilchard (PROXY clupeid) | lab | 10-22 C | [S] | van der Lingen 1995, MEPS 129:41 |
| 24 | burst and pursuit per strike | cod 1.0-2.0 s pursuit; whiting 1.9-2.5 s median hunting time | 0-group cod; whiting 23-30 cm | lab | - | [S from F] | "Intag under födosök" E1 (Ellis & Gibson 1997; Staniland 1995) |
| 25 | strikes per capture | 1.4-1.7 (bluefish line, p_s 0.6-0.7); about 5 (percid p_s 0.2) | various | lab | - | [S from F] | "Fangstsannolikhet for fiskbyten" |

Model inputs used in section 4 [D on the repository]: FIELD_QB in `lib/diagnostics/field_diet.py` gives Q/B of
2.83 (water column), 4.2 (whiting), 4.46 (benthivores), 6.2 (planktivores) and 2.75 (mackerel).

## 1. Recovery after burst or exhaustive exercise

**Exhaustive (lab chase to exhaustion).** This takes minutes of continuous bursting:
- 10 min of chasing to exhaust a sole (#5);
- herring larvae were still responding after 3 min (#16).

Full metabolic recovery then takes hours:
- **PCr and ATP:**
  - within about 0.5-1 h in herring larvae (#16) and in the studies Marras et al. review (Milligan & Wood 1986 and
    others, #12 [S via F]);
  - "within the first few hours" in eelpouts at 0 C (#4).
- **White-muscle lactate and glycogen:** 4-12 h in still water at 5-11 C (#1, #2, #6), up to 24 h (trout at
  10 C, #1).
- **Benthic flatfish (sole, flounder):** lactate is retained in the muscle and is still elevated at 12 h (#2, #5).
  This is the only PROXY for the benthivores' flatfish.
- **Gadoids:**
  - cod muscle pH recovers within 4 h, and lactate is back by 8 h (#6, #7);
  - haddock blood lactate is still raised at 6 h and back by 12 h (#8, #9).
- **EPOC** after an exhaustive chase lasts several hours: salmon about 0.7 + 3.4 h plus a slow tail (#10); sea
  bream 7.8 h (#11); sea bass more than 3.5 h (#13).

No cod EPOC duration was found. Reidy et al. 1995 measured only 2 h [S].

**Performance comes back long before the metabolites:**
- salmonids repeat a Ucrit after 40-45 min (#15);
- sea bass after 5 min rest still reached 79 % of their first burst speed, repeatably, with an unimpaired aerobic
  gait-transition speed (#12).

**Recovery is aerobic, and it runs faster while swimming slowly.** Trout swimming at 0.9 BL/s cleared lactate and
rebuilt glycogen in 2 h, against more than 6 h in still water (#14).
- The model's gadoids search at about 0.6-0.8 BL/s ("Intag under födosök" E3), so search is itself this kind of
  active recovery [J].
- Hooked sharks and tunas, obligate swimmers like mackerel, resumed normal behaviour, short bursts included, while
  still at elevated speed (#17).

**Short natural bursts.** A fast-start or strike lasts on the order of 0.1-4 s (#22 intro; #24). The cost per
burst is small:
- 0.53 mg O2/kg per burst at 10 C (#11, PROXY);
- with gadoid SMR taken as 30-70 mg O2/kg/h at 7-10 C [J], that is 0.53/70-0.53/30 h = 0.45-1.1 min of SMR per
  burst [D].

**Species gaps:** saithe, whiting, hake, adult herring and mackerel have no recovery time course (see Gaps).

## 2. How often wild fish burst

- **Gadoid predators:**
  - The per-capture burst load comes only from tank studies: 1-4 s per strike (#24) and 1.4-5 strikes per capture
    (#25), so about 1.4-20 s of bursting per capture [D: 1.4 x 1 s to 5 x 4 s].
  - Unsuccessful attacks are usually not followed by pursuit (bluefish, whiting; "Fangstsannolikhet").
- **No field burst telemetry exists for any model species.**
  - The only wild burst count found is a carangid: about 5-12 threshold bursts per day (#22).
  - The cod accelerometer chapter (Wright 2014 thesis, Swansea, "Preparing for attack: strike types and
    performance") could not be retrieved.
- **Saithe in the field** attack herring schools in fast group approaches, and herd them with killer whales in
  Lofoten. Cod and haddock accompany herring schools, and their attacks change school structure without dispersing
  it [S: Pitcher et al. 1996, ICES JMS 53:449; Nøttestad et al. ICES CM 2002/N:20]. No durations or attack counts.
- **Planktivores:**
  - Herring particulate feeding (one dart per item) and filter feeding are graded aerobic activities. In the
    clupeid proxy, respiration rises with speed and bite intensity (#23).
  - The feeding speeds of herring and mackerel (about 1-2 BL/s [J]) are well below their 200-min sustained
    speeds of 3.5-4 BL/s (#18). Feeding builds no anaerobic debt [J].
  - Mackerel cannot stop swimming (ram ventilator; sleep.md section 5), so a rest phase is not available to it at
    all.
- **Prey escapes:**
  - A single C-start lasts about 0.1 s.
  - The cost that lasts is the stress or fright response: 30-40 min of cardiac recovery after one 30-s simulated
    attack at 24 C (#19, PROXY prey).

## 3. Does incomplete recovery cut feeding or capture success?

**Capture capacity, partly:**
- burst speed is down about 20 % after 5 min, then stable (#12);
- full burst capacity returns in 40-45 min (#15);
- sustained (aerobic) swimming is not reduced (#12, #17).

The refractory effect is lower burst performance, and so lower capture probability on the next attempt within
about an hour. It is not a period without foraging [J on #12, #15, #17].

**Appetite:**
- No study on any species measured food intake after exhaustive exercise alone.
- After catch-and-release, pike were slower to show interest in prey and to attack it (#20). Catch-and-release
  combines exhaustion with hooking, air exposure and handling stress, so it is an upper bound and not natural
  exertion.
- Pike physiology was back in 6 h (#21).
- Feeding after exercise speeds glycogen recovery in trout (fed fish within 6 h; fasted juveniles incomplete at
  24 h) [S: Wu & Milligan, SICB abstract]. Fish do eat during recovery.

**Reverse direction (already in the model):** fed fish have lower burst speeds ("Vilans avkastning" lit_activity_risk).
Digestion competes with aerobic scope, which is satiation and SDA, not recovery from exertion.

## 4. Order-of-magnitude time cost per capture [D]

**Break-even** is the recovery time that must EXCLUDE foraging after each capture to close the gap.
- For intake while foraging to fall from x times field to field, with recovery time R per capture, the formula
  is R = G x 24 h / n, where n is captures per day at the field ration.
- n = (Q/B / 365) x body mass x diet share / item mass.
- Body masses, diet shares and item masses are [J]: item sizes follow "Intag under födosök" E1, and Calanus CV-CVI
  is taken as about 1 mg wet.

| group (body mass) | ration g/d | prey (share, item) | captures/d at field ration | break-even R per capture |
|---|---|---|---|---|
| water column, saithe 2 kg | 2.83/365 x 2000 = 15.5 | fish (0.3-0.7, 10-30 g) | 0.16-1.1 | **6.4-45 h** |
| | | krill (0.3-0.7, 0.12 g) | 39-90 | 4.6-11 min |
| whiting 250 g | 4.2/365 x 250 = 2.9 | fish (0.2-0.5, 3-9 g) | 0.06-0.48 | **22-165 h** |
| | | krill/shrimp (0.5-0.8, 0.12 g) | 12-19 | 33-53 min |
| benthivores, cod 1 kg | 4.46/365 x 1000 = 12.2 | fish (0.15-0.3, 10-30 g) | 0.06-0.37 | **31-185 h** |
| planktivores, herring 150 g | 6.2/365 x 150 = 2.55 | copepods (0.7-1, 1 mg) | 1800-2500 | **23-33 s** |
| mackerel 400 g | 2.75/365 x 400 = 3.0 | copepods (0.7-1, 1 mg) | 2100-3000 | **23-32 s** |

Worked row (saithe, fish): G x 24 = 0.291 x 24 = 6.98 h. Dividing by 1.09 or 0.155 captures per day gives 6.4 or
45 h.

**Actual recovery per capture, piscivore on fish, prorated (an additive upper bound):**
- Burst load per capture is 1.4-20 s. Exhaustion takes 180-600 s of bursting, and full recovery from exhaustion
  4-24 h.
- Recovery per capture = burst / exhaustion x full = 1.4/600 x 4 h = 0.6 min, up to 20/180 x 24 h = 160 min.
  Central about 2-30 min.

**EPOC route:**
- 1.4-10 bursts x 0.53 mg O2/kg = 0.74-5.3 mg O2/kg per capture, which is 0.6-11 min of SMR at 30-70 mg O2/kg/h.
- With about one SMR of spare scope while cruising, it is repaid in about 1-11 min.
- Caveat: Svendsen's "burst" is a burst-and-coast excursion of at least 4 cm by an 80 g sea bream in a swim
  tunnel, not a predatory strike of 1-4 s by a 0.25-2 kg gadoid. Mapping one strike to one burst is [J].

**Bound that needs neither proration nor the EPOC mapping:** assume every fish capture costs a full exhaustive
bout, with 4-24 h of recovery that excludes foraging. Compare that with the break-even column:
- benthivores (cod): break-even at least 31 h, more than 24 h, so still short;
- whiting: at least 22 h, reached only at the extreme corner (24 h recovery and the highest fish capture rate);
- water column (saithe): 6.4-45 h, which OVERLAPS 4-24 h.

So the verdicts differ in strength:
- For cod and whiting, the capture counts alone settle it.
- For saithe, the verdict rests on two [J] steps:
  - a natural capture is a small fraction of an exhaustive bout. The tank strikes of 1-4 s are by 0-group cod and
    whiting on shrimp; saithe's fast group approaches on herring schools (section 2) may involve longer chases,
    unmeasured;
  - recovery runs during search (#14, #17).

**Comparison:**
- **Fish prey, by group:**
  - Saithe on fish: prorated, at most 2.7 h per capture (the extreme corner, and lactate clearance is not linear in
    load) against the break-even of at least 6.4 h. The full-exhaustion bound above overlaps it, though.
  - Whiting and cod: break-evens of at least 22 h and 31 h, far above any recovery estimate, because so few of
    their captures are fish.
  - Central estimates fall short by 1-3 orders of magnitude.
- **Krill:** a strike on krill is a single dart (#24 scale). A 5-50 min recovery per krill would mean each krill
  capture costs about 1-10 % of a full exhaustion. No evidence supports that [J].
- **Planktivores and mackerel:** 23-33 s of foraging-excluding recovery would be needed per copepod.
  - Size alone does NOT dismiss this. One Svendsen burst is 0.45-1.1 min of SMR-equivalent (section 1), the same
    order as the break-even. High item rates make the per-item break-even small, not hard to reach.
  - The deciding datum is the sustained particulate bite rate of herring or sprat. If fish sustain several bites
    per minute for hours, per-item recovery is refuted directly. It was searched for (Gibson & Ezzi 1985, Batty et
    al. 1986 and 1990: abstracts give modes, not rates) and not found.
  - The verdict therefore rests on [J]: a particulate bite is a short aerobic dart, not a burst-and-coast
    excursion (#23, [S] proxy); filter feeding has no per-item strike; and mackerel cannot rest.
  - Not supported, graded [J].
- **The discriminator: does recovery exclude search at all?**
  - The evidence points to concurrence: recovery is aerobic and faster while swimming slowly (#14), wild obligate
    swimmers resume normal behaviour during it (#17), and aerobic speed is unimpaired (#12).
  - By the logic of "Intag under födosök" E1 (a background process), the additive numbers above are an upper bound.
    The concurrent cost is about 0 for search time, plus a temporary drop in capture probability of under about
    20 % for about 1 h after a hard burst (#12, #15).
  - The pike catch-and-release delay (#20) points the other way. It is an unnatural stressor.

**Prey side (escapes):**
- Break-even number of fright events per day, each excluding foraging for 30-40 min (#19): G x 24 h / (0.5-0.67 h)
  = planktivores 25-33, benthivores 17-23, whiting 16-21, water column 10-14, mackerel 28-38 per day.
- Bound from predation: the booked fish M2 on the planktivores is about 0.35 /yr (0.1023 + 0.174 + 0.0186 + 0.0545
  from AGENTS.md; mammals add a little). With capture p about 0.5, each individual meets about 0.35/0.5 = 0.7 attacks
  per year [D]. Even 100 near-misses per attack is under 0.2 per day, far below break-even.
- **Unbounded part:** school-level alarms. Every member of a school reacts to an attack on any member, so alarms per
  individual scale with school size (about 10^4 fish x 0.7/yr / 365 = about 20 per day [D, school size J]). Whether
  herring stop feeding for tens of minutes after each school-level evasion is not measured.
  - The bass value is a single fish in a tank at 24 C, with a cardiac response, not feeding.
  - This is the one branch where an exertion or fright cost could reach the gap for planktivores. It would be a
    predator-presence (fear) effect, not burst recovery [J].

## 5. Judgement

**Piscivores (water column, whiting, benthivores):**
- Natural strikes use seconds of anaerobic work per capture, about 0.2-11 % of an exhaustive bout. Prorated recovery
  is minutes, at most about 2.7 h at the extreme corner.
- Fish captures are rare at field ration (0.06-1.1 per day), so even 1-2.7 h per capture would remove
  only about 0.3-12 % of the day [D: 1 h x 0.06/d = 0.25 %; 2.7 h x 1.1/d = 12 %].
- Recovery also runs during slow search.
- **Verdicts by group:**
  - **Cod and whiting:** not comparable to the 44-47 % gap. This is robust on capture counts alone; even a full
    exhaustive bout per fish capture falls short (cod) or touches only at the extreme corner (whiting).
  - **Saithe (29 %):** not comparable on the central estimate. But a full exhaustion per capture would overlap the
    gap, so the verdict rests on two [J] steps: natural captures are far from exhaustive, and recovery is
    concurrent with search.

**Planktivores and mackerel:** not supported, graded [J].
- The per-copepod break-even (23-33 s) is small, so size alone does not dismiss it.
- The verdict rests on: particulate bites are aerobic darts ([S] proxy), filter feeding has no per-item strike, and
  mackerel cannot rest.
- The settling datum, a sustained herring particulate bite rate, was not found.

**What remains open:**
- a fear or alarm effect on schooling prey (planktivores), which is unmeasured;
- a modest within-hour drop in capture success after a hard burst. This would act on p, not on time, and is at most
  about x0.8 for about 1 h after rare events.

## Gaps (searched, not found)

- Saithe, whiting, hake, adult herring, mackerel: no exhaustive-exercise recovery time course (lactate, PCr,
  glycogen, EPOC). Searched "saithe exhaustive exercise recovery", "herring exhaustive exercise lactate" and
  "Atlantic mackerel burst lactate recovery"; only larvae (herring) and capture-stress or flesh-quality work
  (mackerel crowding, saithe longlining: Roth & Rotabakk 2012, not read).
- Cod EPOC duration after an exhaustive chase at 5-15 C: Reidy et al. 1995 measured only 2 h. Soofiani & Priede
  1985 and Bushnell et al. 1994 were not obtained.
- Full texts not obtained (bot walls or closed): Wood 1991 J Exp Biol 160:285; Milligan 1996; Kieffer 2000; Reidy et
  al. 1995 and 2000; Zhang et al. 2018 (HAL blocked); Beamish 1968; the Svalheim 2017 and Karlsson-Drangsholt 2018
  full texts (munin.uit.no unreachable); van der Lingen 1995 (HTTP 429); the Wright 2014 Swansea thesis (cod strike
  types, 403).
- Field burst or strike telemetry with post-burst inactivity for any model species: none. The only wild-cod
  accelerometer work is activity level, not events ("Vilans avkastning").
- Wild attack rates per hour and attacks per capture for gadoids in open water: none (the CODFUN gap, as before).
- Food intake measured after exhaustive exercise (not catch-and-release): none for any species.
- Herring particulate bite rates and per-bite cost: not found.
- A school-level alarm frequency and post-alarm feeding pause for herring or sprat: not found.
