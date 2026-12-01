# Field time and activity budgets of the model's fish (2026-12-01)

Literature subagent for "Vila och återhämtning". Research only: nothing in the library, code, tests,
AGENTS.md or the resume was changed. Downloads are in `papers/time_budgets/` (untrusted, not for
commit; PDFs converted to text with pdftotext, nothing executed).

Grades: [F] read in the full text (PDF in papers/time_budgets/); [A] abstract, record or search
summary only; [S] secondary (an earlier note or a citing paper); [D] derived here, arithmetic shown;
[J] judgement. Wild / captive is stated for every number.

## Question

The model's fish can eat 1.4-4.8x their field ration; wild fish eat ~0.22-0.53 of Cmax. Does
MEASURED field inactivity / rest take a share of the day large enough (roughly 30-80 % beyond the
dark hours for visual feeders) to explain the gap, and is that rest a need (fixed, comes back
after deprivation) or compressible (shrinks when food is short, grows when fed)?

Not redone: the sleep review ("Mättnad året runt"/sleep.md section 5: no sleep-like state found in
these species beyond nocturnal inactivity in darkness), diel feeding timing (diel_feeding.md),
the intake-while-foraging decomposition ("Intag under födosök").

## The main caveat: what "inactive" means in each method

| Method | What it sees | What "inactive" can hide |
|---|---|---|
| Data storage tag, depth only (cod: Righton 2000, Hobson 2007; plaice: Hunter 2004; anglerfish: Ofstad 2022) | vertical movement of the fish (and the tide when it lies still) | all horizontal swimming and feeding on or just above the bed. For a bed feeder "inactive" = "on the bed", which is where it forages. An upper bound on rest, not a measurement of it |
| Acoustic position + body acceleration (cod: van der Knaap 2021) | step length per 30 min and VeDBA | sit-and-wait or slow searching close to one spot; a low-VeDBA small-step state is the best available proxy of rest |
| Acceleration bursts (spurdog: Klöcker 2024) | fast starts per hour (feeding or escape proxy) | everything that is not a burst |
| Sonar / echosounder tracking (herring, Norway pout, whiting, sprat) | swimming speed of schools or single targets, minutes to an hour | no state classification at all |

No study found classifies a wild individual of these species into rest / search / handling with a
validated feeding signal. "Share of time actually foraging" is therefore never measured; the
closest is the cod "locally active" state, which the authors say "very likely" includes feeding.

## Key numbers

| Quantity | Value | Species, setting | Wild / captive | Grade | Source |
|---|---|---|---|---|---|
| Inactive / locally active / transit (whole period, survey included) | 0.47 / 0.41 / 0.12 | cod 32-56 cm, Belwind wind farm, S North Sea, 20-30 m, Jun-Aug 2018, ~18.5 C, 24 fish | wild | F | van der Knaap et al. 2021, 10.1016/j.cub.2021.01.050 |
| Same, seismic exposure OFF, at 12:00 | ~0.42 (CI ~0.36-0.50) / ~0.37 (0.31-0.42) / ~0.20 (0.16-0.29) | same | wild | F (read off Fig. 4A, +- 0.02) | same |
| Diel pattern, exposure off (covariates at survey-period means, 18.7 C) | inactive ~0.30 at 00 UTC, max ~0.43 at 09-10 UTC, min ~0.27 at 21-22 UTC; locally active min ~0.30 at ~07, max ~0.48 at ~20 UTC; transit ~0.33 at night, ~0.20 at 13-15 UTC; text: "locally active ... most of the time during dusk and dawn", inactive more likely 06-18 h | same | wild | F (Fig. 4C read-off, +- 0.03; text) | same |
| 24 h means, exposure off | inactive ~0.35, locally active ~0.39, transit ~0.26 | same | wild | D: mean of the Fig. 4C sinusoids (min + max)/2: (0.27 + 0.43)/2, (0.30 + 0.48)/2, (0.20 + 0.33)/2; sum 1.00 | same |
| As h/d | inactive ~8.4 h/d; not "locally active" ~14.6 h/d | same | wild | D: 0.35 x 24, 0.61 x 24 |  |
| Activity vs temperature | VeDBA fell with temperature (p < 0.001) | same | wild | F | same |
| Proportion of time active (vertical movement > 7 cm/min or frequent direction changes) | 0.51 (Apr-May, migration), 0.13 (Jun-Aug, on feeding grounds), 0.23 (late Aug-mid Oct, active only at night), 0.44 (Oct) | cod 50-78 cm (mean 64), released off Lowestoft, 22 DSTs, 1595 fish-days | wild | F (ICES CM 2000/Q:09, "not to be cited without permission") | Righton, Turner & Metcalfe 2000 |
| Implied "not vertically active" | 0.49 / 0.87 / 0.77 / 0.56 | same | wild | D: 1 - active | same |
| Day/night (Fig. 5, hourly) | I: ~0.67 at all hours; II (Jun-Aug): ~0.22-0.27 in darkness, ~0.13-0.16 by day; III: ~0.40-0.50 in darkness, ~0.10-0.15 by day; IV (Oct): ~0.65-0.70 by day, ~0.50-0.58 in darkness. Fig. 5 levels for I and IV sit above the text means (0.51, 0.44); not reconciled | same | wild | F (figure read-off) | same |
| July-September | "predominantly inactive", on the seabed most or all of the time | cod, same programme | wild | A | Turner, Righton & Metcalfe 2002, Hydrobiologia 483:201 |
| Day types | seabed (SB) 70 % of days, seabed with ascents 20.5 %; Jutland Bank 63.9 % SB + 35.9 % SW, 0.2 % midwater; S North Sea May-Sep > 95 % of time very close to the bed | cod, 92 DSTs, 11 007 fish-days | wild | F | Hobson et al. 2007, 10.3354/meps347101 |
| Midwater vs near the bed | 43 % / 57 % of time | 14 southern North Sea (migratory) cod, 40-468 d | wild | A | Hobson et al. 2009, 10.3354/ab00144 |
| Swimming speed vs ration | max ~0.6 BL/s at ~half of maximum intake; ~0.2 BL/s at unlimited food AND at no food; swimming cost 24 % of food energy at maintenance ration, 2 % at maximum | young cod, tanks | captive | A | Björnsson 1993, 10.1139/f93-277 |
| Diel activity | slightly lower swimming speed during a 5 h night period; more active by day; baits found by 70 vs 45 % of fish in the active vs inactive period | cod, N Norway fjord, stationary positioning | wild | A | Løkkeborg 1998, 10.1006/anbe.1998.0772; Løkkeborg & Fernö 1999, 10.1023/A:1007504712163 |
| Diel activity | Jun-early Sep: > 3 km/d, active at night, daily migration between deep cold water (~30 m) where INACTIVE and shallow warm water (< 15 m) where they FED; mid Sep-Dec: active by day in small home ranges over sand, resting at night at fixed rocky sites; once the column was isothermal they stayed in the shallow feeding areas day and night | cod 28-33 cm (age 3), Conception Bay, Newfoundland | wild | A | Clark & Green 1990, 10.1139/z90-214 |
| Activity proxy vs temperature | activity (short-term depth change) and distance moved lower in cold winter water for smaller cod; nightly rise to shallow feeding habitat, stronger in small cod; no time budget | cod 30-80 cm, coastal Skagerrak (Tvedestrand), 4 years | wild | F (Europe PMC XML) | Freitas et al. 2015, 10.1002/ece3.1496 |
| Midwater swimming | 1/4-1/3 of the time (6-8 h/d [D]) in Dec-Jan (migration), "virtually zero" by May; "rarely left the seabed" in summer | plaice, 31 mature females, S North Sea, up to 220 d | wild | F | Hunter et al. 2004, 10.3354/meps279261 |
| Vertical activity | ~5 % of hourly records with > 5 m vertical movement; higher in winter and at night | anglerfish (member of the water-column group), Faroes, DSTs | wild | F | Ofstad et al. 2022, 10.3389/fmars.2022.823066 |
| Fast starts (burst proxy) | median 8 /h year round; 1 /h in Aug-Sep; more by day; "no evidence of resting at depth ... active lifestyle across both day and night" | spurdog, 19 pregnant females, Norwegian fjords, up to 365 d | wild | F | Klöcker et al. 2024, 10.1186/s40462-024-00498-2 |
| School speed | 0.82 m/s (1995), 0.94 m/s (1996), ~3 BL/s; at night 1.00 vs day 0.78 m/s (1995) | Norwegian spring-spawning herring, Norwegian Sea, April, migrating / feeding | wild | F | Misund, Melle & Fernö 1997, Sarsia 82:107, 10.1080/00364827.1997.10413644 |
| Overwintering swimming | constant swimming 0.25-0.42 m/s (buoyancy control); that overwintering herring do not feed is general knowledge, not from this source | NSS herring, fjord, winter | wild | A; feeding J | Huse & Ona 1996, ICES JMS 53:863 |
| In-situ speed | ~14-16 cm/s by day, ~10-11 by night at depth; 16-24 cm/s in the upper 10-30 m | mostly Norway pout and whiting feeding on krill, 120 m site (location not read) | wild | A | Onsrud, Kaartvedt & Breien 2005, CJFAS 62:1822 |
| Individual swimming | "rise and sink" swimming all day at depth; feeding negligible at depth; some surface at night | sprat, overwintering, Bunnefjorden | wild | A | Solberg & Kaartvedt 2014, 10.1007/s00227-013-2334-1; Solberg et al. 2012, MEPS 464:245 |
| Time at farms | 8-10 h/d close to the sea cages when resident | saithe, Norwegian fjord, 3 months | wild | A | Uglem et al. 2009, MEPS 384:251 |
| Lab thermal choice | males left a cool refuge for warm water only to feed, then rested in cool water; ~4 % saving | small-spotted catshark (proxy, not a model species) | wild tracking + captive choice | A | Sims et al. 2006, J Anim Ecol 75:176 |

## Per species

**Cod (benthivores).** The only accelerometer budget (van der Knaap 2021, summer, ~18.7 C) gives
~0.35 of 24 h inactive with the noise off (~8.4 h/d), ~0.39 locally active (the state the authors
say "very likely" includes feeding) and ~0.26 transit [D on F]. The inactive phase was DAYTIME and
the active phase dusk, night and dawn, when the same cod are known from stomachs to feed (Reubens et
al. 2014, cited there [S]); activity fell as the water warmed. Depth-only DSTs give larger
"inactive" shares (0.49-0.87 by season, Righton 2000), which are upper bounds on rest: a cod
working the bed scores as inactive. The phase of the inactive period is plastic:
- inactive by day: wind-farm cod (summer); Righton's cod in Jun-Oct (active mainly in darkness,
  Fig. 5); Newfoundland juveniles in summer, resting in deep cold water by day and feeding in
  shallow warm water at night [A] - a "hunt warm, rest cool" pattern in cod itself;
- inactive at night: Løkkeborg's fjord cod (more active by day [A]); Righton's cod in October;
  Newfoundland juveniles in autumn, resting at fixed rocky sites at night [A].
So the inactivity is not tied to darkness; it is the complement of whatever period the cod uses for
feeding at that place and season [J]. Righton et al. read the June-August near-total inactivity on
the feeding grounds as a "rest period" or "sit and wait strategy ... to conserve energy if prey are
not abundant", with feeding "only rarely"; they did not measure feeding [F]. Coastal Skagerrak cod
rise at night to shallow feeding habitat and are less active in cold winter water (Freitas 2015 [F],
no budget).

**Haddock.** No tag-based activity budget found (searched; gap). Diel feeding timing only
(diel_feeding.md).

**Whiting, Norway pout.** No tag budget. In-situ target tracking in a krill layer: slower at night
(10-11 vs 14-16 cm/s), interpreted as a switch from visual to non-visual feeding, not as rest [A].
Earlier note ("Intag under födosök" E3): whiting and pout sat in the krill layer day and night with
half-full stomachs in January (Onsrud 2004 [F there]).

**Plaice / dab (flatfish).** DSTs see only midwater swimming: 6-8 h/d in winter migration, ~0 in
summer [F]. Plaice feed on the bed, so summer "inactivity" is the feeding season on the bed, not rest
[J]. Plaice do not feed during spawning or migration (Rijnsdorp 1989, Arnold & Metcalfe 1996, cited
by Hunter [S]); a post-spawning rest on the bed is mentioned as a possible "recovery period" [F,
authors' suggestion].

**Saithe.** No activity budget. Wild saithe spend 8-10 h/d at farm cages when resident [A], and eat
0.43-0.65 of farm saithe's intake away from farms (Dempster 2011 [S]) - the farm is a natural
experiment showing that wild saithe eat more when food is easy to get, so field intake is not capped
by a fixed rest need [J].

**Hake.** Only a pilot DST showing diel vertical migration (de Pontual et al. 2012, J Fish Biol
81:728 [A]); no activity share (gap).

**Anglerfish (water-column member).** "Inactive" 95 % of the time by depth, but the authors note
anglerfish rest motionless on the seabed while feeding (ambush) [F]: inactivity IS foraging here.

**Spurdog.** Acceleration bursts by day and night all year; the authors explicitly find no resting
phase; summer bursts drop to ~1 /h while the sharks sit in warm surface water, read as
thermoregulation of pregnant females [F]. A catshark proxy shows rest after feeding by choice
(hunt warm, rest cool) [A].

**Herring, sprat.** Schools swim continuously; migrating herring swam faster at night than by day
[F]; overwintering herring swim constantly [A] (and do not feed [J]); sprat swim all day at depth with
negligible feeding [A]. No rest phase is measured; the non-feeding time is the dark (visual feeding,
diel_feeding.md) and the winter (photoperiod-bound appetite, plateaus.md [S]), not rest.

**Mackerel.** Obligate ram ventilator, constant swimming (Bloch et al. 2013 via Norman 2024 [S], in
sleep.md). Feeding is by day (diel_feeding.md) and stops in autumn while food is present
(plateaus.md [S]). No rest phase exists to take time from foraging.

## Does rest follow feeding, and does it change with food? (items 2-3)

- **Captive, direct:** Björnsson 1993 [A] is the only test found that varies food and measures
  activity in a model species: swimming was highest at about half of maximum intake and lowest at
  BOTH unlimited and zero food. Inactivity therefore rises with satiation (fed fish stop searching)
  and with starvation (energy saving), and is lowest in between. Rest is not a fixed quota. BUT:
  wild cod eat ~0.53 of Cmax, i.e. near the ration at which these captive cod swam MOST, so this
  experiment does not show that field inactivity at field rations is satiation-driven either.
- **Wild, indirect:** activity is plastic with place, season, temperature and the timing of prey
  vulnerability (cod: day vs night by site; Righton's switch from 0.51 to 0.13 active on reaching
  the feeding grounds); none of the wild studies measured food alongside activity.
- **Post-meal rest:** no wild study of these species links inactivity bouts to meals (searched;
  gap). The proxy is the catshark's rest in cool water after feeding [A].
- **Fish with spare time and prey that do not feed:** yes, from earlier notes - whiting and pout
  in the krill layer with half-full stomachs in January [S]; herring condition following day length
  with food in excess [S]; mackerel stopping feeding in autumn while food is present [S]; Righton's
  summer cod almost motionless on the feeding grounds [F]. In each case the non-feeding time follows
  appetite or season, not a measured rest need.
- **No rebound / deprivation evidence** for any of these species (sleep.md section 5).

## Size: is the measured inactive share as large as the gap needs?

If intake were proportional to the foraging-time share T (no gut buffer, saturated pairs), the
non-foraging share that would close each group's gap is 1 - 1/excess [D]:

| Group | Potential / field ration | Non-foraging share needed | Measured, best available |
|---|---|---|---|
| benthivores | 1.89 | 1 - 1/1.89 = 0.47 | cod: inactive ~0.35, not locally active ~0.61 (accelerometer, summer, 18.7 C); depth-only DSTs 0.49-0.87 (upper bounds); plaice on the bed ~1 in summer (= feeding place) |
| whiting | 1.78 | 1 - 1/1.78 = 0.44 | none (gap); slower at night in a krill layer |
| water column | 1.41 | 1 - 1/1.41 = 0.29 | spurdog: no rest phase; anglerfish 0.95 "inactive" = ambush foraging; saithe, hake none |
| planktivores | 3.18 | 1 - 1/3.18 = 0.69 | herring, sprat: continuous swimming, no daytime rest measured |
| mackerel | 4.76 | 1 - 1/4.76 = 0.79 | obligate swimmer, no rest phase |

The budget_gate potential already includes the month's light on the visual pairs, so these shares
are "beyond the dark hours" for the visual pairs [J, from AGENTS.md section 298 description].

- **Cod / benthivores:** the measured inactive share is about the size needed (0.35 inactive,
  0.61 not locally active, against 0.47). On size alone it could explain the benthivore gap.
- **Pelagics:** the needed 0.7-0.8 has no measured daytime rest behind it at all.
- **Whiting, water column:** no usable measurement.

Two caveats on translating any measured share into lost intake:
1. **Gut buffer.** Field rest lowers the daily intake only if the rate while active cannot make up
   for it. A stomach holds 1-4 days of meals ("Födonivå och mättnad i fält" headline 2; "Intag
   under födosök" E4), so a fish active for a window can still eat 0.6-0.9 of Cmax per day. In the
   model the ceiling 1/h is a per-tick digestion rate with no gut, so a model time share cuts intake
   proportionally while a field rest share need not. The measured inactive share therefore cannot be
   copied into the model as a time cost one-to-one [J].
2. **Inactive is not "not foraging"** for bed feeders and ambush predators (method table above).

## Need: is the rest fixed (a recovery need) or compressible?

[J] Nothing measured in these species shows a need:
1. **Phase is plastic.** The inactive period is by day at some sites and seasons and by night at
   others (cod, five studies), always the complement of the feeding window. In the one
   accelerometer study the cod were inactive at midday and active at dusk, night and dawn, when
   their prey is most vulnerable (the dawn/dusk intake pattern of Rindorf & Gislason 2005 for
   whiting). That reads as "not worth searching now", a payoff matter (light, schooling F, prey
   availability), not as a recovery debt.
2. **No rebound or deprivation evidence** in any model species (sleep.md section 5); no sleep-like
   state beyond nocturnal inactivity.
3. **Plastic with food, captive only.** Björnsson's cod swam least when fed to satiation and when
   starved. That shows rest is not a fixed quota. It does NOT show that field inactivity is
   satiation-driven: at the field ration (~0.5 Cmax) those cod swam most. So satiation-driven rest
   at field ration is not shown either, and the double-counting argument (a rest term on top of
   Holling h and the reserve room) holds only for rest that follows satiation, which is unmeasured
   in the wild.
4. **Non-feeding with spare time and prey present** exists (krill-layer gadoids in January with
   half-full stomachs; herring winter appetite; mackerel autumn stop; Righton's summer cod) and in
   each case tracks season or appetite, not a measured rest need.

**Verdict.** Size: for cod the measured field inactivity (~0.35-0.6 of 24 h) is as large as the
benthivore gap needs; for herring, sprat and mackerel (the largest gaps) no daytime rest is measured
and none is plausible for obligate or schooling swimmers; whiting and the water column have no data.
Need: the inactivity is not shown to be a need; it is phase-plastic, follows the prey's vulnerable
period and season, shows no rebound, and in the one food experiment it changes with ration. It is
compressible as far as the evidence goes, and it re-describes the "acquiring food" limit of the
earlier notes (a feeding window) rather than adding a separate recovery cost. With a gut buffer,
even an incompressible rest share would not cut daily intake proportionally.

## Gaps (searched, not found)

- Any wild accelerometer or tail-beat activity budget for haddock, whiting, saithe, hake, Norway
  pout, sprat, herring or mackerel.
- The van der Knaap Table S2/S3 (supplement) with the exposure-off state probabilities as numbers
  (read off the figure here).
- Full texts of Björnsson 1993, Løkkeborg 1998, Løkkeborg & Fernö 1999, Clark & Green 1990,
  Turner et al. 2002, Onsrud et al. 2005, Uglem et al. 2009, Huse & Ona 1996, de Pontual et al.
  2012, Sims et al. 2006 (paywalled or blocked; read as abstracts or summaries).
- Any wild study measuring activity and food (stomachs, prey density) on the same fish.
- Post-meal inactivity in wild gadoids, flatfish or clupeids.
- A wild share of time spent foraging (search + handling) for any model species.
- Rest deprivation / rebound in any model species.
- The CODFUN acoustic attack-rate data (already a gap in "Intag under födosök").

## Files in papers/time_budgets/

van der Knaap 2021 (10.1016_j.cub.2021.01.050), Righton et al. 2000 ICES CM (vliz276036), Turner et
al. poster (cefas620), Hobson 2007 and 2009, Hunter 2004 (10.3354_meps279261), Ofstad 2022,
Klöcker 2024 (10.1186_s40462-024-00498-2), Misund et al. 1997 (vliz31848), Freitas et al. 2015
(freitas2015_epmc.xml / .txt, Europe PMC full-text XML), Monk 2023 (Tvedestrand
cod; no activity budget), Skjaeraasen et al. 2022 (aei014p229: cod at salmon farms, not used),
Unpaywall records (*.json).
