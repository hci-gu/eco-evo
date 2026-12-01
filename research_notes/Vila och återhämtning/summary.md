# Rest and recovery as a limit on fish intake: synthesis (2026-12-01)

Question (user): fish (and mammals) rest and recover in the field; can rest / recovery - not only sleep - take
enough time from foraging to explain why the model's fish are satiated all year (potential intake 1.4-4.8x
the field ration)? Research only; nothing in the library, code, tests or AGENTS.md was changed. Parts, each
written by a research subagent and saved here: `time_budgets.md` (field activity budgets), `digestion_recovery.md`
(postprandial recovery and what lab Cmax contains), `exercise_recovery.md` (recovery after bursts). Grades as in
the parts: [F] full text, [A] abstract, [S] secondary, [D] derived, [J] judgement.

## What would have to be found

If intake scaled with foraging time, the incompressible non-foraging share that closes each gap is
1 - need/potential: water column 0.29, whiting 0.44, benthivores 0.47, planktivores 0.69, mackerel 0.79 (annual;
poorest month 0.09 / 0.35 / 0.45 / 0.52 / 0.67). Resume 329 tested time cuts directly: measured mammal rest (up
to the captive porpoise 0.46) changed nothing; a 0.50 night cut on the benthivores' bed pairs gave a flat lower
fill and decline.

## Findings

1. **Field rest exists, but follows the food (time_budgets.md).** The only accelerometer budget for a model
   species is wild cod (van der Knaap et al. 2021, wind farm, summer): inactive ~0.35, locally active ~0.39,
   transit ~0.26 of 24 h [F read-off, D]. Depth-only tags give 0.49-0.87 "inactive", an upper bound that counts
   bed feeding as rest (Righton 2000 [F]). Rest falls opposite each population's feeding window (day in one, night
   in another); no rebound after deprivation and no sleep-like state in any model species. Captive cod swam least
   both at satiation and when starved, most at ~half ration (Bjornsson 1993 [A]). Herring, sprat, mackerel and
   spurdog show no rest phase. No budget for haddock, whiting, saithe, hake, Norway pout or mackerel. Verdict:
   cod's inactive share is near the benthivore gap in SIZE, but nothing shows it is a fixed need rather than the
   shape of the feeding window; and the stomach buffers 1-4 days of meals, so rest need not cut daily intake.
2. **Digestion is already inside lab Cmax (digestion_recovery.md).** The Bjornsson 2001 protocol behind every
   gadoid ceiling is satiation feeding 3-6 days a week for 103-261 days: a long-run 24-h mean with every pause
   in it [F]. Appetite returns with gastric emptying, not with the end of SDA (whiting refeed at ~40 % fill,
   every ~21 h [S]); cod SDA lasts 65-250 h and overlaps into a plateau. A "rest after feeding" factor would
   count digestion twice. Field ceiling / lab Cmax ~1.0 for every group at normal oxygen; benthivores 0.55-0.95
   only if wild fish keep 30-40 % of aerobic scope free (unmeasured); wild whiting maxima 3.1-6.2 % BW/d reach the
   ceiling; saithe at fish farms eat 1.5-2.3x wild saithe. Exceptions: hypoxia, warm water, small juveniles.
3. **Burst recovery is minutes, and runs during swimming (exercise_recovery.md).** After exhaustion (lab,
   proxies, 5-11 C): PCr 0.5-1 h, lactate / glycogen 4-12 h (cod ~8 h [S]); recovery is aerobic and faster while
   swimming slowly; one natural burst costs ~0.5-1 min of SMR [D]. Break-even recovery per capture: saithe 6-45 h,
   whiting >= 22 h, cod >= 31 h, herring / mackerel 23-33 s per copepod; natural captures cost minutes. Not a
   gap-sized term for whiting or benthivores; for saithe and the plankton feeders the "no" rests on judgement
   (no sustained herring bite rate found). Open: school-level alarms on the prey side (fear, not recovery).

## Synthesis [J]

- Rest and recovery in these fish are either already in the model (digestion in h = E/Cmax; darkness in the
  visual pairs' dark_ratio) or compressible (cod's inactivity tracks the feeding window). No measured,
  incompressible recovery share of the size needed (0.3-0.8 of the time) exists for any group.
- The parts converge with "Intag under födosök" and "Födonivå och mättnad i fält": the field gap is ACQUIRING
  food (finding catchable prey: patches, schools, twilight windows), not processing it. So B1's factor belongs on
  the encounter side (a / search), not on the ceiling, and it is still unmeasured.
- A learned fatigue / sleep-debt state could still improve time budgets and diel patterns (resume 329.4), but
  it does not lower the fill.

## What would settle it

- Wild accelerometer + feeding data on the same gadoids (activity and stomach / prey on one fish).
- Share of aerobic scope wild gadoids sustain while feeding (tags with heart rate or tail beat).
- A sustained herring bite rate in the field.
