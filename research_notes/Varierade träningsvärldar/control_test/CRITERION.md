# Does training in varied climates make the policies better off today's climate?

Written 2026-12-19, while fix133 (the control) was in its first updates and
before any result of this test. Replaces `../design.md` 7.4-7.5, whose rule
("higher reward with one sign in all seeds") decides nothing: two frozen policy
sets differ the same way in every world seed, because world noise is under 1 %.

## Runs compared

| Role | Run | Updates | Climate varied | Temperature input |
|---|---|---|---|---|
| Varied (V) | fix132, frozen copy | 550 | yes | yes |
| Control (C) | fix133 | 550 | no | yes |
| Yardstick | fix131 | 1260 | no | no |
| Yardstick | fix130 | 1133 | no | no |

V and C share every training flag except the two shares. The yardsticks show
how far two trainings WITHOUT variation differ in their response to a shifted
climate. They also differ in length and in the input, which makes the yardstick
wider, so the test stricter.

## Worlds

- The full 60x60 box, unfished (every inference impact map x 0) and with the
  currents on, as in training.
- Four start days a quarter apart (306, 32, 123, 214; world seeds 12-15). The
  warm-up is 60 days with the set's own policies under the same condition, then
  the manifest's groups are re-anchored and 1460 ticks (one year) are scored.
- Conditions: today; temperature -3, +3, +5 C; outside density x0.5 and x2 of
  the planktivores and of the mackerel, one at a time. The outside scale follows
  the trainer: start x k on the adults, juveniles kept.
- Two families: temperature (3 conditions), outside density (4).

## Measure

R = the training's own objective: the year mean of ln(E_t / E_0) per decision
maker, migration taken out (`RolloutRunner.results`), averaged over the four
start days.

- D(c) = R_V(c) - R_C(c): V against C at condition c.
- G(c) = D(c) - D(today): what V gains off today's climate beyond what it has
  today. This removes a constant difference between the two trainings.
- Floor F(c) = the largest of: 0.02 (about 2 % of energy; a judged limit for
  what is worth naming), |D(today)|, and the largest |G(c)| between any two of
  the three runs without variation.

## Rule

- **Gain** (group, condition): G > F, D >= 0.02, and G > 0 on at least 3 of the
  4 start days. **Loss**: the mirror image.
- A group **gains in a family** with a gain in at least 2 of its conditions and
  no loss there. It **loses in a family** with any loss there.
- Verdict per family:
  - **SUPPORTED**: at least 2 groups gain and no group loses.
  - **MIXED**: at least one group gains and at least one loses.
  - **AGAINST**: at least 2 groups lose and none gains.
  - **NOT SHOWN**: everything else. One group gaining alone is reported, not
    claimed.
- **Cost today**: a group whose year-mean biomass in V differs from C by more
  than 0.10 in ln at today's climate is named.

By chance (simulation with exchangeable runs and independent groups): one group
gains in a family in 2-15 % of the cases, SUPPORTED comes out in 5 % or less.
The groups are coupled through the food web, so the true figures are higher.

## Read beside it, deciding nothing

- E_0 and the year-mean energy: each set warms up with its own policies, so
  the scored start differs between sets.
- Totals and starvation per group. With co-evolution a group's reward can also
  rise because its predators or competitors got worse. For a group that gains,
  a swap run (V's policy for that group inside C) is required before the gain
  is ascribed to that group's own policy.
- A 3-year run from day 306 at every condition: totals and starvation.

## Limits stated in advance

- One training per arm. The outcome is an indication, not proof; a repeat needs
  a new training seed for both arms.
- The seals differ strongly between trainings (404.5), so their floor will be
  high and little can be shown for them.
- A shift moves the Q10 rates only (`../design.md` 6). Nothing here is a test
  against field data.

## Known before writing

Resume 404: at +-4 C, fished, the fish totals of fix132 (550) and fix131 moved
alike; zooplankton stood 7-8 % higher in fix132 at +4 C; the seals 1.4x higher
at 0 C. No training reward has been compared between these runs off today's
climate, and nothing from fix133 has been seen.
