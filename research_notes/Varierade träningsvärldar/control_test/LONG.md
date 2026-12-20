# Does fix132 profit from reading the temperature after longer training?

Written 2026-12-20T13:26:22+01:00, before either run. Known: at update 550 it did not
(after_tables.txt). Policies: fix132 at update 1653, frozen in data/fix132_u1653.

Two runs, worlds and measure of CRITERION.md, conditions today / T-3 / T+3 / T+5:
"reading" (climate_reward.py) and "blind" (blind_shift.py: rates shifted, the
input shows today's sea; identical at today by construction).

B = reward reading - reward blind, per decision maker and shifted condition,
mean of the four start days.

- Benefit in a condition: B >= 0.02 and B > 0 on at least 3 of 4 start days.
  Harm: the mirror image.
- A group benefits with a benefit in at least 2 of the 3 conditions and no harm;
  it is harmed with any harm.
- READING PAYS: at least 2 groups benefit and none is harmed.
  READING COSTS: at least 2 groups are harmed and none benefits.
  MIXED: at least one of each. NO BENEFIT SHOWN: everything else.

Consequence agreed beforehand: PAYS = keep the input and use the latest fix132
for warming; anything else = propose the input off before the next training from
scratch (the user decides). Beside it, deciding nothing: the change from today
against fix131 and fix130, and against fix132 at 550.

One training only; the zooplankton's and mammals' results move the others (the
mammals have no temperature input, so theirs is indirect).
