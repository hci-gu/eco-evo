# Control test of the varied training climates (resume 405)

**Verdict (criterion locked before any result): NOT SHOWN**, for temperature and
for outside density. Only whiting gains at a shifted temperature (two groups
were required); the seals lose when the planktivores outside are halved.
The variation costs nothing at today's climate.

**What the follow-up shows (decided after the verdict, exploratory)**

1. The control (fix133) is the odd run in warm water. fix132 answers a shift as
   fix131 and fix130 do, which have neither the temperature input nor variation.
2. At +3 C most of the control's fall disappears when its temperature input is
   held at today's sea; at +5 C only part of it. Input without variation harms.
3. fix132 does as well or better with the input held at today's sea than when it
   reads the shift; only the water column gains from reading. No benefit of the
   input is shown at update 550.

**fix132 at update 1653, reading against blind (rule locked before the runs, `LONG.md`)**

READING COSTS, narrowly: planktivores and porpoises lose a little at +5 C, no
group benefits. The large cost at update 550 is mostly gone, but no general
benefit has come. Proposal: the input off before the next training from scratch
(the user decides). `long.txt`, `scripts/long_tables.py`.

One training per arm, unfished, shift = Q10 rates only.

Files: `CRITERION.md`, `verdict.txt` (result), `AFTER.md`, `after_tables.txt`
(follow-up), `HASHES.txt`, `scripts/run_all.sh` (main test, ~50 min),
`scripts/blind_shift.py`. `data/` is not in git.
