# Acceptance test of library variants (written 2026-12-03 BEFORE any variant was run)

Runs: research_notes/"Mötestakt ur magar"/scripts/kgrowth.py on results/fix120_frozen (fix120 u100, trained on the
348 library), 60x60, seed 123, --currents on, 5 years, the variant library via --library; fished = the inference
maps (today's fishing), unfished = --impact-scale bottom_trawling=0 --impact-scale pelagic_trawling=0.
Baseline = the 348 library (tables/fix120).

Groups judged: the free fish groups benthivorous_fish, whiting, planktivorous_fish (water column and mackerel have
their biomass set outside the box; mammals reported, not judged here).

C1 (fished holds): each judged group's year-5 end/b0 in [0.80, 1.25] AND |year-5 net rate| < 0.05 /yr.
C2 (unfished rises): for each judged group with fishing mortality, year-5 end/b0 unfished > fished, AND the
unfished year-5 net rate >= 0 (not declining).

Limits: frozen policies trained in the 348 world (fix117: retraining moved realisation 0.65 -> 0.96). A variant
that passes is a screen result, never by itself grounds for a library change. Copy H's margin (1/0.75) is read off
the baseline run (realised ration / field ration ~0.75): a diagnostic of cause, never a library value.
