# Cascade test: criterion (written before the run, 2026-12-21)

Question (user): is the fished seal decline a real cascade (fishing -> less
seal food), as the field's ~-3.3 %/yr since 2016-17 (Carroll et al. 2025,
food limitation) might suggest?

Test: frozen fix132 u1653, inference world (day 306, 60 d warm-up, today's
climate), 10 years. Worlds in one batch: today's fishing with the
planktivores' outside density scaled x1.0 / 1.4 / 1.8 / 2.2 (section 403's
per-world outside scale on the migration target; start unchanged), and
unfished at x1.0 as reference. Library and manifest untouched.

The "field level" of the planktivores is their design density (348:
annual mean 3.62 t/km2, 13 030 t in the box). The reference world is the
fished world whose realised planktivore mean over years 6-10 is closest
to that (interpolated between scales when none is within 5 %).

Measure: the fished seals' trend = (B_10 / B_1)^(1/9) - 1 on the 1 January
totals of years 1 and 10, and the worst single year.

Verdict, at the design planktivore level:
- CASCADE AS IN THE FIELD: trend -1 to -6 %/yr and no year below -10 %.
- NO DECLINE: trend > -1 %/yr (the static projection, 407.1: 1.05 of need,
  predicts this).
- STILL A CRASH: trend < -6 %/yr or a year below -10 %.

## Follow-up batch: two seeds, 20 years (written before the run, 2026-12-21)

The first batch gave STILL A CRASH on the worst-year clause, but one seed's
noise is 5-7 % in single years and every lifted world was still falling in
year 11. Worlds, for each of seeds 12 and 13: fished x1.0, fished x1.5,
unfished x1.5 (x1.5 ~ the design level: x1.4 gave 0.95, x1.8 1.17 of
design). 20 years, same world and policies otherwise (`cascade.py --set long`).

Questions and readings (each must hold in BOTH seeds to count):
1. Fishing effect at design planktivores: seals in year 20 (mean of the year),
   fished x1.5 / unfished x1.5. Below 0.8 = fishing holds the seals down.
2. Where it ends: the fished x1.5 seals' trend over years 16-20 (yearly
   means, log-linear fit). Levelled if within +-1 %/yr; still falling if
   below -1 %/yr.
3. Field size: the fished x1.5 seals' mean decline from their peak (yearly
   means) to year 20. Compatible with the field's -3.3 %/yr if between -1 and
   -6 %/yr.
The planktivores must reach 0.9-1.1 of design (years 6-20) in the x1.5
worlds, else the reading is at another level and is reported as such.
