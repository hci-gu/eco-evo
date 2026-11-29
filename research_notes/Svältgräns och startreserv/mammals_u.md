# Mammals to the reserve room; field u and starvation rate (section 323, 2026-11-29)

User: "Lägg in reservrummet. Aldrig K utan att jag sagt det. Hämta u från fältet." The u point was
chosen as "lipid used up" under the condition u <= the seasonal low; the starvation rate as "the
value that agrees with the field"; the start reserve flat 0.7.

## 1. Why the gate went

- No lipostat in the mammal data (mammals_copepods.md sections 1-2, 247.1). No study gives a reserve
  level at which porpoise or seal intake falls. Seals eat least in the moult, when they are thinnest.
- Under the gate the derived g pays r_max + M1 at s* (porpoises 0.776, seals 0.794). Frozen fix114
  porpoises held fill 0.82 for ten years, which gave a gross of 0.233 /yr against the 0.20 that g pays.
  That excess was the porpoises' growth above r_max (3.2x / 3.8x in 10 yr, fished / unfished).
- Section 240's rule was tested on a library copy with `appetite: reserve_room` (u 0.5, old
  starve_rates). Over ten years fill was 0.97 for porpoises and 0.98 for seals, flat over the year.

## 2. u

| | ME | lipid part (pre-46) | u = protein phase / ME | healthy seasonal low [J] |
|---|---|---|---|---|
| porpoises | 2800 | 2550 | 0.089 | ~0.25 (summer) |
| seals | 5200 | 4675 | 0.101 | ~0.19 (September) |

Starvation starts once the mobilisable lipid is gone. Starved porpoises have 9-11 mm blubber left
(structural) and muscle atrophy. The protein share is section 46's calibration, not a measurement;
the field only brackets u (~0.1-0.3 / ~0.1-0.2, summary.md). The point barely moves growth: at fill
0.97 the gross is P (s - u)/(1 - u), 0.94 P at u 0.5 and 0.97 P at u 0.1. What it moves is the
starvation onset and the growth floor.

## 3. starve_rate

Field time to death = Chossat's ~50 % body-mass loss at a measured fasting rate. Those rates were
measured at normal activity, so the model fast is run at the active cost (feeding_cost x RM) from
fill 0.7, and T95 (all animals dead) is set on the field time (model/mammal_fasting.py, stdout).

| | field rate | time to death | starve_rate (bracket) | T50 / T95 | before 323 (active) |
|---|---|---|---|---|---|
| porpoises | 3.3 %/d (24-h fasts, SEAMARCO) | ~15 d (10-20) | 0.81 (0.55-1.56) | 7.5 / 15 d | 3.75 / 6.25 d |
| seals | ~1.5 %/d (Steller sea lions; grey seal mothers ~2) | ~33 d (25-50) | 0.33 (0.19-0.52) | 16 / 33 d | 19 / 57 d |

The 3-5 d porpoise target of section 46 was never measured; the 24-h fasts and the blubber
arithmetic both point to 2-3 weeks. Harbour seals survive 15-21 d fasts, which T50 16 d sits just
under (T50 counts half the biomass, not half the animals).

## 4. Start reserve

Neither mammal had a start table, so training drew u +- 0.3, which with u ~0.1 would have meant
[0, 0.4]. `start_fill` is now flat 0.7: inference starts as before, and training draws
[0.4, 1.0]. The monthly fills are judgement only (Siebert and Karpovich are given as image or
abstract only).

## 5. Not done

- No K (user). The mammals still grow without bound wherever food never binds (section 323 books).
- Seasonal start fills for the mammals; a measured harbour seal fasting rate (Markussen 1992 full
  text); a porpoise time to death.
