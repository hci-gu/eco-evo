# Seals: model cost against the field ration (2026-12-02)

User: "Utred sälarnas kostnad mot fältransonen." This follows the no-divisor test (resume 344.13), where frozen
fix117 u200 seals starved out in year 1 at gains/cost 0.76. That section blamed the model cost. This note shows the
cost is right and the field ration in tonnes is wrong.

## 1. Answer

The B1 seal target, 5.1 % BM/d (section 341), is about 0.76 of the field ration. The model's cost is consistent with
the field requirement.

- **Where the 5.1 % comes from.** `../Parametervärden för sälar i Skagerrak/diet_and_foraging.md` line 76 is an own
  calculation: "For an 80 kg seal 4.1 kg/day is 5.1 % of body mass per day."
  - The 4.1 kg/d (19.6 MJ/d GE) is Härkönen & Heide-Jørgensen's per-capita mean of the whole population.
  - That population's mean mass is 41.8 kg (Olesiuk 1993's reading). Section 324.2 reconciled it to about 55 kg
    today, which is the mass the colony kernel converts box seals at.
  - Dividing a per-capita ration by an adult male's 80 kg understates the per-kg ration by 55/80 = 0.69.
- **Prey energy partly offsets it.** H&HJ's fish are 4.8 MJ/kg GE; the model's seal diet is 5.22 MJ/kg (static
  qualities of the potential diet, 205 586 MJ / 39.41 t). That is a factor of 1.09. Net: 0.69 x 1.09 = 0.76.

## 2. The numbers, in model units

Model ME per tonne eaten is 4 469 MJ (today's books, 130 490 MJ/t-yr over 29.2 t/t/yr). That is 0.857 of GE, against
the field ME/GE of 0.87.

| Quantity | Population kg (MJ/kg/d) | At-sea tonne (MJ/t/yr) | Model prey (t/t/yr per at-sea t) | % BM/d per population kg |
|---|---|---|---|---|
| Field requirement, central 0.30 ME (324.2, seals_at_sea.md) | 0.345 GE | 136 900 ME | 30.2 | 6.6 |
| Range 0.25-0.41 ME | 0.29-0.47 GE | 114 000-187 000 ME | 25.1-41.2 | 5.5-9.0 |
| H&HJ 19.6 MJ/d per seal at 55 kg, paid in model prey | 0.356 GE | | 31.2 | 6.8 |
| B1 target of 341 / 344.13 (5.1 % / 0.8) | 0.266 GE | 104 000 ME | 23.3 | 5.1 |

Notes to the table:
- The requirement includes growth and reproduction (about 5 %) and the time ashore at near-resting cost.
- A juvenile-biased box (seals_at_sea.md section 3) needs 1.1-1.4x the central value.

Model cost per at-sea tonne:

| Case | MJ/t/tick | MJ/t/yr | MJ/kg/d |
|---|---|---|---|
| Eat (rest 50 x feeding 1.5 = 75, plus ashore 12.5) | 87.5 | 127 750 | 0.35 |
| Rest | 62.5 | 91 250 | 0.25 |
| Realised, today's books (I / gains-cost: 130 490 / 1.21) | | 107 800 | 0.30 (0.84 of all-eat) |

The field requirement net of production is 0.375 x 0.95 = 0.356 MJ/kg/d per at-sea kg. That equals the all-eat cost,
by construction (324.2).

Section 344.13's "110 000 MJ/t/yr" left out the time ashore; it is the realised mix, not the cost of eating.

## 3. What this changes

- **344.13's seal reading is wrong.**
  - The seals there were offered 23.3 t/t/yr, 0.76 of the field ration.
  - They realised about 18.5 t/t/yr (82 542 MJ / 4 469), i.e. 0.80 of that target.
  - The "29 t/t/yr" in the books of that run was a sampling artefact. The ration divides by the 5-day snapshot mean
    of B, which overstates the ration when B decays within days. The tick-summed I is right.
  - Not a cost error, and not "a deficit no policy can solve".
- **Today's library.**
  - The seals already eat about 29 t/t/yr, close to the corrected field ration of 30.2.
  - They grow +20 %/yr because their food never binds. The surplus has two sources: gains/cost 1.21 (the realised
    cost is 0.84 of all-eat), and the full reserve (fill 0.98) against growth_reference_fill 0.7.
  - Growth paid is 0.308 /yr against 0.210 at fill 0.7. Net of M1 0.10 that is +0.21, against r_max 0.11.
  - The seals' growth is therefore A (fill above the reference) plus r_max without a K. It is not overeating
    relative to the field.
- **No-divisor convention.**
  - The seal target would be 30.2 t/t/yr (25-41), x1.30 on 344.13's x0.305. That is about x0.40 on today's a,
    to be calibrated: the potential is not linear in a.
  - At realisation 1 that means I about 137 000 ME against a 127 750 all-eat cost plus about 5 % production:
    margin about 0. This is the same position as porpoises and whiting in 344.13: a frozen policy at realisation
    about 0.8 would still starve, slowly.
- **341 convention (with the 0.59 foraging divisor).**
  - The target is 30.2 / 0.59 = 51 t/t/yr, above the pre-341 potential of 45.0.
  - Under 340's rule (no a is raised, as for the water column), the seal factor would be 1: 341's x0.614 is a
    product of the mass error.
  - Not applied (the user's decision).
- **Currency.** Calibrating the seals in tonnes ties the target to the prey energy. A target in MJ, as
  `calibrate_b1_mammals.py` already does for the porpoises, removes the conversion: 136 900 MJ ME = 159 700 MJ GE
  per at-sea tonne per year at the central requirement.

## 4. Sources and checks

- seals_at_sea.md (Däggdjurens saknade kostnader): requirement 0.30 ME MJ/kg/d, range 0.25-0.41, at-sea share 0.80.
- diet_and_foraging.md line 76: the 80 kg own calculation.
- tables/fix117/{f,u}117_u200.txt: today's seal books.
- tables/fix117/test_nodiv/f_nd.txt: the 344.13 run.
- scripts/potential_mammals.py on today's library: seals 39.41 t/t/yr, 205 586 MJ/t/yr.
- Nothing was run beyond these; nothing applied.

## 5. Applied (resume 345, user: "Gör vad som behövs")

Library changes:
- Seal pairs back to the pre-341 a: benthivores 0.1, water column 0.05, whiting 0.05, planktivores 0.002.
- growth_reference_fill removed; g 0.00016000535260 (s* = 1).

Why factor 1: the corrected target in 341's convention is 266 700 MJ GE/t/yr, above the potential at the old a
(235 300), and no a is raised.

Frozen fix117 u200, 5 yr, fished / unfished:

| Group | After 345 | Before (today's library) |
|---|---|---|
| Seals | 1.68 / 1.68 (+0.106 /yr = r_max, ration 29.0, fill 0.98) | 2.66 / 2.81 |
| Benthivores | 1.98 / 3.69 | 1.85 / 3.53 |
| Porpoises | 0.80 / 0.90 | 0.80 / 0.94 |

Tables: tables/fix117/seal_345.

## 6. Superseded by section 346 (the consistent rule)

Section 346 applied one rule to every reserve-room decision maker. Section 5's reversal no longer stands.

- **B1:** a = min(chain a, B1 a), with the B1 a setting the potential to the field ration per day in MJ.
  - Seals: 157 330 MJ GE/t/yr, a x0.31163, 30.3 t/t/yr.
- **A:** reference fill at the start_fill mean.
  - Seals 0.7 [J], so g is 0.00024014158929 again.

See calibrate_rule346.py and resume 346.
