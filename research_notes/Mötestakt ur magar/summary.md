# Encounter rate per group from stomachs (B2 step; 2026-12-01, resume 337)

Question (user: "Ja, ta fram mötestakten per grupp"): the field encounter rate per searching fish-day, per group and
prey class, against the engine's encounter at the same quarter and the field prey densities. Research only; nothing
in the library, code, tests or AGENTS.md changed.

What this is: the field ration from single-fish stomachs, read as an encounter rate. It is independent of the model's
OUTPUT, not of the field ration (it is B1's input read from stomachs). Meal rate and meal size are not separately
identified ("Fest och svält"/stomach_meals.md, Limits), so no meals-per-day value is used. What the stomach shape adds:
(1) meals are small and stomachs often empty, so the ration is encounter-limited and ration / prey density is a
legitimate encounter measure; (2) three readings of the appetite bracket it; (3) the split by prey class and quarter.

## Method
- `scripts/model_encounter.py`: runs `tools/probes/budget_gate.py` unchanged with `potential_ration` wrapped and
  records, per group, month and prey, lambda_j = a_j B_vis,j averaged over the group's field bed-depth spread
  (section 298: the month's light, ingestion q10, krill season; prey at START densities) and h_j.
  `tables/model_encounter.json`. No handling denominator: what the fish meets while searching the whole tick [D].
- `scripts/field_encounter.py`: per species x quarter (NS + Skagerrak + Kattegat, regurgitated dropped), per prey
  class j: I_j = (1 - P0) x share_j x mean over weighed fed fish of 24 R'(L, T, E_j) sqrt(S) / W (WGSAM 2024
  square-root evacuation, R' ~ E^-0.85; plaice and mackerel rows [J]). Class shares from content mass shares
  (`"Bottenbytenas funktionella respons"/tables/fish_records.csv`: bed = polychaetes, molluscs, echinoderms, small
  crustaceans, shrimps, crabs, Nephrops; fish; rest = pelagic incl. krill + unidentified). E_j the model's prey
  energies: bed per species from its sub-classes (infauna-type 2.6, shrimps / crabs 3.75, Nephrops 3.6 kJ/g), fish
  5.0 [J], rest 4.2 [J]. Group values: class intakes biomass-weighted over the covered members FIRST, then divided by
  the model's class encounter. Readings: R1 parallel digestion (lambda = I); R2 the engine's Holling
  (lambda = I / (1 - sum h I), model h, on the weighted intake); R3 appetite gate (lambda = I / s, s from the share
  of weighed / empty fish below 2.4 % BW, 0.4 of a 6 % satiation meal, down to the empty share P0). All three
  presuppose that a fish below the refeeding fill eats what it meets: they do NOT separate a low a A from a plateau
  below Cmax. Factor = field / model in the same quarter. `tables/field_encounter_stdout.txt`.
- Transfer [J]: prey density at the hauls is unmeasured; the model's start (field) densities are the denominator.

## Results (`tables/field_encounter_stdout.txt`) [D on F, J]

Model encounter at field densities (t prey / t fish / day while searching): benthivores 3.4-3.6 (bed 3.0-3.2, fish
0.27-0.38, krill 0.11-0.13), whiting 0.18-0.37 (krill 0.13-0.34), mackerel 0.09 in Q2. Field rations 0.17-2.6 % BW/d.

Per member (factor field / model; R2 is unstable where the engine load h I nears 1):

| stratum | n | P0 | I % BW/d | R1 | R2 | R3 | per class R1: bed / fish / rest |
|---|---|---|---|---|---|---|---|
| cod Q1 | 1427 | 0.19 | 1.05 | 0.0031 | 0.0068 | 0.0035-0.017 | 0.0007 / 0.030 / 0.0009 |
| cod Q3 | 101 | 0.06 | 1.98 | 0.0056 | (load 0.96) | 0.0078-0.094 | 0.0026 / 0.031 / 0.0015 |
| cod Q4 | 597 | 0.12 | 1.99 | 0.0055 | (load 0.93) | 0.0067-0.048 | 0.0026 / 0.043 / 0.0015 |
| haddock Q1 | 206 | 0.35 | 0.78 | 0.0023 | 0.0035 | 0.0023-0.0066 | 0.0022 / 0.0013 / 0.0073 |
| plaice Q1 (winter fast) | 753 | 0.66 | 0.21 | 0.0006 | 0.0007 | 0.0006-0.0009 | 0.0006 / - / - |
| plaice Q3 | 735 | 0.33 | 1.02 | 0.0029 | 0.0050 | 0.0030-0.0088 | 0.0029 / - / 0.011 |
| whiting Q1 | 821 | 0.34 | 0.74 | 0.027 | 0.041 | 0.029-0.078 | 0.14 / 0.19 / 0.0033 |
| whiting Q3 | 369 | 0.27 | 1.43 | 0.080 | 0.20 | 0.10-0.29 | 0.52 / 0.26 / 0.0053 |
| mackerel Q2 (1 cruise) | 910 | 0.01 | 1.20 | 0.13 | - | - | composition not recorded |

Benthivores, class intakes weighted over covered members (haddock 0.386, cod 0.314, plaice 0.038 of the group):

| quarter | members (coverage) | intake % BW/d (bed / fish / rest) | R1 | R2 | R3 | per class R1: bed / fish |
|---|---|---|---|---|---|---|
| Q1 | cod, haddock, plaice (0.74) | 0.87 (0.45 / 0.37 / 0.05) | 1/394 | 1/230 | 1/364-1/95 | 1/679 / 1/74 |
| Q3 | cod, plaice (0.35) | 1.88 (0.81 / 1.04 / 0.03) | 1/190 | (load 0.90) | 1/138-1/12 | 1/379 / 1/36 |
| Q4 | cod (0.31) | 1.99 (0.82 / 1.14 / 0.02) | 1/180 | (load 0.93) | 1/149-1/21 | 1/386 / 1/23 |

Q3 and Q4 are member values (cod, with plaice in Q3), not group values.

## Reading [J]
1. Benthivores: the field fish meets ~1/100-1/400 of the engine's encounter at field densities (R1, R2 and R3 where
   stable). That is field X ~0.3-1 against the engine's ~100: the 336.5 gap, now per member and quarter.
2. Not one factor per group. Group Q1: bed 1/680 vs fish 1/74 (x9); cod Q3 / Q4: bed 1/380 vs fish 1/23-1/36
   (x10-17). Haddock alone has bed ~ fish (fish is 7 % of its diet). The benthivores' excess sits mostly on the BED
   pairs - the prey-specific pattern of 294.8 (krill ~0.01, fish ~0.16). Caveat: cod's "fish" includes gobies and
   small demersal fish that the model files under epifauna.
3. Whiting (after 296's x0.154): total 0.03-0.08; fish 0.19-0.26, bed 0.14-0.52; "rest" 0.003-0.005 is NOT a krill
   value (pelagic incl. krill + unidentified, 5-10 % of the content; the 1981 krill-rich whiting sets are not in this
   table). The engine's whiting encounter is 75-87 % krill (13-34 % BW/d); the existing krill anchor is 0.0099
   ("Mötesfaktorn per grupp").
4. Mackerel Q2: total 0.13 (R1 only), one cruise, composition not in the record table.
5. Season: Q1 below Q3 / Q4 by ~2x in cod (spawning) and whiting; plaice Q1 is a winter fast. Quarter values only;
   no annual factor is formed (the krill-factor error of 294.8).
6. R2 is unstable for cod Q3 / Q4: its field ration (~2 % BW/d, mostly fish) sits at the group's fish-prey ceiling
   (h ~218, 1.8 % BW/d), so the engine's Holling needs an unbounded encounter. The sample is small Kattegat cod,
   whose mass-specific Cmax exceeds the group's.
7. Not answerable here: whether feeding is rare large meals or frequent small ones (rate and size are not
   identified), and whether the step is a low a A or a plateau below Cmax (all readings assume a hungry fish eats
   what it meets).
8. Open: planktivores (no herring or pout single-fish stomachs here), water column (saithe gives P0 only), long
   rough dab, dab, witch (0.19 of the benthivores; LRD pooled only, no evacuation row).

## What it means for B1 / B2
- These are the field values B1 would take, prey-class by prey-class; one factor per group would break the booked
  diets (the bed pairs need ~10-17x more cut than the fish pairs).
- 325.3 still applies: a lower encounter alone gives a flat lower fill and a decline unless g is paid at the field
  fill (option A). Nothing applied.
- B2 is not closed by this: the step is now measured per prey class, not explained. The bed-pair size of the step
  (1/380-1/680 for the group) is far beyond every mechanism of 325-336 combined (336.5: ~2-20 on X).
