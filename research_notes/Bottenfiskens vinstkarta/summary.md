# Payoff map of the benthivores by bed depth: why they stand deep (2026-11-29)

Diagnostic only, with no library or code change. Follows research_notes/"Utebliven predation på bottenfisk" and
resume 314.7(b) / 315.

Run: `scripts/payoff_map.py` (frozen fix113 u450, tensor engine, eager, 60x60, currents on, seed 123, 3 years after
the 60-day warm-up), fished and unfished -> `tables/payoff_map_stdout.txt`. Every tick it accumulates, per cell:
- benthivore B, J and fill;
- the benthivores' food intake (MJ);
- the tonnes each predator ate of them (`intake`);
- fishing loss and the action mix;
- prey and predator densities.

Everything is then aggregated per bed class, and per edge band (0-2, 3-5, >= 6 cells from the edge).

## Result (fished; unfished the same pattern, F 0)

| class | area | B share | food MJ/t/d | fill | WC M2 /t/yr | per accessible t | seals | F | move share | infauna A / epifauna t/km2 | WC t/km2 | J/B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| < 100 m | 0.23 | **0.02** | 53.6 | 0.93 | **1.11** | **6.8** | 0.008 | 0.09 | 0.83 | 23.8 / 5.4 | 0.85 | 0.42 |
| 100-150 m | 0.30 | 0.23 | 49.7 | 0.98 | 0.074 | 0.83 | 0.056 | 0.10 | 0.13 | 20.8 / 4.0 | 0.80 | 0.21 |
| 150-250 m | 0.32 | 0.53 | 49.5 | 0.98 | 0.030 | 0.54 | 0.054 | 0.29 | 0.12 | 11.6 / 1.6 | 0.43 | 0.12 |
| >= 250 m | 0.15 | 0.23 | 49.3 | 0.98 | 0.044 | 1.15 | 0.055 | 0.20 | 0.34 | 6.6 / 1.0 | 0.28 | 0.07 |

The field shares by class are 0.31 / 0.44 / 0.19 / 0.06. "Per accessible t" divides by f_J J + f_A A with the
pair's stage_access [0.3746, 0.01104].

Reading [D]:

1. **Food favours the shallow beds.**
   - Infauna A there is 2-4x what the deep beds hold and epifauna 3-5x, because the prey are undepleted.
   - Intake is +8 % per tonne.
   - But the fill is 0.93-0.98 everywhere (the reserve-room cap), so the extra food is worth little.
2. **Water-column predation dominates.**
   - Over < 100 m beds the water column takes **~1 /yr per tonne** of benthivores, 20-40x the deeper classes.
   - Per accessible tonne it is still 6-13x, so the juvenile-rich composition there (J/B 0.42, recruit import
     2.71x over < 100 m) is only part of it.
   - Two causes: the water column's density (0.85 vs 0.28-0.43 t/km2), and its pair's depth table, whose a over
     < 100 m beds is 3.7x the 150-250 m class and 5.8x the >= 250 m class.
   - The benthivores that are shallow keep moving (move share 0.83).
3. **Not walls.** Interior cells (>= 6 from the edge) show the same pattern: < 100 m WC M2 0.83-0.99 /t/yr,
   B 0.007-0.009 on 0.077 of the area.
4. **Seals sit with the benthivores** (deep, 7-9 kg/km2) and take 0.04-0.06 per tonne there, against 0.008 shallow:
   they follow, they do not drive.
5. **Fished:** F per tonne is 0.20-0.29 on 150-250 m and >= 250 m beds against 0.09-0.10 shallow. The flight lands
   the group on the trawl grounds. Training worlds are unfished, so trawling is no part of the learned payoff.

## The chain

1. The water column's vision rule (light at depth; 269, 280, 299) makes every WC pair's a much higher over shallow
   beds. The depth tables (< 100 / 100-150 / 150-250 / >= 250 m) are:
   - benthivores 0.073 / 0.060 / 0.020 / 0.013;
   - planktivores 0.040 / 0.022 / 0.006 / 0.003;
   - krill 0.032 / 0.015 / 0.0026 / 0.00009.
2. Through those tables the trained water column stands shallow (< 100 m 0.33 against the field 0.04; 298.1).
3. The benthivores avoid a ~1 /yr predation risk there and stand deep.
4. Deep means the trawl grounds, so the fished decline gets its extra -0.07 /yr.

So the depth input (311) is the route the policy uses, not the cause. The same placement existed before it (fix106,
fix108, fix110). fix109's WC at 100-150 m left the benthivores bimodal (0.15-0.30 < 100 m).

research_notes/"Djupgradientens bärare" (2026-11-22) already showed the WC gradient is mostly vision, not
geometry. No field-tied variant brings the WC's policy-free intake ratio (< 150 / 150-250 m) to ~1:
- 1.5-1.9 after 299's Ke 2e-3;
- its largest lever, the gadoid dark-vision bracket, is unresolved by x30 in Ke.

**The benthivores' depth placement therefore cannot be fixed in the benthivores. It follows the water column's,
which is the open item.**
