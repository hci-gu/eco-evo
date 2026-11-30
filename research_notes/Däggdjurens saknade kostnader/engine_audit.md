# What the model charges the mammals, and how far food is from binding (2026-11-29)

Main-agent audit, for the question "which costs do the mammals lack" (user, after section 323). The
library is as of commit f665788 (section 323: reserve-room appetite, field u). Numbers come from
fgconfig/fg_library.yaml and tools/probes/budget_gate.py at the start densities of mareld2.yaml.

## 1. The bill (per tonne of mammal; 1 tick = 6 h, 1460 ticks/yr)

| term | porpoises | seals | source of the value |
|---|---|---|---|
| rest | 60 MJ/t/tick (0.24 MJ/kg/d) | 50 (0.20) | lab / captive resting |
| eat action | 1.5 x rest = 90 (0.36 MJ/kg/d) | 1.5 x rest = 75 (0.30) | wild FMR incl. heat increment of feeding (Rojano-Donate 2018; Markussen 1994) |
| move action | 1.3 x rest | 1.3 x rest | judgement / transit swimming |
| temperature | none | none | endotherm; thermoneutral |
| SDA / growth cost c | none (inside the eat cost) | none | - |
| production | gross ~0.19-0.21 /yr at the lean energy content (8500 / 10000 MJ/t), evenly every tick | same | derived g, section 323 |
| reproduction, lactation, moult, haul-out, commuting | none | none | the model has one pool, no sexes or ages, the seals never leave the water |

Trained fix114 policies eat on ~94 % (porpoises) and ~91 % (seals) of their ticks, so the annual bill is
about 60 x 1.49 x 1460 = 130 000 MJ/t/yr (porpoises) and 50 x 1.47 x 1460 = 107 000 (seals). Production
at the lean energy content is ~1 600 and ~2 100 MJ/t/yr, which is 1.2 % and 2 % of the bill.

## 2. The margin: how much more could they take in than they spend?

budget_gate per-predator block (ration ceiling 1/h; quality = (assimilation - SDA) x energy content):

| | ceiling, % BM/d | best prey quality / quality needed at the ceiling = intake capacity / eat cost | field maximum intake |
|---|---|---|---|
| porpoises | 14.0 % | 5846 / 2574 = 2.27x | 4-9.5 % BM/d routine (Kastelein et al. 1997); 14 % only as a short catch-up ("Vintermetabolism sill och tumlare" porpoise_winter.md) |
| seals | 18.9 % | 5716 / 1590 = 3.6x | routine 3-5 % adults, ~8 % yearlings; highest sustained gross ~0.57 MJ/kg/d; recommended ceiling ~15 % BM/d on gadoids and ~11 % on herring ("Parametervarden for salar i Skagerrak" (a-umlaut) energetics.md section 4) |

Prey density needed to cover the eat cost from one prey alone (budget_gate per-pair block), against the
start density (t per km2 cell; visible = what the pair's floors let the predator see):

| pair | needed visible | start B (visible) | margin |
|---|---|---|---|
| porpoises -> planktivores | 0.025 | 4.72 (4.72) | ~190x |
| porpoises -> benthivores | 0.62 | 1.53 (1.05) | 1.7x |
| seals -> benthivores | 0.34 | 1.53 (0.88) | 2.6x |
| seals -> whiting | 0.63 | 0.45 | below the need alone |
| seals -> planktivores (Type III) | 10.9 | 4.72 | below the need alone |

## 3. Reading

- The model's eat cost is the measured wild FMR. A missing cost therefore has to be something the
  animals measured for FMR did not pay: reproduction (most tagged porpoises and seals were not
  lactating females), time out of the water, commuting, moult.
- A missing cost can create a lean season or food limitation only where it pushes demand past what the
  animal can take in. That takes one of two things: the intake ceiling, or the prey density at which the
  intake falls below the cost.
  - Porpoises: their main pair saturates at ~1/190 of the box's planktivore density, and the ceiling is
    2.3x the cost. No plausible extra cost (+10 to +50 %) makes the box's food binding. Only the ceiling
    could bind, and the model's 14 % BM/d is above the routine field maximum of 9.5 %. At 9.5 % the
    capacity would be ~1.5x the eat cost.
  - Seals: their main prey sits only 2.6x above the needed density (1.7-2.6x for the benthivore pairs),
    and the ceiling is 3.6x. Here a cost of +30-50 % would bring the binding density to within ~2x of
    the box's prey, and falling benthivores (0.38 fished at year 10) would bind it.
- Time limits act differently from costs: time hauled out removes intake, so they scale down the 2.3-3.6x
  capacity directly.
