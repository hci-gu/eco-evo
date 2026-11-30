# Costs the mammals lack (2026-11-29): summary

User: "Utred vilka kostnader däggdjuren saknar". Investigation only. Library, engine and tests are
untouched. Files:
- engine_audit.md: what the model charges, and the margin between intake capacity and cost (main agent).
- porpoises.md, seals.md: literature subagents (saved by them), with sources tagged [F], [S], [A] and [J].
- papers/: Unpaywall PDFs and records.

## 1. Findings

1. The model's eat cost is the measured wild FMR (porpoises 0.36 MJ/kg/d, seals 0.30). A missing cost
   must therefore be something the measured animals did not pay. The two groups lack different things.
2. Porpoises: every itemised missing cost together is ~2-6 % of the annual bill (central ~3.5 %), and
   2.5-6 % of the monthly bill in July-October. The items are:
   - synthesis cost of new tissue: real 20-25 MJ/kg against the model's 8.5;
   - calf metabolism;
   - milk transfer loss;
   - heat of gestation;
   - lactating females' extra foraging.
   Per lactating female the cost is large, +30-40 % of her FMR in June-October (Yasui & Gaskin 1986;
   Gallagher et al. 2018). Averaged over the population it is small. The wild lean season is mostly an
   insulation cycle: thinning starts in March-April, before births, and captive animals on set rations
   show it too.
3. Seals: the energy items (lactation, moult, male breeding, gestation) are ~3-5 % of the annual bill,
   concentrated in June-September (+7.5-12.5 % there). Time ashore weighs far more. Seals spend 20-30 %
   of the day hauled out over the year and 35-55 % in August. The model's seals never leave the water.
   The box's seal biomass is built as seals AT SEA (seal_box_kernel.py, x0.8), so each box tonne must
   catch the ration of the animals' whole day, ashore time included. That is +25-43 % over the year and
   +54-122 % in August.
4. Whether a missing cost can make food binding depends on the margin (engine_audit.md):
   - Porpoises: their main pair saturates at ~1/190 of the box's planktivore density, and the ceiling of
     14 % BM/d is 2.3x the eat cost. With the field foraging share (~62 % of the time) it is still ~1.8x.
     The missing costs cannot make the box's food binding. Only the intake ceiling (field routine
     maximum 9.5 % BM/d) or a diel structure could.
     - Diel structure: the porpoise pairs carry no day/night term, while 72 % of capture attempts are at
       night. Summer nights at 58 N are ~6 h.
   - Seals: their main prey is only 2.6x above the needed density, and the ceiling is 3.6x the cost. Time
     ashore plus the summer costs (+50-120 % in August per box tonne) would bring the needed density to
     the box's own benthivore density in summer. A falling benthivore stock (0.38 fished at year 10)
     would then bind it.
5. Reproduction in the model is one pooled reserve and an even production rate. A female-specific lean
   season cannot appear in a single pool.

## 2. Effect and options (the user decides)

- (a) Seals: charge the time ashore. Either a forced haul-out share by month (the box tonne forages
  only (1 - ashore) of the tick, the at-sea tonne pays the ashore rest cost), or an energy-only
  equivalent (the ashore cost charged on the box tonne). This is the only item that can make food
  binding at the box's prey densities. Data: monthly ashore share for Skagerrak (Galatius et al. 2026,
  abstract only; survey-window values are upper bounds).
- (b) Both: a growth_cost c for the mammals (the synthesis of new tissue, 20-25 MJ/kg against 8.5).
  This is the 241 mechanism, ~1-2 % of the bill, and it does not change food limitation.
- (c) Porpoises: intake ceiling to the field routine maximum (~9.5 % BM/d) and/or a day/night term on
  their pairs. These change the margin (2.3x -> ~1.5x) and the timing (short summer nights). Food would
  still not bind at today's planktivore density.
- (d) A seasonal mammal reserve or a set point (as section 271). This is the observed insulation cycle,
  not a cost, so it is not in scope here.

None of these bounds the porpoise level. Their density in the box is set by the distribution of the
North Sea population (section 323.1).

## 3. Main uncertainties

- The FMR anchors: porpoise FMR may be up to 45 % higher (tidal-volume assumption), and the reproductive
  state of the tagged animals is unknown. For seals, Härkönen & Heide-Jørgensen's Skagerrak requirement
  is ~40 % above Olesiuk's.
- The seals' summer ashore share in the Skagerrak, and how far offshore trips reach the box.
- Calf FMR and milk yield (porpoises), and a harbour seal fasting / moult metabolic rate.

## 4. Follow-up: the seals' intake per tonne at sea (seals_at_sea.md, 2026-11-29)

User: "FMR borde väl vara det viktigaste" -> "starta sälutredningen".
- Population requirement reconciled: 0.30 MJ/kg/d ME (range 0.25-0.41). Olesiuk's method re-summed with
  today's ~20 % of the day ashore (he assumed 40 %) and a stationary age structure (mean mass 54.7 kg)
  gives 0.27-0.33. Härkönen & Heide-Jørgensen's ~20 MJ per seal per day over 55 kg gives 0.31-0.33. Their
  0.41 was a 41.8 kg juvenile-heavy population scaled linearly. The model's eat cost (0.30) is therefore
  the whole-day requirement of the population, not of an at-sea tonne.
- Share at sea 0.795 per year (0.71-0.87), so the kernel's x0.8 holds. Per at-sea tonne the intake is
  0.30 / 0.8 = 0.375 (x1.25 the eat cost); by month the central values are x1.17 (Feb) to x1.50 (Aug).
- The box's seals are a biased subset. In the Anholt tags, yearlings forage ~25 km out and adults ~9 km;
  all ages go ~37 km out in winter but stay ~10 km out in summer. Box seals are thus mostly juveniles
  (x1.4-1.7 per at-sea tonne) and mostly winter visitors. The August ashore peak hardly reaches the box.
- Effect on the margin (engine_audit.md): seals -> benthivores 2.6x falls to ~2.1x (x1.25) or 1.5-1.9x
  (juvenile-heavy). Food does not bind at today's benthivore density. It binds once the visible
  benthivores fall to ~half (fished year 10: 0.38).
- Open: monthly 24-h haul-out shares (Galatius et al. 2026, Mar Mamm Sci, abstract only); who uses the box
  (no Swedish at-sea tracking); a year-round wild FMR.

## 5. Built (section 324): the seals' time ashore

`ashore_share` 0.2 on the seals (lib/world/haul_out.py). Each at-sea tonne pays rest x h/(1 - h) =
+0.25 x rest per tick (eat 75 -> 87.5 MJ/t/tick); feeding_cost is unchanged. starve_rate 0.33 -> 0.31
keeps T95 at 33 d. Frozen fix114 over 10 yr: seals 2.36 / 2.62 (fished / unfished; 2.52 / 2.66 without),
fill 0.97-0.98, ration 21-25 t/t/yr. The margin to the box's benthivores is still ~2x, so the term does
not bound the seals. Seal M2 on benthivores rises 0.05 -> 0.13 (fished) and porpoise M2 on planktivores
0.11 -> 0.28-0.35 by year 10 as the mammals grow.
