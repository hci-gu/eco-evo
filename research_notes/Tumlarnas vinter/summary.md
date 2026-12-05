# The porpoises' spring deficit (section 352, 2026-12-04; user: "Ta dig an tumlarna nu")

Nothing in lib/, fgconfig/, the manifest or the library changed. Files: scripts/porpoise_months.py ->
tables/porpoise_months_stdout.txt (main agent); evidence.md, data/, papers/ (literature subagent).

## Model, policy-free (design densities, T = 1, per tick, equal cells)
Income / need by month Jan-Dec: 0.97 0.89 0.83 0.81 0.93 1.33 1.48 1.54 1.42 1.32 1.15 1.09 (annual 1.147).
The planktivores carry the swing: 0.56 (Apr) to 1.30 (Aug) of the monthly need = design density 2.9 vs 4.9 t/km2
(adult presence Feb 0.6 of August, IBTS Q1/Q3) x energy factor 0.77 vs 1.35 (lean spring herring). Benthivores,
whiting and the water column add 0.25-0.28, flat. Jan-May deficit 6 197 MJ/t against the usable reserve
(1 - u) ME = 2 551 MJ/t: 2.43x. The porpoises starve every spring.

## Field (evidence.md; grades there)
1. Presence: porpoises are in the eastern Skagerrak all year (DCE 284 high density summer and winter; Store Rev
   C-PODs 92-100 % of days, no Jan-May drop); tracked Skagerrak animals shift west in Dec-Feb, size in the box
   unknown. No box density by month (Waggitt et al. 2020 monthly maps, Dryad, need a manual download).
2. Diet: herring 42-56 % by weight (Kattegat-Skagerrak), gadoids ~27-41 %, 4-27 % prey outside the model's
   groups (gobies, hagfish, sandeels, eelpout); no Skagerrak Q1 diet by weight.
3. Energetics: blubber and mass peak Jan-Mar, fall from April to a minimum Aug-Oct, rebuilt Oct-Jan; captive
   intake lowest in April, highest mid-November, FMR flat (Lockyer 2003, Rojano-Donate 2018, Siebert 2022).
   Seasonal swing ~4 000-7 000 MJ/t (blubber energy 27-38 MJ/kg, not measured), 1.5-2.7x the model's usable
   reserve; captive animals on adequate rations show the same cycle (a regulated cycle, not shortage) [J].
   Births ~8 June, nursing 8-12 months: females lactate and gestate in Jan-May; the model has no reproduction
   cost for porpoises.
4. Planktivores in winter: the model's Feb 0.6 of August lies inside the field's 0.2-0.8 (herring IBTS).

## Reading
- The size of the model's draw-down (6 200 MJ/t) is inside the field's seasonal swing (4 000-7 000 MJ/t); the
  model's reserve (2 551 usable) is not. ME 2800 was read in 323 as "about the seasonal swing" from captive mass
  swings of 7-12.6 %; the blubber series give a larger swing.
- The timing is 3-5 months early (model trough May, field Aug-Oct): in the model the prey season drives it, in
  the field a regulated appetite cycle and reproduction.
- Migration is not supported as the explanation (present all year); missing prey (4-27 %) is smaller than the
  deficit (~20 % of Jan-May need).

## Waggitt et al. 2020 monthly maps (user download; scripts/waggitt_box.py, tables/waggitt_box_stdout.txt)
The maps (10 km, UTM30N, animals/km2, surveys 1980-2018) end at ~10.4 E: 46 of the box's 49 cells are NODATA
(outside the model domain); the box figures in the stdout rest on 3 edge cells and are not used. The 26 valid
cells within 60 km of the box centre (western Skagerrak): 0.324-0.356 /km2, Jan-Apr 0.93 of July, annual
range +-5 %. With the acoustics (present all year): porpoises stay in the Skagerrak through Jan-May at about
their summer density [F, model-based maps]; a seasonal presence (migrating group) has no support. The reserve
(ME) is the remaining field-backed candidate.
