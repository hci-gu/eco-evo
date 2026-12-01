# Diel availability of bed prey and the gadoid feeding window: synthesis (B2, track 1; 2026-12-01)

Question (user, B2 track 1): wild cod rest opposite their feeding window ("Vila och återhämtning"); is the window
set by WHEN bed prey are available, and can such a window explain the benthivores' and whiting's field feeding
level (0.22-0.53 of lab Cmax) and so the model's all-year satiation (benthivores' potential 1.89x the field ration)?
Research only; nothing in the library, code, tests, AGENTS.md was changed. Parts (research subagents, saved here):
`prey_availability.md` (prey side), `feeding_window.md` (predator side and a stomach model); scripts in `scripts/`
(run with `python3 -I`), output in `tables/`. Grades: [F] full text, [A] abstract, [S] secondary, [D] derived,
[J] judgement.

## Prey side (prey_availability.md)

- Bed light [D, repo glider K]: beds < 150 m (53 % of the box) have a real day; 150-200 m (19 %) 1e-6 - 1e-4 lx
  at noon; >= 200 m (28 %) darker by day than any station where a bed-prey rhythm was measured.
- Single taxa have strong rhythms (crabs and buriers emerge at night 3-100x [F]; Pandalus and mysids leave the bed
  at night, night/day 0.22-0.55 [F]; Nephrops trough/peak 0.03-0.3 [F/D], phase unresolved on < 150 m beds).
- The model groups pool opposite phases: infauna night/day 1.34 (box 1.24), trough/peak 0.70 (0.77) [J inside cited
  ranges, weakest]; epifauna 1.23 (1.12), trough/peak 0.71 (0.80); Nephrops 24-h mean 0.3-0.7 of peak.
- With the bed pairs saturated (X ~ 190), intake at the group troughs is >= 0.98 of the ceiling; a window on total
  intake needs a multiplier < 0.005. A diel multiplier changes the diet per tick, not the total.

## Predator side (feeding_window.md)

- Measured windows: whiting on sandeel, late May, 7.9 C (Mergardt & Temming 1997 [F], evacuation-corrected): intake
  peaks 22-24 h, two thirds between 17 and 03 h, ration 0.6-1.1 of lab max [D]. Loch Gairloch, July-August (Dobby
  1995 [F]): dab and plaice by day (morning and evening peaks), whiting early morning, haddock a short midnight peak.
  Bed prey and buried sandeel at night, fish prey at dawn and dusk. No winter series for any species.
- Field stomachs are seldom full: P90 2-4 % BW against satiation meals of 5-8 %; 1-7 % of stomachs > 5 % (ICES
  stomach database [D]).
- Stomach model (`scripts/stomach_window.py`; window share W, in-window rate r, r = 1 the Cmax rate; measured
  emptying times of a full stomach 48-120 h): if the fish can fill its stomach in the window, ration/Cmax is 0.8-1.0
  for any W 0.1-0.6 (the buffer bridges the gap); whenever r W < ~0.7 the ration is r W and the stomach plays no
  role. The field 0.22-0.53 needs r 0.4-2.6 at W 0.2-0.6; field in-window rates are ~0.3-2.3 [D, partly J]; no field
  series is stomach-limited.

## Synthesis [J]

- The feeding window is real and sets WHEN gadoids eat; it does not set HOW MUCH. A level below Cmax then needs
  either a low in-window rate (an unsaturated encounter, x = a h B ~ 1) or a ceiling below Cmax that does not
  depend on prey density.
- CORRECTION (2026-12-01, resume 332): the first version of this note said the level IS the unsaturated
  encounter and that the bed pairs' a is 1-2+ orders too high, citing "Födonivå och mättnad i fält" (P1). Two
  later notes reject P1: "Exponering av bottenbyten" (mechanistic e stands, x stays >> 1) and "Mättnad hos
  bottenbyten" (lab cod on Crangon give a ~ the library's; field bed intake flat over 2-7x prey contrasts, i.e.
  saturated in density). Which alternative holds is measured in "Bottenbytenas funktionella respons".
- Cutting the ceiling by the window alone (resume 329) does not reproduce the field in an engine without a gut.
- A diel availability on the bed pairs (like dark_ratio) is supported for the timing and would move the diel pattern
  and the diet per tick; it is a second, smaller item.

## Next B2 step (proposed)

A FIELD functional response for bed prey: gadoid / flatfish ration (or stomach content per prey) against measured
bed-prey density across stations or gradients (trawling gradients, ICES stomach + benthos surveys). It measures
the bed pairs' a and h on independent data, without setting today's ration by construction (which B1 would).
