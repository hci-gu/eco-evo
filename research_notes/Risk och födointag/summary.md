# Predation risk and intake: synthesis (B2; 2026-12-01, resume 334)

Question (user: "Ta risk"): can predation risk hold wild demersal fish at 0.1-0.5 of lab Cmax chronically, i.e. is
the field level a choice to forgo food for safety? Research only; nothing in the library, code, tests or AGENTS.md
changed. Parts: `literature.md` (agent; `scripts/risk_feeding_optimum.py`), my `scripts/tradeoff.py`.
Builds on "Vilans avkastning" (activity-dependent risk r ~1-2, seals 1-5) and "Lukt och rovdjursundvikande".

## Theory with box numbers [D] (`tables/tradeoff_stdout.txt`)
Benthivores, booked predation 0.25 /yr (+ up to 0.32 of M1 as upper case), r 1.3-5, intake Holling in foraging
time, Gilliam mu/g (independent of the growth scale) or g - mu:
- at the model's saturation (X 30-128) risk cuts the foraging TIME to 0.08-0.36 of the day but intake stays
  0.83-0.96 of the ceiling (0.93-0.97 without risk);
- at X 1-3 the fish needs all its time; intake 0.48-0.75 (0.50-0.75 without risk).
The agent's independent form (linear growth-ration slope of cod, haddock, plaice) agrees: risk lowers foraging
time, not the feeding level; the field level is reached only if all predation scales with feeding intensity
in a cubic form (whiting 0.39-0.43, planktivores 0.40-0.47), and f* = 1 when only the part rest avoids counts.

## Evidence (literature.md)
- Persson et al. 2012 (0.22-0.44) is ACUTE: intake rate between the 1st and 5th prey of 48-h starved cod after one
  odour pulse, ~7 fish. Its likeness to the field level is a coincidence.
- Acute effects are large (0.1-0.7 of control); meta-analysis -57 % feeding but -8 % growth (Preisser & Bolnick
  2008, mostly invertebrates).
- Chronic, proxies / juveniles only: wrasse with cod 11 d intake 0.80 (ns, habituation); ocean pout with cod
  8 wk growth 0.75 at 3 C, 0.89 (ns) at 8 C; juvenile rock sole with pollock 6 wk growth 0.29-0.68 under a
  feeding schedule of ~2 h three times a week at 0.3 predators/m2. Large costs only where the fish cannot move
  its feeding in time or space.
- Field: grey seals displaced cod in the southern Gulf of St Lawrence with record-low condition, intake not
  measured; Baltic cod low intake attributed to hypoxia and prey, not fear.
- Per group chronic reduction [J]: benthivore juveniles 0-0.4 (proxy), adults 0-0.1 (no data), whiting 0-0.25
  (proxy), planktivores 0-0.1, water column / mackerel none.

## Result [J]
Risk does not hold the field level: at abundant food it shortens foraging, not intake; chronic intake costs in
fish are small except where feeding cannot be shifted. It shapes when and where fish eat (already the learned
part of the model). Not the B2 mechanism. Not applied.

## B2 ledger after 325-334
Out: sub-km patchiness, time budgets, sleep / rest / recovery, digestion, feeding windows, field functional
response (no adult bound), handling of cropped parts, risk. Left: the wild Cmax itself (aerobic scope kept free,
330: benthivores 0.55-0.95, unmeasured), and the field ration estimates themselves (stomach x evacuation, Q/B).
Papers that would help (user fetch): Swain 2015 (10.1111/1365-2656.12391), Armstrong & Schindler 2011
(10.1038/nature10240), Preisser 2005, Essington 2001, Killen 2007.

## Addendum: Swain, Benoit & Hammill 2015 full text (user-supplied; papers/10.1111_1365-2656.12391/) [F]
- sGSL 1971-2012: as grey seal risk rose ~an order of magnitude, cod, white hake and thorny skate shifted into
  low-risk (deep) areas; non-prey fishes did not. Temperature and abundance did not explain the shifts.
- In September cod and skate are in poorer condition in deep than in shallow water (their Fig. S11, Supporting
  Information, not in the PDF); read by the authors as safer but less profitable habitat. Intake / stomachs were
  NOT measured, and the deep slope water is warmer, so a metabolic share of the condition gap is not excluded [J].
- Reading [J]: risk acts through habitat choice (where to eat), which the model's policies can already learn
  against seals. The cost shows only where intake depends on local food: at the model's bed-pair saturation
  (X 30-128) a poorer habitat costs almost nothing, so this is again the functional-response question (332),
  not a separate ceiling. Does not change the result above.
