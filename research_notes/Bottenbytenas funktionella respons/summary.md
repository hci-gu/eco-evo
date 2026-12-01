# Field functional response on bed prey: synthesis (B2 step after track 1; 2026-12-01, resume 332)

Question (user: "Ta fram responsen"): measure the demersal fish's functional response on bed prey in the field,
on data independent of the model (not setting a from today's ration, which would be B1). Under the engine's
shared-handling multi-prey Holling II, total bed intake I ~ X/(1+X), X = sum a h A over the bed prey, so the
elasticity d ln I / d ln B_total = 1/(1+X). Research only; nothing in the library, code, tests or AGENTS.md
changed. Parts: `ices_stomach_benthos.md` (ICES stomachs x NSBS 1986, agent), `literature.md` (22 new sources,
agent), my scripts `model_side.py`, `realised_x.py`, `kattegat_ratio.py`. Grades [F] [A] [S] [D] [J] as in the parts.

## Correction to track 1 (resume 331)

Track 1's first draft said the field level is an unsaturated encounter and the bed pairs' a is 1-2 orders too high,
citing "Födonivå och mättnad i fält" P1. "Exponering av bottenbyten" (223.14) and "Mättnad hos bottenbyten" had
already rejected P1. 331 and its summary are corrected.

## Model side [D]

- Today's library, box-mean start: benthivores x infauna 53.6, epifauna 66.4, Nephrops 8.1, X_bed 128
  (elasticity 0.008; all bed prey at 0.3 of today still gives 0.98 of the intake). Half-saturation of the bed set
  at today's mix: ~0.8 t WW km-2 of total bed prey (today ~102).
- Frozen fix116, 60x60 unfished, weighted by benthivore biomass: X_bed 61 / 40 / 31 in years 1-3 (local
  draw-down of exposed infauna and epifauna); < 14 % of the biomass ever sits at X < 10, none at X < 1.
- Whiting -> epifauna x 0.25 (since the 299 factor): already unsaturated.

## Field side

1. ICES stomachs x NSBS 1986 (25-103 rectangles per predator, benthos contrast x11-53): total bed-prey intake
   flat in all five predators (elasticity -0.12 to 0.11, CIs ~ +-0.1-0.2), BUT invalid as a bound: diet
   composition should track the grab groups' shares with slope 1 at any X; observed -0.38 to 0.19, all CIs exclude
   1, and station biomass correlates 0.26 at 35-60 km. The map does not describe the prey a fish meets. No X
   excluded [D].
2. Juvenile plaice, Wadden Sea 1986 (van der Veer & Witte 1993 [F], DEB feeding level [D]): intertidal n 7,
   elasticity 0.15 (0.08-0.22) -> X ~6 (4-11), from ~2 to ~18 over the x10 food range; B50 ~2.7 g AFDW m-2 =
   13-40 t WW km-2 (conversion [J]); sublittoral unbounded; a 2009 repeat (x2.5 contrast) flat. Food = total
   macrofauna (not harvestable parts), food and plaice density collinear, one year.
3. Adult flatfish: no density response found. Kattegat ([D], `kattegat_ratio_stdout.txt`): on all 18 stations
   plaice condition rises with ln B (+0.020) and ln B/P (+0.021, R2 0.27), but the slope is carried by the two
   coarse-sediment stations K and S (lowest B, lowest condition); on the 15 fine-sediment stations of the
   October analysis nothing is significant for any species (plaice ln B -0.009, ln B/P +0.011, CIs span 0).
   Condition integrates past intake anyway. Irish Sea (Johnson 2015 [F]): B/P constant along the gradient,
   fullness flat - cannot separate a saturated from a ratio-dependent response; inconsistent with a
   prey-dependent X ~1 (-38 % expected at prey x0.45), but with 15 stations and no reported power.
4. Gadoids: no study of total bed intake against total bed density (literature.md).

## Plateau (level)

- Juvenile plaice: Holling fit through the slope gives a plateau 0.45-0.67 of lab ad lib (female / male DEB
  curve); Freitas 2012, Teal 2008 also below maximum. Adult yellowtail flounder ration 0.31-0.51 of need,
  equal across sites (Collie 1987).
- ICES stomachs (evacuation model): bed-prey ration 0.11-0.32 of Cmax (part of the diet, not a plateau);
  all-food ration haddock 0.30, whiting 0.43, cod 0.74-0.81 (upper bound) [D]. Its sameness at high and low
  benthos comes from the uninformative 1986 map and says nothing about density.

## Synthesis [J]

- No adult response could be derived: no adult gadoid or flatfish dataset bounds X (ICES x NSBS invalid,
  Kattegat nothing on fine sediment, Irish Sea confounded by constant B/P).
- The juvenile plaice X (~2-18) cannot be set against the model's X (31-128): h differs (0-group plaice Cmax
  8-15 % BW/d at 15-18 C [J] vs the group's 3.6 % at 7.4 C), so the same a gives the adults a 2-4x larger X.
  On an attack-rate basis (`a_basis.py`), the model's infauna pair per tonne of TOTAL infauna (0.0051) is
  1.8-10x the juvenile field a (0.0005-0.0029), before uncorrected factors of opposite sign (per-tonne search
  of a 6 vs 30 cm fish and temperature raise the expected juvenile a; tidal access of intertidal flats lowers
  the field a). A weak direction (model a on infauna possibly a few-fold high), not a value.
- Level: field intake is below Cmax (adult bed ration 0.11-0.32 of Cmax as part of the diet; haddock 0.30 and
  whiting 0.43 of Cmax on all food; juveniles 0.37-0.56 of ad lib at mid food). That it is INDEPENDENT of density
  rests only on the juvenile Holling extrapolation (plateau 0.45-0.67); the ICES "equal at high and low benthos"
  comes from the uninformative map and is not evidence.
- So B2 still has two candidate parts the data cannot separate: a lower bed-pair a (few-fold, if any; juvenile
  plaice only) and a level below Cmax from something else (time/risk, harvest of cropped parts, prey activity).
  Hiddink 2016 (next section) separates neither.
- Not a library value; nothing applied.

## Hiddink et al. 2016, station level (after the user supplied the PDF; `hiddink2016.md`) [D, digitised]

- Fig. 7 fullness and fraction empty digitised, prey recomputed from Dryad (reproduces Fig. 4), consumers from the
  catches; 13 plaice / 15 dab stations (17-30 cm fish). The paper's "fullness mirrors the prey-to-consumer ratio" is
  not reproduced at station level (B/P R2 <= 0.06).
- Intake index (fullness x (1 - empty)) on own prey: plaice -0.29..-0.18 alone, -0.06..+0.15 with trawling;
  dab spans ~-1..+1.3. With the between-grab reliability (0.63 / 0.70), trawling and leave-one-out, no X is
  excluded. Plaice intake rises along the trawling gradient (+0.09 per pass/yr), confounded with consumers.
- So the one subadult/adult set with co-located stomachs and prey bounds neither X nor a; no level claim.

## What would settle it

- Gadoid and flatfish stomachs and prey from the same hauls over a wide prey contrast with enough stations
  (> ~40) and replicate grabs: the Kattegat design scaled up; or Hiddink 2016's raw stomach data (not in the
  public DAPSTOM portal; request to Cefas or the authors) to replace the digitised station means.
- A plaice / dab gastric evacuation rate at Kattegat August temperature, to turn fullness into ration.
- Swedish SHARK benthos x ICES stomachs in Kattegat / Skagerrak (not fetched).
