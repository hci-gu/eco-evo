# Cropped parts versus whole animals in benthivore stomachs

Question: how much of the bed-prey intake of the `benthivorous_fish` members is cropped parts? The parts
in question are brittle-star arms, bivalve siphons and polychaete tails or heads. The note also asks for
item masses, items per stomach, and the bite rate those numbers imply. The purpose is a handling
(bite-rate) ceiling: thousands of few-mg bites a day might cap intake below the digestive Cmax.

Grades: [D] derived here from data; [F] read in a paper; [S] secondary (a citation or snippet); [A] an
abstract; [J] judgement.

## Summary

1. **Plaice: much of its bed-prey mass is parts.** The evidence is one 2024 Swedish survey that counts
   crustaceans at every digestion stage but almost never brittle stars. The control holds for the
   brittle-star arms [D].
   - **All areas:** arms are 0.48 of plaice bed-prey mass (0.14 counting only digestion-stage-0/1 mass).
     Adding bivalve soft tissue, which may be siphons or crushed shells, gives 0.63. All uncounted
     soft-class mass gives 0.78.
   - **Inside the box** (61 stomachs, 104 m, median 180 g): arms 0.53 (stage 0/1 only: 0.15); with
     bivalves 0.88; upper bound 0.96.
   - **Per box stomach** (4.5 g of bed prey): ~1 200 arm pieces at 2 mg each (240-4 800 at 10-0.5 mg;
     340 from stage-0/1 mass only), plus ~520 siphon tips if the bivalve tissue is siphons [D/J].
   - **Bites per day:** ~1 200-3 500 in the box at a residence of 1-0.5 d [J]. Plaice of 25-40 cm in the
     Kattegat and Skagerrak take 600-2 900/d.
   - **Implied bed ration:** 1.4-2.8 % of body mass per day with all stomach mass, or 0.4-0.8 % without
     the stage-2 remains. That is 0.1-1.0 of Cmax.
2. **Cod: parts are negligible.** They are under 1 % of cod bed-prey mass [D]. Cod bed prey is 75 %
   decapods. Its polychaetes are counted and large (median 545 mg), and include Aphrodita.
3. **Haddock: not identified from these data.**
   - The only modern cruise (Norway 2025, 130 m) counts nothing, its crustaceans included.
   - The only counting cruise (Netherlands 1982, pooled) counted every brittle-star row: Ophiothrix at
     ~150 mg each, which is whole animals.
   - Ophiuroids are 33 % and polychaetes 38 % of haddock bed mass.
   - Under the data's own control the parts share is ~0.005. Taking all uncounted mass as parts gives
     0.64 [D].
   - The [J] 0.33 reading takes the ophiuroid mass as arms. Mattson 1992, via Sköld et al. 1994 [S],
     says predators "crop only the arms". An earlier note leaves arms versus discs in haddock open.
4. **Long rough dab: no parts found.** Scotland 1991 counted everything. Its ophiuroid items weigh
   89 mg (whole small brittle stars or discs) [D].
5. **Dab, witch and lemon sole: counts only, from DAPSTOM.** Only one programme ever named a part
   (plaice, 1957-58, IVb). In it, "Mactridae (siphons)" were 60 % of the plaice bivalve items of
   1950-99 [D].
6. **Group, biomass-weighted.** This covers 0.864 of the 0.935 member weight; dab, witch and lemon sole
   have no masses. There are two branches, because haddock (weight 0.386) decides the result.
   - **Mass share that is parts** [D/J]:
     - 0.02-0.03 with haddock read by its data
     - 0.17 with haddock at [J] 0.33
     - 0.32 taking all uncounted soft-class mass as parts
   - **Bed items per stomach with prey:** 1.8 counted.
     - Branch 1 (haddock by its data): 15 with parts (52 at the lightest part masses), i.e. 15-30
       bites/d per fish.
     - Branch 2 (haddock's uncounted mass read as arms and fragments): 120, i.e. 120-240 bites/d.
7. **Handling.** At ~3 s per bite [J; the value in `Mättnad hos bottenbyten`]:
   - 1 200-3 500 bites/d is 1-3 h/d for a 180-g plaice. This does not bind.
   - A 1-kg fish at Cmax (29-42 g of bed prey a day) on 2-mg parts would need ~15 000-21 000 bites/d,
     i.e. 12-18 h/d. This binds.
   - Cod, the member large enough for that, does not crop in these data.

## Sources and coverage

| Source | Members | What it gives | Years, areas | Files |
|---|---|---|---|---|
| ICES Stomach Content Database (download on disk) | cod 1 951 records (3 283 fish), haddock 320 (564), long rough dab 109 pooled (869), plaice 1 277 (1 280) | Count, wet weight, digestion stage per prey row | cod 1981-2025, haddock 1982 + 2025, LRD 1991, plaice 2024; NNS, CSNS, Kattegat, Skagerrak; Sound/Belts out | `../Födonivå och mättnad i fält/data/A_ices_stomach/all` |
| DAPSTOM (Cefas) | all seven members | Minimum number of individuals per prey taxon; no weights | 1885-2009, IVa-c and SD21 | `data/dapstom/dapstom_<SP>.csv` |

The ICES data hold no dab, witch or lemon sole in the region. The 2023 SE IBTS Q1 cod (457 records) have
no prey rows and drop out.

Member weights are the long-run GOV biomass shares from `../Fiskgrupper i rutan/benthivores/scripts/group_weights.py`:
haddock 0.386, cod 0.314, LRD 0.126, dab 0.045, plaice 0.038, witch 0.017, lemon sole 0.009. Each group
value is renormalised over the members that carry data for it. These are biomass weights, not bed-intake
weights: cod eats mostly decapods, so an intake weighting would lower cod's share further.

## Methods

### ICES (`scripts/ices_parts.py`)

Parts are not flagged in the database, so each bed-prey row goes into one of three bins:

- **uncounted**: weighed, but with no count. These are fragments with no countable disc, hinge or head.
- **small**: counted, but the mass per item is below a whole-animal floor [J]. The floors are ophiuroid
  10 mg, bivalve 5 mg and polychaete 5 mg, also run at x0.5 and x2.
- **whole**: everything else.

The control decides whether "uncounted" means cropped. For each predator x cruise, the uncounted share of
soft-class mass is compared with the uncounted share of whole-swallowed crustaceans (amphipods, cumaceans,
isopods, mysids, decapods). Uncounted mass enters the brackets net of its own cruise's control:
mass x (1 - control). Table 3 in `tables/ices_parts_stdout.txt` gives the control by cruise; table 6d
gives it by digestion stage.

| Cruise (plaice) | Soft classes uncounted | Crustaceans uncounted | Excess |
|---|---|---|---|
| SE 2024 IBTS Q3 (Kattegat/Skagerrak, 869 soft rows) | 0.947 | 0.026 | 0.92 |
| SE 2024 IBTS Q1 | 0.967 | 0.000 | 0.97 |
| DK 2024 (CSNS) | 0.537 | 0.000 | 0.54 |
| DE 2024 Q1 / Q3 | 0.26 / 0.12 | 0.07 / 0.00 | 0.19 / 0.12 |
| NL 2024 | 0.000 (parts counted as items, see below) | 0.000 | 0 |
| NO 2024 Q3, NO 2025 Q1 (haddock) | 1.00 | 1.00 / 0.98 | ~0: no information |

Within the SE 2024 Q3 plaice stomachs, the share of rows counted at each digestion stage (stage 1 /
stage 2) is:

| Class | Stage 1 | Stage 2 | Reading |
|---|---|---|---|
| Crustaceans (control) | 1.00 | 0.96 | Digestion does not stop an analyst counting a crustacean |
| Ophiuroids | 0.17 (156 rows) | 0.00 (186 rows) | A disc would be counted had one been there: the uncounted mass is arms with no disc [D/J]. The counted ophiuroids weigh 150-200 mg each (whole animals). |
| Bivalves | 0.53 | 0.02 | The polychaete pattern, not the ophiuroid one. 20 % of the uncounted bivalve mass sits in stomachs noted "broken shells". It may be siphons and feet or crushed small bivalves (DAPSTOM records plaice bivalves in thousands of individuals), so it is kept out of the arms reading. |
| Polychaetes | 0.72 | 0.11 | Tails and heads, or worms broken by digestion. Polychaetes enter the upper bracket and the fragment reading only. |

The ICES code list for DigestionStage was not checked. The 1981 manual's codes are 0 pristine, 1 partly
digested, 2 skeletal remains (`../Vitlingens fiskbyten/data/step2_lit/stomachs/vliz_278195.txt`). 73 % of
plaice uncounted ophiuroid mass is stage 2. Ossicle residue may stay longer than 0.5-1 d and inflate the
rate, so every plaice number is also given from stage-0/1 mass alone as a lower bracket.

**Mass brackets** (table 4):

- **lo**: counted-small ophiuroids and bivalves.
- **arms**: lo + net uncounted ophiuroid and unidentified-echinoderm mass.
- **arms, stage 0/1**: the same, from stage-0/1 mass only.
- **+ bivalves**: arms + net uncounted bivalve mass.
- **hi**: all small and uncounted soft-class mass, with no control.

**Part masses:**

| Part | Central | Range | Basis |
|---|---|---|---|
| Brittle-star arm piece | 2 mg | 0.5-10 mg | See the list below this table. |
| Bivalve siphon tip | 3 mg | 1-10 mg | The NL/DE counted plaice bivalve items under 10 mg have an item-weighted median of 3.3 mg [D]. The tip mass itself is [J]. |
| Polychaete fragment | 10 mg | 3-30 mg | [J]; "one or a few tailtip segments" per attack (de Vlas 1979 [S]) |

The brittle-star arm piece mass rests on four lines of evidence:

- Duineveld & Van Noort 1986 [A]: 0.84 g wet m-2 yr-1 = 420 arms gives 2.0 mg per arm cropped by dab
  (via `../Exponering av bottenbyten` and `../Bentos och torskfiskar`).
- The NL/DE plaice cruises count parts as items (table 4e). The counted ophiuroid items below 10 mg have
  an item-weighted median of 2.0 mg [D].
- 31 % of those rows sit at the 1-mg recording floor. All counted items have a median of 7 mg and a p75
  of 27 mg; that set includes whole juveniles and discs.
- Sköld et al. 1994 [F]: a 9.7-mm regenerate is 0.196 mg DW (DW = 0.01056 L^1.288), ~0.5 mg wet at
  DW/WW 0.4 [J].

**Item readings per stomach with prey** (tables 6, 6b, 6c):

| Reading | Content |
|---|---|
| counted | Counted bed items |
| S1 | counted + arm pieces from net stage-0/1 mass |
| A | counted + arm pieces from all net mass |
| B | A + siphon tips from net bivalve mass |
| C | B + polychaete fragments from net mass, Aphroditidae excluded |
| C_many | C at the lightest part masses |
| raw | counted + arms + fragments with no control. This is the conditional reading for haddock. |

**Per-stomach handling:**

- Pooled records (Number > 1) divide by Number and include any empties inside the pool. This includes
  the Norwegian 2025 haddock records marked Number = 2 although they carry one length and weight. Read as
  individuals, their per-stomach values would double.
- The Norwegian "Grouped weight" rows repeat one weight over a taxon's length-class rows. They are
  collapsed to one weight with the summed count (457 groups, all with identical weights).
- Predator mass is IndWgt (the DK 2023-25 cruises are in kg and are converted), else 0.01 L^3 [J].
- Resolution: the SE and DK cruises weigh to 0.01 g and the DE, NL and NO cruises to 0.001 g. Item
  masses of a few mg are resolved only in the latter.

### DAPSTOM (`scripts/dapstom_fetch.sh`, `scripts/dapstom_parts.py`)

- Fetched from the portal's JSON endpoints on 2026-12-01.
- All years and every division starting IV or III, plus SD21 (Kattegat; plaice only). Division labels
  are normalised.
- Prey classes come from the portal's "Prey group".
- Named parts are found by regex on prey names (SIPHON, ARM, FRAGMENT, TAIL, HEAD, PALP, FOOT, DISC).
- Items per stomach are the summed minimum number over individual non-empty stomachs. Pooled records
  are summed / Number of stomachs.

### Group (`scripts/group_weighting.py`)

Biomass-weighted means of the member values, renormalised over the covered members, in two haddock
branches.

## Results

### 1. Parts share of bed-prey wet mass (ICES) [D]

| Member | Bed g | Ophiuroid / bivalve / polychaete share of bed mass | Uncounted within each | lo / arms (stage 0/1) / + bivalves / hi |
|---|---|---|---|---|
| cod | 8 525 | 0.009 / 0.021 / 0.188 | 0.02 / 0.01 / 0.03 | 0.000 / 0.000 (0.000) / 0.000 / 0.007 |
| haddock | 654 | 0.333 / 0.006 / 0.379 | 0.84 / 0.22 / 0.94 | 0.000 / 0.005 (0.005) / 0.005 / 0.636 |
| long rough dab | 166 | 0.219 / 0.282 / 0.036 | 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| plaice, all | 1 001 | 0.502 / 0.189 / 0.165 | 0.95 / 0.86 / 0.74 | 0.000 / 0.482 (0.143) / 0.632 / 0.779 |
| plaice, Kattegat 25-40 / <25 cm | 250 / 93 | | | arms 0.68 / 0.81 (stage 0/1: 0.17 / 0.22); + bivalves 0.72 / 0.84 |
| plaice, Skagerrak <25 / 25-40 / >=40 cm | 90 / 294 / 103 | | | arms 0.44 / 0.40 / 0.57 (0.12-0.15); + bivalves 0.66 / 0.63 / 0.90 |
| plaice, CSNS (DE, NL, DK) | 122 | | | arms 0.11-0.17; + bivalves 0.27-0.36; hi 0.50-0.53 |
| plaice, inside the box (61 stomachs, SE IBTS 2024) | 275 | 0.57 / 0.36 / 0.07 | 0.95 / 1.00 / 0.82 | 0.000 / 0.529 (0.148) / 0.876 / 0.956 |

Group, biomass-weighted over cod, haddock, LRD and plaice (0.864 of 0.935):

| Reading | Group value |
|---|---|
| arms, stage 0/1 | 0.009 |
| arms | 0.024 |
| + bivalves | 0.030 |
| arms, haddock at [J] 0.33 | 0.17 (0.175 with bivalves) |
| hi | 0.32 |

### 2. Parts share of bed-prey items

- **Directly, where parts were counted as items.** In the 1-mg cruises (DE, NL), these shares of the
  counted plaice items lie below the floor (at x0.5 / x1 / x2) [D]:

  | Class | Below the floor | Median | n items |
  |---|---|---|---|
  | ophiuroids | 0.27 / 0.41 / 0.57 | 7 mg | 164 |
  | bivalves | 0.09 / 0.16 / 0.23 | 32 mg | 134 |
  | polychaetes | 0.20 / 0.27 / 0.39 | 16 mg | 207 |

  Cod and haddock have no counted soft items below the floors. A counted 1-10 mg brittle-star item can
  also be a juvenile.
- **With the net uncounted mass converted at the part masses** (readings A / B / C; table 6c) [D/J]:
  - plaice: 0.995-0.996 of bed items are parts
  - cod: 0.35-0.53, on < 1 % of the mass (a few grams of uncounted Kattegat echinoderm tissue at 2 mg each)
  - haddock: indeterminate, because its control nets the uncounted mass to ~0
  - long rough dab: 0

  Wherever parts occur, they dominate the item count because they are ~50-100x lighter than whole items.
- **DAPSTOM** (counts only):
  - The single programme that named parts: plaice, IVb, 1957 and 1958. "Mactridae (siphons)" were 81 of
    472 bivalve items in 1957 and 1 395 of 1 481 in 1958. Over 1950-99 that is 1 476 of 2 452 plaice
    bivalve items (0.60). Over all years it is 0.066 [D].
  - No other member or era names a part.
  - 83-100 % of bed-prey records carry a minimum number of 1 (`tables/dapstom_parts_stdout.txt` 3d).
    Elsewhere, parts were entered as the taxon at one individual, so DAPSTOM gives presence-level lower
    bounds, not bite counts.
  - Razor clams (Ensis, Cultellus, Phaxas; siphon tips or feet in flatfish, but also spat) are 0.08-0.29
    of the bivalve records [J: not counted as parts].

### 3. Mass per counted item, mg wet, item-weighted median / p90 (ICES) [D]

| Class | Plaice | Plaice, 1-mg cruises (median) | Cod | Haddock | LRD | All four |
|---|---|---|---|---|---|---|
| ophiuroid | 59 / 238 | 14 (DE/NL rows: 7) | 211 / 1 529 | 150 / 152 (whole Ophiothrix) | 89 / 137 | 142 / 275 |
| bivalve | 53 / 463 | 32 (DE/NL rows: 24) | 1 083 / 4 830 | 120 / 490 | 1 918 / 2 937 | 120 / 2 429 |
| polychaete | 32 / 210 | 16 | 545 / 7 590 | 150 / 845 | 35 / 266 | 135 / 4 625 |
| small crustacean | 10 / 25 | 4 | 13 / 98 | 15 / 15 | 150 | 12 / 98 |
| decapod | 30 / 290 | 34 | 521 / 5 414 | 483 / 782 | 120 / 405 | 419 / 4 800 |
| part (assumed) | arm 2 (0.5-10), siphon 3 (1-10), fragment 10 (3-30) | | | | | |

The SE and DK cruises cannot record below 10 mg. Their small items are therefore stored at >= 10 mg,
which biases the all-cruise medians upward.

### 4. Bed items per stomach with prey, and bites per day

Residence time: 0.5-1 d [J]. dos Santos & Jobling 1995 [F] give alpha ~30 h for Arenicola meals in cod,
against 58-88 h for fish (via `../Magtömning och energitak`). A few-mg piece leaves at least as fast as
its meal; calcite may slow ophiuroid and bivalve remains.

| Member (median W) | Counted (ICES) | DAPSTOM min. number (mean / p90) | With parts: S1 / C (C_many) | Bites/d (reading C) |
|---|---|---|---|---|
| cod (204 g) | 1.7 | 2.5 / 7 | 2.2 / 3.6 (8.6) | 4-7 |
| haddock (355 g) | 0.3 (nothing counted) | 1.7 / 3 | net: 3.2 / 4.9; raw: 241 | 5-10 net; 240-480 raw |
| haddock >= 40 cm (800 g), raw | 0 | | 377 arms + 168 fragments (raw) | 550-1 100 raw |
| long rough dab (80 g, n 15) | 6.9 | 1.2 / 2.6 | 6.9 | 7-14 |
| plaice (140 g) | 1.15 | 1.55 / 2 | 57 / 237 (902) | 240-470 |
| plaice 25-40 cm, Kattegat / Skagerrak (252 g) | 1.0 / 2.2 | | 340 / 1 474; 184 / 883 | 900-2 900 (C); 180-680 (S1) |
| plaice inside the box (180 g) | 2.3 | | 337 / 1 743 (6 427); arms alone 1 197 (241-4 779) | 1 200-3 500 (A-C); 340-670 (S1) |
| dab, witch, lemon sole | - | 1.3, 0.86, 0.86 / 2 | no mass data | - |
| **group, branch 1** | 1.8 | 1.85 / 4.2 (all seven) | 5.7 / 15 (52) | 15-30 |
| **group, branch 2** (haddock raw) | | | 112 / 120 (151) | 120-240 |

Implied bed ration (stomach bed mass / residence; table 6b):

| Group | All stomach mass (% BW/d) | Without stage-2 remains (% BW/d) |
|---|---|---|
| plaice, Kattegat / Skagerrak | 1.0-2.7 | 0.3-0.9 |
| plaice, box | 1.4-2.8 | 0.4-0.8 |
| cod | 0.4-1.6 (one class, 25 Skagerrak cod: 1.4-2.9) | |
| haddock | 0.45-1.1 | |

The benthivore Cmax of ~108 kJ/kg/d is ~2.9-4.2 % BW/d of bed prey at E 2.6-3.75 kJ/g.

## What this means for a handling ceiling (J)

- **The member that crops in the data is plaice.** It is a small member (weight 0.038), and at 150-250 g
  its bite rate is not limiting: ~600-3 500/d, at most ~1 per 12 s over a 12-h day.
- **The group number hinges on haddock (0.386).** Its stomachs hold the same classes as cropping plaice,
  but no haddock cruise separates arms from discs.
  - Branch 1 (haddock by its data): ~15-30 bites/d per fish.
  - Branch 2 (haddock crops as cited): ~120-240 bites/d per fish of ~200-350 g, and ~550-1 100 for
    800-g haddock.
- **Cod, the largest fish, does not crop.** It takes counted whole items of ~0.5 g. A handling ceiling
  for parts therefore misses the members large enough for it to bind, except haddock in branch 2.
- **The ceiling scales with predator mass.** At 3 s per bite [J], a 1-kg fish at Cmax on 2-mg parts would
  need ~15 000-21 000 bites, or 12-18 h/d. The data reach no further than ~250-g plaice and ~800-g haddock
  (raw), and do not say whether large fish take larger pieces.

## Limits

- Parts are inferred, not flagged. The inference rests on one strong control (SE 2024 plaice, inside and
  near the box; it holds for ophiuroids, not for bivalves or polychaetes) and on the DAPSTOM 1957-58
  siphon records. Elsewhere it depends on each cruise's counting convention.
- Haddock is unresolved from data. Its parts share needs a cruise that counts crustaceans but not
  ophiuroids, or Mattson 1992 in full (not read).
- Dab, the member with the literature's arm-cropping record (Duineveld & Van Noort 1986 [A]; Kaiser &
  Ramsay 1997 [F]: dab "graze the exposed arms, while leaving the oral disc intact"), has no mass data
  here.
- Stage-2 ophiuroid mass (73 % of the plaice arm mass) carries a factor ~3.5 between readings S1 and A.
  The current ICES DigestionStage codes were not checked against the vocabulary.
- Part masses: the arm piece has two independent anchors (2.0 mg each). The siphon tip has one data
  anchor (3.3 mg), and the fragment mass is [J]. Item counts scale inversely with them (x0.2-x4 over the
  ranges).
- Residence time is [J] and the same for all classes. Longer residence (calcite) means fewer bites per
  day.
- The ICES plaice data are one year (2024). Cod in "Kattegat" includes 20-m fish from the northern Sound
  (55.85 N, 12.7 E falls in `area_of`'s Kattegat). Long rough dab is one 1991 pooled programme.
- The SE and DK weight resolution (0.01 g) hides few-mg items.
- DAPSTOM minimum numbers are presence-level for 83-100 % of records.

## Files

- `scripts/dapstom_fetch.sh`: portal metadata and CSV download.
- `scripts/dapstom_parts.py`: writes `tables/dapstom_parts_stdout.txt`, `dapstom_named_parts.csv` and
  `dapstom_items_per_stomach.csv`.
- `scripts/ices_parts.py`: writes `tables/ices_parts_stdout.txt`, `ices_bed_mass_bins.csv`,
  `ices_parts_mass_brackets.csv`, `ices_uncounted_by_cruise.csv`, `ices_item_mass.csv`,
  `ices_per_stomach.csv`, `ices_items_per_stomach.csv` and `ices_items_group_reading.csv`.
- `scripts/group_weighting.py`: writes `tables/group_weighting_stdout.txt`.
- `data/dapstom/`: downloads. `data/worms/`: WoRMS records for prey AphiaIDs missing from the Q3 file.
  See `data/README.txt`.
- `tables/handling_ceiling_stdout.txt` and `tables/model_effect_stdout.txt` are not from this analysis.
