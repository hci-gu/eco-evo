# Handling ceiling for bed prey (benthivorous fish)

**Question.** Is there a handling (bite-rate) ceiling below the digestive Cmax for the benthivore group?
Many bed-prey "items" are cropped parts of a few mg. Jeschke et al. 2002 give the intake ceiling as
1/max(b, c), where b is the digestion time and c the handling time per unit food.

**Scope.** This note replaces the JUDGED inputs of the earlier estimate with measured ones. The
earlier estimate is `../Mättnad hos bottenbyten/tables/Q2Q3_notes.txt` section 6 and
`Q3_item_handling_stdout.txt`; it assumed 3 s per bite, 2 mg arm tips and 1-10 mg siphon tips.

**Files.**
- Script: `scripts/handling_ceiling.py`; output: `tables/handling_ceiling_stdout.txt`.
- Downloads: `papers/` (one directory per source; Holmes and Sasaki figure pages rendered to `img/`).

**Grades.**
- [F] full text read
- [A] abstract only
- [S] secondary (the citing source is named)
- [D] derived here
- [J] judgement

**Model inputs.** Group Cmax 104.7 kJ/kg/d at 7.4 C; infauna 2.6 kJ/g wet. That gives 40.3 g wet per kg
per day at Cmax: 4.0 / 20.1 / 80.5 g/d at 0.1 / 0.5 / 2 kg. Cmax per kg is held constant over fish
mass, as in the model. A real mass exponent of about -0.25 would make the 2 kg need ~0.6x and the 0.1 kg
need ~1.3x the values used here [J]. That is enough to flip the borderline 2 kg results below.

## 1. Evidence table

### 1a. Handling time and bite rate (question 1)

| # | Source | Fish, size, T | Prey | Measured value | Grade |
|---|---|---|---|---|---|
| 1 | Holmes 1979, PhD thesis, Stirling (`papers/holmes_thesis`), Table 2, Table 33, Appendix 2 | Plaice 10.4 cm TL (9.8-11.1), flounder 10.3, sole 18.1. Lab, 15 ± 1 C, 30-min sessions, 50 prey per 0.26 m2 (~190 m-2), constantly re-stocked | Enchytraeid worms laid on sand ("browsed", 100 % capture; mass not given, ~1-5 mg [J]); Corophium | **Pure handling (Lunge + Bite + Chew) per item [D]:** plaice 6.8 s (worms) and 8.5 s (Corophium); flounder 2.6 and 7.7 s; sole 3.3 s (worms). Bite is logged at 1 s per successful bite, so the Bite total = the number of bites. **Median attack interval:** plaice 8 s (worms) / 21 s (Corophium), flounder 7 / 18 s, sole 12 s; means 16 / 56, 40 / 56, 30 s. **Session time per item:** plaice 17.7 s (worms). Handling took 0.38 of the session for plaice on worms and 0.06-0.14 in the other trials; the rest was pauses (26 %), burying (15 %) and turning. Only plaice is a group member; flounder and sole are not. | F (D per item) |
| 2 | Holmes 1979, text p. 107 and p. 35 | as above | as above | "worms required less hunting, being 'browsed', rather than chased". Plaice use a body arch "well-suited to 'browsing' on sedentary worms that were partly emerged from the sand". The thesis names polychaete tentacles and bivalve siphons as the natural food of young pleuronectids, but did not test them. | F |
| 3 | Sasaki et al. 2002, Fish Sci 68:104 (`papers/sasaki2002`), Table 1 | Juvenile stone flounder *Platichthys bicoloratus*, 16-43 mm SL, 0.08-1.5 g; field at 12-18 C | *Nuttallia olivacea* siphon tips | **Bites per day:** 56 siphon tips/d per juvenile, March to early July (40-90 per half-month). If the whole ration were siphon tips, 86-132 tips/d. Ration 7.6-19.7 % BW/d, derived from growth through their lab regressions. Season total 6375 tips = 6.21 g. | F |
| 4 | Moreira 1995 via Lees 2024 | Black-headed gull (bird, contrast only) | Scrobicularia siphons 6.5-32 mm | 7.9-17.0 siphons per minute | S |

Footnote to #1: Table 2 lists 5 plaice-worm sessions, but the Appendix 2 total is 10 800 s (6 × 30
min). The per-item values use the Appendix totals.

### 1b. Bite mass (question 2)

| # | Source | Fish, size, T | Prey | Measured value | Grade |
|---|---|---|---|---|---|
| 5 | Sasaki et al. 2002, Fig. 3 / eq. 3 | as #3 | *Nuttallia* siphon tips | **Mean fresh mass per piece in stomachs:** Wp = 1.23 exp[-41.4 exp(-0.165 L)] mg (n 150 stomachs). That is 0.155 mg at 16 mm SL and 1.18 mg at 41 mm, with an asymptote of 1.23 mg; single stomachs reach ~2 mg (outliers 2.4-3). "The mean loss at each cropping was approximately 1 mg". Pieces are "< 0.2 % of the soft bodyweight of clams measuring 30 mm". Prey side: a clam was cropped 25.8 times (22.1 mg) per season = 0.86 mg per crop. | F |
| 6 | Tomiyama et al. 2004, Fish Sci 70:531 (`papers/tomiyama2004`) | 74 age-0 (15.7-53.3 mm SL) and 6 age-1 (96.5-152.6 mm SL) stone flounder | *Nuttallia* siphon tips | **Tip size:** age 0 1.43 × 1.33 mm (width × length), age 1 2.60 × 3.71 mm. Tip width rises with fish SL (rs 0.75, n 912). Age-1 tips are ~9x the age-0 volume, i.e. ~10 mg if age-0 ≈ 1 mg [D]. **Count:** age-1 stomachs held 187 / 6 = 31 measured tips each; 274 juveniles held 3919 tips (14 per stomach). Measured tips only, so lower bounds. | F (D for mass) |
| 7 | Arrighetti et al. 2005 via Lees 2024 | Electric ray *Discopyge* | *Amiantis* siphon tips | 5921 tips = 85.5 g wet → **14.4 mg per tip** [D]; 95.5 tips per ray stomach | S |
| 8 | Duineveld & van Noort 1986, Neth J Sea Res 20:85 (abstract) | Dab (size not in the abstract), Oyster Ground, southern North Sea | *Amphiura filiformis* arms | 0.84 g wet per m2 per yr = 420 arms → **2.0 mg wet per cropped arm** [D]. 20 % of all arms carry a recent distal regeneration. | A |
| 9 | de Vlas 1979b via Lees 2024 | Juvenile plaice and flounder, Balgzand | *Arenicola* tail segments | **Mass per nip [D]:** 120 mg AFDW per worm per yr cropped, at 2.2-3.8 nips per worm per month and "one or a few tail segments per attack". Over Mar-Dec that is 3.2-5.5 mg AFDW per nip, i.e. 21-37 mg wet at AFDW:wet 0.15 [J]. | S (D) |
| 10 | Trevallion 1971 via Lees 2024 | 0-group plaice, Loch Ewe | *Tellina tenuis* siphons | Siphon regeneration 0.3 mg dry per clam per week, i.e. the supply rate per clam | S |
| 11 | ICES stomach DB, box (earlier note, `Q3_ices_items_stdout.txt`) | Plaice (mean 128 g), cod (321 g), LRD | All benthic items | **Median wet mass per counted item:** plaice ophiuroid 16 mg, polychaete 30 mg, bivalve 45 mg; LRD ophiuroid 58 mg; cod ophiuroid 128 mg, polychaete 1083 mg. **Items per non-empty stomach:** 1.1-1.5. The DB has no prey-part field: an arm and a whole animal cannot be told apart. | D |

### 1c. Diet share of cropped parts (question 3)

| # | Source | Fish, size, T | Prey | Measured value | Grade |
|---|---|---|---|---|---|
| 12 | ICES DB 2000+ by member (`../Fiskgrupper i rutan/benthivores/tables/ices_benth_diet_taxa.csv`) | Haddock NNS 2025 (755 g of prey); plaice box / Skagerrak / Kattegat; cod | Diet by mass | **Haddock:** polychaetes 30.8 %, ophiuroids 24.1 %. The identified haddock ophiuroids are whole *Ophiothrix* (240 counted items, 35.6 g); most of the ophiuroid mass is unidentified "Ophiuroidea". **Plaice:** ophiuroids 57 / 47 / 75 %, bivalves 36 / 26 / 3 %, polychaetes 7 / 15 / 8 % (box / Skagerrak / Kattegat). **Cod:** bed infauna 3-12 %, mostly whole *Aphrodita*. | D |
| 13 | Mattson 1992 (Sarsia 77:33) abstract; Sköld et al. 1994 citing Mattson | Haddock, Norwegian west coast | Ophiuroids | Haddock target "the entire fraction of small to medium-sized endobenthos, and secondarily ... ophiuroids". Haddock crop arms and do "not generally consume the entire brittle star". Prey size and feeding depth rise with fish size. | A / S (earlier note) |
| 14 | Kaiser & Ramsay 1997, MEPS 152:307 (`papers/kaiser1997`) | Dab 18.4-19.6 cm, Irish Sea, 40 m | *Amphiura* | Dab normally "graze the exposed arms, while leaving the oral disc intact". Before trawling, arms were in < 15 % of stomachs. After a beam trawl exposed whole animals, dab "ate large numbers of the oral discs" and the stomach-content index rose. | F |
| 15 | de Vlas 1979a via Lees 2024 | Juvenile plaice and flounder, Wadden Sea | All | **Plaice:** 5.6 g wet m-2 yr-1, of which 36 % was regenerable parts (siphon tips, tails, palps, heads). **Flounder:** 0.9 g, 12 % regenerable. "About one-third of the total food intake" was cropped parts. | S |
| 16 | Edwards & Steele 1968 via Lees 2024 | 0-group plaice and dab, Loch Ewe | *Tellina* siphons, polychaete palps | Plaice took mainly *Tellina* siphons; dab took mainly polychaete palps. As the fish grew, both shifted to whole polychaetes, amphipods and cumaceans. | S |
| 17 | de Raedemaecker et al. 2011, JMBA 91:1215 (`papers/vliz236758`) | Plaice 70-90 mm TL, Irish beaches | Siphons | Siphons typified the diet on 3 of 6 beach-years: 7.5-17.3 siphons per gut on average, 72-92 % of within-group similarity. | F |

### 1d. Maximum feeding on cropped prey (question 4) and field limitation (question 5)

| # | Source | Fish, size, T | Prey | Measured value | Grade |
|---|---|---|---|---|---|
| 18 | Sasaki et al. 2002, Fig. 2 (`papers/sasaki2002/img`) | Stone flounder 22 mm SL at 12 C (n 32), 34 mm at 18 C (n 30) | Pre-cut frozen siphon pieces, rations 1-15 % BW and excess | **Highest observed daily intake on siphon tissue (read off the figure):** ~32 % BW/d at 12 C and ~24 % at 18 C. Maintenance 3.78 / 5.36 %; gross efficiency 0.23 / 0.35. The pieces were cut by hand, so this is the digestion-limited ceiling on siphon food. **Field rations [D]:** 19.3 % (March) and 7.6 % (late June), i.e. ~0.6 and ~0.3 of those maxima. These are not independent, because the field ration is derived from growth through the same regressions. No measurement of maximum intake by cropping was found. | F (D) |
| 19 | Ende et al. 2018, Aquat Living Resour (abstract; full text 403) | Common sole 100 g and 300 g, 48 h | Buried *Alitta virens* (whole worms) at 80-650 m-2 | 100 g sole "reached satiety ... at nearly every prey density". In 300 g sole intake rose **linearly with density** and they "did not reach satiation rates even at highest prey densities". | A |

## 2. What the measurements change

**1. Measured handling time per item reproduces the earlier 3 s; the temperature factor is judged.**
- The measured pure handling of a small soft item is 3.3 s (2.6-6.8) at 15 C, from 10-18 cm flatfish on worms. That reproduces the earlier judged 3 s: fixed 2 mg arm tips need 37 h/d at 2 kg (earlier 34).
- Plaice, the only group member measured, takes 6.8 s: about 2x the central hours (76 h/d at 2 kg).
- The 7.4 C values (3.5 / 5.7 / 13.6 s) apply a Q10 of 1.5-2.5 [J] and multiply the hours by 1.36-2.01.
- No handling of a retracting part was measured: Holmes' worms could not withdraw, so a strike failure p would add a factor 1/p.

**2. Bite mass scales with fish size, up to a cap set by the prey.**
- **Siphon tips (stone flounder).** The piece mass rose ~8x (0.155 → 1.18 mg) while the fish grew ~14x (0.106 → 1.46 g). The count needed therefore stayed at 90-130 bites per day.
  - At ~40 mm SL the piece mass levels off at 1.23 mg; the fish then needs larger clams. Age-1 fish (10-15 cm) took tips of ~10 mg [D].
- **Amphiura arms.** The only measured arm piece is 2 mg (dab). The exposed tip caps the crop at about 3-9 mg [J].
- **The box's bivalves are mostly the small *Abra nitida*.** Siphons available to large fish are probably at the low end, so the scaled siphon value at 2 kg (15 mg) is optimistic [J].

**3. Item counts per stomach confirm the scale.**
- Plaice: 7.5-17 siphons per gut (7-9 cm). Stone flounder: 14 tips per stomach (age 0) and ≥ 31 (age 1, 10-15 cm).
- A 2 kg fish at Cmax would need thousands of 2-6 mg pieces per day.

## 3. Computation (scripts/handling_ceiling.py; tables/handling_ceiling_stdout.txt)

**Method.**
- Bites per day at Cmax: N = 40.3 g/kg/d × M / m.
- Handling hours per day: N × t / 3600, with t = 5.7 s (central) at 7.4 C, i.e. measured 3.3 s × Q10 factor 1.69 [J].
- Range columns: (high mass, low t) to (low mass, high t).
- ceil/Cmax = 24 h / handling hours: the multiple of Cmax that pure handling on that item alone would allow with round-the-clock foraging. Halve it for 12 h foraging.
- The t sensitivity is in section 2b of the output: at 15 C with no temperature factor, divide every hour value by 1.69; for plaice alone, multiply by 2.0.

**Two bite-mass scenarios.**
- **Fixed:** the measured small-fish mass held at every fish size, as in the earlier note.
- **Scaled:** the mass rises with fish size up to the prey cap. Arms 2 / 4 / 6 mg [A→J]; siphon tips 10 / 15 / 15 mg [F, D → J]; palps and heads 0.5 / 1 / 2 mg [J].

| Item class | M kg | Fixed: mg | bites/d | handling h/d (range) | ceil/Cmax | Scaled: mg | bites/d | handling h/d (range) | ceil/Cmax |
|---|---|---|---|---|---|---|---|---|---|
| Arm tip | 0.1 | 2.0 | 2 013 | 3.2 (0.8-15) | 7.6 | 2 | 2 013 | 3.2 (0.8-15) | 7.6 |
| Arm tip | 0.5 | 2.0 | 10 067 | 15.8 (3.9-76) | 1.5 | 4 | 5 034 | 7.9 (2.2-38) | 3.0 |
| Arm tip | 2.0 | 2.0 | 40 269 | 63 (16-303) | 0.38 | 6 | 13 423 | 21 (8.7-101) | 1.14 |
| Siphon tip | 0.1 | 1.2 | 3 356 | 5.3 (3.3-95) | 4.6 | 10 | 403 | 0.6 (0.3-3.0) | 38 |
| Siphon tip | 0.5 | 1.2 | 16 779 | 26 (16-474) | 0.91 | 15 | 1 342 | 2.1 (0.7-15) | 11 |
| Siphon tip | 2.0 | 1.2 | 67 115 | 105 (65-1896) | 0.23 | 15 | 5 369 | 8.4 (2.6-152) | 2.9 |
| Palp / head [J mass] | 0.1 / 0.5 / 2 | 0.5 | 8k / 40k / 161k | 13 / 63 / 253 | 1.9 / 0.38 / 0.09 | 0.5 / 1 / 2 | 8k / 20k / 40k | 13 / 32 / 63 | 1.9 / 0.76 / 0.38 |
| Lugworm-type tail nip | 0.1 / 0.5 / 2 | 28 | 144 / 719 / 2 876 | 0.2 / 1.1 / 4.5 | 106 / 21 / 5.3 | same | | | |
| Whole small polychaete | 0.1 / 0.5 / 2 | 30 | 134 / 671 / 2 685 | 0.2 / 1.1 / 4.2 | 114 / 23 / 5.7 | 30 / 64 / 410 | 134 / 315 / 196 | 0.2 / 0.5 / 0.3 | 114 / 49 / 78 |
| Whole ophiuroid | 0.1 / 0.5 / 2 | 16 | 252 / 1 258 / 5 034 | 0.4 / 2.0 / 7.9 | 61 / 12 / 3.0 | 16 / 58 / 128 | 252 / 347 / 629 | 0.4 / 0.5 / 1.0 | 61 / 44 / 24 |

**Group weighting** (section 3 of the output; member weights from the long-run GOV shares).
- Cropped parts as a share of each member's diet mass [J on D/S]:
  - haddock 0.12 (0.05-0.30); 0.25-0.30 if every ophiuroid gram is an arm
  - cod 0.01 (0-0.05)
  - long rough dab 0.05 (0-0.20)
  - dab 0.25 (0.10-0.50)
  - plaice 0.40 (0.20-0.60)
  - witch 0.20 (0.10-0.30)
  - lemon sole 0.45 (0.30-0.60)
  - others 0.05 (0-0.10)
- **Biomass-weighted, the group share is 0.09 (0.04-0.22) of the whole diet.** Haddock carries about half of it. The haddock arm-versus-disc split is the largest uncertainty, because the ICES DB cannot resolve parts.

**Mixed-diet handling at Cmax** (section 4 of the output; central t at 7.4 C). Parts are mixed as arms 0.5, siphons 0.3, palps 0.2 [J]. Each cell is the share-weighted sum of the item hours.

| M kg | Fixed: group f 0.09 | Fixed: cropper f 0.4 | Scaled: group f 0.09 | Scaled: cropper f 0.4 | Lab cycle (×5.3), scaled: group / cropper | Lab cycle (×5.3), fixed: group / cropper |
|---|---|---|---|---|---|---|
| 0.1 | 0.8 h/d | 2.5 | 0.7 | 1.9 | 3.6 / 10 | 4.3 / 13 |
| 0.5 | 4.0 | 12.3 | 1.5 | 4.7 | 7.9 / 25 | 21 / 65 |
| 2.0 | 16.1 | 49 | 3.0 | 10.7 | 16 / 57 | 85 / 260 |

**Field check** (section 5 of the output; Sasaki et al. 2002 [F]).
- A 0.1-1.5 g stone flounder covered a 7.6-19 % BW/d ration with ~90-130 tips/d. That is 5-15 min of handling per day at 15 C.
- Handling does not bind for juveniles, because their bite mass scales with their body. It can only bind once bite mass hits the prey-side cap while the fish keeps growing.

## 4. Reading

**1. The verdict depends on whether bite mass scales with fish size.**
- **Fixed mass (the earlier assumption):** 2 mg arm tips need 37 h/d of handling at 2 kg at the measured 15 C time; that is 63 h/d with the judged Q10, and 76-128 h/d for plaice alone. Siphon tips at the juvenile 1.2 mg are worse still.
- **Prey-capped scaling:** arm tips still exceed 24 h at 2 kg (21 h/d at 7.4 C, 12 h/d at 15 C; ceiling 1.1x Cmax at 24 h, 0.57x at 12 h). For a 0.5 kg fish they bind only if it forages under ~8 h/d.
- Siphon tips do not bind below 2 kg once the fish can crop 10-15 mg tips.
- Whole items (polychaetes, ophiuroids, bivalves of 16-400 mg) never bind: 1 h/d or less in the scaled case.

**2. At group level, pure handling cannot explain field feeding at 0.1-0.5 of Cmax.**
- With the biomass-weighted 9 % cropped share, pure handling takes 0.7-3 h/d at Cmax (scaled), so the handling ceiling is 8-34x Cmax at 24 h and 4-17x at 12 h.
- With fixed masses it takes 0.8 / 4.0 / 16 h/d at 0.1 / 0.5 / 2 kg. Only the 2 kg fish under a 12 h day is then limited, to 0.75x Cmax.
- A cropping specialist (plaice/dab-like f 0.4) needs 12 h/d at 0.5 kg with fixed masses, but 4.7 h/d scaled.
- Handling can therefore cap the cropped PART of the diet (as the earlier note said), not the group's whole ration.

**3. With the lab cycle in place of pure handling, the group still stays near Cmax.**
- In Holmes's sessions, pure handling was only 6-38 % of a feeding session even at ~190 easy prey per m2. The cycle per item was 17.7 s (plaice) to 41 s (flounder) at 15 C.
- With that cycle and scaled masses, the group needs 3.6 / 7.9 / 16 h/d at 0.1 / 0.5 / 2 kg. At 2 kg that is 1.5x Cmax over 24 h and 0.76x over 12 h, not the 0.1-0.5 Cmax range.
- Only a cropper reaches 0.1-0.5 Cmax with the cycle: 25 h/d at 0.5 kg, 57 h/d at 2 kg, i.e. 0.42x Cmax at 24 h and 0.21x at 12 h. The fixed-mass group gets there too (85 h/d at 2 kg).
- But the cycle contains search and pauses, which are not Jeschke's c. In the model they belong to the attack rate and the time budget, not to h.

**4. Direction in the model (J): handling-limitation raises h only on the parts.**
- It does that through the item mass, h_part = t / m per tonne, and leaves whole-item pairs on h = E / Cmax.
- How much a single infauna pair's mass-weighted handling term lowers the ceiling depends on whether handling and digestion overlap:
  - **Jeschke's SSS form (they overlap):** the ceiling is 1/max(b, c), so it falls only where the mixed-diet handling hours exceed the foraging hours. With the scaled values that never happens, not even for a 2 kg cropper at 12 h (10.7 h/d). With fixed values the group binds only at 2 kg under a 12 h day.
  - **Additive Holling form:** the ceiling falls by a factor 1 / (1 + hours/24). That is 3 / 6 / 11 % (scaled) or 3 / 14 / 40 % (fixed) at 0.1 / 0.5 / 2 kg for the group share.

**5. Field evidence for handling-limitation is suggestive, not decisive.**
- Kaiser & Ramsay: dab switched to discs and the stomach index rose once trawling exposed whole animals. That fits handling-limitation or exposure-limitation; the two cannot be separated.
- Ende et al.: 300 g sole were not satiated on buried ragworm even at 650 m-2, while 100 g sole were. Larger fish were limited by extraction or search, not by digestion. These were whole worms [A].
- Sasaki: juveniles are not handling-limited.
- No North Sea benthivore study closes bite mass × bite rate × feeding time against a field ration.

## 5. Gaps

1. **Handling per cropped part.** No time per arm crop, siphon nip or palp bite exists for any member; the transfer from enchytraeids is [J].
   - No strike success on retracting parts was found.
   - Plaice is the only member with a measured handling time.
2. **Bite mass of large fish (> 15 cm).** No measurement for haddock, cod, adult plaice or dab on Amphiura arms or *Abra* siphons.
   - The 2 mg arm piece is one derived value from an abstract. The scaled values at 0.5-2 kg are [J], and they decide the verdict.
3. **Palp and head masses.** None measured. That class dominates the parts' hours (section 4 of the output), so its J mass matters.
4. **Arm vs disc in haddock stomachs.** The ICES DB has no part field. Haddock carry ~half of the group's cropped share, and the range runs from 0.05 to 0.30 of their diet.
5. **Maximum intake by cropping** (as opposed to pre-cut pieces). Not found. Sasaki Fig. 2 gives only the digestion-limited ceiling on siphon tissue (~24-32 % BW/d in 0.1-0.5 g fish).
6. **Temperature of handling.** The Q10 1.5-2.5 applied to motor and handling time is [J]; no flatfish handling time was measured at 5-10 C.
7. **Field time budget.** No in situ foraging-hours estimate exists for adult haddock, plaice or dab. The decision between pure handling (section 4, point 2) and the lab cycle (point 3) needs it.
8. **Cmax allometry.** A constant per-kg Cmax overstates the 2 kg need by ~1.6x [J]; the borderline 2 kg arm-tip result (21 h/d) is sensitive to it.

**Papers that need a user fetch** (closed, or the site refused the default client):
- de Vlas 1979a, Neth J Sea Res 13:117, doi:10.1016/0077-7579(79)90037-1. Plaice/flounder intake and the regenerable share.
- de Vlas 1979b, Neth J Sea Res 13:362, doi:10.1016/0077-7579(79)90012-7. Lugworm tail nips: mass per nip.
- de Vlas 1985, Neth J Sea Res 19:147. Macoma siphon tips: mass per nip, nips per day.
- Duineveld & van Noort 1986, doi:10.1016/0077-7579(86)90064-5. Full text: arm piece size, dab size and stomachs.
- Edwards, Steele & Trevallion 1970, J Exp Mar Biol Ecol 4:156 (Loch Ewe III). Plaice on *Tellina* siphons in enclosures: possibly a maximum feeding rate by cropping (question 4).
- Trevallion 1971, J Exp Mar Biol Ecol 7:95.
- Peterson & Quammen 1982, J Exp Mar Biol Ecol 63:249.
- Mattson 1992, Sarsia 77:33, doi:10.1080/00364827.1992.10413490. Haddock: arms vs discs.
- Sköld, Loo & Rosenberg 1994, MEPS 103:81. Arm regeneration mass.
- Bowmer & Keegan 1983; Munday 1993 (*A. chiajei*: 33.5 mm regenerated arm per individual in 21 months, via Lees).
- Ende et al. 2018, Aquat Living Resour, doi:10.1051/alr/2018004. Open access but HTTP 403 to this client.
- Holmes & Gibson 1983, Anim Behav 31:1244. The published version of the thesis data.
- Grant & Brown 1998, Can J Fish Aquat Sci 55:1307 (juvenile cod bite rates). The MUN thesis PDF was refused.
- Hinz, Kröncke & Ehrich 2005, J Fish Biol 67:125 (dab, items per stomach).

**Not reached.** Burrows 1994 and the Burrows/Gibson plaice foraging-time papers were seen only as search hits; no values.
