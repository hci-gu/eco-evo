# Diel feeding in the field: share of daily intake eaten in darkness (2026-11-30)

**Purpose.** Compare the model's share of daily food intake taken in darkness with field data, per
model group. This is a literature scan only: library and engine untouched. PDFs are in papers/diel/
(untrusted downloads, not for commit).

**Grades.**
- [F] number read in a full text in papers/diel/ or papers/temming2004/
- [A] abstract or search snippet only
- [S] secondary (cited in another paper)
- [D] derived here, arithmetic shown
- [J] judgement

**Raw fullness.** "Raw fullness" means the stomach series is not corrected for gastric evacuation. A
fullness peak lags the intake by roughly one evacuation half-time (about 2-10 h), so a dawn peak
means feeding at night.

**Day length [D].** Declination from Spencer (1971), in radians:

    d = 0.006918 - 0.399912 cos g + 0.070257 sin g - 0.006758 cos 2g + 0.000907 sin 2g
        - 0.002697 cos 3g + 0.00148 sin 3g,    g = 2 pi (doy - 1) / 365

The hour angle H at solar altitude h then follows from

    cos H = (sin h - sin(lat) sin d) / (cos(lat) cos d)

The time above altitude h is 2H / 15 hours. Sunrise and sunset use h = -0.833 deg; civil twilight
uses h = -6 deg. The sun's lowest altitude at solar midnight is -(90 - lat - d).

Two checks against values stated in the sources:

| Site and date | Stated day | Formula |
|---|---|---|
| Bornholm, 5 Jun 2001 | 16.9 h | 17.2 h |
| Catalan Sea, 27 Jun | 15.15 h | 15.1 h |

**Model box at 58 N [D].**

| Date | Night, sunset to sunrise | Darker than civil twilight |
|---|---|---|
| 21 Jun | 5.8 h | 3.3 h |
| 15 Jul | 6.4 h | 4.3 h |
| Equinoxes | 11.6-11.8 h | ~10.4 h |
| 21 Dec | 17.5 h | 15.8 h |
| 15 Jan | 16.9 h | 15.2 h |

If feeding were constant around the clock, the night share would equal night hours / 24: 0.24 at
midsummer, 0.49 at the equinox and 0.73 at midwinter.

## Bottom line

No source read here states the share of daily consumption eaten in darkness as a number.
- Only one series for a model species in the region is evacuation-corrected: Mergardt & Temming 1997,
  whiting on sandeel. It was seen in the abstract only.
- Pedersen 2000 used an evacuation-based method, but its full text was not available.
- Every other record is raw fullness or prey occurrence.
- Nearly all records are from May to September, when nights at 55-60 N last 5-10 h. There is no
  winter diel series for any model group.
- The one derived number: North Sea mackerel in July take at most 0.07-0.21 of the daily ration in
  the 8 h around the night, an R-free upper bound [D].

## Key table

Methods: occ = prey occurrence; E&P = Elliott & Persson. "?" = not in the source as read.

| Species, size | Region, depth | Month | Night h [D] | Prey | Night share / pattern | Method | Grade | Source |
|---|---|---|---|---|---|---|---|---|
| Whiting 20-35 cm | N Sea, 5 sites, 44-137 m | early Sep 1988-89 | ~10.3 at 56-58 N | crabs, other benthic invertebrates, dab | mainly at night and in the early morning at 4 of 5 sites | occ, GLM, GMT | F | Rindorf 2003, 10.3354/meps249265 |
| (same) | same | same | same | krill | dawn, and early afternoon to some hours after dusk; little at midday | occ | F | same |
| (same) | same | same | same | shrimp; whiting as prey | daylight into early evening; whiting as prey peaks at midday (one site) | occ | F | same |
| (same) | same | same | same | herring, sprat | no diel pattern detectable (long digestion masks it) | occ | F | same |
| Whiting ? | off Scottish coast | May-Jun 1992 [S] | ~6.6 at 57 N [J] | 2-yr-old sandeel | single peak, maximum 22:00-24:00, minimum 08:00-10:00 | back-calculated from partly digested prey and decay curves (evacuation-corrected) | A; S for place and month | Mergardt & Temming 1997, 10.1006/jmsc.1996.0190 |
| Whiting 25-30 cm | 54 deg 53'N 0 deg 54'W (OCR), 77-118 m, 9.0 C | 18-22 Jul 1996 | sunset-sunrise 7.4; civil 5.7 | buried 0-group sandeel | empty stomachs fall from >15 % (early evening) to <3 % (end of night); sandeel occurrence ~20 % -> ~100 %; max mean ~3 g before dawn. Crepuscular and nocturnal | raw fullness, series 19:43-04:36 | F | Temming et al. 2004, 10.1111/j.0022-1112.2004.00400.x |
| Whiting, pelagic vs demersal | N Sea, 90 m, 6 C [S] | 1992-93 | ? | demersal: 85 % fish [S] | pelagic whiting fed at night, demersal whiting by day; specific ration 4.0-10.3 %/d (in-situ evacuation) | evacuation-based | A | Pedersen 2000, 10.1006/jfbi.2000.1316 |
| Whiting 10-39 cm | E North Sea off Jutland | 18 Jul-3 Aug 1985 | ~7.4 at 56 N | 0-group herring, sandeel, benthos | no diel variation in empty share or content | raw fullness | F | Dahl & Kirkegaard, ICES CM 1986/H:68 |
| Whiting | W Scotland sea loch | ? | ? | ? | main feeding in the morning hours | dynamic stomach model | S | Hall et al. 1995, 10.2307/5826 (via Rindorf 2003) |
| Haddock 25-30 cm | as Temming 2004 | Jul 1996 | 7.4 / 5.7 | buried 0-group sandeel | more sandeel than whiting; contents rise through the night | raw fullness | F | Temming et al. 2004 |
| Haddock 15-26 cm | SW Norway coastal bank, 75 and 140 m | Jul 1991 | ~6.2 at 59 N [J] | polychaetes, isopods | early morning, and noon to a few hours after sunset | stomach dry weight | A | Albert 1995, 10.1006/jmsc.1995.0084 |
| Haddock | W Scotland sea loch | ? | ? | ? | main feeding 22:00-24:00 | dynamic stomach model | S | Hall et al. 1995 (via Rindorf 2003) |
| Cod ? | central N Sea, 2 areas | 7-18 May 1984 | ~7.9 at 56 N [J] | fish in one area, invertebrates in the other | morning and evening content peaks, stronger where invertebrates dominate | 24 h survey, GAM | A | Adlerstein & Welleman 2000, 10.1139/f00-249 |
| (same) | same | same | same | (same) | invertebrates eaten at night, fish by day | Rindorf 2003's reading of the same study | S | same |
| Cod >25 cm | Barents Sea 77.4 N, 160-170 m, 1 C | 8-9 Oct 2016 | ~14.9 | capelin, polar cod | odds of fresh pelagic fish fall with hours since civil dawn (beta -0.18 /h); dawn feeding; half of a median meal digested in ~45 h | fresh prey, GLMM | F | Skaret et al. 2020, 10.3354/meps13254 |
| Cod, pelagic 0-group 2-3 cm | 60 N 0 E, 147 m depth | 17-20 Jun 1991 | ~5.2 | copepods, invertebrates | peak 12:00-20:00 | prey numbers, GLM | F | Bromley et al. 1997, 10.1006/jmsc.1996.0211 |
| (same) 3-5 cm | same | same | same | fish | peak 00:00-08:00 | same | F | same |
| Norway pout 11-15 cm | SW Norway bank | Jul 1991 | ~6.2 [J] | copepods | mostly midday | dry weight | A | Albert 1995 |
| Norway pout 15-20 cm | same | same | same | ? | no diel variation | same | A | same |
| Norway pout | N North Sea | ? | ? | ? | feeding peaks at night | ? | S | Raitt & Adams 1965, cited in an IMR stock narrative (hi.no, 2021) |
| Norway pout, 0-group 2-4 cm | 60 N | Jun 1991 | ~5.2 | copepods | most intense 04:00-16:00; larger fish start earlier and eat little 16:00-24:00 | prey numbers | F | Bromley et al. 1997 |
| Herring 12-26 cm | Bornholm Basin (Baltic) 55.35 N | 4-6 Jun 2001 | 7.1 (sunset 19:23, sunrise 02:27 UTC); sun min -12 deg (nautical twilight all night) | copepods, cladocerans | minimum 48-54 mg at night, peak 196-313 mg at 16:30 UTC; the night decline follows lab evacuation: "not feeding or feeding only to a minor extent" (authors; no number) | raw fullness against an evacuation curve | F | Bernreuther et al. 2013, 10.3354/meps10405 |
| Sprat 11-16 cm | same | same | same | Podon, Temora | minimum 47 mg at night, peak 122 mg at 22:30 UTC; active feeding 19:30-22:30 UTC, sunset to the darkest hour (solar midnight ~22:56 UTC) | same | F | same |
| Herring, sprat | Baltic | - | - | zooplankton | consumption models assume daylight-only feeding, dawn and dusk included (Koster & Schnack 1994, Cardinale et al. 2003) | 24 h fisheries | S | Bernreuther 2007 thesis; Cardinale et al. 2003, 10.1016/S0990-7440(03)00007-X |
| Herring 0-group | Baltic | summer-autumn | ? | copepods (Acartia) | "eating only during daylight hours" | diel stomach series | A | Arrhenius & Hansson 1999, MEPS 191:295 |
| Sprat 0-group 35-84 mm | Baltic | Aug-Nov | ? | zooplankton | diel fullness used to estimate evacuation; ration 11 % -> 2 % of body weight per day | diel stomach series | A | Arrhenius 1998, ICES JMS 55:319 |
| Herring, sprat 0-group | W Scotland, inshore | Apr 1970-Mar 1972 | ? | copepods | daily feeding rhythms of the two species coincide (timing not seen) | ? | A | De Silva 1973, 10.1007/BF00354272 |
| Herring | S Gulf of St Lawrence | late Jun 2001 | ~8.1 at 47 N [J] | Calanus | two fullness peaks, morning and evening; evacuation fast | raw fullness | A | Darbyson et al. 2003, 10.1046/j.1095-8649.2003.00247.x |
| (same) | same | same | same | (same) | evacuation half-time ~1.75 h, ~2x mackerel | from Darbyson | S | via a Newfoundland citing paper |
| Herring (lab) | - | - | - | Artemia | biting threshold 0.01 lx; only filtering seen in the dark (companion study) | IR video | A | Batty et al. 1990, Mar Biol 107:383 |
| Mackerel 20-45 cm | E North Sea off Jutland | 18 Jul-3 Aug 1985 | ~7.4 (sunset ~19:50, sunrise ~03:15 GMT) | 0-group herring 50-90 %, copepods | empty 37 % at 01-06 GMT, 8-23 % by day; content lowest at night, highest before sunset; night share <= 0.07-0.21 [D] | raw fullness; E&P below | F, D | Dahl & Kirkegaard 1986 |
| Horse mackerel 20-34 cm | same | same | same | 0-group herring, gobies | same tendency as mackerel; 4 hauls only | raw fullness | F | same |
| Mackerel | S Gulf of St Lawrence | late Jun 2001 | ~8.1 [J] | zooplankton | intensity rises through the day, peak mid-afternoon | raw fullness | A | Darbyson et al. 2003 |
| Mackerel, adult | Irminger Sea, latitude ? | summer | short (at 63 N in July no darker than civil twilight [J]) | Calanus | main prey 16:00-24:00 solar time | fresh stomach contents | A | Jansen et al. 2019, 10.1016/j.fishres.2019.01.020 |
| (same) | same | same | same | euphausiids, myctophids | 22:00-08:00 solar time | same | A | same |
| Mackerel | Icelandic waters | summer, 2011-14 | short | copepods, krill | time of day had "only small impacts"; lower stomach weight 18:00-23:00 | GAM | A | Kvaavik et al. 2019, 10.1371/journal.pone.0225552 |
| Blue whiting | NE Irminger Sea | summer | short | euphausiids, copepods | highest intake noon to late evening, minimum in the morning | stomachs, n = 624 | A | Post et al. 2021, 10.3354/meps13918 |
| Hake, juvenile 9-12 cm | NW Mediterranean (Catalan Sea) | 27 Jun 2000 | 8.85 (sunrise 06:20, sunset 21:29) | euphausiids by night, mysids by day | intake starts in early night, peaks early morning, rest before sunset; larger juveniles (fish, decapods) mostly by day; ration 1.5 % (Exp) or 4.1-5.1 % (Sq-r) of body weight per day | fullness and digestion stage | F | Modica et al. 2011, 10.3354/meps09341 |

The two Bromley 0-group cod rows show that prey type switches the peak within one cohort.

**Temming 2004 night.** The paper's "sunset to sunrise (2315-0500 hours)" matches civil dusk and dawn
in UTC+2 at 54.9 N on 21 July [D]:
- Solar noon at 0.9 W is ~12:10 UTC = 14:10 UTC+2.
- Half the civil-twilight day is 9.15 h, giving 23:19 and 05:01 UTC+2.
- Sunset to sunrise proper is 22:28-05:52 UTC+2 (7.4 h).
- The series start at 19:43 is ~2.7 h before sunset.

The OCR'd 54 deg 53'N is therefore consistent.

## [D] Mackerel night share (Dahl & Kirkegaard Table 4)

**Data.** Mean content of all fish = (1 - share empty) x mean of non-empty fish. Interval midpoints
are 3.5, 8, 11.5, 15 and 19.5 h GMT. No samples were taken between 22:00 and 01:00.

| Length | Content, g |
|---|---|
| 25-29 cm | 0.40, 1.18, 2.02, 4.26, 4.08 |
| 30-34 cm | 1.14, 3.77, 6.94, 4.93, 4.92 |
| 20-24 cm | 0.82, 0.43, 1.53, 1.55, 2.71 |

**Model.** Elliott & Persson: C = (S1 - S0 e^(-R dt)) R dt / (1 - e^(-R dt)).

The "night" term is the 8 h interval 19:30-03:30. It holds the whole 7.4 h night plus ~35 min of
light (19:30-19:50 and 03:15-03:30).

**Constraint on R.** That term is non-negative only if R >= ln(S_19.5 / S_3.5) / 8:

| Length | Minimum R |
|---|---|
| 25-29 cm | 0.29 /h |
| 30-34 cm | 0.18 /h |
| 20-24 cm | 0.15 /h |

Below that, the data say evacuation outran any intake.

**Ceiling, independent of R.** As R grows large, C_i -> S_end,i R dt_i, so

    share -> S_3.5 x 8 / sum(S_end,i x dt_i)

| Length | Ceiling share | Night/day rate ratio |
|---|---|---|
| 25-29 cm | 0.066 | 0.14 |
| 30-34 cm | 0.10 | 0.23 |
| 20-24 cm | 0.21 | 0.53 |

The rate ratio is (share/8) / ((1 - share)/16).

**At finite R** (share, with the rate ratio in brackets; negative terms clipped to 0):

| Length | R = 0.3 /h | R = 0.5 /h |
|---|---|---|
| 25-29 cm | 0.005 (0.01) | 0.05 (0.11) |
| 30-34 cm | 0.07 (0.14) | 0.09 (0.21) |
| 20-24 cm | 0.15 (0.36) | 0.19 (0.48) |

**Reading.**
- Constant feeding would give a share of 0.33 and a ratio of 1.
- Even the ceiling leaves the night rate at 0.14-0.53 of the day rate.
- Each cell holds ~15-35 stomachs pooled over 2 weeks, so this is an order-of-magnitude bound.

## Per model group

**Planktivores (herring, Norway pout, sprat, blue whiting).**
- **Herring.** Daylight feeders with dawn and dusk peaks:
  - In the one evacuation-checked series (Baltic, June) the night decline matches evacuation, i.e.
    none or minor intake [F].
  - The same holds for 0-group Baltic herring [A], and Gulf of St Lawrence herring peak morning and
    evening [A].
  - The lab gives a mechanism: biting needs >= 0.01 lx, while filtering is possible in the dark [A].
  - No diel series was found for adult herring in the North Sea, Skagerrak or Norwegian Sea.
    Bachiller et al. 2016 (10.1371/journal.pone.0149238), read in full, has no diel analysis [F].
- **Norway pout.** The sources contradict each other:
  - Small pout eat copepods at midday, and large pout show no diel signal (Albert 1995, July) [A].
  - Raitt & Adams 1965 have feeding peaking at night [S]. That paper was not seen, and its prey and
    season are unknown.
- **Sprat.** A contradicting pattern: feeding continues from sunset to the darkest hour in June
  (Baltic) [F]. Nautical twilight lasts all night there, so this says little about a 58 N winter night.
- **Blue whiting** (Irminger) eat from noon to late evening [A].
- [J] The field expectation is a night share near 0-0.1 for herring in summer. There are no winter
  data.

**Benthivores (cod, haddock, flatfish).** Timing follows prey type, not species.
- **Night or crepuscular,** on benthic invertebrates and buried sandeel:
  - Cod, May, central North Sea [S/A].
  - Haddock on sandeel, July [F].
  - Haddock in a Scottish sea loch, 22:00-24:00 [S].
  - Poor-cod, not a model species [A].
  - Mattson 1990 (10.1080/00364827.1990.10413454) has coastal cod temporarily specialising on
    nocturnally swarming cumaceans and amphipods [A].
- **By day or at twilight,** on mobile prey:
  - Cod on fish by day [S].
  - Barents cod on capelin at dawn, October [F].
  - Haddock on polychaetes and isopods, SW Norway, July: daylight and evening [A].
- **Flatfish.** No diel series for dab, plaice, witch or long rough dab:
  - Ntiba & Harding 1993 (10.1016/0077-7579(93)90009-H) describe a diel pattern for long rough dab,
    but only the abstract was seen and it gives no timing.
  - Dab caught by whiting at night [F] shows dab exposure, not dab feeding time.
- [J] For a group eating mostly benthos, the field night share is plausibly at or above
  night-hours/24 in summer. There is no number.

**Whiting.** The best-studied group, and the pattern depends on prey.
- **Night:**
  - Benthic prey and buried sandeel (Rindorf 2003; Temming 2004) [F].
  - The evacuation-corrected sandeel series peaks at 22:00-24:00 [A].
  - Pelagic whiting fed at night (Pedersen 2000) [A].
- **Dawn and dusk:** krill [F].
- **Day:**
  - Shrimp and fish prey [F].
  - Demersal whiting fed by day (Pedersen 2000) [A].
- **No diel signal:** herring and sprat as prey, masked by digestion [F]; nor off Jutland in July [F].
- [J] Whiting are the group most likely to eat a large share of their food in darkness, on benthos.
  The model's whiting eat epifauna, krill and fish, so the field expectation is a mixed pattern.

**Water column predators (saithe, hake, spurdog).**
- **Saithe:** no adult diel series found. The 0-group has one feeding period (Robb 1981,
  10.1111/j.1095-8649.1981.tb02813.x) [A].
- **Hake:** juveniles in the Mediterranean eat euphausiids at night and early morning; larger
  juveniles eat fish by day [F]. No NE Atlantic adult data.
- **Spurdog:** no diel feeding study found. Searches by name (Bendall; Tribuzio) gave only diet,
  ration and diel catchability studies. One unattributed snippet says dogfish caught at 01:30-04:30
  held more food; its source is unidentified and it is not used.

**Mackerel and horse mackerel.**
- **North Sea, July, on 0-group herring:** daylight feeding with a pre-sunset maximum; night share
  <= 0.07-0.21 [D from F].
- **Gulf of St Lawrence:** afternoon peak [A].
- **Contradicting pattern:** Irminger mackerel switch at night (solar 22:00-08:00) to euphausiids
  and myctophids [A]. That "night" is high-latitude summer twilight.
- **Icelandic waters:** weak time-of-day effect [A].
- **Horse mackerel:** the same day tendency as mackerel, on thin data [F]. Cape horse mackerel in
  South Africa (Pillar & Barange, snippet only) show their stomachs evacuating through the night,
  i.e. no feeding then [A].

## Gaps and leads

**Paywalled reads that would give quantitative night shares:**
- Mergardt & Temming 1997 (OUP): hourly intake of whiting on sandeel.
- Pedersen 2000: whiting, consumption by period, pelagic vs demersal.
- Adlerstein & Welleman 2000: cod, GAM by hour.
- Darbyson et al. 2003: herring and mackerel ration by period.
- Hall et al. 1995 (JSTOR): uptake-rate cycle for four species.
- Jansen et al. 2019: mackerel.

**No winter (Nov-Feb) diel series for any group.** At 58 N the night then lasts 16-17.5 h, so visual
feeders either feed in the dark or compress their intake into ~7 h of light. This is the most
relevant gap for the model.

**No data for:**
- adult herring in the North Sea, Skagerrak or Norwegian Sea;
- plaice, dab, witch and long rough dab (beyond the abstract);
- adult saithe, NE Atlantic hake, and spurdog.

**Searched by name, outcome:**
- Not found or not seen: Raitt & Adams 1965 (only the secondary citation above); Jones 1978 on
  haddock; Du Buit on saithe; Bendall on spurdog; Tribuzio (no diel ration study found); Pepin on
  mackerel (none found; the Gulf diel paper is Darbyson et al.).
- No diel content in what was found: Daan 1973 (10.1016/0077-7579(73)90002-1); the full text was not
  seen. An ICES 1980 table lists "diurnal variation" with Daan as a source, but the values were not
  seen.
- De Silva 1973: the open Stirling thesis PDF is over 10 MB and could not be fetched.
- The ICES 1981 and 1991 stomach projects were not designed for diel analysis; only the 0-group cruise
  (Bromley et al. 1997) was.
