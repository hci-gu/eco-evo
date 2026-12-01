# Bed prey through the 24 h: when are they available to a fish on the bed? (2026-12-01)

Literature subagent, prey side (B2, track 1). Research only: the library, code, tests, AGENTS.md and
mareld_resume.txt are untouched. Files:
- `scripts/bed_light_hours.py` -> `tables/bed_light_hours_stdout.txt` (light at the bed, hours above thresholds)
- `scripts/prey_profiles.py` -> `tables/prey_profiles_stdout.txt`, `tables/prey_profiles.json` (24-h profiles)
- `papers/prey/` (untrusted downloads, read with pdftotext / `python3 -I`; not for commit) and
  `papers/prey/RECORDS.txt` (sources read through WebFetch only).

Grades: [F] number read in a full text by me (incl. "read off figure"); [A] abstract only; [S] secondary
(a search summary, or a number cited by another paper); [D] derived here, arithmetic shown; [J] judgement.
"[F via X]" = read in full by an earlier subagent and recorded in note X, not re-opened by me (mostly
`research_notes/"Refugium och utbyte i bentos"/tables/part_A_nephrops_behaviour.txt` = **RA**, and
`.../part_C_shrimp_crab_mysid.txt` = **RC**). Field vs lab, depth and season are given per number.

## 1. Question and bottom line

Hypothesis under test: the wild benthivores' feeding window (and their rest opposite it) exists because bed
prey are only available at certain hours, so the field encounter is time-limited. The model's three bed
prey groups have no diel variation.

**Bottom line**

1. **Individual taxa have strong diel rhythms; the model groups mostly do not.**
   - Single taxa swing 3-100x between day and night: Nephrops, burying shrimps, Goneplax, portunid crabs on
     the shelf.
   - Inside each model group, taxa with OPPOSITE phases are pooled. Crabs, small shrimps, cephalopods and
     brittle-star arms come out at night. Northern shrimp and mysids leave the bed at night.
   - About 28 % of the box's beds lie at >= 200 m, where the bed never gets a light cue (section 2).
   - So the group-level 24-h profile is shallow. On beds < 150 m, where the rhythm is strongest, the equinox
     values are night/day 1.34 (infauna) and 1.23 (epifauna), trough/peak 0.70-0.71 (central). At the
     high-amplitude end they reach night/day <= ~2.5 and trough/peak >= ~0.3 [D]. Box means are flatter:
     night/day 1.1-1.3, trough/peak 0.73-0.80.
   - Only the single-taxon ratios and the Nephrops trough are measured. The group amplitudes are [J]
     choices inside the cited ranges, combined by arithmetic [D].
2. **Norway lobster is the exception: a strong rhythm whose phase is unresolved on beds < 150 m.**
   - The amplitude is the firm part: trough/peak 0.03-0.3 [F/D]; box central 0.14-0.15.
   - On 150-200 m beds a midday peak is the firm expectation, by light-equivalence with the Mediterranean
     slope. On >= 200 m beds a midday peak is [J].
   - On < 150 m beds the bed light predicts a daytime plateau, as in the Irish 51-160 m UWTV. The only
     in-region data point the other way: Jensen's "night" at > 70 m in the Skagerrak/Kattegat, and
     crepuscular emergence at 120-135 m in the N Kattegat. Both are reported below (section 6).
   - 24-h mean ~0.3-0.7 of the peak, either phase [D].
   - It is a minority prey (0.002-0.09 of the benthivore diet).
3. **The bed prey cannot make the model's feeding window by themselves** [D]. At X = sum a h B_vis ~ 190:
   - A multiplier m(t) on visible prey changes intake by X m / (1 + X m).
   - At the group trough m ~ 0.3-0.8 the fish still eats 0.983-0.993 of the ceiling: 57/58 at m 0.3 and
     152/153 at m 0.8.
   - For off-window intake to fall to half the ceiling, m would need to fall below 1/190 ~ 0.005. No group
     comes near that.
   - A field stomach signal does not contradict this. Whiting stomachs show a 3-4x day/night difference in
     the occurrence of crabs and "other benthos" (section 5). Under the engine's shared handling a saturated
     predator's intake of ONE prey still tracks that prey's availability: own-density elasticities are
     0.5-0.9 against 0.006 for the whole menu ("Födobegränsning"/benthic). So a per-prey diel signal is what
     X ~ 190 predicts too. It says nothing about field X.
   - The measurement that would discriminate is diel variation in TOTAL stomach content or ration of bed
     feeders. That is predator-side, outside this note.
   - Read together: the prey-side rhythm is real and shifts the diet's composition through the day. It
     cannot make the total-intake window at today's X.

## 2. Light at the bed in the box [D]

The light convention of research_notes/"Ljus under 65 m" (VOTO glider K: 0.092 mid-water; 0.098 / 0.102 /
0.115 / 0.139 in the 100 m above the bed; surface clear-sky x 0.5) is evaluated per bed depth and date.
The 150-250 m bed-class K is applied at every depth, including the < 150 m and >= 250 m beds [J].
Source: `tables/bed_light_hours_stdout.txt`.

Box bed-depth area from `maps/depth.npz` [D]: < 100 m 0.232, 100-150 0.299, 150-200 0.192, 200-250 0.132,
>= 250 0.146.

| bed | noon lx 21 Jun / equinox / 21 Dec (median K) | h/d above 1e-5 lx, 21 Jun / eq / 21 Dec | h/d above 1.35e-4 lx (Amphiura lab level) |
|---|---|---|---|
| 75 m | 1.3 / 0.8 / 1.1 | 21.8 / 13.8 / 9.0 | 19.9 / 13.0 / 8.2 |
| 100 m | 0.05 / 0.03 / 0.04 | 19.5 / 12.9 / 8.0 | 18.2 / 12.1 / 7.0 |
| 150 m | 2.6e-4 / 1.7e-4 / 2.3e-4 | 16.7 / 11.1 / 5.8 | 10.7 / 4.8 / 3.8 |
| 175 m | 2.4e-5 / 1.5e-5 / 2.1e-5 | 12.0 / 6.5 / 4.0 | 0 |
| 200 m | 2.4e-6 / 1.5e-6 / 2.1e-6 | 0 (12.3 h in June at bright-K p25) | 0 |
| 250-300 m | <= 2e-8 | 0 | 0 |

Midnight bed light is < 1e-6 lx at every depth >= 100 m. The December noon is not lower than the equinox noon
because the convention's December Secchi (11.5 m) is the clearest of the year.

Reading [D/J]:

- **Beds < 150 m (53 % of the box): a real day.**
  - Bed light passes the Nephrops activity window (Farmer 1975, 1 to 1e-5 lx [F via RA]) by day.
  - The bed-light day is about sunrise to sunset plus up to 1 h of twilight each side.
- **Beds of 150-200 m (19 %): a dim day.**
  - Noon is 1e-6 to 1e-4 lx, about the noon light at the Mediterranean 400 m Nephrops station, 2e-7 umol =
    ~1e-5 lx (Aguzzi et al. 2003 Fig. 4 [F]).
- **Beds >= 200 m (28 %): darker by day than any station where a bed-prey rhythm has been measured.**
  - Exception: Irish 340-570 m UWTV, where the light was not measured.
  - A light-cued rhythm there needs an endogenous clock entrained at undetectable light, or other cues
    (tides, inertial currents) [J].

## 3. Key numbers

| # | Quantity | Value | Taxon | Field/lab | Depth, season | Grade | Source |
|---|---|---|---|---|---|---|---|
| 1 | Trawl density by 2-h bin; trough/peak | 0.032 (Oct), 0.029 (Jun); min at 08-12 h; peaks 02-04 and 14-20 h | Nephrops | field, W Med | 100 m, Oct and Jun | F (read off Fig. 4) + D | Aguzzi et al. 2003, 10.3354/meps258201 |
| 2 | same, mean/peak | 0.44 (Oct), 0.30 (Jun) | Nephrops | field | 100 m | D | same |
| 3 | same, 400 m: trough/peak; mean/peak | 0.092 / 0.37 (Oct); 0.155 / 0.45 (Jun); single midday peak | Nephrops | field | 400 m (noon ~2e-7 umol) | F (figure) + D | same |
| 4 | survey catch vs haul start time | GAM smooth +2.4 at 04:30 to -1.35 at 11-13 h, so ~exp(3.75) = 42x dawn/midday (95 % band ~9-150x); "decreased regularly from sunrise to mid-day" | Nephrops | field, Bay of Biscay | ~100 m, Jul 2004 | F (figure; negative binomial, log link stated) + D | Trenkel, Rochet & Mahevas 2008, 10.1111/j.1365-2400.2007.00564.x |
| 5 | emergence timing by depth | crepuscular 120-135 m, midday 205-220 m (N Kattegat, May); "night" > 70 m (Skagerrak/Kattegat, summer) | Nephrops | field trawl | as stated | F via RA (Farmer 1975 Table XXI) | Hoglund & Dybern 1965; Jensen 1962-65 |
| 6 | UWTV pattern | 51-160 m "diurnal with a plateau"; 340-570 m single peak 7-17 h; visible per burrow at peak 0.06-0.12, fully emerged 0.037-0.066 at 101-160 m | Nephrops | field video, Irish FUs | 15-570 m, May-Sep | F via RA | Aguzzi et al. 2021, 10.1038/s41598-021-85240-3 |
| 7 | individual time out | burrow holders: 0.35 of 24 h fully out (8.4 h/d), 0.16 door-keeping | Nephrops | field telemetry (released animals) | 315-475 m, Jun-Sep | F via RA (recomputed Table 2) | Aguzzi et al. 2023, 10.1007/s11160-023-09787-2 |
| 8 | activity light window | "1 to 10-5 lx" | Nephrops | review | - | F via RA | Farmer 1975 FAO Synopsis 112 |
| 9 | catch vs light | depth, cloud cover, sea state and pressure explain catch; read as bed light | Nephrops | field commercial | 200-650 m, NW Med | F | Maynou & Sarda 2001, 10.1006/jmsc.2001.1091 |
| 10 | night/day density (dawn, day, dusk, night) | 3.4 and 3.5 on the shelf; 1.3 and 0.9 on the slope; dusk = night | Liocarcinus depurator | field trawl, W Med | 100-110 m and 400-430 m, Oct and Jun | F via RC (preprint Table 2) | Bahamon et al. 2009, 10.1093/icesjms/fsp190 |
| 11 | night/day "folding factor" | shelf: L. depurator 5, Goneplax 10, Processa 100; slope: 2.5, 2.0 (Goneplax), Pontophilus 3, Munida intermedia 0.5, M. tenuimana 2, Nephrops 0.1 | decapods | field trawl | 100-110 / 400-430 m | F via RC (orders of magnitude) | Aguzzi & Bahamon 2009, 10.1016/j.fishres.2009.08.010 |
| 12 | stomach fullness morning vs afternoon | 0.41 vs 0.19 >50 % full: nocturnal feeding | Munida rugosa | field creel | Clyde, 8-115 m | F via RC | Zainal 1990 thesis |
| 13 | bottom-trawl catch night / noon | 0.40 (max correction 2.47); 24-h mean 0.68 of noon; corrections 1.8-3.5 (Davis Strait) | northern shrimp | field | ~368 m, Aug, 64-67 N | F via RC | Jones & Parsons 1978, ICNAF 78/XI/87 |
| 14 | day/night catch | 1.9-6.33 | northern shrimp | field | Canada | S via RC | Frechette et al. 1983 (cited by Baker 2021) |
| 15 | Skagerrak survey | no sun-height effect (Jan-Feb; berried females stay on the bed) | northern shrimp | field | Skagerrak, winter | F via evidence_A1 (Bottensamhallets epifauna) | ICES/IMR shrimp survey |
| 16 | day CPUE / night CPUE | 0.39 (stow net, vertically resolved); beam-trawl survey day effects not significant | Crangon crangon | field | German Bight coastal stow-net data (site and depth not read; predictions made at 9.3 m), Aug-Oct 2005 and May-Sep 2006-07 | F (WebFetch, Table 4) | Schulte et al. 2018, 10.1093/icesjms/fsx203 |
| 17 | bottom-metre hyperbenthos night/day | total 2060/3620 = 0.57; mysids (0.17 x 2060)/(0.44 x 3620) = 0.22 | mysids, amphipods | field sledge | 91 m, Bay of Biscay | S/F via RC (Mees & Jones 1997 review) + D | Mees & Jones 1997 (OMBAR 35) |
| 18 | migrating mysids on shelf / Trench | "not abundant"; non-migrating fjord species dominate there | mysids | field | Norwegian shelf / Trench | F via RC | Kaartvedt 1989, MEPS 57:119 |
| 19 | arm activity, day vs night | significant day decrease under white (p 0.0021), green (p 0.0005), blue (p 0.0010); none in no-light or red; light 1.5e12 photons s-1 m-2 (= 2.5e-6 umol [D]) | Amphiura filiformis | lab, animals from 30 m, Kristineberg; 13:11 LD | - | F (WebFetch; means only in a figure) | Delroisse et al. 2014, 10.1186/1471-2164-15-1035 |
| 20 | in situ arm activity | "diurnal activity pattern" recorded by time-lapse; exogenous rhythm under manipulated photoperiod; cited later as feeding "more intense at night" | Amphiura filiformis | field + lab | 30 m, Gullmarsfjord | S (search summaries of the abstract; full text closed) | Rosenberg & Lundberg 2004, 10.1007/s00227-004-1365-z |
| 21 | in situ arm activity vs current | feeding arms rise 1-2 h after slack, peak at mid-tide (25-35 arms per image), retract at slack; no light term | Amphiura filiformis | field t-SPI | 22 m, Galway Bay, Sep-Oct 1998 | F | Solan & Kennedy 2002, 10.3354/meps228179 |
| 22 | arms raised | ~2 arms, 10-20 mm; few in still water | Amphiura filiformis | flume | - | F via "Bentos atkomlighet" evidence_A | Loo et al. 1996 |
| 23 | siphon / feeding activity | 24.9 % of time at 10 C, 54.6 % at 15 C (no diel term reported) | Abra nitida | lab | Brofjord animals | F via evidence_A | Gremare et al. 2004, MEPS 267:195 |
| 24 | out-of-burrow activity | "restricted to the hours of darkness", most just after lights-off; excursions near zero after dawn | Nereis (Alitta) virens | lab actograph | intertidal species | S (search summaries of the abstracts) | Last & Olive 1999, 2003, 2004 (Biol Bull) |
| 25 | cirratulid palps | Aphelochaeta marioni "feeds at night" | polychaete | - | - | S via evidence_A (MarLIN) | - |
| 26 | whiting stomach occurrence by hour | crab ~0.55-0.68 at 03 h vs ~0.15-0.2 at 15-19 h (Loc. 1-3); "other benthic inv." (polychaetes, hermits, brittle stars) ~0.6 at 03-07 h vs ~0.15-0.25 at 19 h; shrimp (Pandalus + Crangon) eaten by day into the evening (Loc. 2) | whiting 20-35 cm | field | 44-73 m (Loc. 1-4), early Sep | F (read off Fig. 3-4) | Rindorf 2003, 10.3354/meps249265 |
| 27 | dab, plaice trawl catch | S North Sea: day > night, first haul after sunset +17 %; N North Sea "a reversed picture"; dab night catch ~4x day (Parrish et al. 1964) | dab, plaice | field commercial | S North Sea 1959-60 | F (OCR) | de Groot 1968, ICES CM 1968/B:6 |
| 28 | sepiolids | buried by day, active at night | Sepiola, Rossia | aquaria and field notes | - | S | FAO species account; conchsoc pages |

## 4. Per prey type

### 4.1 Norway lobster (model group `norway_lobster`)

**Pattern [F].** Emergence is light-gated and shifts with depth, i.e. with light:
- nocturnal or bimodal crepuscular on bright shelves: Med 100 m, Biscay ~100 m, N Kattegat 120-135 m;
- a daytime plateau at 51-160 m in Irish waters;
- a single midday peak on dim slopes: Med 400 m, Irish 340-570 m, N Kattegat 205-220 m.

The trough is deep:
- 0.03 of the peak on the Med shelf;
- 0.09-0.16 on the Med slope (rows 1-3);
- ~1/42 at midday vs dawn in Biscay (row 4).

Catches never reach zero; Aguzzi 2003 at 400 m: "Low but constant levels ... during the night".

**Box [D/J].**
- **Beds < 150 m: phase unresolved.**
  - Light-equivalence (section 2) puts these beds in Farmer's window all day, which predicts a daytime
    plateau as in the Irish 51-160 m UWTV [J].
  - The only in-region series point the other way: Jensen's "night" at > 70 m (Skagerrak/Kattegat, summer)
    and crepuscular emergence at 120-135 m (N Kattegat, May). Biscay and the Med at ~100 m both show midday
    troughs.
  - Both phases are carried in section 6. The amplitude (trough/peak ~0.03-0.3) is common to both.
- The 150-200 m beds should peak at midday, as the Med slope does.
- On >= 200 m beds (~27 % of the box's Nephrops K, area x the E1 Nephrops depth K of "Havskräfta och exponerad epifauna": 200-250 m 0.132 x 10.87 + >= 250 m
  0.146 x ~2 of 6.4 [D]) the light is below every measured
  station.
  - Central [J]: still entrained, midday peak, trough/peak 0.3.
  - Range 0.1 (as the slope) to 1 (arrhythmic). Inertial and tidal periodicities are measured in
    telemetry (RA) and in Biscay UWTV (Bahamon et al. 2025 [F via RA]).

**Share of 24 h.**
- At the peak window 0.04-0.09 of the population is fully out, 0.06-0.12 including door-keepers (Irish
  UWTV, row 6).
- The 24-h mean is (mean/peak) x peak share = 0.37-0.86 x 0.04-0.09 = **~0.015-0.08** fully exposed [D].
- Released animals in the telemetry study were out 0.35 of 24 h, an upper bound for an undisturbed animal
  (RA explains why).
- Berried females (Aug/Sep to Apr/Jun) mostly stay in [F via RA].

The library's f (0.07 emergence x 0.29 size window = 0.02) is already a time-mean.

**Profile (box, central; 6-h blocks 00-06/06-12/12-18/18-24 solar, mean 1):**

| date | blocks | trough/peak |
|---|---|---|
| June | 0.70 / 1.30 / 1.30 / 0.70 | 0.15 |
| equinox | 0.42 / 1.58 / 1.58 / 0.42 | 0.14 |
| December | 0.38 / 1.62 / 1.63 / 0.38 | 0.14 |

Range trough/peak 0.06-0.41. Share of availability after sunset: 0.10 / 0.20 / 0.38 against night shares of
24 h of 0.24 / 0.50 / 0.73 [D].

### 4.2 Crabs, hermit crabs, squat lobsters (0.65 of `mobile_epifauna`)

**Liocarcinus depurator, the portunid of the box's mud [J]:**
- nocturnal on the shelf, night/day 3.4-3.5 (Med 100-110 m) [F via RC];
- weaker or absent on the slope, 0.9-1.3;
- sits inactive on the surface by day at 17 m off Lundy (Atkinson [F via RC]), so it can be visible but
  inactive by day.

**Goneplax:** "not seen on the mud surface during the day" (17 m, Lundy); night/day 10 on the shelf,
arrhythmic on the slope [F via RC].

**Munida:** site-dependent, from diurnal (W Scotland reef [A]) to nocturnal feeding (Clyde stomachs, row 12);
the slope folding factor is 0.5-2.

**Hermit crabs:** no rhythm data found (searched; RC also); always on the surface [J].

**Used [J]:**
- split 0.5 portunids, 0.25 hermits, 0.25 Munida;
- R = night/day 3.4 (2-5) on beds < 150 m, 2 (1.3-3.5) at 150-200 m, 1.3 (0.9-2.5) at >= 200 m;
- hermits and Munida 1 (up to 1.5-2).

### 4.3 Northern shrimp (0.15)

Pandalus is on the bed by day and leaves it at night; the time off the bed scales with night length:
- "about dusk ... about dawn" (Barr 1970 [A via RC]);
- night/noon bottom-trawl ratio 0.29-0.55 (rows 13-14), so R = 0.4 (0.15-0.55) for a bed feeder;
- 24-h mean 0.51-0.75 of the daily maximum (W Greenland, Oct-Dec) and 0.68 (Davis Strait, Aug) [F via RC].

**Season:**
- ovigerous females do not migrate;
- the Skagerrak Jan-Feb survey shows no day/night effect (row 15).

So in December R is set halfway to 1 [J].

**Fate at night:** the animals that leave are prey for pelagic and semi-pelagic fish at night (RC). For
the benthivores they are a DAY prey.

### 4.4 Small shrimps (0.09)

**Burying shrimps** (Processa, Solenocera, Pontophilus, Crangon spp.) are nocturnal emergers:
- Processa night/day ~100 on the 100 m Med shelf, arrhythmic to diurnal on the slope (row 11);
- Pontophilus norvegicus 3 on the slope;
- Crangon crangon day/night CPUE 0.39 at ~9 m (row 16).

**Crangon allmanni**, the deeper North Sea Crangon: no diel data (searched, RC too).

**Pandalus montagui** leaves the bed at night (males; day catch 1.52x night [F via RC]), the opposite sign.

**Used [J]:** R 5 (2.6-20) on beds < 150 m, 3 (1-10) at 150-200 m, 2 (1-3) at >= 200 m.

### 4.5 Mysids and hyperbenthos (0.06)

Near-bed mysids leave the bottom metre at night: bottom-metre night/day 0.22 at 91 m (row 17). Lophogaster
burrows by day and is pelagic all night (Kaartvedt 1989 [F via RC]). On shelf and Trench grounds the
migrating species are rare and bottom-bound species dominate (row 18).

For a bed feeder: R 0.5 (0.22-1) [J]. Twilight is the crossing time, when they are in the bottom metres
moving.

### 4.6 Cephalopods and small demersal fish (0.06)

- Sepiolids bury by day and hunt at night (row 28 [S]).
- Fries's goby lives in Nephrops burrows [S]; snake blenny burrows [J].
- No diel numbers found.
- Used R 2 (1-5) [J].

### 4.7 Brittle stars (infauna; 0.65 of the 100 m stock biomass, 0.04 at 300 m; 0.30-0.34 of the diet)

What is exposed is the suspension-feeding arm tips (e 0.06 of Amphiura biomass, evidence_A).

**Three pieces of evidence:**
- a photoperiodic, mainly nocturnal arm rhythm in situ at 30 m in the Gullmarsfjord (row 20, [S]);
- a lab day-suppression of arms under very dim blue/green light (row 19, [F]);
- in Galway Bay (22 m, tidal) the arms followed the current, not the clock (row 21, [F]).

**Caveat on row 19 [J].** The stated intensity (2.5e-6 umol m-2 s-1) is 5-6 orders below daylight at 30 m,
although the authors say it matched in situ light. Either the unit is off or the test was deliberately dim.

If the number is right, arms are suppressed at about the noon bed light of a 150 m bed (2-3e-6 umol;
section 2). The rhythm would then hold on < 150 m beds, fade at 150-200 m and vanish below [D/J].

**Supporting:** "some species of brittle stars have been shown to be mainly nocturnal" (Basch 1988 in Skold
1998, cited by Rindorf 2003 [S]).

**No day/night ratio is measured anywhere.**

**Used [J]:** R 2 (1-4) < 150 m, 1.5 (1-3) at 150-200 m, 1 (1-2) at >= 200 m.

The Skagerrak is near-microtidal. If arm feeding follows the flow as in Galway Bay, the forcing at depth is
wind and inertial currents, with no fixed phase to the day [J].

### 4.8 Polychaetes (0.17 of the 100 m stock, 0.44 of 300 m numbers; 0.49 of the diet)

- Errant nereids forage out of the burrow only in darkness (row 24; lab, intertidal species [S]).
- Cirratulid palps feed at night (row 25 [S]).
- Nothing was found for the deep deposit feeders of the box (Scalibregma, capitellids, spionids at
  100-300 m).
- Used [J]: R 1.5 (1-3) < 150 m, 1.2 (1-2), 1 (1-1.5).

### 4.9 Bivalves (0.12 / 0.44; 0.09-0.12 of the diet)

- Siphon and foot activity depends on temperature, food and flow (rows 23, and Macoma flow work [A]).
- No diel term was found for Abra, Nucula or thyasirids (searched).
- Mussel gape is wider at night [S], not a model taxon.
- Used R 1 (1-1.5) [J].

### 4.10 Small crustaceans in the infauna (amphipods, cumaceans; ~0.01-0.05 of the stock, 0.04 of the diet)

"Deep-living hyperbenthic cumaceans and amphipods are associated with the sediment during the day, and
swimming activity ... increases within the lower metres of the water column during darkness" (Mees & Jones
1997 [F via RC]). This is night emergence into the bed feeders' layer.

No temperate subtidal emergence-trap ratio was found (searched).

Used [J]: R 3 (1.5-5) < 150 m, 2 (1-4), 1.5 (1-3).

## 5. Links between prey timing and fish feeding timing (item 3)

**Measured:**

- **Rindorf 2003** (whiting, 5 North Sea sites, 44-137 m, early September; row 26) is the only direct
  link. Prey in the stomach followed prey behaviour:
  - bottom-dwelling prey (crabs, "other benthic invertebrates", dab) were eaten "mainly at night and in the
    early morning", with small differences between sites;
  - shrimp (a Pandalus-Crangon mix), krill and other crustaceans were eaten by day into the evening;
  - she reads the low daytime occurrence of crabs and benthos as "a reflection of diel changes in
    availability" [F].
  - At the deepest site (137 m) whiting hardly ate benthos at all.
- **Temming et al. 2004:** whiting and haddock eat buried 0-group sandeel crepuscularly and at night (in
  diel_feeding.md [F]); sandeel bury at night, so the fish dig them out.
- **Albert 1995:** haddock on polychaetes and isopods in the early morning and from noon to a few hours
  after sunset, 75-140 m [A, in diel_feeding.md].

Rindorf's occurrence ratio is ~3-4x between 03 h and 15-19 h. Occurrence lags intake by the evacuation time,
so the intake contrast is larger [J].

**What the stomach signal does and does not show [D/J].**
- It is a PER-PREY signal. Under shared handling (the engine since 242) a predator saturated on its whole
  menu still shifts its diet toward whichever prey is more available at the hour: own-density elasticity
  0.5-0.9, whole-menu 0.006 ("Födobegränsning"/benthic summary).
- So a 3-4x diel change in crab occurrence is expected at X ~ 190 as well. It does not bound field X.
- What it does show: the diet's composition follows the prey's rhythms in the field.
- The measurement that discriminates is diel variation in TOTAL stomach content or ration of bed feeders.
  That is predator-side (diel_feeding.md); no evacuation-corrected total for a bed feeder at the box's
  depths was found here.

**Not found** (searched):
- any measurement tying cod, haddock or flatfish feeding hours to Nephrops emergence;
- crab activity of the box's own grounds;
- any prey predation-risk window measured with fish present. Aguzzi et al. 2009c [F via RC] interpret
  slope buriers' timing as avoiding Nephrops, not fish.

**Flatfish catchability** (row 27): plaice and dab are day-active in the southern North Sea and reversed in
the north. This is predator behaviour, not prey availability.

## 6. Derived 24-h availability per model prey group [D]

`scripts/prey_profiles.py`. Each taxon has three relative levels (day, twilight within 1 h of
sunrise/sunset, night) from its R:
- nocturnal emergers have twilight = night;
- taxa that leave the bed have twilight = the mean;
- Nephrops has a day plateau on beds < 150 m and a midday sine peak deeper. An alternative phase for
  < 150 m (twilight 1, night 0.5, day = trough) is run beside it.

Weights are the library member shares x each taxon's time-mean exposed share f (crabs 0.6, hermits 0.8,
Munida 0.5, northern shrimp 0.75, small shrimps / mysids / cephalopods 0.6). For the infauna the weights
are stock x f (Amphiura 0.06, polychaetes 0.25, bivalves 0.30, small crustaceans 0.6, others 0.2), with
plain stock and diet shares as sensitivity.

Box = area share x relative K by depth class. "Low / high amplitude" sets every R to its near-1 or far
bound.

Arithmetic example, epifauna, < 150 m, equinox, central:
- portunids: day 1, night and twilight 3.4. Day without twilight is 10.0 h, night 9.9 h and twilight 4.1 h, so
  mean = (1 x 10.0 + 3.4 x 14.0)/24 = 2.40, giving day 0.42 and night 1.42 of the mean.
- Pandalus is the opposite: day 1, night 0.4, twilight 0.7.
- Weighted by 0.325 x 0.6, 0.15 x 0.75, ... the group lands at night/day 1.23, trough/peak 0.71
  (tables/prey_profiles_stdout.txt).

**Box results (6-h blocks 00-06 / 06-12 / 12-18 / 18-24 solar, mean 1):**

| group | date | central: blocks; trough/peak; night/day | range trough/peak (high - low amplitude) | share of availability after sunset (central) vs night share of 24 h |
|---|---|---|---|---|
| benthic_infauna (stock x f) | 21 Jun | 1.10/0.90/0.90/1.10; 0.75; 1.28 | 0.45-0.99 | 0.29 vs 0.24 |
| | equinox | 1.11/0.89/0.89/1.11; 0.77; 1.24 | 0.48-0.99 | 0.55 vs 0.50 |
| | 21 Dec | 1.04/0.96/0.96/1.04; 0.78; 1.17 | 0.49-0.99 | 0.76 vs 0.73 |
| mobile_epifauna | 21 Jun | 1.10/0.90/0.90/1.10; 0.73; 1.26 | 0.50-0.90 | 0.29 vs 0.24 |
| | equinox | 1.06/0.94/0.94/1.06; 0.80; 1.12 | 0.62-0.93 | 0.52 vs 0.50 |
| | 21 Dec | 1.02/0.98/0.98/1.02; 0.80; 1.10 | 0.63-0.92 | 0.75 vs 0.73 |
| norway_lobster | 21 Jun | 0.70/1.30/1.30/0.70; 0.15; 0.36 | 0.06-0.41 | 0.10 vs 0.24 |
| | equinox | 0.42/1.58/1.58/0.42; 0.14; 0.26 | 0.06-0.39 | 0.20 vs 0.50 |
| | 21 Dec | 0.38/1.62/1.63/0.38; 0.14; 0.22 | 0.06-0.37 | 0.38 vs 0.73 |
| norway_lobster, beds < 150 m, ALTERNATIVE crepuscular/nocturnal phase | 21 Jun | 1.67/0.32/0.32/1.69; 0.10; 3.34 | 0.03-0.30 | 0.52 vs 0.24 |
| | equinox | 1.40/0.60/0.60/1.40; 0.10; 2.28 | 0.03-0.30 | 0.69 vs 0.50 |
| | 21 Dec | 0.98/1.02/1.03/0.98; 0.10; 1.40 | 0.03-0.30 | 0.79 vs 0.73 |

**Per depth class** (equinox, central; trough/peak and night/day). A single cell does not average across
classes, so these are what a fish on one bed meets:

| group | < 150 m | 150-200 m | >= 200 m |
|---|---|---|---|
| infauna | 0.70; 1.34 (high amplitude 0.42; 1.93) | 0.85; 1.14 | 0.96; 1.03 |
| epifauna | 0.71; 1.23 (high 0.57; 1.38) | 0.81; 1.10 | 0.91; 0.98 |
| Nephrops | 0.10; 0.25 | 0.12; 0.18 | 0.30; 0.41 |

**Infauna weight sensitivity** (equinox, < 150 m, central): plain stock 0.60 / 1.50, diet 0.63 / 1.45,
stock x f 0.70 / 1.34. The highest infauna amplitude anywhere, at high amplitude with stock weights in June,
is trough/peak 0.32 and night/day 2.5.

**Available share of 24 h** (time-mean exposure as a share of the peak exposure, box central) [D]:
- infauna 0.83-0.96;
- epifauna 0.81-0.93;
- Nephrops 0.37-0.70 (0.32-0.51 on < 150 m beds with the alternative phase).

**How the box profiles should be read:**
- They are shapes with a 24-h mean of 1. The library's exposed_share 0.2 (infauna), f (epifauna pairs) and
  the Nephrops emergence share are already time-means (params_split.md 2.5). A diel multiplier must keep
  mean 1 or the exposure is counted twice.
- The infauna and epifauna peak mildly in the dark hours. Nephrops peaks by day on beds >= 150 m; on
  < 150 m beds its phase is unresolved, so the menu may be partly out of phase there. Only on beds < 150 m
  does a fish face a real hour-to-hour change in the infauna and epifauna, and there it is <= ~2.5x.

## 7. What this means for the hypothesis [J]

1. **The prey side gives the right SIGN for whiting.**
   - Their bed prey peak at night, and Rindorf's stomachs follow that.
2. **The benthivores get a weak and mixed signal.**
   - Infauna and epifauna are mildly nocturnal. Nephrops is diurnal on beds >= 150 m; its phase on
     < 150 m beds is unresolved.
   - Cod's measured rest is DAYTIME in summer at a 20 m wind farm (time_budgets.md), which agrees with a
     nocturnal menu there.
   - In the box, 47 % of the beds are >= 150 m, where the light cue fades.
3. **The amplitude cannot create a feeding window at the model's X ~ 190; section 1 gives the arithmetic.**
   - A window in TOTAL intake driven by prey availability needs the off-window encounter near or below
     the ceiling, X m <~ 1.
   - With the group troughs of 0.3-0.8 that requires X <~ 1-3 overall. No field number here measures X:
     the per-prey stomach signal does not (section 5).
   - This is the same conclusion "Exponering av bottenbyten" and "Födobegränsning" reached from the
     feeding level: the field feeding level is a time-budget matter. The prey rhythm here explains WHEN
     fish forage on a given taxon, not WHY they forage only part of the day.
4. **Two shapes are usable without contradicting the time-means:**
   - a mild nocturnal multiplier on the infauna and epifauna, depth-damped, mean 1;
   - a strong daytime multiplier on Nephrops.

   Neither moves the total bed intake of a saturated predator. At X ~ 190 a diel multiplier would shift
   the diet's composition from tick to tick (crabs and buriers at night, Pandalus and possibly Nephrops by
   day), not the total. Whether to build either is the caller's decision; nothing here recommends a
   library value.

## 8. Gaps (searched, not found)

**Nephrops**
- No Skagerrak/Kattegat day/night catch ratio with numbers. Only Farmer's Table XXI timing; Simpson 1965 and
  the Swedish 1960s series were not reached.
- No emergence data at Skagerrak bed light below 1e-5 lx (>= 200 m).
- No cod or haddock feeding hour tied to emergence.

**Brittle stars**
- No measured day/night arm-activity ratio for Amphiura. The full text of Rosenberg & Lundberg 2004 is
  closed; Springer and ResearchGate refused access.
- No study of arm activity at > 50 m or at bed light < 1e-4 lx.
- The units of the Delroisse et al. light level are unverified.

**Other infauna**
- No diel feeding or emergence data for the box's deep deposit feeders (Scalibregma, capitellids, spionids,
  Abra nitida, Nucula, thyasirids).
- No temperate subtidal emergence-trap night/day ratio for amphipods or cumaceans.

**Epifauna**
- No diel or burial data for Crangon allmanni, Pontophilus spinosus, Eualus, hermit crabs, Munida in northern
  Europe, Eledone, sepiolids at depth, gobies or snake blenny.
- No Skagerrak or fjord Pandalus night ascent in numbers.

**Predators**
- No measured predation-risk window for bed prey with gadoids or flatfish present.

**Light**
- No light measurements at the Irish 340-570 m UWTV sites, which would anchor the deep-bed case.

## Sources and records

PDFs in `papers/prey/`: Solan & Kennedy 2002; Aguzzi et al. 2003; Trenkel et al. 2008; Maynou & Sarda 2001;
de Groot 1968. Unpaywall JSON records for the other DOIs tried. `papers/prey/RECORDS.txt` lists the
WebFetch-only reads.

The predator-side PDF (Rindorf 2003) is in `papers/predator/`, read there, not copied.
