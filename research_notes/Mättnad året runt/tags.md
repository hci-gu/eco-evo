# Tag data on the foraging process: harbour seals, harbour porpoises (2026-11-30)

Literature subagent for "Mattnad aret runt" (summary.md). Question: do field tags show the
foraging process itself (time budget, attempts, captures, intake per foraging hour, response to
prey density), independently of FMR? Model context: model porpoises and seals have a potential
intake ~2-3x cost and forage ~90-94 % of the time.

Grades: [F] read in full text (PDF in papers/tags/); [A] abstract, snippet or a summariser's
reading of a page (not verified line by line); [S] secondary (a later paper or report citing it);
[D] derived here, arithmetic shown; [J] judgement. Already-known sources (task brief) are cited
as "known" and not re-read, except Vance 2021, re-read for the numbers in 1-3.

## 1. At-sea activity budget (harbour seal; grey seal as labelled proxy)

**Russell et al. 2015, Oikos 124:1462 (doi 10.1111/oik.01810)** [F, accepted manuscript via the
Wayback copy of the St Andrews repository]. UK, 126 harbour and 63 grey seals, SRDL/GPS-phone tags
(dive summaries), Bayesian state-space model in 6-h intervals. States: hauled out, resting at sea
(surface), foraging, travelling. "Foraging" is an INFERRED movement state (diving with slow,
tortuous movement), not measured feeding. Median individual proportions, non-breeding season
(Table 1; medians do not sum to exactly 1):

| | on land | rest at sea | foraging | travelling |
|---|---|---|---|---|
| harbour seal | 0.20 (0.10-0.36) | 0.11 (0.01-0.30) | 0.47 (0.28-0.62)* | 0.20 (0.06-0.29)* |
| grey seal (proxy) | 0.17 (0.07-0.31) | 0.17 (0.07-0.33) | 0.40 (0.22-0.63) | 0.21 (0.09-0.41) |

\* harbour seal foraging/travel split only estimable in SE Scotland (elsewhere one diving state).
Resting total 0.32 (0.15-0.53) harbour, 0.36 grey; diving 0.68 / 0.64.
- [D] harbour seal share of AT-SEA time in the foraging state: 0.47 / (1 - 0.20) = 0.59; resting
  at sea 0.11 / 0.80 = 0.14; travel 0.25. Grey seal: 0.40 / 0.83 = 0.48 foraging.
- Season (harbour seal) [F]: females' probability of resting 0.34 (Jan) -> 0.76 (pupping season);
  hauled out 0.18 (end April) -> 0.34 (mid July), resting at sea 0.20 (May) -> 0.42 (mid July).
  Males: resting lowest in January (0.35), highest in May (0.49). SE Scotland foraging and travel:
  females' foraging peaks in March (0.47) and falls to 0.24 towards pupping, travel 0.30 (start of
  year) -> 0.05 (pupping); males flat (foraging 0.44, travel 0.18). These are worded "given diving"
  but 0.44 + 0.18 does not sum to 1, so they are probably unconditional probabilities of the whole
  budget [J]; treat as approximate.
- Coverage: tags are shed at the moult, so the data are thinnest July-September (Russell &
  McConnell 2014 DECC report [F]); August (moult) is effectively NOT covered by these budgets.
- "Time spent resting at sea and on land was interchangeable to some extent" [F].

**Vance et al. 2021** (known; re-read [F]): Wadden Sea, 8 seals, 12 offshore trips (complete trips
7 +- 2.3 d); 13 foraging dives/h (SD 1.6), mean 3.3 min; at-sea rest median 205.8 min/d (= 3.43 h,
i.e. 14 % of a day at sea), increasing by 36.9 min per trip day; resting dives only 7.5 % of dives.
[D] non-rest at-sea time ~20.6 h/d, i.e. ~86 % of at-sea time is diving/foraging on these trips
(higher than Russell's 0.59 because the trips are offshore and continuous).

**Sharples et al. 2012, PLoS ONE 7:e37216 (doi 10.1371/journal.pone.0037216)** [F]: 7 UK regions,
SRDL/GPS. Mean trip 4.5 d (Moray Firth) to < 1 d (Thames); longest trips Jan-Feb (Orkney, Shetland,
Hebrides), December (Moray Firth). Sex, size and condition did NOT predict trip duration; region,
time of year and inter-trip duration did. No prey data.

Other budget numbers: Dutch Wadden Sea GPS seals spend ~10 % of time on land in winter vs > 20 % in
spring-summer (Aarts et al. 2016, WMR report doi 10.18174/400306 [A]); a 2025 Dutch campaign found
longer, farther trips in winter (Aarts et al. 2026, KEC 6.0 report, doi 10.18174/717161 [A]); the
companion tagging report (Brasseur & Aarts 2026, WMR C050/26, doi 10.18174/717248 [F, grepped])
shows accelerometer prey-capture attempts only as maps, no rates. Kattegat (Anholt, 27 seals):
ranges peak Feb-Mar, seals stationary in the spring breeding season (Dietz et al. 2013, ICES JMS
70:186, doi 10.1093/icesjms/fss144 [A]). No activity budget with a foraging state was found for
Skagerrak/Kattegat harbour seals.

Grey seal proxy, Sable Island (Austin et al. 2006, Ecology 87:3095, doi 10.1890/0012-9658(2006)
87[3095:LMDAHT]2.0.CO;2 [F]): 60.7 +- 6.2 % of time at sea, trips 3.2 d, 82 dives/d, 3.3 dive
bouts/d of 3.4 h (~11 h/d in bouts [D: 3.3 x 3.4]).

## 2. Prey-capture attempts per dive / hour, success, day-night, season

- Vance 2021 (known): ~600-900 PrCA (jerk transients) per 24 h (Table 2; daily counts 271-973),
  high-value-prey captures (surface-handled) 15-25/d. PrCA fell 24.8 per trip day [F].
  [D] per non-rest at-sea hour: 800 / 20.6 h ~ 39 PrCA/h; per foraging dive: 800 / (13 x 20.6)
  ~ 3.0 (assumes the 13 dives/h refers to non-rest at-sea time; over 24 h it would be ~2.6).
  Attempts only: no success and no prey mass from the tag. No day/night split was reported.
- Heaslip et al. 2014, Can J Zool 92:309 (doi 10.1139/cjz-2013-0137) [F]: Sable Island, 32 adult
  males, Crittercam + TDR, 1995-97 breeding season, daytime samples only. 20.2 complete dives and
  46.1 prey encounters per seal; prey encountered in 0.60 (0.07-1.00) of dives; 2275 capture
  attempts for 1474 encounters. [D] 2.3 encounters and 3.5 attempts per filmed dive (2275 / (32 x
  20.2)); 1.54 attempts per encounter. Mean dive 3.4 (extracted as "s", unit unverified; min is
  likely) and 25 m deep.
  Dives ended earlier when no prey were met or met late.
- Bowen et al. 2002 (known): success per attempt flounder 79.9 %, buried sand lance 63.7 %, schooling
  sand lance 37.5 %. Re-read [F]: per 10-min video unit (VSU) 5.5 capture attempts on cryptic sand
  lance, 1.9 on flounder, 9.2 on schooling sand lance, with ~80 % of the VSU spent diving (Table 2);
  [D] = 33, 11 and 55 attempts per hour of foraging video. Table 5's "gross energy intake" (38-237
  kJ/min) is profitability: the authors say it "ignores the search time between encounters", so it
  is not an intake per foraging hour. Breeding-season males (mass change -1.2 to +0.3 kg/d),
  daytime samples (05:30-15:00) only.
- [D] attempt rates agree across methods: ~3 per dive and ~39/h (Vance, accelerometer, Wadden Sea)
  vs 3.5 per dive (Heaslip) and 11-55/h by prey type (Bowen), video, Sable Island.
- Day/night and season: no harbour seal PrCA series by day/night or season was found. Indirect:
  Moray Firth winter seals foraged by day on clupeid schools in deep channels (Thompson et al. 1991,
  J Anim Ecol 60:283, doi 10.2307/5460 [S]); Salish Sea TDR bout types differ by day/night, season,
  sex and site (Wilson et al. 2014, PLoS ONE 9:e92838, doi 10.1371/journal.pone.0092838 [A]); grey seal foraging probability highest
  in the last quarter of the day (0.44 vs 0.36; Russell 2015 [F]).

## 3. Intake per foraging hour from the tag itself

**No purely tag-derived intake exists for harbour seals.** The nearest is the Sable Island camera
(video counts x video success), which still needs an assumed prey size:
- [D] Bowen 2002 Tables 2 and 4, including search (same arithmetic as plateaus.md section 7):
  attempts per min x success x energy of a 15-cm prey = cryptic sand lance 0.55 x 0.637 x 95.8 kJ =
  ~34 kJ/min; schooling sand lance 0.92 x 0.375 x 95.8 = ~33 kJ/min; flounder 0.19 x 0.80 x 88.6 =
  ~13 kJ/min (~2.0, 2.0 and 0.8 MJ per hour of foraging video). At 20-cm sand lance x1.65.
- [D/J] Against need: Harkonen & Heide-Jorgensen's 5.1 % BM/d for a ~109-kg male (Bowen Table 1
  mean) = 5.6 kg/d x 4.3-6.7 kJ/g = 24-37 MJ/d, i.e. 12-18 h/d of such foraging on 15-cm sand lance
  (7-11 h on 20-cm). That is the same order as the field foraging share (Russell 0.47 of total
  time = 11 h/d; Vance ~20 h/d at sea, non-resting, on offshore trips). On these numbers the field
  seal has NO 2-3x spare intake at its observed foraging time; the main uncertainty is prey size,
  which can shift the result by ~2x either way. Single prey type, daytime, breeding males.
- [D/J] Other cross-study step: Vance's ~800 PrCA/d x success 0.4-0.8 (Bowen) = 320-640 prey/d. A ration of 3-4 kg/d (SEA5
  SMRU report [S]; Harkonen & Heide-Jorgensen 1991 5.1 % BM/d, known) then implies a mean prey of
  5-11 g (3500 g / 640 to / 320), i.e. a 10-cm sand lance (8 g, Bowen 2002 Table 4). If the mean prey
  were 25-50 g, the same attempt rate would give 8-32 kg/d, 2-8x the ration. The tag data therefore
  cannot say whether wild seals have spare capacity: it rests entirely on prey mass and success,
  which the accelerometer does not measure.
- Grey seal proxy, stomach-temperature telemetry (Austin 2006 [F]): 0.0-2.9 feeding events/d per
  seal (Table 1; [D] mean of 19 adults 1.36/d); feeding in only 27.2 % of dive bouts and 46 of 79 trips
  (58 %). A stomach-temperature "event" is a meal (one cold drop can be many small prey), so this is a
  lower bound on prey items, but it shows that a large share of the inferred foraging time yields no
  detectable meal.
- Harbour seal stomach-temperature work found is pups (Sauve et al. 2014, PLoS ONE [A]: solid food
  0.7 % of ingestions) or captive validation (a Bekkby & Bjorge 1998 meal-size study is cited from
  memory, unverified [J]); Bjorge et al. 1995 (known).
- Lactating harbour seals (Sable Island): time diving rose through lactation and food intake rose
  six-fold by late lactation, inversely with maternal mass (Bowen et al. 2001, Funct Ecol 15:325,
  doi 10.1046/j.1365-2435.2001.00530.x [A]; how intake was measured is not in the abstract).

## 4. Tag foraging rate or time paired with concurrent prey density (most important)

A FUNCTIONAL RESPONSE (per-animal intake or capture rate vs measured prey density) was NOT found for
either species. What exists is aggregative (where animals forage vs prey) or effort-vs-prey-type:
- Womble et al. 2014, Mar Biol 161:1361 (doi 10.1007/s00227-014-2424-8) [S, NPS summary and an
  abstract snippet; no open copy found]: Glacier Bay, 12 juvenile female harbour seals with TDR + VHF, hydroacoustic prey
  surveys. Seals from the glacial-ice site, where prey were less dense and deeper, dived deeper and
  longer, had lower % bottom time and travelled farther: more effort per dive at lower prey density.
  The authors read it as offset by the ice's value as a resting platform / refuge. Only two sites.
- Thomas et al. 2011, MEPS 441:225 (doi 10.3354/meps09370) [F]: Salish Sea harbour seals (TDR, GPS,
  scats) vs the herring spawning pulse. Diving frequency was 20 % lower in the spawning season, when
  seals ate juvenile herring and pollock (4.43 +- 0.35 vs 5.53 +- 0.53 dives/h), interpreted by the
  authors as less effort on easily handled prey. Prey abundance by season was not measured; seals
  did not track the spawning aggregations.
- Thompson et al. 1991 [S, via Tollit & Thompson 1996, Can J Zool 74:1110, doi 10.1139/z96-123,
  Discussion passage read]: Moray
  Firth, radio-tracked seals plus surveys of overwintering clupeids. Winter 1988-89: clupeids > 90 %
  of the diet by mass and seals used inshore haul-outs and foraging sites "apparently in relation to
  the local availability of overwintering clupeid prey"; in the next three winters clupeids were less
  abundant in the inner firths (fishery data), the diet was sandeel and gadoids, and haul-out and
  foraging data showed a change of foraging AREA. The documented response to a prey decline is a
  diet and area switch, not a measured change in foraging time. Summer radio-tracking in the same
  firth: most trips < 12 h, some up to 6 d and 45 km (Thompson & Miller 1990, J Appl Ecol 27:492,
  doi 10.2307/2404296 [F]).
- Grey seal proxy: winter foraging areas vs bottom-trawl survey (Harvey et al. 2012, MEPS 462:273,
  doi 10.3354/meps09844 [A]): foraging zones had more small plaice, hake, redfish, large herring and
  cod. Aggregative only.
- Porpoise: satellite-tracked distribution (1998-2009; 60 642 km2 north of 56 N, eastern North Sea,
  Skagerrak and Kattegat; ~870 km2 grid cells) best explained solely by herring from the ICES
  acoustic survey; porpoises and herring both high in the Kattegat, along the Norwegian Trench and
  around Skagen (Sveegaard et al. 2012, MEPS 468:245, doi 10.3354/meps09959 [F]).
  C-POD hourly probability of a buzz ("foraging-positive hour"; modelled as hourly presence/absence,
  apparently over all hours rather than porpoise-positive hours [J], so it mixes occurrence and
  foraging) rises with MODELLED, static sandeel density in the Moray Firth, all
  year, more weakly Oct-Mar, and is higher at night (Fernandez-Betelu et al. 2024, PrePARED report
  001 [F]; effect sizes only in figures); seasonal porpoise density in the Sound vs stomach
  contents (Sveegaard et al. 2012, Mar Biol, doi 10.1007/s00227-012-1883-z [A]). All aggregative,
  none per-animal.
- Method caveat for any future pairing: scientific echosounders reduced porpoise C-POD detections by
  65-79 % within ~30 min of pinging (Hubert et al. 2025, bioRxiv 10.1101/2025.11.03.686290 [F]).

## 5. Does foraging time rise when prey is poorer?

Harbour seal:
- Russell 2015 [F]: no link between regional activity budgets and regional population trajectories
  or condition; Western Scotland had the lowest resting (i.e. the highest diving effort) yet a stable
  population. Foraging share is a poor indicator of food stress.
- Vance 2021 [F]: daily PrCA count was not a significant covariate of resting time; trip length is
  argued to be set by accumulating rest need, not patch depletion.
- Womble 2014 [S]: more effort per dive at the site with lower prey density (see 4).
- Thomas 2011 [F]: 20 % fewer dives/h in the season when the diet was juvenile herring/pollock (see 4).
- Moray Firth, clupeid-poor winters after 1988-89: diet and foraging-area switch (Tollit & Thompson
  1996 [S, one Discussion passage], citing Thompson et al. 1991); foraging time was not reported.
- Winter: longer trips, more time at sea in winter in the UK, Kattegat and the Netherlands
  (Sharples 2012 [F], Dietz 2013 [A], Aarts 2016 [A]); whether this is need, prey or temperature is
  not separated in any of them.
- Lactation (need, not prey): diving time and intake rise (Bowen 2001 [A]).
- Kattegat-Skagerrak: harbour seal counts now declining (~3.3 %/yr at the end of 2003-2023) with
  deteriorating body condition reported (Carroll et al. 2025, PLoS ONE 20:e0326933 [A]); no tag study
  of foraging effort accompanies it.
Grey seal proxy: juveniles, especially males, spent more time travelling in winter, "possibly because
they found it harder to fulfil their energetic requirements" (Russell 2015 [F], speculative).
Porpoise: no tag study relating foraging time to prey availability between years, sites or after a
prey decline was found (see 6b).

## 6. Porpoise gaps

(a) Deep / offshore tag data with foraging (buzz) measures:
- None found deeper than the DTAG studies (5-50 m dives in the Belt Seas; Wisniewska 2018, known).
- Greenland satellite-TDR porpoises dived to 410 m offshore (mean max 248 m for 2 females), no
  acoustic data (Nielsen et al. 2018, MEPS 597:259, doi 10.3354/meps12588 [A]).
- Danish waters A-tag + TDR, 3 porpoises: 6-179 dives/h, < 100 to > 50 000 clicks/h; a female in open
  water had 3x the sonar activity of the males and no diel rhythm (Linnenschmidt et al. 2013, Mar
  Mamm Sci 29:E77, doi 10.1111/j.1748-7692.2012.00592.x [A]).
- Japan (Sanriku), A-tags fixed to a bottom gillnet (not animal-borne): 78.2 % of 276 foraging events
  deeper than 25 m (Maeda et al. 2021, PLoS ONE 16:e0246838, doi 10.1371/journal.pone.0246838 [A]).
(b) Is the ~38 % non-foraging time compressible?
- No direct tag evidence. Indirect: captive porpoises' intake cycles seasonally, 7-9.5 % BM/d, with
  intake rising before winter weight gain (Lockyer et al. 2003, NAMMCO Sci Publ 5, doi 10.7557/3.2743
  [A]); wild FMR is stable over the year while intake cycles (Rojano-Donate et al. 2018, J Exp Biol
  221:jeb185827 [A]). Both show intake varying with need, not foraging time varying with prey.
- Tag-derived intake re-analysed (Booth 2020, Mar Mamm Sci 36:195, doi 10.1111/mms.12632 [A]):
  energy intake estimated from published tag foraging rates spans "a broad range of plausible
  levels", driven mostly by assumed prey size, and "in all but the worst case scenarios" porpoises
  are well equipped and "may be capable of recovering from some lost foraging opportunities" - i.e.
  the tag rates do not by themselves show that wild porpoises sit at their energy limit.
- Contrary to the "near-continuous foraging" premise: drone video of Funen porpoises (539 sequences,
  > 130 h) saw foraging in 58 % of videos; of 98 videos with prey interactions, a successful capture
  was recorded in 11 (a per-video count, not a per-attempt success rate),
  and the authors note "little evidence in our large visual dataset supporting such ultrahigh foraging
  rates" (Stedt et al. 2024, Ecol Evol 14:e70671, doi 10.1002/ece3.70671 [A]; visual, shallow, daytime).

## Key numbers

| quantity | value | species / site | grade | source |
|---|---|---|---|---|
| time hauled out, non-breeding | 0.20 | harbour seal, UK | F | Russell 2015 |
| time resting at sea | 0.11 | harbour seal, UK | F | Russell 2015 |
| time in foraging state | 0.47 (0.28-0.62) | harbour seal, SE Scotland | F | Russell 2015 |
| foraging share of at-sea time | 0.59 | harbour seal | D | 0.47 / 0.80 |
| foraging share of at-sea time | 0.48 | grey seal | D | 0.40 / 0.83 |
| female resting, pupping season | 0.76 (Jan 0.34) | harbour seal | F | Russell 2015 |
| at-sea rest, offshore trips | 3.43 h/d, +37 min per trip day | harbour seal, Wadden Sea | F | Vance 2021 |
| PrCA per day | 600-900 (271-973) | harbour seal, Wadden Sea | F | Vance 2021 |
| PrCA per non-rest hour at sea | ~39 | harbour seal | D | 800 / 20.6 h |
| attempts per dive | ~3 (accel.), 3.5 (video) | harbour seal | D | Vance; Heaslip 2014 |
| dives with prey encountered | 0.60 | harbour seal, Sable | F | Heaslip 2014 |
| capture success per attempt | 0.38-0.80 by prey type | harbour seal, Sable | F | Bowen 2002 |
| mean prey mass implied by ration | 5-11 g | harbour seal | D/J | 3.5 kg / 320-640 prey |
| meals per day (stomach temp.) | 1.36 (0-2.9) | grey seal, Sable | D on F | Austin 2006 |
| dive bouts with a meal | 0.27 | grey seal, Sable | F | Austin 2006 |
| dives/h, easy vs other prey season | 4.43 vs 5.53 | harbour seal, Salish Sea | F | Thomas 2011 |
| videos with a seen capture, drone | 11 of 98 with prey interaction | porpoise, Funen | A | Stedt 2024 |
| seal intake while foraging, incl. search | 13-34 kJ/min (15-cm prey) | harbour seal, Sable | D | Bowen 2002 T2, T4 |
| foraging time to meet 5.1 % BM/d | 12-18 h/d (15-cm), 7-11 h (20-cm) | harbour seal | D/J | see 3 |

## Gaps (searched, not found)

- Any harbour seal or porpoise FUNCTIONAL RESPONSE from the field: per-animal capture or intake rate
  against concurrently measured prey density (echosounder, trawl). Searched: tag + echosounder/prey
  field/trawl survey for both species, Moray Firth, Wadden Sea, Bay of Fundy, Pentland, Baltic.
- Harbour seal PrCA by day/night or by season; any tag series covering the August moult.
- Harbour seal intake per foraging hour from a tag (camera with prey size, or stomach temperature in
  free-ranging adults).
- Between-year or before/after-prey-collapse changes in harbour seal or porpoise foraging time from
  tags (searched sandeel, herring, Moray Firth, Wadden Sea, Kattegat-Skagerrak, Baltic).
- Porpoise buzz data from water deeper than ~50 m or offshore; porpoise evidence that non-foraging
  time shrinks when food is poor or need is high.
- Skagerrak/Kattegat harbour seal activity budgets with a foraging state (only movement / haul-out
  studies found).
