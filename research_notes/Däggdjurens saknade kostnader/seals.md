# Harbour seals: energy costs and foraging-time limits the model does not charge

Scope: wild harbour seals (Phoca vitulina) of the Kattegat-Skagerrak, and a model seal group that lives
the whole year in a 60 x 60 km offshore box (57.81-58.31 N, 10.07-11.15 E; 100-300 m Norwegian Trench
slope, no land). Question: which costs and time limits on foraging do wild seals carry that the model does
not charge, how large are they, and when in the year do they fall?

Tags: [F] read in the primary source (or its full-text abstract); [S] seen through another paper, review,
report, search snippet, page summariser or an earlier project note; [J] my own arithmetic or judgement. Nothing here is fitted to model output.

Not redone here (see the earlier notes): resting and field metabolic rates, HIF, intake ceilings, blubber
energy, assimilation (`Parametervärden för sälar i Skagerrak/energetics.md`); counts, survival, Leslie
mean mass (`population_and_mortality.md`); haul-out bout lengths and the Riaz 17 % figure
(`distribution_and_impacts.md`); how many seals reach the box (`Bärförmåga för säl och tumlare/seals.md`,
`seal_box_kernel.py`); starvation line and seasonal fat (`Svältgräns och startreserv/mammals_copepods.md`).

## 0. Model as charged (from the task; per tonne of seal; 1460 ticks/yr)

- Eat tick 75 MJ/t (0.30 MJ/kg/d, HIF included), move 65, rest 50. Trained seals: eat ~91 %, move ~9 %.
- Annual bill at the eat cost ~105 000 MJ/t/yr. In model ME units this is close to Olesiuk's (1993)
  whole-population daily requirement (0.33 MJ/kg/d gross x 0.87 = 0.29 MJ/kg/d ME) [J, from the energetics
  note], but 30 % below Härkönen & Heide-Jørgensen's (1991) Skagerrak requirement (0.47 gross = 0.41 ME).
- Production is one pool at ~0.2 /yr gross at 10 000 MJ/t; no sexes, ages, births, moult, haul-out,
  commuting. Library pair ceilings 1/h: benthivores h 21.2 (0.047 t/t/tick), whiting 22.6, water column 23.9.
- Measured realised state: fill 0.98 every day, net growth ~r_max, ration ~22 t/t/yr. At 91 % eat ticks that
  ration is 22 / (1460 x 0.91) = 0.0166 t/t per eat tick = ~35 % of the benthivore ceiling [J].

## 1. The accounting basis decides what "missing" means [J]

The box holds no haul-out, so a model tonne can be read two ways, and the missing items differ:

- **Reading R (resident).** A model tonne is a whole seal population living in the box. Its daily bill
  (~0.30 MJ/kg/d) is then about right as a whole-day mean (Olesiuk level), and what is missing is (a) the
  reproduction, moult and male-breeding items of sections 3-5 and (b) a TIME limit: no intake during the
  hours a real seal is ashore, so the whole day's food must be caught in the remaining at-sea time.
- **Reading K (kernel).** `seal_box_kernel.py` converts colony counts to box tonnes with x 0.8 "share of
  time at sea", i.e. a box tonne is a tonne of seals AT SEA. A real population of B / f_sea eats only at sea,
  so each box tonne must catch the whole population's daily requirement divided by f_sea:
  0.29 / 0.75 = 0.39 ME MJ/kg/d (Olesiuk) or 0.41 / 0.75 = 0.55 (H&HJ), against the 0.30 charged.
  The missing item is then a LOADING of +30 % (annual, f_sea 0.75) to +80 % (August, f_sea ~0.55) on the
  per-box-tonne requirement, not lost time. Transit (section 2.2) is already inside the kernel's usage
  shares and adds nothing.

Below, haul-out is given as a share of the 24-h day so that either reading can use it. The items must not
be stacked across the two readings.

## 2. Time-budget limits

### 2.1 Haul-out (time ashore = no foraging)

Findings:
- Kattegat (66 harbour seals tagged 2004-2017, satellite): highest haul-out probability at night all year
  except adults in the mating season (daytime); "Harbor seal haulout probabilities were similar to other
  parts of their range during autumn, winter, and spring, but lower during summer"; June and August data
  "suggest that previous abundance estimates were too low". Galatius et al. 2026, abstract via Crossref [F,
  abstract only; monthly values not read, full text blocked].
- Norwegian Skagerrak, post-moult Aug-Nov 2017-22 (GPS phone tags, n = 26): mean haul-out bout 5.8 h
  (0.2-27.7 h); 74.3 haul-outs per seal over 103.6 d -> ~17 % of time ashore. Riaz et al. 2026 [S, full text read
  through a page summariser]; the
  17 % is a product of means [J, from `distribution_and_impacts.md`].
- Svalbard (n = 60): immature and mature seals 5.2 h/d (22 %) in September falling to 1.2 h/d (5 %) in
  February, 4 h/d (17 %) in June; "In more southerly populations, these age groups haul out ~25-30 % of the
  time in the early autumn and ~11-18 % in the winter". Tags went on after the moult; no July-August data.
  Hamilton et al. 2014 [F; the southern figures are their citation, so S for those].
- West Scotland: daily mean time hauled out 11-27 %, varying with place, time and sex. Cunningham et al.
  2009 [S]. San Juan Islands TDR: 16.5 % (breeding season) and 16.9 % (non-breeding) of time hauled out.
  Howard 2009 [S, via the energetics note].
- Moult: Orkney seals "were present on the haul-out site during 80 % of the days of the moulting season";
  Alaska ~50 % and 41 % of days just before and after it (Thompson 1987; Pitcher & Calkins 1981, as cited by
  Härkönen & Heide-Jørgensen 1990) [F for the citation; days present, not hours ashore]. 57 % of the
  population ashore at the late-August survey time (Härkönen & Harding 2001 via Olsen et al. 2010) and 0.72
  of time hauled out during the moult vs 0.34 post-moult (Lonergan et al. 2013; Cunningham et al. 2009, as
  cited by Paterson et al. 2021) [S]. The survey figures are shares ashore in the daytime low-tide window,
  i.e. UPPER bounds for the 24-h share [J]; Galatius' "lower during summer" points the same way.
- Skagerrak calendar (Naturvårdsverket 2023 report 7129, citing Härkönen & Heide-Jørgensen 1990, Infantes et
  al. 2021, Härkönen et al. 2002) [S]: births from late May/early June, peak ~19 June, last in early July;
  lactation 3-4 weeks; mating at the end of lactation in July; delayed implantation; moult starts late July
  with 1-3-year-olds, adult females early August, adult males late August; the largest share ashore in late
  August; in early summer pregnant females are >90 % of the seals on land while the others stay at sea.
- At-sea rest: on offshore trips Wadden Sea seals rested a median 205.8 min/d (~14 % of the day) at sea,
  rising 36.9 min per day of trip; prey-capture attempts in transit matched those at the offshore sites.
  Vance et al. 2021 [S, via `Sälars jakt i ljus och mörker/diel_foraging.md`, which read the full text].

Monthly 24-h share ashore, population mean, for the Skagerrak [J synthesis of the above; ranges, not data]:

| Month | Share ashore h | Main reason | Basis |
|---|---|---|---|
| Jan-Mar | 0.08-0.18 | winter, longest trips | Hamilton (southern 11-18 %), Svalbard 5 % |
| Apr-May | 0.15-0.25 | pre-breeding; pregnant females gather in May | Galatius peak Mar-May (W Baltic) |
| Jun | 0.20-0.35 | pupping and lactation (mothers mostly ashore or near shore) | NV 7129, Bowen 2001 |
| Jul | 0.20-0.35 | mating (adult males display at sea, see 4.2), juvenile moult starts | NV 7129 |
| Aug | 0.35-0.55 | moult peak | survey shares 0.57-0.72 are upper bounds |
| Sep | 0.25-0.40 | late adult-male moult | Svalbard 22 %, southern 25-30 % |
| Oct-Dec | 0.15-0.25 | post-moult | Riaz 17 % (Aug-Nov), Scotland 11-27 % |
| Annual | 0.20-0.30 | | |

Magnitude [J]:
- Reading R: a model seal eats on ~91 % of ticks. A real seal forages at most (1 - h)(1 - r_sea), with
  r_sea ~0.14 at-sea rest (Vance; partly overlapping the model's 9 % non-eat ticks, so the factor is not
  stacked on 0.91): annual 0.75 x 0.86 = ~0.65 of the day; August 0.45-0.65 x 0.86 = 0.39-0.56.
  To catch the same ration, the per-foraging-tick intake must rise by 0.91 / 0.65 = x1.4 (annual) and
  x1.6-2.3 in August, i.e. from 0.0166 to ~0.023 t/t/tick (49 % of the benthivore ceiling) annually and
  0.027-0.038 (58-80 %) in August. Energy: a tick ashore costs ~1.0-1.2 x rest (hauled-out RMR 45-52 MJ/t/tick;
  +18 % while moulting, Paterson et al. 2021 [S via the energetics note]), less than an eat tick, so time
  ashore SAVES ~15-30 MJ/t per tick but forfeits that tick's intake.
- Reading K: loading on the per-box-tonne requirement h / (1 - h): +25-43 % annual, +54-122 % in August, of
  the whole-population daily requirement (not of the eat cost).

### 2.2 Central-place foraging (commuting from coastal haul-outs)

Findings:
- Distance to haul-out is the "primary driver of distribution for harbour seals in all regions" (UK, Carter
  et al. 2022) [S, via `Bärförmåga.../seals.md`, which read the PDF].
- UK regions: average trip duration from 4.5 d (Moray Firth) to < 1 d (Thames); short trips where deep water
  is close to the haul-out (Orkney, Shetland, Outer Hebrides); mean trip distance males 36.6 km, females 30.7 km
  (all regions); The Wash 86 km (SD 111). Sharples et al. 2012 [F, full text via Europe PMC].
- Anholt (Kattegat): almost all at-sea positions within 40 km of the haul-out; trip extent tied to duration
  (Andersen et al. 2013) [S]. Norwegian Skagerrak haul-outs mostly within 25 km of the tagging site (Riaz 2026)
  [S]. No Swedish Skagerrak at-sea tracking found.
- Swimming at the preferred 1.4 m/s costs 2.2-2.4 x RMR (Davis et al. 1985; Williams 1987, via Olesiuk 1993)
  [F], i.e. ~1.25-1.3 x the model's rest, which is the model's move cost (energetics note) [J].

Box geometry [J; straight-line (equirectangular) distances from the 60 x 60 cell centres to the seven haul-out anchors of `seal_box_kernel.py`; script not kept]: nearest haul-out
distance over the box is 6-80 km, median 43 km; 28 % of the box lies within 30 km and 61 % within 50 km.
A round trip to the median cell at 1.4 m/s takes ~17 h (20 km: 8 h; 50 km: 20 h; 70 km: 28 h).

Magnitude [J]: on a 1-4-day trip to the box median, transit is ~18-40 % of the trip. Transit costs about what
the model's move tick costs, so the ENERGY cost is already in the model's price list; it is a TIME item.
Because seals catch prey in transit (Vance 2021), transit is foraging outside the box, not dead time: under
reading R it lowers the share of the population's food taken from the box (and its predation on box prey);
under reading K it is already inside the kernel's usage shares. It does not by itself make box food limiting.

## 3. Reproduction (females)

Findings:
- Olesiuk 1993 [F]: term foetus 10.2 kg at 7.2 MJ/kg = 73.4 MJ, placenta 5.9 MJ, net foetal investment
  79.3 MJ, gross 113 MJ; pup gain birth -> weaning 13.8 kg at 33.1 MJ/kg = 456.8 MJ plus 172.4 MJ pup
  maintenance over 5.5 weeks = net nursing 629.2 MJ, gross 946 MJ; "about 1060 MJ for each reproductive
  female" per year. Lactating DER 2.8 x that of non-lactating females of equal mass; lactation 89 % of the
  cost of reproduction; net reproduction 3.2 % of the population's gross budget (4.5 % of NE).
- Härkönen & Heide-Jørgensen 1991 (Skagerrak model, via Olesiuk 1993) [S]: 4.5 % of metabolisable energy to
  reproduction, 1.5 % to the moult, 2.0 % to growth.
- Sable Island (n = 17, 24-d lactation): maternal mass -33 % over the first 19 d; mothers withdrew 713.8 MJ
  (60.5 % of stored energy), pups deposited 346.8 MJ (48.7 % of it) - Bowen, Oftedal & Boness 1992 [S, search
  snippet; the fat mass is garbled in the snippet]. Females lost 32 % of postpartum mass and 62 % of body
  energy by late lactation, 97 % of it from fat; food intake rose six-fold through lactation, less in heavier
  mothers - Bowen et al. 2001 [S, abstract via search]. Feeding trips start about halfway through lactation
  and last 7 h or more (Parks Canada, Sable Island) [S].
- Skagerrak: pups ~8 kg at birth -> 18-25 kg at weaning after 3-4 weeks of suckling; mothers fall from ~72 to
  ~46 kg (~37 %) (Härkönen & Heide-Jørgensen 1990, via Naturvårdsverket 2023) [S].
- Pregnancy rate of Swedish west-coast females aged 6-25: 67 % (8/12) in 2022/23 (NRM 2024) [S, via the
  population note]; "one pup per year when food is free, every second year at lower food" (Harding 2022) [S].

Demography [J; a 40-class female Leslie matrix plus a male cohort, with the survival, pregnancy, age-at-first-pup
and mass-at-age assumptions of `population_and_mortality.md` section 3 (s0 0.40-0.75, s1-3 0.85-0.89, adult F 0.95,
adult M 0.91, pregnancy 0.67-0.90, first pup at 4-5); script not kept]: 3.3-4.4 births per tonne of population per year; mothers 23-30 %
of biomass; mature females 33-40 %; males aged 5+ 28-32 %; mean mass 53-58 kg. (My birth-flow variant gives
lambda 1.102 for the parameter set the earlier note lists at 1.119; the per-tonne numbers are used as a range.)

Magnitude [J]:
- Cost per birth in model units (ME = 0.87 x Olesiuk's gross): foetus 113 x 0.87 = ~100 MJ, nursing
  946 x 0.87 = ~820 MJ. Two parts of the nursing cost are already paid by the model: the tissue of a weaned
  pup through its production term (18-25 kg x 10 MJ/kg = 180-250 MJ, up to ~380 MJ if a reserve fill is priced
  in), and the pup's own upkeep while suckling, since the pup tonnes are biomass and billed like any other
  (Olesiuk's 172.4 MJ net = ~225 MJ in these units). Missing: nursing ~220-420 MJ + foetus ~100 = ~320-520 MJ
  per birth.
- Per tonne of population: lactation 3.3-4.4 x 220-420 = 730-1 850 MJ/t/yr, gestation 330-440, together
  **~1 000-2 300 MJ/t/yr = 1.0-2.2 % of the annual bill**. Gestation falls Jan-May (foetal growth after
  implantation; a judgement on timing); lactation falls late May-early July, ~75 % of it in June:
  **June +550-1 400 MJ/t, i.e. +6-16 % on the June bill (~8 750 MJ/t)**, July +180-460.
- Drawn from stores (observed under the mothers' reduced intake, not a deficit at a flat ration): 26 kg lost
  per Skagerrak mother x ~25.5 MJ/kg = ~660 MJ per mother [J: 25.5 MJ/kg = 713.8 MJ / ~28 kg, where 28 kg
  is 33 % of a ~86 kg postpartum mass that I inferred from the snippet's fat figures, not a reported mass]; x 3.3-4.4 = **2 200-2 900 MJ/t of population in ~4 weeks = 42-56 % of
  the model's 5 200 MJ/t reserve capacity** (this draw includes the mothers' own upkeep while ashore).
- Time: mothers (23-30 % of biomass) forage little in early lactation and only near the haul-out later, so
  ~0.23-0.30 x ~20 d / 365 = 1.3-1.6 % of the population's annual foraging time is lost, all in June, and
  none of it in an offshore box.

## 4. Moult and male breeding

### 4.1 Moult (July-September)

Findings:
- Captive wild-caught adult males: post-haul-out VO2 over 3 h 0.76 L/min while moulting vs 0.62 post-moult,
  ~+18.4 % (~500 kJ per haul-out), highest in the first 40 min (Paterson et al. 2021) [S, values from the
  energetics note, which read the PDF]. RMR was reported LOWER during the moult in fasting or post-absorptive
  harbour and spotted seals (Ashwell-Erickson et al. 1986; Rosen & Renouf 1998) [S]. Seals must haul out for
  longer as the moult proceeds (Paterson 2019 thesis abstract) [S].
- Captive seals voluntarily reduce intake during the moult and usually lose mass then (Rosen & Renouf 1998;
  Kastelein et al. 2005) [S]. Wild adults are leanest in Aug-Sep: Alaska all cohorts leanest in September,
  adults +10.68 points of body fat by January (Karpovich et al.) [F abstract]; SW Baltic/Kattegat adults
  lowest Aug-Sep (Siebert et al. 2022) [S, via mammals_copepods.md, which read it].
- Moult period for individuals: "1-2 months" (NOAA species page) [S]; harbour seal moult is diffuse, not
  catastrophic [S]. No individual duration from a primary source was found.
- H&HJ 1991 put the moult at 1.5 % of metabolisable energy [S].

Magnitude [J]: energy 1.5 % of ME -> 1 600 MJ/t/yr on the model's bill (2 200 on H&HJ's own higher bill),
**1.5-2.1 %, July-September (mostly August)**. The sign of the metabolic change is contested (hauled-out cost
up, fasting RMR down), so the energy item could be near zero; the moult's main effect is TIME (2.1: August
h 0.35-0.55) and voluntary hypophagia.

### 4.2 Male breeding season (late June-July)

Findings (Sable Island, Coltman et al. 1998, abstract via search) [S]: breeding males lost 0.47 +/- 0.04 % of
initial mass per day over the ~4-week season (n = 34; one snippet garbles this to 0.04 %); total energy
expenditure 33.3 +/- 1.9 MJ/d = 3.9 +/- 0.2 W/kg (n = 17); foraging supplied 61.8 +/- 4.0 % of it.
Loss composition 64.3 % fat, 27.8 % water, 6.9 % protein [S, via mammals_copepods.md]. Free-living males in
the mating season ~6 x Kleiber, in negative energy balance (Reilly & Fedak 1991) [S]. Kattegat adults shift to
daytime haul-out in the mating season (Galatius 2026) [F abstract].

Magnitude [J]: 3.9 W/kg = 0.337 MJ/kg/d, +12 % on the model's eat cost; 0.382 x 33.3 = 12.7 MJ/d from stores
x 28 d = ~360 MJ per ~99-kg male = 3.6 MJ/kg. With males 5+ at 28-32 % of biomass: extra expenditure
~300 MJ/t/yr (0.3 %), store draw ~1 000-1 150 MJ/t in late June-July, lost foraging ~0.38 x 28 d x 0.3 /
365 = ~0.9 % of annual foraging time. Small on the year, concentrated in July, near the coast.

## 5. Other candidates (brief)

- **Thermoregulation.** Thermoneutral in 6-17 C water in every model found; waste heat of HIF and swimming
  (~59 W per average seal) covers the 18-36 W an elevated RMR at 0 C would cost (Olesiuk 1993) [F]. Since the
  model's eat cost includes HIF: ~0 for adults [J]. Juveniles: in-water lower critical temperature ~10 C for
  26-50 kg seals (cited by Hamilton et al. 2014) [S]; lean Skagerrak pups (17 kg in October) survive their first
  winter at 0.63-0.65 vs 0.95-0.96 at 25-32 kg (Harding et al. 2005) [S] - a winter cost for weaned pups, not
  quantified.
- **Juvenile metabolism.** Elevated juvenile maintenance is 8.4 % of Olesiuk's population budget [F]; the
  model's rest 50 was already chosen as a population (not adult) value (energetics note), so it is mostly
  charged.
- **Diving to 100-300 m** [J, not sourced, flagged]: transit to the bed at an assumed ~1.2 m/s vertical speed
  takes ~5.6 min at 200 m vs ~1.4 min at 50 m; with 4-8-min dives the bottom-time share would roughly halve.
  Adults do forage in 150-200 m basins (Bjørge et al. 1995) [S]. This is a search-time limit that may already
  be in the encounter-derived attack rates; check before treating it as missing.
- **Disease and parasites.** PDV (1988, 2002: ~50-60 % mortality) and the 2014 influenza (~10 %) are
  mortality pulses, not steady energy costs (population note) [S]. Not quantified as energy.
- **Endogenous appetite.** Captive intake swings 2.5-10 x over the year, lowest at the moult (Rosen 1995;
  Rosen et al. 2021; Renouf & Noseworthy 1991) [S/F abstracts, energetics and mammals_copepods notes]: an
  intake limit, not a cost.

## 6. Summary and closure tests

| Rank | Item | Magnitude | Months | Kind | Confidence |
|---|---|---|---|---|---|
| 1 | Haul-out (R: lost time; K: loading) | h 0.20-0.30 annual, 0.35-0.55 Aug. R: foraging share 0.91 -> ~0.65 (0.39-0.56 Aug). K: requirement per box tonne +25-43 % annual, +54-122 % Aug | all, peak Aug, Jun (mothers) | time | direction high; Skagerrak summer 24-h shares not measured (medium-low) |
| 2 | Lactation (+ gestation, rank 6) | 730-1 850 MJ/t/yr (0.7-1.8 %); June +6-16 % of the month's bill; store draw 2 200-2 900 MJ/t in ~4 weeks (42-56 % of the 5 200 reserve) | late May-early Jul | energy + time | medium |
| 3 | Moult | 1 600-2 200 MJ/t/yr (1.5-2.1 %), possibly ~0; voluntary hypophagia | Jul-Sep (Aug) | mostly time/appetite | low-medium |
| 4 | Male breeding | +300 MJ/t/yr (0.3 %); store draw ~1 000-1 150 MJ/t; ~0.9 % of foraging time | late Jun-Jul | time | medium (Sable Island) |
| 5 | Commuting to the box | transit 18-40 % of a 1-4-d trip; energy already in the move cost | all | time outside the box | low (no local trips) |
| 6 | Gestation | 330-440 MJ/t/yr (0.3-0.4 %; inside the 1.0-2.2 % reproduction total) | Jan-May | energy | medium |
| 7 | Deep diving | bottom-time share ~halved at 200 m (unsourced) | all | time | low |
| - | Thermoregulation, disease | ~0 / pulses | winter / rare | - | - |

Energy items together (2, 3, 4, 6): ~3 000-4 800 MJ/t/yr = **2.8-4.6 % of the bill**, of which ~2 600-4 400 in
June-September (+7.5-12.5 % on those four months; June alone +7-17 %).

Closure test 1 (summer draws vs measured swing) [J]: June-September store draws OBSERVED under the animals'
own reduced intake (not deficits at a flat ration) - mothers 2 200-2 900 + males 1 000-1 150 = 3 200-4 000 MJ/t of population - against the measured seasonal fat
swing scaled to the population (adults 10.7 points x 39 MJ/kg = ~4 200 MJ/t on ~60 % of the biomass; subadults
6.1 points = ~2 400 MJ/t on the rest; ~3 400 MJ/t in all, Alaska). Same order: no gross double counting, and it
does not call for a large moult energy cost (consistent with section 4.1's contested sign); the test mixes
Alaska, Sable Island and Skagerrak animals, so it is a check of order of magnitude only.

Closure test 2 (refill) [J]: at the benthivore ceiling a seal assimilates ~0.047 t/t/tick x ~4 500 MJ/t x 0.85
= ~180 MJ/t/tick against an eat cost of 75, a surplus of ~105 MJ/t/tick. The June lactation draw (2 200-2 900)
would refill in ~21-28 ticks (5-7 days), the July male draw in ~2-3 days. So **energy items alone cannot hold
the model's fill down**: a seal that can reach its ceiling simply eats ~3-5 % more. A lean season can only
come from limits on intake: time ashore (reading R), the at-sea loading (reading K), voluntary hypophagia at
the moult, and - decisively - whether the encounter rate at the box's prey densities, not the Holling ceiling,
binds once the ration has to be caught in 0.39-0.65 of the day (50-80 % of the ceiling per foraging tick in
August). That last check is a model calculation (the seals' potential ration at box prey densities) that I did
not run.

## 7. Main uncertainties

1. **Accounting basis (R vs K).** Under K every box tonne must catch 1 / f_sea of a whole-population ration
   (+30 % annual, ~+80 % August); under R the same numbers are a time limit. This choice moves the requirement
   more than all itemised costs together.
2. **24-h summer haul-out share in the Skagerrak.** Only survey-window shares (0.57-0.72, upper bounds) and
   Galatius 2026's statement that Kattegat summer haul-out is LOWER than elsewhere were available; the monthly
   values are in Galatius 2026 (full text not read). The August value sets the depth of the seasonal intake cut.
3. **Overall requirement level.** H&HJ's Skagerrak requirement (0.41 ME MJ/kg/d) is ~40 % above Olesiuk's
   (0.29), mainly because of how juvenile costs were scaled; this gap is larger than every item in section 6.

## References

- Andersen SM et al. 2013. Aquatic Conserv. doi:10.1002/aqc.2393 (record: https://openpolar.no/Record/crwiley:10.1002%2Faqc.2393) [S]
- Ashwell-Erickson S, Fay FH, Elsner R, Wartzok D 1986. Can J Zool 64:1086-1094. doi:10.1139/z86-163 [S]
- Bowen WD, Oftedal OT, Boness DJ 1992. Physiol Zool 65:844-866. doi:10.1086/physzool.65.4.30158543 [S]
- Bowen WD, Iverson SJ, Boness DJ, Oftedal OT 2001. Funct Ecol 15:325-334. doi:10.1046/j.1365-2435.2001.00530.x [S]
- Carroll D et al. 2025. PLOS ONE. doi:10.1371/journal.pone.0326933 (via the population and carrying-capacity notes)
- Carter MID et al. 2022. Front Mar Sci 9:875869. https://eprints.gla.ac.uk/274391/1/274391.pdf (via `Bärförmåga.../seals.md`)
- Coltman DW, Bowen WD, Boness DJ, Iverson SJ 1998. Physiol Zool 71:387-399. doi:10.1086/515418 [S]
- Cunningham L et al. 2009. Harbour seal movements and haul-out patterns: implications for monitoring and management. St Andrews portal record https://research-portal.st-andrews.ac.uk/en/publications/harbour-seal-movements-and-haul-out-patterns-implications-for-mon/ (via `diel_foraging.md`) [S]
- Galatius A, Teilmann J, et al. 2026. Mar Mamm Sci. doi:10.1111/mms.70208 (abstract via api.crossref.org) [F abstract]
- Hamilton CD et al. 2014. PLOS ONE 9:e86055. doi:10.1371/journal.pone.0086055 [F] (PDF in papers/)
- Härkönen T, Heide-Jørgensen MP 1990. Z Säugetierkunde 55. https://archive.org/download/biostor-183335/biostor-183335.pdf [F]
- Härkönen T, Heide-Jørgensen MP 1991. Ophelia 34:191-207 (via Olesiuk 1993) [S]
- Härkönen T, Harding KC, Lunneryd SG 1999. J Appl Ecol 36:825-841. doi:10.1046/j.1365-2664.1999.00434.x (not read)
- Harding KC et al. 2005 (pup winter survival; via Naturvårdsverket 2023 and the population note) [S]
- Karpovich SA, Pendleton GW, Blundell GM (ADF&G). https://www.adfg.alaska.gov/static/home/library/pdfs/wildlife/research_pdfs/differences_harbor_seal_percent_body_fat_predict_population_trends.pdf [F abstract]
- Naturvårdsverket 2023. Rapport 7129, Reproduktionsperioder och andra störningskänsliga perioder hos säl. https://naturvardsverket.se/4aff4a/globalassets/media/publikationer-pdf/7100/978-91-620-7129-5.pdf [F for the report; S for its citations]
- NOAA Fisheries, harbor seal species page. https://www.fisheries.noaa.gov/species/harbor-seal [S]
- Olesiuk PF 1993. Fish Bull 91:491-515. https://spo.nmfs.noaa.gov/sites/default/files/pdf-content/1993/913/olesiuk.pdf [F]
- Olsen MT et al. 2010. NAMMCO Sci Publ 8:77-94 (via `distribution_and_impacts.md`) [S]
- Parks Canada, Sable Island harbour seals. https://parks.canada.ca/pn-np/ns/sable/nature/animaux-animals/phoques-communs-harbour-seals [S]
- Paterson WD et al. 2021. Physiol Biochem Zool 94:152-161. https://research-repository.st-andrews.ac.uk/bitstream/10023/25035/1/Moss_2021_PBZ_Increased_metabolic_rate_VoR.pdf [S, via the energetics note]
- Paterson W 2019. Energetics of moulting in phocid seals. PhD thesis, St Andrews. https://research-portal.st-andrews.ac.uk/en/studentTheses/energetics-of-moulting-in-phocid-seals/ [S, abstract]
- Reilly JJ, Fedak MA 1991. J Zool 223:461-468 [S]
- Riaz J et al. 2026. Ecol Evol. doi:10.1002/ece3.72718 (PMC12796850) [S, via a page summariser]
- Rosen DAS, Renouf D 1998. Can J Zool 76:1520-1528. doi:10.1139/z98-080 [S, abstract]
- Sharples RJ et al. 2012. PLOS ONE 7:e37216. doi:10.1371/journal.pone.0037216, PMC3357409 (full text via Europe PMC) [F]
- Vance HM et al. 2021. Sci Rep. PMC7985366 (via `diel_foraging.md`) [S]
