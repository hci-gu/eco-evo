# Harbour seals: energy an at-sea tonne must catch, by month

Scope: Kattegat-Skagerrak harbour seals (Phoca vitulina) using a 60 x 60 km offshore box in the
eastern Skagerrak (58.1 N, 100-300 m, Norwegian Trench slope). The box has no haul-out. Its nearest
haul-outs (Lysekil, Vaderoarna, Koster, Hvaler) lie 20-80 km inshore of it.

The quantity:

    intake per at-sea tonne (m) = population daily requirement per kg (m) / share of the 24-h day at sea (m)

This note builds on `seals.md` (same folder), `../Parametervärden för sälar i Skagerrak/energetics.md`
and `../Bärförmåga för säl och tumlare/seals.md` plus `seal_box_kernel.py`. It does not repeat them.

Tags:
- [F] read in the primary source (full text, or a table or figure read off the PDF);
- [A] abstract only;
- [S] via another paper, a review, a search snippet or an earlier project note;
- [J] my own arithmetic or judgement.

Nothing here is fitted to model output. The model's numbers appear only in the comparison column:
eat cost 0.30 MJ/kg/d, ceiling ~3.6x that.

Energy convention: GE = gross energy; ME = metabolisable energy = 0.87 GE (6 % faeces + 7 % urine;
Olesiuk 1993 [F]). The heat increment of feeding (HIF, 17 % of GE in Olesiuk) is inside ME, as in the
model's eat cost. So the model comparison is in ME. The requirements below include growth and
reproduction (~4-6 % of the budget); the model's eat cost does not, since the model pays production
through its growth term. Strictly, the matching expenditure is ~0.95 x the values given.

## 0. Answer

Central requirement of the population: **0.30 MJ/kg/d ME (0.35 GE)**, range 0.25-0.41 ME
(0.29-0.47 GE), at a population mean mass of ~55 kg (section 1). Annual mean share of the day
ashore: **0.205** (range 0.13-0.29), i.e. 0.80 at sea (section 2).

Per at-sea tonne (section 4 gives the formula and a coupling term c):

| Month | Share ashore h, central | h range | c | ME per at-sea kg (MJ/kg/d) | GE | x 0.30 | R range at central h (ME) | x 0.30 | h range at central R (ME) | x 0.30 |
|---|---|---|---|---|---|---|---|---|---|---|
| Jan | 0.14 | 0.08-0.20 | 1.02 | 0.36 | 0.41 | 1.19 | 0.30-0.49 | 0.99-1.63 | 0.34-0.38 | 1.14-1.25 |
| Feb | 0.12 | 0.06-0.18 | 1.03 | 0.35 | 0.40 | 1.17 | 0.29-0.48 | 0.98-1.60 | 0.34-0.37 | 1.12-1.23 |
| Mar | 0.15 | 0.08-0.22 | 1.02 | 0.36 | 0.41 | 1.20 | 0.30-0.49 | 1.00-1.64 | 0.34-0.38 | 1.14-1.27 |
| Apr | 0.18 | 0.12-0.25 | 1.01 | 0.37 | 0.42 | 1.23 | 0.31-0.50 | 1.03-1.68 | 0.35-0.39 | 1.17-1.31 |
| May | 0.20 | 0.14-0.28 | 1.00 | 0.38 | 0.43 | 1.25 | 0.31-0.51 | 1.04-1.71 | 0.36-0.40 | 1.19-1.35 |
| Jun | 0.24 | 0.16-0.35 | 0.99 | 0.39 | 0.45 | 1.30 | 0.32-0.53 | 1.08-1.77 | 0.36-0.44 | 1.21-1.45 |
| Jul | 0.25 | 0.16-0.35 | 0.98 | 0.39 | 0.45 | 1.31 | 0.33-0.54 | 1.09-1.79 | 0.36-0.44 | 1.21-1.45 |
| Aug | 0.38 | 0.25-0.55 | 0.93 | 0.45 | 0.52 | 1.50 | 0.38-0.62 | 1.25-2.06 | 0.39-0.58 | 1.31-1.93 |
| Sep | 0.28 | 0.18-0.40 | 0.97 | 0.40 | 0.47 | 1.35 | 0.34-0.55 | 1.12-1.84 | 0.37-0.46 | 1.23-1.54 |
| Oct | 0.20 | 0.14-0.28 | 1.00 | 0.38 | 0.43 | 1.25 | 0.31-0.51 | 1.04-1.71 | 0.36-0.40 | 1.19-1.35 |
| Nov | 0.17 | 0.12-0.25 | 1.01 | 0.37 | 0.42 | 1.22 | 0.31-0.50 | 1.02-1.67 | 0.35-0.39 | 1.17-1.31 |
| Dec | 0.15 | 0.10-0.22 | 1.02 | 0.36 | 0.41 | 1.20 | 0.30-0.49 | 1.00-1.64 | 0.35-0.38 | 1.16-1.27 |
| Year | 0.205 | 0.13-0.29 | | 0.38 | 0.44 | 1.27 | | | | |

How to read the table [J]:
- Every entry is [J], built from the sourced inputs of sections 1-2.
- The R range and the h range are given separately, at the other input's central value. Pairing a
  high R with a high h would stack incompatible extremes (section 4.1).
- The monthly seasonal factor of the requirement itself is set to 1 (section 1.5): no source gives a
  monthly requirement shape. The month-to-month signal in the table comes from the time ashore only.
- Box seals are not the population mean seal (section 3). They are mostly yearlings and subadults.
  A box biomass that is 50-90 % age 0-2 needs 0.34-0.41 ME per kg over the whole day (against the
  central 0.30). Per at-sea tonne that is 0.43-0.52 ME on the annual mean (x1.4-1.7 of 0.30).
- The summer rows (lactation, mating, moult) barely apply to the box: in Jun-Aug all age classes
  stay near the haul-outs (section 3.1).
- Even the highest cell (0.62 ME, August) is ~0.57 of the model's intake ceiling (~1.08 MJ/kg/d).
  The requirement alone does not reach the ceiling.

Use in a fixed-biomass model: see section 4.2. The h(m) signal cancels if the box biomass is held
at the annual at-sea level.

## 1. Part 1: the population daily requirement

### 1.1 The two estimates and what each includes

**Olesiuk 1993, Strait of Georgia** [F, full text and Tables 1-2 read]
- Method: an energetic life table, 15,810 seals, population growing 12.5 %/yr. Each sex and age
  class (0-29 yr) has its own mass, BMR, a juvenile correction (1.8x at weaning falling to 1.0 at
  maturity), growth, and reproduction for females.
- Mean per-capita gross daily energy requirement (DER) is 172 W at a mean mass of 44.7 kg. That is
  0.33 GE / 0.29 ME MJ/kg/d. Per class it runs from 150 W (yearlings) to 215 W (full-grown males,
  89 kg).
- Maintenance is the MEAN of two gross estimates:
  - MR1: captive ingestion, 1.85-1.94x BMR.
  - MR2: an activity budget of 40 % of the time hauled out at BMR and 60 % swimming at 2.3x BMR. This
    gives 1.8x BMR net and 2.5x gross. MR2 was 31-37 % above MR1.
  - The 40 % came from early radio-tag studies: 44 % (Sullivan 1979), 35-60 % (Pitcher & McAllister
    1981) and 37 % (Yochem et al. 1987).
- Olesiuk calls MR1 a likely underestimate (captive seals are quiescent) and MR2 a likely
  overestimate. His uncertainty is +-13 % from this choice and ~+-25 % overall.
- Stomach volumes give 73 % of the energetic-life-table food requirement (adults 2.1 vs 2.5 kg/d).
- Growth plus reproduction make up 4.4 % of GE. HIF is 17 % of GE.
- For a stationary population (fecundity reduced) he gives 2.1 kg/d = 3.9 % of mean mass, against
  1.9 kg = 4.3 % while growing. The per-kg requirement thus falls ~9 % as the structure ages.

**Härkönen & Heide-Jørgensen 1991, Skagerrak** (Ophelia 34:191-207; doi:10.1080/00785326.1991.10429695;
full text not obtained)
- 4,680 kcal/d = 19.6 MJ/d per seal, "ingested", i.e. GE. Same value for 1979 and 1989 despite
  changes in population structure. 3.67-4.15 kg fish/d. ~2,400 t/yr in 1989. Built from seasonal mass
  changes plus maintenance and growth [S: abstract via a search summary; Aarts et al. preprint;
  Lundström et al. 2010 [F] repeats 4,680 kcal and 3.7-4.2 kg/d].
- Adult males 5,890 kcal/d = 24.6 MJ/d (via Aarts et al.) [S].
- Olesiuk [F] reports their mean per-capita requirement as 227 W at a mean mass of 41.8 kg. That is
  0.47 GE / 0.41 ME MJ/kg/d. Their budget split was 73.1 % maintenance, 19.0 % activity, 2.0 % growth,
  4.5 % reproduction and 1.5 % moult.
- Olesiuk attributes the 32 % gap "primarily" to scaling. H&HJ estimated juvenile requirements and
  extrapolated them to adults linearly with body mass (with a 1.4 juvenile correction like his own).
  Olesiuk scaled to M^0.75, and body mass rises 29 % (females) to 39 % (males) more than metabolic
  mass from weaning to adulthood [F, Olesiuk].
- Paterson et al. 2021 cite the same ~20 MJ/d as the requirement of "an adult harbor seal" [S].
  Olesiuk's reading (per capita at 41.8 kg) is the one used here.

### 1.2 Reconciliation [J, own recomputation of Olesiuk's Tables 1-2]

I re-summed Olesiuk's tables (21 male and 30 female age classes). As published they give 171.9 W at
44.7 kg, matching his 172 W. I then varied the two things that differ from today's Skagerrak:

| Variant | Mean mass (kg) | GE MJ/kg/d | ME MJ/kg/d |
|---|---|---|---|
| Published method (mean of MR1 and MR2), growing population | 44.7 | 0.33 | 0.29 |
| Same, MR2 at 20 % of the time ashore (modern telemetry, section 2) | 44.7 | 0.36 | 0.31 |
| MR2 only (wild activity budget), 20 % ashore | 44.7 | 0.43 | 0.37 |
| Published method, stationary age structure (classes reweighted by 1.125^age; 184 W per seal) | 54.7 | 0.29 | 0.25 |
| Same, MR2 at 20 % ashore | 54.7 | 0.31 | 0.27 |
| MR2 only, 20 % ashore, stationary | 54.7 | 0.38 | 0.33 |
| H&HJ 1991 as published | 41.8 | 0.47 | 0.41 |
| H&HJ per seal 19.6-21.0 MJ/d at 55 kg (held, or +7 % as in the Olesiuk reweight when the population ages) | 55 | 0.36-0.38 | 0.31-0.33 |

Reading:
- The 40 % gap is mostly not a disagreement about seals. It comes from three choices:
  1. **Mean mass and age structure.** Both budgets are per capita for young, growing populations at
     42-45 kg. The per-kg requirement falls ~10 % for a stationary population (Olesiuk's own
     3.9 % / 4.3 %; my reweight -13 %, while the requirement per seal rises 7 %). My stationary
     reweight lands at a mean mass of 54.7 kg, the kernel's 55 kg. The Skagerrak population today is at N/K ~0.82 and declining
     (Carroll et al. 2025, via `Bärförmåga.../seals.md`). The project uses a Leslie mean mass of
     52-57 kg (`population_and_mortality.md`, an assumed mass vector).
  2. **Mass scaling of adults.** H&HJ scale linearly, Olesiuk to M^0.75. Olesiuk's figures suggest
     H&HJ's adults are 30-40 % too costly per seal; their adult male (24.6 MJ/d) is 32 % above his
     (18.6 MJ/d at 89 kg).
  3. **Activity.** Olesiuk's 40 % ashore at BMR is double today's telemetry shares (section 2). Each
     10 points fewer hours ashore adds ~4 % (mean method) to ~7 % (MR2 only) to the requirement.
- Corrected for 1 and 3, Olesiuk gives 0.27-0.33 ME at 54.7 kg. At 55 kg, H&HJ gives 0.31-0.33 ME.
  Both sit near 0.30.
- The central equals the model's eat cost by derivation, not by anchoring on it. Evidence below the
  central: Olesiuk's published method for a stationary population (0.25), and stomach volumes (73 %
  of his life-table value). Evidence above it: Olesiuk's MR2-only budget (0.33), H&HJ at 55 kg
  (0.31-0.33), the FMR review mean (0.40 expenditure, breeding-season adults weighted; section 1.3)
  and Bjørge 2002 (0.28-0.34 ME).
- **Central value: 0.30 MJ/kg/d ME (0.35 GE).**
- **Range: 0.25-0.41 ME (0.29-0.47 GE).** The low end is Olesiuk's published method for a stationary
  population; the high end is H&HJ as published at 41.8 kg. 0.41 would apply only if the population
  mean mass were back near 42 kg.
- This is the whole-day requirement of the whole population: pups after weaning, juveniles and
  adults, including lactation, growth and the time ashore at near-resting cost.

### 1.3 Other estimates (consistency checks)

- **Bjørge et al. 2002** (central Norway, Sandøy; energetics simulation for 20 Jun-31 Aug, 750 seals)
  [F]:
  - 4 kg/d per capita "averaged over all animals and all periods" on a 1,050 kcal/kg diet, i.e.
    ~4,200 kcal = 17.6 MJ/d GE per seal. Mean mass not stated.
  - By class (kg/d): pups 1.6, juvenile females 3.4, juvenile males 3.8, adult females 5.7 (7.2
    during lactation, with the pup's need assigned to the mother), adult males 5.5.
  - Activity budget: 0.2 ashore, 0.2 short swimming, 0.2 migratory swimming, 0.4 feeding for most
    groups. Lactating females 0.2 / 0.4 / 0.13 / 0.27; territorial males in July 0.15 / 0.65 / 0.07 /
    0.13. These were set from the literature, not measured.
  - At 45-55 kg this would be 0.32-0.39 GE = 0.28-0.34 ME [J]: inside the range.
- **Aarts et al. (Dutch Wadden Sea)**: used H&HJ's 4,680 kcal; ~4.6 kg/d on a 1.007 kcal/g diet
  [F, bioRxiv preprint 10.1101/267567; the published Ecosphere 2019 version not read]. The same
  preprint cites captive ad-lib intake of 6,071 kcal/d = 25.4 MJ/d for 4 adult males, 1 subadult male
  and 1 adult female (Rosen & Renouf 1998) [S].
- **Kastelein et al. 2005** (captive, Harderwijk): males ~950 kg food/yr at age 1 rising to ~1,200
  kg/yr at 13; females ~1,000 kg/yr; reproduction amplifies female seasonality; immatures show no
  seasonal change [S, via energetics note]. Diet energy not given.
- **FMR**:
  - Reilly & Fedak 1991: free-ranging males in the mating season (DLW, n = 1 with DLW, 3 by water
    turnover), 52.5 MJ/d, ~6x Kleiber, in negative balance [S]. This is an upper bound for breeding
    males, not a population mean.
  - Coltman et al. 1998: breeding males on Sable Island 3.9 W/kg = 0.34 MJ/kg/d [S].
  - Review: harbour seal FMR 2.3-6.0x Kleiber (mean 3.76x) [S, PMC10545007 via energetics note].
    3.76x Kleiber at 55 kg = 0.40 MJ/kg/d of expenditure [J]. This is the top of the range. It is
    not adopted as central because the mean is built from few studies, two of them on breeding
    adults (Reilly & Fedak; Coltman et al.), whose season is the most costly of the year.
  - No year-round DLW or heart-rate FMR for wild harbour seals was found. Sharples et al. 2012
    (PLOS ONE) is a movement study, not an FMR study.
- **ICES WGMME**: not consulted.

### 1.4 Which applies to the Skagerrak today [J]

- H&HJ's model is the only local budget, but it describes the 1979-1989 recovering population at
  41.8 kg. Their per-capita figure is robust (same in 1979 and 1989); their per-kg figure is not.
- Olesiuk's structure is the better template; his activity budget needs updating to the shorter time
  ashore seen in modern telemetry.
- Both converge on ~0.30 ME per kg at ~55 kg. The kernel uses 55 kg (`seal_box_kernel.py`), so
  0.30 is the value that is consistent with the box biomass.
- If the box biomass were converted at a lower mass (juvenile-biased box, section 3), the per-kg
  requirement must rise with it.

### 1.5 Seasonal shape of the requirement

No source gives a measured monthly requirement for wild harbour seals.

- Olesiuk assumed constant daily ingestion. He argued that even an extreme blubber swing (55 <-> 21 %
  of mass over 6-month halves) would move intake only to 125 % / 75 % of the annual mean [F].
- **Expenditure items** (`seals.md`, [J]): lactation, moult, male breeding and gestation are
  ~3-5 % of the year, concentrated in Jun-Sep (+7.5-12.5 % on those months). Much of it is paid from
  stores, by females near the haul-outs, not by box seals.
- **Wild fat cycle**:
  - Alaska: adults leanest in September, +10.7 points of fat by January; subadults +6.1 by March
    (Karpovich et al.) [A].
  - SW Baltic / Kattegat: adults lowest Aug-Sep; juveniles lowest Apr-Jul (Siebert et al. 2022)
    [S via `Svältgräns och startreserv/mammals_copepods.md`].
  - Implied intake shape (energy that must be caught = expenditure + store change) [J]:
    - Oct-Jan: x1.05-1.10.
    - Jun-Aug: x0.88-0.92 (stores drawn by mothers, breeding males, moulting seals).
    - Feb-May: ~1.0.
    - Magnitude: ~3,400 MJ/t of population deposited Sep-Jan (`seals.md` closure test).
- **Captive appetite** (not requirement):
  - Spotted seals (sister species, Alaska / California): hyperphagia May-July, hypophagia Oct-Jan.
    Monthly intake max/min up to 2.5x by year 9 (Rosen et al. 2021) [F]. This is the opposite phase
    to the wild fat cycle.
  - Captive harbour seals reduce intake at the moult and lose mass (Rosen & Renouf 1998; Kastelein et
    al. 2005) [S].
  - Captive cycles mix an endogenous appetite rhythm with fixed feeding, so they say little about
    what a wild population must catch.
- **Conclusion:**
  - The central factor is 1 in every month.
  - If a shape is wanted, use the wild fat-cycle variant: x1.07 Oct-Jan, x0.90 Jun-Aug, 1.0
    otherwise, normalised to an annual mean of 1. It is an alternative, not a central estimate.
  - Under that variant August falls from x1.50 to ~x1.35 of 0.30, and Oct-Jan rise to ~x1.30.

## 2. Part 2: share of the 24-h day at sea, by month

### 2.1 What was measured

**Kattegat (Galatius et al. 2026, Mar Mamm Sci, doi:10.1111/mms.70208)** [A; the full text (CC BY-NC,
KU repository) refused automated download; abstract via the KU record]
- 66 harbour seals, satellite-tagged 2004-2017.
- Kattegat seals hauled out mostly at night all year, except adults in the mating season (daytime).
- Western Baltic seals peaked in Mar-May.
- Kattegat age differences were minor.
- Summer haul-out probabilities were "lower than in other parts of the range"; autumn, winter and
  spring were similar to elsewhere. The authors infer that June and August abundance estimates were
  too low, i.e. that fewer seals are ashore at survey time than assumed.
- **The monthly values were not obtained. This is the single most useful missing input.**

**Norwegian Skagerrak (Riaz et al. 2026)**
- Post-moult Aug-Nov: 74.3 haul-outs x 5.8 h over 103.6 d = ~17 % ashore [S via the earlier notes;
  product of means].

**Lyngør, Norwegian Skagerrak coast (van Meurs 2023 MSc thesis; Diversity 2024, doi:10.3390/d16010038)**
[F, Figure 12 read off]
- Time-lapse camera on one skerry, Feb 2022-Jan 2023, hourly photos day and night. These are counts
  on one site, not shares.
- Approximate monthly medians (weekdays / days off): Jan 8/9, Feb 5/12, Mar 9/13, Apr 11/9, May 8/7,
  Jun 5/2, Jul -/4 (9-22 July missing), Aug 19/14, Sep 13/12, Oct 8/8, Nov 4/13, Dec 8/7.
  Overall mean ~9 seals.
- August is ~1.8-2x the annual mean, September ~1.4x, June the lowest (~0.4x).
- The summer holiday (25 Jun-14 Aug) brought heavy boat traffic.
- Clear night haul-out in autumn and winter.
- [J] The shape supports an August peak about twice the annual mean. The June low may be disturbance
  or a non-pupping site, so June is not read from it.

**Dutch Wadden Sea (Aarts et al. preprint)** [F]
- Tagged seals spent 17 % of their time on land on average, 20-23 % in Apr-Sep.
- No August data (Appendix S2, Figure S1 shows no August point; tags are glued on after the moult and lost at
  the next).

**St Andrews Bay (Sharples et al. 2009, MEPS 378:289)** [F]
- 25 seals of 50-92 kg tracked Nov-Jul (none Aug-Oct).
- Haul-out probability (when within 10 km of a haul-out) lowest in Nov-Jan: logit offsets -1.9 Nov,
  -1.0 Dec, -0.7 Jan, ~0 Feb-Jun.
- Time within 10 km of a haul-out lowest in December (Nov-Jun mean 0.39), highest in June.
- Dietz et al. 2013 summarise it as highest haul-out probability in June-July.

**Other populations**
- Svalbard: adults and subadults 5.2 h/d (22 %) in September falling to 1.2 h/d (5 %) in February.
  The paper cites southern populations at ~25-30 % in early autumn and 11-18 % in winter (Hamilton et
  al. 2014) [F; southern values S].
- West Scotland: 11-27 % daily (Cunningham et al. 2009) [S].
- Hood Canal (late May-early Nov, 25 TDRs; moult there late Aug-Nov): mid-day haul-out probability
  rose linearly from mid-August into September and was highest in late Oct-Nov; no age or sex effect
  was detected (London et al. 2012) [F, no monthly shares extracted].
- Survey windows:
  - 57 % (Härkönen & Harding 2001; Härkönen et al. 1999 via Bjørge et al. 2002: "approximately 56 %
    of the total population were gathered on haul-out sites available for counting" in the
    Skagerrak-Kattegat).
  - Up to 70 % in the early moult (ICES 2001 via Bjørge 2002) [F for Bjørge's text].
  - 0.72 during the moult (Lonergan et al. 2013 via Paterson 2021) [S].
  - These are midday, low-tide, moult-peak shares, so **upper bounds** for the 24-h August share.
- Orkney: twice as many seals ashore in the August moult survey as in June-July boat surveys
  (Thompson & Harwood 1990) [F].
- Older radio-tag studies give 35-60 % of the time hauled out (Olesiuk's sources) [F, as cited].
  Modern GPS/SRDL tags give 11-27 %.

### 2.2 Monthly central values and their basis

| Month | h central | Range | Basis and tag |
|---|---|---|---|
| Jan | 0.14 | 0.08-0.20 | Southern winter 11-18 % (Hamilton, cited) [S]; St Andrews winter low [F]; Svalbard 5 % low end [F]. Value [J] |
| Feb | 0.12 | 0.06-0.18 | Widest ranging Feb-Mar in the Kattegat (Dietz 2013) [F]; Svalbard minimum Feb [F]. [J] |
| Mar | 0.15 | 0.08-0.22 | St Andrews Feb-Jun level [F]; W Baltic peak Mar-May (Galatius 2026) [A], Kattegat not stated. [J] |
| Apr | 0.18 | 0.12-0.25 | Wadden Apr-Sep 20-23 % [F]; Anholt seals return to the haul-out in spring (Dietz 2013) [F]. [J] |
| May | 0.20 | 0.14-0.28 | As April; pregnant females gather (NV 7129 via `seals.md`) [S]. [J] |
| Jun | 0.24 | 0.16-0.35 | Pupping and lactation: mothers mostly ashore or near shore; Wadden 20-23 % [F]; Galatius "summer lower than elsewhere" [A] keeps it moderate. [J] |
| Jul | 0.25 | 0.16-0.35 | Mating (adult males at sea, display sites); juvenile moult starts late July; Bjørge 2002 assumed 0.15-0.2 ashore for these groups [F]. [J] |
| Aug | 0.38 | 0.25-0.55 | Moult peak. Survey shares 0.56-0.72 are upper bounds [F/S]; Lyngør August ~2x the annual mean count [F] gives ~0.35-0.40 at an annual 0.2; Galatius summer lower [A]. **[J], bounded above by the survey shares** |
| Sep | 0.28 | 0.18-0.40 | Late adult-male moult; southern early autumn 25-30 % [S]; Svalbard 22 % [F]; Lyngør Sep ~1.4x the mean [F]. [J] |
| Oct | 0.20 | 0.14-0.28 | Riaz Aug-Nov 17 % [S]. [J] |
| Nov | 0.17 | 0.12-0.25 | Riaz [S]; St Andrews Nov low [F]. [J] |
| Dec | 0.15 | 0.10-0.22 | As January. [J] |

Annual mean 0.205 (range 0.13-0.29) [J]. This sits on the Wadden (17 %, no August), Norwegian
Skagerrak (17 %, post-moult) and West Scotland (11-27 %) figures, raised for the August moult. The
earlier `seals.md` table (annual 0.20-0.30) is the high side of this range. Galatius' "summer lower"
argues for the lower side in Jun-Aug.

Sexes and ages:
- Lactating females (late May-early July, 3-4 weeks) are mostly ashore or within a few km.
- Adult males in July spend time at display sites near haul-outs (Bjørge 2002 budget: 0.15 ashore,
  0.65 short swimming).
- Juveniles moult first (late July), adult females early August, adult males late August
  (NV 7129 via `seals.md`) [S].
- Galatius: age differences minor in the Kattegat [A].
- Every class's August peak in hours ashore therefore falls in a slightly different week, which
  flattens the population August mean below the survey-window share [J].

## 3. Part 3: are the at-sea seals in the box the population?

### 3.1 Who reaches 20-80 km offshore

**Anholt, Kattegat (Dietz et al. 2013)** [F, full text]
- 27 seals tagged (17 yearlings, 8 subadults, 2 adults).
- Mean distance from the tagging site by age:

  | Age | Mean distance (km) |
  |---|---|
  | Yearlings | 25.5 |
  | Subadults | 12.0 |
  | Adults (n = 2) | 8.9 |

- All ages by season:

  | Season | Mean distance (km) | 90 % kernel (km2) |
  |---|---|---|
  | Summer | 9.7 | 1,722 |
  | Autumn | 22.6 | 6,885 |
  | Winter | 36.9 | 10,608 |
  | Spring | 31.2 | 5,730 |

- Females moved further than males in autumn and winter (all ages 25.7 / 45.4 km vs 12.3 / 17.7 km).
- Home ranges: yearlings 6,414 km2, subadults 2,534, adults 1,713.
- In summer all age groups stayed around Anholt.
- They cite Härkönen & Harding 2001 for the Skagerrak: females are more site-faithful in summer than
  males, and yearlings have larger home ranges than adults.

**Sharples et al. 2012 (UK)** [F]
- Short trips where deep water lies close to the haul-out; trip distance not predicted by sex.
- Mean trip distance: males 36.6 km, females 30.7 km.

**Galatius et al. 2026, MEPS** [F, full text]
- 90 harbour seals from the Skagerrak to the Baltic, Jun-Aug locations excluded.
- Distance to haul-out is the primary driver of habitat suitability.
- "Deeper waters in the northern Skagerrak ... seem to be rarely used by harbour seals". Deep
  Skagerrak waters off Norway lay outside the environmental range the tagged seals used.

**Mareld EIA** [F, via `Bärförmåga.../seals.md`]: the farm area is unlikely to hold seals.

Verdict [J]:
- The seals that reach the box are a **biased subset**: mostly yearlings and subadults, mostly in
  autumn-spring, little in Jun-Aug.
- In summer lactating females and breeding adult males stay within ~10 km of the haul-outs. The
  summer rows of the table (lactation, mating, moult) apply only weakly to box seals.
- Per-kg requirement of age 0-2 seals in Olesiuk's tables, with MR2 at 20 % ashore, is 0.50 GE /
  0.43 ME, against 0.28 GE / 0.25 ME for ages 3+ [J from Tables 1-2]. Ages 0-2 are 15 % (stationary)
  to 32 % (growing) of population biomass. A box biomass that is 50-90 % age 0-2 needs **0.34-0.41
  ME per kg** over the whole day, against the population central of 0.30.
  The box juvenile share itself is not measured: the Anholt sample is juvenile-heavy, and no Swedish
  at-sea tracking exists.
- Box seals are lighter than 55 kg (age 0-2 are 24-39 kg in Olesiuk's tables). The kernel converts
  seal-equivalents to tonnes at 55 kg, so for a juvenile-biased box it overstates the box tonnes, while
  the per-kg requirement is higher. The box consumption (tonnes x per kg) moves less than either.

### 3.2 Is 0.8 a sound annual mean at-sea share?

- Yes [J]: the annual mean of section 2 is 0.795 (range 0.71-0.87).
- The kernel docstring's 0.75-0.9 range is about right; 0.75 is closer to the old radio-tag era.
- Two caveats:
  - The kernel's 0.8 is "outside the moult" (Riaz Aug-Nov). As a year-round mean it is correct
    because the moult months are offset by low winter haul-out.
  - Monthly, the at-sea share runs from ~0.62 (August) to ~0.88 (February).
- The count-to-total factor 1.6 (= 1/0.62) rests on 57-65 % of the population ashore at the August
  survey. Galatius et al. 2026 find Kattegat summer haul-out lower than elsewhere [A]. If that holds
  for the Skagerrak, the total population, and hence the box biomass, is underestimated. This is not
  the requirement, but it scales box consumption one-for-one.

### 3.3 Is "a box tonne = seals at sea" the right reading?

Yes, for the kernel as built [J]:
- The kernel distributes at-sea usage and multiplies by the at-sea share. A box tonne is therefore
  seals present at sea in the box, averaged over the year.
- Such a tonne must catch the population's whole-day requirement in its at-sea hours: R/(1 - h). This
  is reading K of `seals.md`.
- Transit and at-sea rest are inside the at-sea hours, and the kernel's usage includes them, so they
  are not deducted again.
- Box hours are probably richer in foraging than the average at-sea hour: transit happens nearer the
  coast, and Vance et al. 2021 found prey-capture attempts in transit. So R/(1 - h) is a lower bound
  for the intake per box-foraging hour.

## 4. How the table is built, and how to use it

### 4.1 Formula and coupling [J]

    I_sea(m) = R x c(m) / (1 - h(m))
    c(m)     = 0.4 + 0.6 x a(h(m)) / a(0.205),   a(h) = h + 2.3 (1 - h)

- Where the terms come from:
  - R: the population requirement at the annual time budget.
  - a(h): Olesiuk's activity factor, BMR ashore and 2.3x BMR in the water.
  - 0.6: the MR2 share of his MR1/MR2 mean at h = 0.205.
- A month with more time ashore costs less (August c = 0.93). For that reason a high-R and a high-h
  extreme cannot be paired.
- With MR2 only (no captive anchor) c would be 0.89 in August and 1.05 in February.
- c ignores the extra costs of lactating mothers and breeding males (section 1.5), which are mostly
  paid from stores and near the coast.

### 4.2 If the model's seal biomass is fixed [J]

- Let N be the population, u(m) the share of at-sea time spent in the box, and B(m) the box biomass.
  Then B(m) = N (1 - h(m)) u(m), and the box consumption is N u(m) R(m).
- If the model holds B at its annual value B = N x 0.8 x mean(u):
  - The intake per model tonne is R(m) u(m) / (0.8 mean(u)).
  - The monthly h signal cancels. What remains is R/0.8 = 0.375 ME (x1.25 of 0.30) times the box
    usage season u(m)/mean(u).
- From Dietz' distances, box usage is high in autumn-spring and low in summer [J]. A plausible u(m)
  is ~1.2-1.4x in Nov-Mar and ~0.3-0.6x in Jun-Aug. This is not measured; it is only the sign from
  Anholt.
- The table's R/(1 - h(m)) applies as written only if the model's biomass also follows the monthly
  at-sea share.

## 5. Largest remaining uncertainties

1. **Monthly 24-h haul-out shares for Kattegat-Skagerrak.** They are in Galatius et al. 2026 (Mar
   Mamm Sci), which I could not obtain. The August value (0.25-0.55) sets the depth of the summer
   loading, and Galatius' "summer lower than elsewhere" points to the low half.
2. **Who uses the box.** No at-sea tracking of Swedish Skagerrak seals exists (GU tags 2025-26 not
   published). Juvenile bias (0.34-0.41 instead of 0.30 ME per kg) and the seasonal box usage u(m)
   rest on the Anholt sample of 25 juveniles and 2 adults. Galatius 2026 MEPS suggests deep Skagerrak
   water is rarely used at all.
3. **Requirement level and mass basis.**
   - 0.25-0.41 ME depending on the mass scaling, the activity budget and the mean mass (42 vs 55 kg).
   - H&HJ's full text (age structure, loss fractions, seasonal mass data) was not read.
   - No year-round field metabolic rate for wild harbour seals exists.

## 6. Named sources not obtained

- Galatius et al. 2026, Mar Mamm Sci (monthly haul-out): full text refused (abstract only).
- Härkönen & Heide-Jørgensen 1991 (Ophelia): no open copy; numbers via Olesiuk, Aarts and Lundström.
- Härkönen 1987 (Neth J Sea Res, haul-out and feeding) and Härkönen et al. 1999 (J Appl Ecol): not open.
- Reder et al. 2003, Cunningham et al. 2009, Thompson et al. 1989 (J Appl Ecol), Russell et al. 2015
  (Oikos activity budgets; St Andrews repository returned 503): not read.
- Sparling et al. and Bowen et al. FMR work; Rosen & Renouf 1998 and Kastelein 2005 full texts;
  ICES WGMME reports: not read.
- Swedish SLU/NRM or Norwegian IMR at-sea telemetry for Skagerrak harbour seals: none published
  (Riaz et al. 2026 did not analyse at-sea locations; GU tags 2025-26 unpublished).

## References

- Aarts G, Brasseur S, Poos JJ et al. 2019. Top-down pressure on a coastal ecosystem by harbor seals. Ecosphere 10:e02538. doi:10.1002/ecs2.2538. Read as the bioRxiv preprint doi:10.1101/267567 (papers/10.1002_ecs2.2538.pdf) [F]
- Bjørge A, Bekkby T, Bakkestuen V, Framstad E 2002. Interactions between harbour seals, Phoca vitulina, and fisheries in complex coastal waters explored by combined GIS and energetics modelling. ICES J Mar Sci 59:29-42. doi:10.1006/jmsc.2001.1137 (papers/10.1006_jmsc.2001.1137.pdf) [F]
- Carroll D et al. 2025. PLOS ONE. doi:10.1371/journal.pone.0326933 [S, via earlier notes]
- Coltman DW et al. 1998. Physiol Zool 71:387-399. doi:10.1086/515418 [S]
- Cunningham L et al. 2009. Aquat Conserv 19. doi:10.1002/aqc.983 [S]
- Dietz R, Teilmann J, Andersen SM, Rigét F, Olsen MT 2013. Movements and site fidelity of harbour seals (Phoca vitulina) in Kattegat, Denmark, with implications for the epidemiology of the phocine distemper virus. ICES J Mar Sci 70:186-195. doi:10.1093/icesjms/fss144 (papers/10.1093_icesjms_fss144.pdf) [F]
- Galatius A, Teilmann J, Iglesias Rivas E, et al. 2026. Year-round haulout activity of harbor and gray seals derived from satellite telemetry in Scandinavia. Mar Mamm Sci. doi:10.1111/mms.70208; KU record https://researchprofiles.ku.dk/da/publications/56f3a60d-397e-442d-88bf-828c89aa3ad3 [A]
- Galatius A, Teilmann J, Ahola MP, et al. 2026. Habitat suitability and distribution of harbour and grey seals in the Baltic Sea region. Mar Ecol Prog Ser 792:meps15206. doi:10.3354/meps15206 (papers/10.3354_meps15206.pdf, from https://www.vliz.be/imisdocs/publications/ocrd/422893.pdf) [F]
- Galatius A, Teilmann J 2026. DCE Scientific note 2026|10 (Kattegat count 9,040, 13,000-15,000 total). https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Notater_2026/N2026_10.pdf [F, context only]
- Hamilton CD et al. 2014. PLOS ONE 9:e86055. doi:10.1371/journal.pone.0086055 (papers/) [F]
- Härkönen T, Heide-Jørgensen MP 1991. The harbour seal Phoca vitulina as a predator in the Skagerrak. Ophelia 34:191-207. doi:10.1080/00785326.1991.10429695 [S]
- Härkönen T, Harding KC, Lunneryd SG 1999. J Appl Ecol 36:825-841. doi:10.1046/j.1365-2664.1999.00434.x [S, abstract via search and via Bjørge 2002]
- Härkönen T 1987. Influence of feeding on haul-out patterns and sizes of sub-populations in harbour seals. Neth J Sea Res 21:331-339. doi:10.1016/0077-7579(87)90007-x [not read]
- Kastelein RA, Staal C, Wiepkema PR 2005. Food consumption and body mass of captive harbor seals. Aquatic Mammals 31:34-42. https://www.aquaticmammalsjournal.org/article/vol-31-iss-1-kastelein/ [S]
- Karpovich SA, Pendleton GW, Blundell GM (ADF&G). https://www.adfg.alaska.gov/static/home/library/pdfs/wildlife/research_pdfs/differences_harbor_seal_percent_body_fat_predict_population_trends.pdf [A, via earlier notes]
- London JM et al. 2012. Haul-out behavior of harbor seals in Hood Canal, Washington. PLOS ONE 7:e38180. doi:10.1371/journal.pone.0038180 (papers/) [F, qualitative only]
- Lundström K, Lunneryd SG, Königson S, Hemmingsson M 2010. NAMMCO Sci Publ 8:329-340. doi:10.7557/3.2697 (papers/) [F]
- Olesiuk PF 1993. Annual prey consumption by harbor seals in the Strait of Georgia, British Columbia. Fish Bull 91:491-515. https://spo.nmfs.noaa.gov/sites/default/files/pdf-content/1993/913/olesiuk.pdf [F, Tables 1-2 recomputed]
- Paterson WD et al. 2021. Physiol Biochem Zool 94:152-161. doi:10.1086/712798 [S]
- Reilly JJ, Fedak MA 1991. J Zool 223:461-468. https://research-portal.st-andrews.ac.uk/en/publications/rates-of-water-turnover-and-energy-expenditure-of-free-living-mal/ [S]
- Riaz J et al. 2026. Ecol Evol. doi:10.1002/ece3.72718 [S, via earlier notes]
- Rosen DAS, Renouf D 1998. Can J Zool 76:1520-1528. doi:10.1139/z98-080 [S]
- Rosen DAS, Thometz NM, Reichmuth C 2021. Seasonal and developmental patterns of energy intake ... Alaskan ice seals. Aquatic Mammals 47:559-573. https://mmru.ubc.ca/wp-content/pdfs/Rosen%202021%20AM%2047.6_1.pdf [F]
- Russell DJF et al. 2016. Activity budgets: analysis of seal behaviour at sea (SMRU report for BEIS; Wash harbour seals resting 0.30 incl. ashore, foraging 0.46, travelling 0.25). https://assets.publishing.service.gov.uk/media/5a7f82de40f0b62305b8796a/SMRU_2016_Activity_budgets-analysis_of_seal_behaviour_at_sea.pdf [F]
- Sharples RJ, Mackenzie ML, Hammond PS 2009. Estimating seasonal abundance of a central place forager using counts and telemetry data. Mar Ecol Prog Ser 378:289-298. doi:10.3354/meps07827 (papers/10.3354_meps07827.pdf) [F]
- Sharples RJ, Moss SE, Patterson TA, Hammond PS 2012. PLOS ONE 7:e37216. doi:10.1371/journal.pone.0037216 (papers/) [F]
- Siebert U, Grilo ML, Kesselring T, et al. 2022. Front Physiol 13:880465. doi:10.3389/fphys.2022.880465 [S]
- Thompson PM, Harwood J 1990. Methods for estimating the population size of common seals. J Appl Ecol 27:924-938 (https://www.vliz.be/imisdocs/publications/ocrd/263631.pdf) [F]
- van Meurs E 2023. Haulout patterns of harbour seal colonies in the Norwegian Skagerrak (MSc thesis, Univ. Agder). https://www.nasjonalparkstyre.no/uploads/files_faerder/2023-11-30-INFO-26-g-Master-Elsa-van-Meurs-haulout-patterns-of-harbour-seal-colonies-in-the-Norwegian-Skagerrak.pdf; published as van Meurs E, Moland E, Bjørge A, Freitas C 2024, Diversity 16:38, doi:10.3390/d16010038 [F, thesis Figure 12]
- Vance HM et al. 2021. Sci Rep (PMC7985366) [S]
