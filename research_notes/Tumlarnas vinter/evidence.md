# Tumlarnas vinter - field evidence (literature only, 2026-12-04)

Question: the model's porpoises meet 0.81-0.97 of their cost Jan-May at design prey densities and die each spring
(deficit ~6 200 MJ/t vs usable reserve 2 551 MJ/t; `tables/porpoise_months_stdout.txt`). Is the field's phase
different: are porpoises in the box Jan-May at summer density, what do they eat then, and when do they draw on
reserves?

Grades: [F] measured, read in the primary source (text, table or rendered figure); [S] secondary (search summary,
abstract, citation in another paper, or earlier note at search-summary level); [J] judgement; [D] my own
arithmetic on graded inputs. Nothing here is a model parameter proposal.

Box: ~58.3-58.9 N, 10.3-11.0 E (eastern Skagerrak, Swedish side, beds 80-400 m).

Season definitions differ between sources - always read them:
- DCE SR284 kernels: summer = Apr-Sep, winter = Oct-Mar.
- Sveegaard et al. 2011 MMS: winter = Dec-Feb, spring = Mar-May, summer = Jun-Aug, autumn = Sep-Nov.
- Sveegaard thesis Paper V / Andreasen: Q1 = Jan-Mar, Q2 = Apr-Jun, ...
- Stedt et al. 2025: Q1-Q4 labelled "early spring", "late spring", "summer/early autumn", "late autumn/winter";
  month mapping not stated in the text.

---------------------------------------------------------------------------------------------------------------

## 1. Seasonal presence in the Skagerrak

### 1.1 Satellite tracking (North Sea / Skagerrak animals tagged at Skagen)

- Sveegaard et al. 2011, Mar Mamm Sci 27:230, doi:10.1111/j.1748-7692.2010.00379.x [F, text and Figs 5-6
  read, `papers/sveegaard2011_mms.pdf`]:
  - Skagerrak group: 26 animals, 665 locations; most tagged in spring (Mar-May) in pound nets at Skagen
    (tagging-site and tagging-season bias).
  - "In spring and summer (the reproductive period), the Skagerrak porpoises stay close to the tip of Jylland."
    In autumn and winter they move "further west into the northeastern North Sea (although high porpoise density
    still remains in Skagerrak)".
  - Westward shift significant (one-way ANOVA F3,57 = 3.42, P = 0.023; spring-winter and summer-winter
    differ); no latitudinal shift (P = 0.93).
  - Fig. 6 seasonal median positions, read off the map [F, figure-read, +-0.3 deg]: spring ~57.9 N 10.5 E
    (tip of Jutland), summer ~57.9 N 10.0 E, autumn ~57.8 N 8.3 E, winter (Dec-Feb, N = 12 animals)
    ~57.7 N 7.3 E. So the winter median lies ~3 deg (~180 km) west of the spring median.
  - Because most animals were tagged at Skagen in Mar-May, the spring median largely marks the release site;
    it is not evidence of a return in spring [J]. Few tracks span a full year.
  - "This shift does not seem to be a coordinated migration, but rather a gradual overall movement."
  - "very little other information is available ... during the winter season, because visual surveys are
    difficult to conduct".
- Sveegaard, Nabe-Nielsen & Teilmann 2018, DCE Videnskabelig rapport 284 [F, text, Fig. 2.6 and Tables 3.1 / 3.4
  read, `papers/SR284.pdf`]: kernels of tagged North Sea-population animals, 1997-2006 and 2007-2016, summer
  (Apr-Sep) vs winter (Oct-Mar); 18-32 animals per panel.
  - "I Skagerrak findes i alle saesoner og artier stor taethed af marsvin i farvandet omkring Skagens Gren.
    Marsvinene foretraekker farvandet langs Norskerenden, hvilket i begge 10-ars perioder er tydeligst om
    vinteren."
  - Fig. 2.6: the eastern Skagerrak north of Skagen toward the Swedish coast (the box's area) is in the high or
    medium kernel in both seasons and both decades; the winter 1997-2006 panel extends the high kernel west
    along the Norwegian Trench.
  - Habitat area 1 "Skagens Gren og Skagerrak" (2 703 km2): summer density "Hoj", winter density "Hoj";
    "uaendret hoj betydning for Nordsopopulationen af marsvin hele aret".
  - Caveat [J]: kernels are the share of tagged-animal positions, not density; the tagged sample comes from
    Skagen. They cannot give a winter/summer density ratio for the box.
- Lockyer & Kinze 2003, NAMMCO Sci Publ 5:143, doi:10.7557/3.2745 [F, text read,
  `papers/lockyer_kinze2003_danish.pdf`]: "Northern ferry lines have harbour porpoise sightings all year round";
  "During the winter months, large concentrations of harbour porpoises have been found in the northern Kattegat
  around Laeso (Danielsen et al. 1992)".

### 1.2 Static acoustic monitoring (C-POD; DPM/day is detection rate, not density)

- Griffiths, Kyhn, Sveegaard, Marcolin & Teilmann 2023, DCE Scientific Report 539 [F, `papers/SR539.pdf`;
  Fig. 3.3 read by eye, `data/sr539_fig3_3_dpm_read.csv`]. Danish Skagerrak reefs: Store Rev (57.72 N,
  9.20-9.36 E; ~125 km SW of the box centre), Gule Rev (57.3 N, 8.2-8.4 E).
  - Porpoises detected on 92-100 % of days. "The data show that porpoises were present at the reefs throughout
    the year, but with a tendency of higher numbers during February to May on Gule Rev."
  - Highest month: ~100 DPM/day at Store Rev east in Feb 2021; lowest ~3 DPM/day there in Apr 2021.
  - Report inconsistency: the conclusion says Store Rev has no Nov-Apr data, but Fig. 2.2 (timeline, page 13
    rendered), section 2.1.1 and Fig. 3.3 all show both Store Rev C-PODs recording Sep 2020 - Aug 2021. The
    figure data are used here. Table 2.1 has its lat/lon headers swapped.
  - From my figure read [D]: no Jan-May drop at either station. Jan-May mean / Jun-Aug mean = 1.19 at Store
    Rev west (49.4 / 41.7) and 2.41 at Store Rev east (45.0 / 18.7), the east value carried largely by one
    February month (~103). Against Jun-Oct: 1.18 and 2.32.
  - Limits [J]: one year, two stations, ~125 km from the box. The report calls them "deep stone reefs" on the
    Norwegian Trench slope ("water depth increase from 100 m to 700 m"), C-PODs 2 m above the bed, so the
    habitat is comparable to the box's slope. DPM reflects detection range and vocal behaviour as well as
    numbers; any seasonal change in detection range is unknown here [J].
- Jorgensen, van Beest & Kyhn 2024, DCE Technical Report 309 [F, text and GAMM tables, `papers/TR309.pdf`].
  Kattegatt Syd (southern Kattegat, Swedish waters; Belt Sea population, not the box's), 5 C-PODs, Dec 2020 -
  Dec 2023: "detection rates increased from a low in January-February through March-May, and increased again in
  August-September"; "only January-February had an average detection rate below 100 DPM per day per month";
  Nov-Feb ~40-100 DPM/day vs up to ~430 in other months.
- Norwegian Skagerrak coast (Raet National Park area, ~58.4 N 8.8 E), 6 C-PODs Mar 2023 - Feb 2024 (UiA MSc
  thesis 2024, "Passive acoustic monitoring of cetaceans in the Norwegian Skagerrak") [S, search summary only;
  host unreachable from here]: presence and vocal activity "significantly higher in spring", especially in the
  north of the park.
- No Swedish offshore Skagerrak C-POD series found. NRM runs periodic PAM in the Kattegat (14 stations
  2019-2023) and aerial line transects for Kattegat/Skagerrak [S, NRM page via search]; no monthly results
  located.

### 1.3 Surveys and modelled monthly maps

- SCANS I-IV and the Danish aerial surveys 2011-2017 in the Skagerrak are July-August only [F, SR284 sec. 2.6].
- Waggitt et al. 2020, J Appl Ecol 57:253, doi:10.1111/1365-2664.13525: monthly 10 km density maps for harbour
  porpoise over the NE Atlantic including the Skagerrak; data doi:10.5061/dryad.mw6m905sz (ASCII.zip, 171 MB).
  NOT READ: Dryad refuses unauthenticated downloads. This is the only source that could give a box-level
  modelled density by month (with the caveat that winter survey effort there is thin) [gap].

### 1.4 Reading for (a) [J]
- No measured monthly density exists for the box. Every field source shows porpoises in the eastern Skagerrak
  all year: high kernels and "high" winter density around Skagen and the trench (tracking), year-round C-POD
  detections with Feb-May at or above summer (Danish Skagerrak reefs, Norwegian coast).
- The one documented shift is a gradual westward net movement of part of the North Sea-population animals in
  autumn-winter (Dec-Feb median ~3 deg west of the spring median, which is itself tagging-biased).
- For Mar-May the support is acoustic: Store Rev detections Feb-May at or above summer, Norwegian Skagerrak
  coast "higher in spring". Mar-May presence near summer level is the best-supported reading. A Dec-Feb reduction is plausible, but
  its size is unmeasured; the acoustic data near the box do not show one. Nothing supports the box being
  emptied in Jan-May.

---------------------------------------------------------------------------------------------------------------

## 2. Seasonal diet

### 2.1 Kattegat-Skagerrak and Swedish west coast
- Borjesson, Berggren & Ganning 2003, Mar Mamm Sci 19:38, doi:10.1111/j.1748-7692.2003.tb01091.x: 112
  bycaught porpoises, western Kattegat and western Skagerrak 1988-96 [S: full text closed, Unpaywall is_oa
  false]. %W via
  Sveegaard thesis Paper V Table 2 [F, read in `../Tumlarens byten/evidence.md`]: herring 56.2, sprat 9.0,
  Gadidae spp. 6.8, cod 5.5, whiting 5.4, saithe 5.0, Norway pout 4.1, sandeels 1.8, hagfish 1.4, gobies 0.8,
  pearlsides 0.4, fish < 5 % 12.7. Hagfish "may be an important food resource, at least for adult porpoises".
  Seasonal split not reached; sampling months unknown, so not an annual mean. The Borjesson row as printed in
  Paper V Table 2 (re-read in the thesis text) sums to 109.1 %W (%N 110.2), while Aarefjord sums to 100.0: the
  thesis table has a transcription or column-alignment problem for this row, so its shares carry ~10 %
  uncertainty.
- Aarefjord et al. 1995 (39 porpoises, Kattegat 1985-90), %W via the same table [F/S]: herring 42.1, Gadidae
  spp. 11.1, cod 10.6, whiting 8.2, gobies 13.1, eelpout 2.2, sprat 1.1, sandeels 0.1, fish < 5 % 11.5.
- Prey outside the model's four fish groups, by weight [D, own arithmetic on the rows above]: Borjesson
  4.4 % (sandeels + gobies + pearlsides + hagfish) to 17.1 % with "fish < 5 %" (15.7 % if the row is renormalised
  to 100); Aarefjord 15.4 % (gobies + eelpout + sandeels) to 26.9 % with "fish < 5 %". "Fish < 5 %" may contain
  model-group species, so the upper values are upper bounds.
- Stedt et al. 2025, Front Mar Sci 12, doi:10.3389/fmars.2025.1517330 [F, `papers/stedt2025_fmars.pdf`]: 65
  bycaught/stranded porpoises, Swedish coast 2017-2022 (Skagerrak, Kattegat, Oresund, southern Baltic); "a
  larger number of porpoises were available from March-May".
  - Overall diet (DNA %RRA): Clupeidae 31.6 (herring 24.0, sprat 7.6), Gadidae 40.6 (cod 33.5, whiting 0.9),
    Gobiidae 18.7 (Aphia minuta 17.0), Anguilla 6.4, Ammodytidae 0.9. Macroscopic %N: gobies 36.4, gadids 28.9,
    clupeids 17.7, cephalopods 10.9.
  - By quarter: "a potentially higher occurrence of clupeids and lower occurrences of gadoids and gobiids
    during late autumn/winter (Q4)"; cephalopods only in Q1 (5 %, juveniles in Oresund/Kattegat); hagfish
    (Myxinidae) 14 % of samples in Q1, none in Q2-Q4; sandeels Q2 7 %, Q4 14 %. Quarter differences not
    significant (Kruskal-Wallis P 0.13-0.29).
  - Skagerrak: clupeids "least common in Skagerrak"; hagfish in "a third of the samples from Skagerrak"; gadoids
    high (juvenile cod suggested); cephalopods 0 %.
  - Sample per quarter and district small; Skagerrak Q1-Q2 had very few animals.
- Roos et al. 2020, NRM report 8:2020 [F, `papers/roos2020_nrm_report8.pdf`] repeats Borjesson: herring
  "dominant prey item ... among both juveniles and adults", hagfish "important prey specially among adults".

### 2.2 Inner Danish waters / Belt Sea (other population; seasonal data exist)
- Sveegaard 2011 PhD thesis, Paper V [F, text and Fig. 3-4 captions read,
  `../Fiskgrupper i rutan/data/top_predators/sveegaard2011_phd.pdf`]: Lick + Andreasen stomachs, Q1 (Jan-Mar)
  n = 30. Cod 38-56 % of mass in every quarter; herring largest in Q1 (18 %); gobies largest in Q2 (22 %);
  whiting 8 % in Q1, 19 % in Q3; gobies in 53-58 % of stomachs in Q1, Q2, Q4. Gobies called "back up" prey.
- Andreasen et al. 2017, Mar Mamm Sci 33:1053, doi:10.1111/mms.12421 [S, from `../Vintermetabolism sill och
  tumlare/porpoise_winter.md`, open access]: adults Q1 and Q4 cod + herring > 80 % of diet; > 50 % of annual
  herring intake in Q1; juveniles gobies 28-38 % outside Q3; required prey mass highest in Q1 "reflecting lower
  prey energy densities, particularly for herring and sprat".

### 2.3 North Sea and Norway
- Santos & Pierce 2003 review: Scottish diet whiting and sandeels, seasonal shifts [S].
- Leopold 2015 (Dutch strandings): gobies, whiting, sandeels, clupeids; lean animals eat more gadoids/gobies
  [S].
- Saint-Andre 2019, UiT MSc (134 bycaught, northern Norway, autumn 2016 / spring 2017): juvenile saithe the main
  prey in all periods [S]. Not the Skagerrak.

### 2.4 Reading for (b) [J]
- In Jan-May the eastern Skagerrak porpoise eats herring (mostly maturing/mature fish, ~26 cm mean per
  Borjesson via Sveegaard), sprat, small gadoids (whiting, juvenile cod, saithe, Norway pout) and a non-trivial
  share of prey outside the model's groups: gobies (incl. pelagic Aphia), hagfish (bottom), sandeels, eelpout.
  Cephalopods are 0 % in Stedt's Skagerrak samples (they are a Kattegat/Oresund juvenile Q1 item). On published
  %W this outside share is ~4-27 %; it may be higher in Q1 (hagfish appears only in Q1 in Stedt 2025), but no
  Skagerrak Q1 %W exists.

---------------------------------------------------------------------------------------------------------------

## 3. Seasonal energetics

### 3.1 Body condition cycle
- Siebert et al. 2022, Front Physiol 13:880465, doi:10.3389/fphys.2022.880465 [F, text and Fig. 4 read,
  `papers/siebert2022_fphys.pdf`]: 412 stranded/bycaught porpoises, mostly Germany (334) and Denmark (55),
  1990-2016, Belt Sea/Baltic. "Highest values were recorded in winter and spring and the lowest values in late
  summer and early autumn." GAM intercept 18.2 mm (mean of 9 sites).
  - Fig. 4A adults [F, figure-read]: peak +9 mm at day ~80-90 (late March), trough about -3 mm at day ~285-295
    (mid-October); swing ~12 mm, i.e. ~27 mm vs ~15 mm.
  - Fig. 4B juveniles: peak +10 mm at day ~65-75 (early-mid March), trough -5.5 mm at day ~260 (mid-Sept).
  - Stranded animals: composition and cause of death vary by season [J].
- Lockyer et al. 2003, NAMMCO Sci Publ 5:107, doi:10.7557/3.2743 [F, text read, `papers/lockyer2003_captive.pdf`]:
  two porpoises in a Kerteminde net pen (natural Danish water, 3-18 C), herring diet.
  - "Weight has fluctuated seasonally, with weight increasing from October, peaking in January, remaining stable
    throughout the winter and then declining rapidly in around April."
  - Winter peaks 44-45 kg (male) and 51-56 kg (female), summer lows 41-44 and 47-48 kg; swing "as much as 7 to
    8 kg".
  - Food "increased rapidly in July and then declined significantly after January"; weight lags intake by 2-3
    months. Intake 3-4.5 kg/d, 7.1-9.5 % of body weight.
- Rojano-Donate et al. 2018, J Exp Biol 221:jeb185827, doi:10.1242/jeb.185827 [F via WebFetch of the article
  page; PDF blocked]: blubber "reached a maximum during January and February (up to 38 mm) and a minimum during
  August and September (down to 17 mm)"; intake "increased steeply in mid-July, reaching a peak in
  mid-November", minimum in April; "increase in blubber mass of up to 10 kg"; "lean body mass was stable across
  seasons"; captive fat 24-37 % of body weight (no seasonal split given); blubber "calorific value of blubber
  (38 MJ kg-1" (Brody 1945); "the 10-20 kg of blubber that adult porpoises have, depending on season". FMR
  "surprisingly stable" across Dec, Aug and Feb. Correction to `porpoise_winter.md` sec. 4: the
  "1 kg of blubber every 2 days ... 10-20 kg" passage IS in Rojano-Donate 2018.
- Kastelein et al. 2018, Aquatic Mammals 44:76, doi:10.1578/AM.44.1.2018.76 [S, in `porpoise_winter.md`]: mass
  and blubber highest in winter; SEAMARCO fasting report: blubber 16-18 mm Aug vs 24-25 mm Feb-Mar.
- Swedish strandings, Roos et al. 2020 [F]: emaciation 10-11 % of causes of death (6 of 11 calves);
  "Average" nutrition 24 mm blubber, "Emaciated" 12 mm.

### 3.2 Reproduction timing and cost
- Births: peak parturition ~8 June in Kattegat/Skagerrak (Borjesson & Read 2003, via Roos 2020) [S]; "late June
  and early July" in Danish waters, nursing "8 or more months" (Lockyer & Kinze 2003) [F]; calf with mother
  8-12 months, eats fish from 3-4 months (Roos 2020) [S]. Mating/conception Jul-Aug, gestation ~10 months [F,
  Lockyer & Kinze 2003].
- So Jan-May, mature females are in late lactation and in gestation at the same time [D from the above].
- Cost: Gallagher, Stern & Hines 2018, Mar Mamm Sci, doi:10.1111/mms.12487: modelled daily energy intake of a
  lactating female 105 % above a non-reproductive female; pregnant + lactating needs the most [S, abstract via
  repository record; California population and diet]. Rojano-Donate 2018: "Pregnant females showed higher
  respiration rates than the lactating ones" [F]. Gallagher et al. 2021, Am Nat 197:296,
  doi:10.1086/712798 (DEPONS energy budget with lactation, water temperature and blubber) - the largest predicted
  disturbance effects are in late summer and fall, "related to lactation costs, water temperature, and body fat"
  [S, abstract; full text 403].

### 3.3 Size of the seasonal swing [D/J]
- Captive Freja: blubber +10 kg on ~56 kg. At 38 MJ/kg (Rojano's value, effectively pure lipid; an upper bound)
  -> 380 MJ / 56 kg = ~6 800 MJ/t. At an assumed 27 MJ/kg for blubber tissue [J: ~70 % lipid, unmeasured
  here] -> ~4 800 MJ/t.
- Lockyer's 7-8 kg mass swing on ~50 kg, if all blubber, at 27-38 MJ/kg -> ~3 800-6 100 MJ/t.
- Field swing ~4 000-7 000 MJ/t of body mass: of the order of the model's 6 197 MJ/t walk and 1.5-2.7x its
  usable reserve (2 551 MJ/t). Whole blubber store 10-20 kg x 38 MJ/kg on ~55 kg = ~6 900-13 800 MJ/t, about
  half mobilisable (Koopman et al. 2002, doi:10.1086/342799) [S, abstract].

### 3.4 Phase on one month axis [D]
| | Reserve maximum | Reserve minimum | Draw-down months |
|---|---|---|---|
| Model, design prey (porpoise_months) | end Dec (cumulative peak) | end May | Jan-May |
| Lockyer 2003 mass, captive | Jan, flat to ~Mar | summer | ~Apr-Aug/Sep |
| Rojano-Donate 2018 blubber, captive | Jan-Feb | Aug-Sep | ~Mar-Sep |
| Siebert 2022 adults, wild (stranded) | late Mar | mid-Oct | ~Apr-Oct |

- Not a simple opposite phase. Model and field both peak in midwinter. The field holds (or still gains) in
  Jan-Mar and draws down in Apr-Sep/Oct. The model draws down in Jan-May and rebuilds from June. The model's
  trough is ~3-5 months earlier than the field's.
- Jan-Mar: field holding, model losing. Apr-May: both losing. Jun-Sep: field losing, model gaining fastest.
- Captive animals with managed, adequate rations show the same cycle, with intake lowest in April. So the field's
  Apr-Sep thinning is a regulated cycle (insulation, reproduction), not evidence of food shortage in those
  months [J].

---------------------------------------------------------------------------------------------------------------

## 4. Planktivores in the Skagerrak in winter (check of the model's Feb ~0.6 of August)

Source of the model's 0.6: the WP2 presence season, a GOV Q1/Q3 ratio (`../Sillens vinterprofil/summary.md`;
mareld_resume 250.3). Nothing new was fetched for this question; in-house evidence:
- `../Sillens vinterbudget/winter_budget.md` sec. 4 [D, ICES DATRAS NS-IBTS 2014-24, box 57.6-58.6 N 9.8-11.5 E]:
  herring biomass index Q1/Q3 = 0.33 (means, excl. age 0), ~0.8 (medians); age 3+ 0.21; ages 1-2 ~90 % of the Q1
  index. Year-to-year range very large (Q1 8-343, Q3 10-2 031 kg/h).
- Payne, Clausen & Mosegaard 2009, ICES J Mar Sci 66:1673 [F in that note; DOI not verified here]: WBSS adults
  leave for the Oresund / Koge Bay to overwinter; juveniles stay in Skagerrak-Kattegat.
- Berg et al. 2017, PLoS ONE 12:e0187374, doi:10.1371/journal.pone.0187374 [F in that note]: NSAS dominate the
  Skagerrak in Q1, WBSS added in summer.
- Sprat: Q1 about a tenth of Q3 (`../Fiskgrupper i rutan/params_planktivorous_fish.md`) [D].
- Herring energy density, North Sea: Q1 4.4-8.5 kJ/g vs Q3 3.9-11.9 kJ/g by length (Pedersen & Hislop 2001 via
  JNCC 633) [S]; site weight at length Q1/Q3 0.80-0.86 [D].
- Reading [J]: the field winter herring presence in the box lies around 0.2-0.8 of August by gear and statistic.
  The model's 0.6 is inside that range and is not low. For the ~26 cm herring porpoises select (between the
  site's age 2, 23.8 cm, Q1/Q3 0.46, and age 3+, 27 cm, 0.21) it is ~0.2-0.5. The prey side therefore supports a lean, thin winter planktivore supply. The tension is on the predator
  side: field porpoises stay in or near the eastern Skagerrak through Jan-May and hold their blubber to March.

---------------------------------------------------------------------------------------------------------------

## 5. Synthesis

(a) Present Jan-May at summer density? No density measurement exists. Year-round presence is well documented,
    with no Jan-May acoustic drop near the box (Store Rev). Tracked North Sea animals shift partly west in
    autumn-winter (Dec-Feb median ~180 km west of the tagging-biased spring median). Best reading: near summer
    level Mar-May (acoustics); Dec-Feb unquantified, possibly lower.
(b) What do they eat? Herring and sprat (lean, mostly juvenile in Q1 in the box), small gadoids, plus ~4-27 % (%W)
    prey outside the model's groups: gobies, hagfish, sandeels, eelpout. Hagfish occurs in Swedish stomachs only
    in Q1 and in a third of Skagerrak stomachs.
(c) When do they draw on reserves? Wild and captive both: blubber/mass maximum Jan-Mar, decline from ~April to a
    minimum Aug-Oct, rebuilt Oct-Jan with intake peaking in November. Swing ~4 000-7 000 MJ/t [D/J].

## 6. Gaps
- No monthly density for the box or the eastern Skagerrak. Waggitt et al. 2020 monthly maps
  (doi:10.5061/dryad.mw6m905sz) blocked here; download manually to extract a box mean by month.
- Borjesson 2003 seasonal split and the months sampled (closed access).
- No Skagerrak-population (North Sea AU) seasonal blubber series; Siebert 2022 is Belt Sea/Baltic.
- Blubber energy density (lipid fraction) not measured in a source read here; MJ/t swing rests on 27-38 MJ/kg.
- Lactation cost for Danish/Swedish porpoises unmeasured; the +105 % is a Californian model.
- Gallagher et al. 2021 full text (monthly energy budget) not reachable.
- Norwegian Skagerrak C-POD thesis and the UiT diet thesis: hosts unreachable from here (search summaries only).
