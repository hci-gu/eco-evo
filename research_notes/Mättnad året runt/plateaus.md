# Per-prey intake plateaus in the field, group by group (2026-11-29)

Research subagent. Literature only. No model run, and no change to the library, manifest, code, tests,
AGENTS.md or resume. No value here is chosen from model output.

Downloads are in `papers/`. They are untrusted and must not be committed:
- Smith & Smith 2020 (`smith2020/`), Fall & Fiksen 2020 (`fall2020/`), Temming et al. 2004 (`temming2004/`),
  Bogstad et al. 1997 MULTSPEC (`multspec1997/`);
- Bowen et al. 2002 and Rindorf et al. 2006, from Unpaywall (`*.pdf`, text in `bowen2002.txt` and
  `rindorf2006.txt`);

**Tags.**
- [F]: full text read here. That includes the thesis text already in the repository, read again here.
- [A]: abstract only.
- [S]: secondary. That is an earlier project note (folder named), or a full text seen only through a fetch
  summary (marked "fetch").
- [J]: own arithmetic or judgement.

## 0. What counts as a plateau, and on which scale

A per-prey plateau, as asked: intake of prey j saturates at a level P_j well below the predator's total maximum
(Cmax), and P_j does not depend on that prey's density. So one abundant prey cannot fill the predator.

The evidence is sorted into four classes. Only class (a) is a plateau in this sense.

| class | what it is | what it can show |
|---|---|---|
| (a) | A fitted per-prey asymptote, with density independence shown across a prey-density gradient | A plateau |
| (b) | Total intake or fullness flat across a prey gradient | Saturation, but not a per-prey cap. It cannot be told apart from eating to need |
| (c) | A field mean ration below Cmax | Nothing ("Mättnad hos rovfisk" M1: any field total equals the need) |
| (d) | A model assumption: multispecies-model forms, mammal diet-share fits | Only what the modellers assumed or fitted on diet shares |

Counter-evidence ("one prey fills the predator") is listed with the same weight as support.

**Scales.** Each value states its own denominator. They are not converted onto one model ceiling, which is the
mixing that "Mötesfaktorn per grupp" (contradiction 4) warns about.
- Wmax: Andersen & Riis-Vestergaard lab maximum for whiting, 136-165 kJ/kg/d at 7 C for 250-120 g. That is
  1.1-1.34 model ceilings ("Mättnad hos rovfisk" M4).
- GER Cmax: the ICES gadoid gastric-evacuation Cmax at a sustained fill of 2.5 %BW ("Krillintag och jaktsätt").
- Hansson / Jobling cod Cmax.
- Wisconsin herring Cmax (Rudstam 1988). Note: this is 3-4x the ad-lib lab rations of De Silva & Balbontin
  ("Fiskgrupper i rutan" params_planktivorous_fish.md).

## 1. Planktivores (herring, Norway pout, sprat, blue whiting) on copepods and krill

**Verdict: no class (a) plateau exists. Confidence low; the data are thin and scale-mismatched.**

1. **Herring YOY in the field, Baltic, Jul-Nov** (Arrhenius & Hansson 1999 [S], "Sillens vinterföda"
   herring_functional_response.md).
   - The fit is Type II on total zooplankton: WSC = 0.21 Z/(1 + 26 Z). Units are g DW food per g DW fish per
     daylight hour, Z in g DW/m3.
   - Asymptote: 0.0081 g/g per daylight hour [J]. With 12-16 daylight hours that is 0.10-0.13 g DW/g DW/d.
   - With fish DW 0.20-0.25 and zooplankton DW 0.13 (their assumption), that is 0.15-0.25 g WW/g WW/d [J].
   - Against the Wisconsin Cmax at 1-5 g and optimal temperature (0.42-0.64 g/g/d), that is **~0.25-0.6 of
     Cmax** [J]. It is higher against Cmax at the cooler autumn temperatures.
   - The observed Z reaches about 3x the half-saturation, so the curve is tested to about 0.75 of its asymptote.
   - Zooplankton is the whole diet here, so this is a total-response asymptote (class b), not a per-prey
     plateau. The DW conversions make it uncertain by about 2x.
2. **Sprat 11-13 cm, central Baltic, August 2015** (Kulke 2018 thesis [F],
   `../Fiskgrupper i rutan/planktivores/data/ediss7589/d.txt`, sections 5.3.7 and 5.4.4).
   - Setup: 269 stomachs from three stations, with Multinet prey concentrations.
   - Result: "Predicted stomach content weights ... were significantly higher than the observed weights. To match
     the observed weights predicted biting rates needed to be reduced by a factor between 0.16 and 0.42."
   - Kulke's reading: the lab bite rates are a physiological maximum that "sprat cannot perform ...
     continuously, especially at lower prey concentrations".
   - Field daily rations are 3.4-4.8 %BW/d. Lab sprat fed up to 16 %BW.
   - So the field rate at the measured prey density is 0.16-0.42 of the lab Type II at the same density.
   - This is an intake-rate-while-foraging reduction at given density (a factor on a, class b/c). With three
     stations, nothing about density independence can be shown.
3. **Adult herring and blue whiting, Norwegian Sea: fullness against zooplankton.**
   - Stomach content is higher in the prey-rich Arctic and mixed waters (Dalpadado et al. 2000 [A]) and in the
     prey-rich west (Kristiansen et al. 2022 [S fetch]; no test of fullness against biomass). Herring intake
     therefore follows prey at basin scale. That is the opposite of a density-independent plateau [J].
   - Bachiller et al. 2016 [S fetch], 2005-10, May and July: "Zooplankton abundance did not have any significant
     effect on either SFD or FI", from a reduced set of 108 stations; no coefficients were given. This is
     station-scale net biomass against fish caught in trawl hauls, and the scale mismatch alone could hide a
     relation [J].
   - Prokopchuk & Sentyabov 2006 [S fetch]: blue whiting fullness was 1.8 in both June and July 2001, while
     C. finmarchicus per stomach fell about 5x. The paper is descriptive and has no test.
4. **Winter, in a krill layer** ("Krillparen mot vintermagar" [S]).
   - Rations are 0.1-0.35 of the field Cmax: pout 0.53-0.65 %BW/d (NE North Sea, Nov-Mar); herring at about
     maintenance (Bernreuther 2007).
   - Krill was present, so this is a low rate inside dense prey. The earlier note reads the herring part as
     appetite (photoperiod), not a capture plateau.
   - The same field herring fatten fast in spring. The limit is seasonal, not per prey.
5. **Herring seasonal intake against light.** Varpe & Fiksen 2010 [A]: an ingestion model with irradiance and
   prey explains the seasonal condition of Norwegian spring-spawning herring better than the prey peaks. This is
   a light limit on the rate while foraging, specific to the group, not a per-prey cap.
6. **Regional multispecies fits.** Smith & Smith 2020 [F], NE US shelf: the planktivores were Type IV (per-prey
   intake falling at high zooplankton density) or Type III. Herring and mackerel are in that group ("Hollingtyp
   per par" lit_fish.md). This is the only per-prey decline found for planktivores.
   - It is regional (bongo stations 8-35 km apart, seasonal means) and fitted in the shared-denominator form.
   - It gives no asymptote as a share of Cmax (class b/d).
7. Norway pout, blue whiting (as predators) and sprat on krill: no functional-response data found.

## 2. Benthivores (cod, haddock, flatfish) on infauna, epifauna, Nephrops and small fish

**Verdict: no class (a) plateau. Totals are flat (class b) and fit one shared gut. One concentrated prey can fill
haddock (sandeel patch, herring spawn). Cod on capelin is unresolved and may be a plateau. Confidence low to
moderate; there are no plateau sizes.**

1. **Total intake flat across prey gradients (class b)** ("Mättnad hos bottenbyten" [S]).
   - Irish Sea plaice and dab: stomach fullness flat while prey changed x0.45 between 15 stations (Johnson et al.
     2015).
   - Kattegat flatfish: condition independent of prey biomass (Hinz et al. 2017 data).
   - Georges Bank haddock: diets track epifauna differing 5-250x, with no consistent change in total intake
     (Smith et al. 2013).
   - Field feeding level: 0.22-0.53 of Cmax ("Födonivå och mättnad i fält").
   - What this shows is a full or need-limited gut over a set of co-occurring bed prey, not a cap per prey type.
     The shared multi-prey Holling form (one search, one gut) fits these data ("Mättnad hos bottenbyten" Q1-Q2).
   - Lab support for the shared form: juvenile cod are Type II on each of three crustaceans, and the
     shared-handling two-prey form predicted the mix (Persson et al. 2012, Ljungberg et al. 2012 [S],
     "Hollingtyp per par").
2. **Cod on capelin, Barents Sea.**
   - Fall & Fiksen 2020 [F], 7-year-old cod, Aug-Oct: mechanistic models predict "high, but reasonable" gut
     fullness, and "in the data, there was a tendency towards lower gut fullness in the high-capelin year". Their
     conclusion: for Barents cod, "internal limitations on feeding are stronger than external limitations down to
     very low prey densities".
   - Fall et al. 2021 [A]: capelin abundance had small effects on consumption; capelin depth (near the seafloor)
     mattered.
   - Yaragina & Marshall 2000 [S, F there]: the cod liver index falls fast below ~1 Mt of capelin, and above that
     there is an upper boundary of 6-7 %.
   - Reading [J]: **unresolved; this may well be a plateau.** Capelin intake barely depends on capelin density,
     and the observed fullness and capelin share sit below the gut-limited model predictions at high capelin.
     Both patterns are what a capelin plateau below Cmax would produce.
   - "Gut close to its limit" is the authors' model conclusion (class d). "Intag under födosök" reads the same
     paper the other way, as encounter theory over-predicting.
   - Strand & Huse 2007 (cited in Fall & Fiksen [F]) is a model in which cod satiate within hours when capelin
     schools are present (class d).
   - The discriminator is the observed capelin intake at saturation as a share of cod Cmax at 1-2 C. It is not
     in the Fall & Fiksen text (the observed fullness is shown only in their Fig. 7b) and was not obtained here
     (section 11).
3. **One concentrated prey fills the fish (counter-evidence).**
   - Temming et al. 2004 [F], northern North Sea, July 1996, 9 C, haddock and whiting 25-30 cm. On a sandeel
     patch both fed "intensively and exclusively" on 0-group sandeel. Mean haddock stomach content there was
     3.19 g, against 0.96 g in the surrounding box.
   - Haddock on herring spawn: stomach content x6 in Mar-Apr (Høines 1992 [S], "Aptit eller fångst i
     krillskiktet").
   - Farm-associated cod: stomach content x1.42 and HSI x2.0-2.8 (Dempster et al. 2011 [S, F there]).
4. **Regional multispecies fits.** Smith & Smith 2020 [F], NE US shelf, 1973-2016.
   - They fitted the shared multi-prey form C_i = a_i X_i^n / (1 + sum a_j h_j X_j^m).
   - Benthivores (haddock, flounders, small cod) were "a combination of type IV (feeding confusion at high prey
     density) and Holling type III". Type IV means the per-prey intake falls at high density.
   - This is regional (stratum or year means), stomach-based, and still a shared-denominator form. It gives no
     plateau size as a share of Cmax.

## 3. Whiting on krill and fish (extending Rindorf & Gislason 2005)

**Verdict: a plateau is shown for schooling fish prey in open water at one season. It is contradicted for
buried sandeel at a patch and for krill. Confidence: moderate that it is conditional; low on its size.**

1. **Rindorf & Gislason 2005** (class a; [S], F in "Mättnad hos rovfisk" and "Krillintag och jaktsätt").
   - Plateaus per fish-prey group: 0.06-0.17 Wmax, at most ~0.22, independent of that prey's density.
   - Total 0.14-0.35 Wmax.
   - Fish prey were eaten "almost exclusively during dawn and dusk".
   - The authors' mechanism is a twilight vulnerability window. Schooling should give Type II.
   - Scope: whiting 20-35 cm, five North Sea sites, September, 15 points.
2. **Rindorf, Gislason & Lewy 2006** [F], more than 36 000 cod and whiting stomachs against IBTS catches.
   - Negative switching: the 95 % limits of b run from 0.081 to 0.390.
   - b rose with the number of stomachs per sample only for the Norway pout references (0.297 at 20, 0.442 at
     99). Reaching b = 1 would take more than 180 000 stomachs in one sample. The abstract states that the
     negative switching "was neither the result of variations in stomach sample size, nor of changes in local
     predator abundance".
   - The authors' candidate mechanisms: prey "less vulnerable at high densities, perhaps due to the formation of
     larger schools", and a saturated stomach.
   - This is consistent with a per-prey plateau but does not size one. It is class (b/d).
3. **Kempf, Floeter & Temming 2008** [S, F in "Mättnad hos rovfisk"]. The diet share saturates above a relative
   abundance and overlap of about 0.1. This is a diet share at regional scale, not a feeding level.
4. **Temming et al. 2004** [F], counter-evidence for buried fish prey.
   - Whiting 25-29.9 cm (~120-210 g [J]; length-weight a 0.0056, b 3.1) aggregated on a sandeel patch. Whiting
     abundance against sandeel in stomachs gave r2 0.48 (0.61 at night).
   - "Maximum mean stomach contents in whiting in the early morning were c. 3 g." The authors predict that this
     is "almost completely evacuated in 24 h at the given field temperature".
   - So the intake is >= ~3 g/d [J], taken mainly at dusk and night. Size-matched [J]:
     - 25 cm (121 g): 2.5 %BW/d, or 99-124 kJ/kg/d at 4-5 kJ/g for 0-group sandeel;
     - 30 cm (212 g): 1.4 %BW/d, or 57-71 kJ/kg/d.
   - Against Wmax at the same size: 165 kJ/kg/d at 120 g and ~141 at 212 g at 7 C, raised x1.1-1.2 [J] for the
     site's 9 C. That gives **~0.5-0.7 Wmax (25 cm) and ~0.35-0.45 Wmax (30 cm)**.
   - This comes from **one prey**, and it is ~2-10x Rindorf & Gislason's per-group plateau.
   - Caveats: one patch over five days (July); the sandeel density is from a weak codend cover; ">= 3 g/d" is a
     lower bound built on the authors' 24-h evacuation statement.
5. **Krill** ("Krillintag och jaktsätt" Q1 [S]). In krill-dominated stomach records (ICES database, 1980-82 and
   1991), whiting >= 20 cm eat krill at a mean 0.32 / 0.75 (low / central band) of the model ceiling, and 0.48 /
   0.89 of those stomachs are above 0.25. Krill is met in some hauls and eaten heavily there.
   - A krill plateau at <= 0.25 is contradicted at the central band and not excluded at the low band.
   - Onsrud et al. 2004 [S]: Oslofjord whiting in a continuous krill layer had half-full stomachs. That is a low
     rate inside dense prey, but in winter.
6. **Large sandeel, 1992** (Mergardt & Temming 1997, via Temming 2004 [F]): a "4 day long mean interval between
   two successive meals of these large sandeel in an average predator". Large items give a low mean ration with
   gorging meals: a meal-frequency limit, not a rate plateau.

## 4. Water-column piscivores (saithe, hake, spurdog) on krill and fish

**Verdict: no plateau datum. The available data say one prey can reach the order of Cmax. Confidence low.**

1. **Saithe on krill** ("Krillintag och jaktsätt" [S]).
   - Krill-dominated stomachs: 0.20 / 0.47 (low / central) of the model ceiling on average.
   - Weighed pools: 0.17-0.42 / 0.36-0.90.
   - Krill presence clusters at the ICES-rectangle scale ("Krillens fläckighet").
   - Large saithe (60-110 cm) under krill swarms had eaten fish (Kaartvedt et al. 2005 [S]).
2. **Saithe at salmon farms** (Dempster et al. 2011 [S]): stomach content x2.35 and HSI x1.4-1.8 with easy
   food. The fish can eat more when food is easy to get; this rules out appetite, not a prey-type cap.
3. **Hake on krill.** Pacific hake, 500 mm, on 72-90 % euphausiids: 2.5 %BW/d at 8.2 C, which is 0.56-1.1 of
   a cod-proxy Cmax (Livingston 1983 [S]). One prey near Cmax.
4. **Spurdog:** nothing found.
5. **Regional multispecies fits.**
   - Smith & Smith 2020 [F]: "nearly all" piscivores (large cod, pollock = saithe, spiny dogfish = spurdog,
     silver and white hake) were Holling Type III in the shared multi-prey form. The fits give no per-prey
     asymptote below Cmax.
   - Moustahfid et al. 2010 [A]: seven NW Atlantic piscivores on four pelagic prey, 30 years. Type II and III
     are "the most common", and differ by predator. The asymptotes were not obtained (paywall).

## 5. Mackerel on copepods, krill and small fish

**Verdict: no plateau. Field intake rises with prey. The documented limit is seasonal. Confidence low.**

- **Iceland, Jul-Aug 2009-14** (Kvaavik et al. 2019 [S fetch]; 3777 stomachs, GAM for 2011-14).
  - "Increase in zooplankton biomass had a positive effect on stomach weight."
  - There is a downturn at the highest biomass with a wide confidence interval, from few samples.
  - Mackerel "feed continuously" there in summer (8.3 % empty).
  - The abstract itself says zooplankton "did not seem to have much influence". The text is not consistent.
- **Norwegian Sea.**
  - Mackerel fullness tracked the C. finmarchicus supply between June and July (Prokopchuk & Sentyabov 2006
    [S fetch]; descriptive).
  - Bachiller et al. 2016 [S fetch]: no significant zooplankton effect (reduced data set, above).
  - Langøy et al. 2012 [A]: feeding incidence similar between years.
- **Regional fits.** Smith & Smith 2020 [F]: mackerel are among the planktivores that are Type IV or III
  (section 1, item 6). Kvaavik's high-end downturn points the same way. Neither gives a size.
- **Seasonal limit** ("Makrillens ranson" [S]). Adult stomachs with content fall from 0.63-0.68 (Jun-Aug) to
  0.27 (Sep) and 0.22 (Oct) while food is still present. That is a seasonal cessation, not a per-prey cap.
- No per-prey intake datum for krill or fish.

## 6. Harbour porpoise

**Verdict: no data that could show a plateau. Intake is set by acquisition (item size x encounter). Confidence
low (absence of data).**

- **Wisniewska et al. 2016** [F], accepted manuscript in `../Tumlarens byten/data/lit/`.
  - Five DTAGged porpoises "foraged nearly continuously".
  - Buzz rates were 0-200/h by day and 50-550/h after dusk, with capture success > 90 % on 3-10 cm fish.
  - Gut passage is ~140 min, and the stomach holds up to 1.9 kg.
  - Prey density was not measured.
  - The rate varies about 10x within a day, so it is not pinned at a ceiling.
- **Rojano-Donate et al. 2024** [S, "Daggdjurens attackrater"]: median 100 buzzes/h.
- **Ransijn et al. 2021** [S, F in "Hollingtyp per par"]: a Type III multispecies functional response fitted to
  stranding diets against IBTS prey in buffers of 50-66 km. It is fitted on diet shares (class d) and identifies
  a switching exponent, not an intake asymptote.

## 7. Harbour seal

**Verdict: no plateau datum. A single prey type gives a rate well below the ceiling, but the cause is
encounter, not a cap. Diets can be wholly one type. Confidence low.**

1. **Bowen et al. 2002** [F], Sable Island, 39 adult males, Crittercam, 1094 capture attempts, May-Jun 1995-97,
   daytime only.
   - **Table 5 "gross energy intake" is profitability, not a foraging rate.** It counts pursuit and handling time
     only; the authors say profitability "ignores the search time between encounters". Values at 10 / 15 / 20 /
     25 cm:
     - cryptic sand lance 38 / 67 / 111 / 164 kJ/min;
     - flounder 11 / 43 / 112 / 237 kJ/min;
     - conspicuous sand lance 33 / 59 / 98 / 144 kJ/min.
   - **Rate including search [J]**, from Table 2 (capture attempts per 10-min video unit x success) and Table 4
     (energy per prey at 15 cm):
     - cryptic sand lance: 5.5 x 0.637 x 95.8 kJ = ~34 kJ/min;
     - conspicuous (schooling) sand lance: 9.2 x 0.375 x 95.8 kJ = ~33 kJ/min;
     - flounder: 1.9 x 0.80 x 88.6 kJ = ~13 kJ/min;
     - at 10 cm sand lance: ~19 kJ/min.
   - Against need: a ~100 kg male at ~2.5x Kleiber needs ~23-30 MJ/d [J]. At 15-cm sand lance that takes ~11-15 h
     of such foraging. On flounder it takes ~29-38 h, so flounder alone cannot meet the need in a day.
   - Against the model seal ceiling: 18.9 %BM/d ("Daggdjurens attackrater") is ~100 MJ/d at ~5.5 kJ/g, or
     ~70 kJ/min averaged over 24 h [J]. The single-prey rates are **~0.2-0.5 of it** per minute of video.
   - Caveats:
     - prey density was not measured;
     - the males were in the breeding season, when they lose mass;
     - the video units are 10-min samples between 05:30 and 15:00;
     - the units of the search-time row in the text layer are unclear [J].
   - Reading [J]: this is a low intake rate while foraging that is set by the encounter and success rate on one
     prey type. It is not a density-independent cap.
2. **Tollit et al. 1997** [S, A in "Hollingtyp per par"], Moray Firth: the diet was "almost totally dominated by
   either pelagic species or species dwelling on or strongly associated with the seabed, depending upon the
   relative abundance of pelagic schooling prey". One prey type can make up nearly the whole diet.
3. **Middlemas et al. 2006** [S fetch, also in "Hollingtyp per par"], Cromarty Firth, 2000, 295 scats.
   - The salmonid diet share follows a steep sigmoid in the salmon index: asymptote 0.59 of the diet by weight,
     exponent 15.
   - This is a diet-share asymptote with total intake unmeasured (class d). The authors note that feeding rate
     was not measured.
4. **Regional fits.** Ransijn 2023 [S] (common m 2.78) and Smout et al. 2014 [S] (grey seal, m fixed at 1.5) are
   diet-share multispecies fits (class d).

## 8. Multispecies models: is a per-prey maximum ever estimated?

- **MULTSPEC, Barents Sea** (Bogstad, Hauge & Ulltang 1997 [F], eqs. 16-17).
  - Cod intake = H_cod f(phi), with f = phi/(G3 + phi), phi = the summed suitable prey plus other food.
  - Each prey's share is phi_prey/phi.
  - This is one total maximum (H_cod, Jobling 1988) shared by all prey (Andersen-Ursin): no per-prey maximum.
- **Bifrost, the capelin assessment** (IMR documentation [S fetch]). Cod consumption of maturing capelin is
  C_max x PredAbility x MatBio/(C_1/2 + MatBio). The parameters are fitted to empirical consumption per cod.
  This is a capelin-specific asymptote, but the documentation gives no values and does not relate it to cod's
  total maximum.
- **North Sea Ecosim** (Mackinson & Daskalov 2007 [S, "Mättnad hos rovfisk"]).
  - One vulnerability v per predator; flow = v B_prey at v near 1.
  - It caps flow per pair in proportion to prey biomass, not at a density-independent level.
- **Regional stomach-based fits** (Smith & Smith 2020 [F]) use the shared-denominator form, as the engine does.

So no multispecies model checked here uses a per-prey intake maximum that is independent of prey density, except
Bifrost's single-prey Type II, whose values were not obtained. Gadget and SMS were not checked (section 11).

## 9. Summary table

| group | plateau evidence | size (denominator) | density independence shown? | counter-evidence | confidence |
|---|---|---|---|---|---|
| planktivores | no (class b/d only) | total-response asymptote ~0.25-0.6 of Wisconsin Cmax (YOY herring [J]); field sprat 0.16-0.42 of the lab FR at the same density [F]; regional Type IV/III (Smith & Smith), no size | no | herring fullness higher where prey is higher [A/S] | low |
| benthivores | no class (a); cod-capelin unresolved | totals flat at 0.22-0.53 of species Cmax [S]; capelin share of cod Cmax not obtained | totals only; capelin intake barely density-dependent [A] | haddock fills on a sandeel patch and on herring spawn | low-moderate |
| whiting | yes, conditional (the only class (a) datum) | fish groups 0.06-0.17 Wmax (<= 0.22) [S/F] | yes (one study, Sep, 15 points) | sandeel patch ~0.35-0.7 Wmax from one prey (size-matched) [J on F]; krill stomachs 0.32-0.75 of the model ceiling [S] | moderate that it is conditional; low on size |
| water column | no datum | krill stomachs 0.20-0.47 of ceiling [S]; hake on krill 0.56-1.1 cod-proxy Cmax [S] | no | farm saithe x2.35 | low |
| mackerel | no | none; regional Type IV/III, no size | no (stomach weight rises with zooplankton) | - | low |
| porpoise | no data | none (continuous foraging, intake set by item size x encounter) | - | - | low |
| harbour seal | no | single-prey rate including search ~0.2-0.5 of the 24-h-averaged model ceiling, encounter-set [J on F] | no | diets almost wholly one type (Tollit) | low |

## 10. One mechanism or group-specific causes? [J]

**The evidence does not support one per-prey plateau mechanism across groups.**

1. **Only one class (a) datum exists.** It is whiting on schooling fish prey in open water in September (Rindorf &
   Gislason 2005).
   - Its authors explain it by a twilight vulnerability window and schooling, which is a property of that prey
     type and setting.
   - The same predator eats one prey well above that plateau when the prey is concentrated and accessible:
     buried sandeel (Temming 2004) and krill-dominated hauls.
2. **The benthivores mostly show the opposite pattern.** One concentrated prey fills haddock (sandeel patch,
   herring spawn), and totals saturate under one shared gut. That is the form the engine already has. Cod on
   capelin is the exception that stays open (item 4). Harbour seal diets can be almost
   wholly one prey type (Tollit 1997). The seal's single-prey rate while foraging (Bowen 2002) is low because of
   encounter, with no sign of a cap.
3. **What is common across groups is weaker and generic.** Realised intake is set by acquisition: encounter with
   accessible prey at the patch and school scale (Temming's aggregation; Rindorf's twilight windows; krill met in
   some hauls; Kulke's sprat at 0.16-0.42 of the lab rate at measured prey density; the Dempster farm
   experiment). So the low field mean is mostly "prey not met in a catchable state", not "prey met but capped".
4. **The seasonal lean periods have group-specific causes:**
   - herring: light-limited ingestion (Varpe & Fiksen) and a photoperiod-bound winter appetite ("Krillparen mot
     vintermagar");
   - mackerel: autumn feeding stops with food still present;
   - gadoids: appetite bound to spawning ("Aptit eller fångst i krillskiktet").
   For the porpoise the limit is not seasonal: intake is set by item size and encounter while it forages almost
   continuously.
   Cod on capelin (section 2) is the one case outside whiting where a plateau may exist; its size is unknown.
5. **A uniform per-prey cap would be applied to cases where the field shows none** (whiting and haddock on a
   sandeel patch, haddock on herring spawn, krill-dominated whiting and saithe hauls). For
   whiting on pelagic fish it would rest on one September study.

## 11. Gaps

**Not obtained:**
- Rindorf 2002 (DTU postprint blocked);
- Moustahfid 2010 (paywall);
- Langøy 2012 and Prokopchuk & Sentyabov 2006 (full text only through a fetch summary);
- Bogstad & Gjøsæter 2001, Johannesen et al. 2016 and Magnússon & Aspelund 1997 (no open access);
- the Bifrost fitted C_max and C_1/2 values.

**Not checked:** Gadget and SMS consumption forms. From earlier notes, SMS uses an Andersen-Ursin
shared-ration form, but this was not re-verified here.

**Not sized:** the observed capelin intake at saturation as a share of cod Cmax at 1-2 C. This decides whether
cod on capelin is a plateau. Look in the Fall 2021 full text and in Bogstad & Gjøsæter 2001.

**Not found anywhere:**
- a field intake-versus-density fit with a per-prey asymptote for any planktivore, mackerel, saithe, hake,
  spurdog, porpoise or seal;
- any whiting plateau outside September;
- any measured krill density alongside gadoid stomachs.

## References

- Arrhenius F, Hansson S 1999. MEPS 191:295-299. doi:10.3354/meps191295 (via "Sillens vinterföda").
- Bachiller E et al. 2016. PLoS ONE 11:e0149238. doi:10.1371/journal.pone.0149238.
- Bogstad B, Hauge KH, Ulltang Ø 1997. MULTSPEC. J Northw Atl Fish Sci 22:317-341.
  https://journal.nafo.int/Portals/0/1997/Bogstad.pdf
- Bifrost documentation, consumption module. https://imrpelagic.github.io/bifrostdocumentation/consumption.html
- Bowen WD, Tully D, Boness DJ, Bulheier BM, Marshall GJ 2002. MEPS 244:235-245. doi:10.3354/meps244235.
- Dalpadado P et al. 2000. ICES J Mar Sci 57:843-857. doi:10.1006/jmsc.2000.0573.
- Dempster T et al. 2011. PLoS ONE 6:e15646. doi:10.1371/journal.pone.0015646 (via "Mättnad hos rovfisk").
- Fall J, Fiksen Ø 2020. Fish Fish 21:63-79. doi:10.1111/faf.12415.
- Fall J et al. 2021. Ecography. doi:10.1111/ecog.05473 (abstract).
- Kempf A, Floeter J, Temming A 2008. MEPS 367:295-308. doi:10.3354/meps07555.
- Kristiansen I et al. 2022. Front Mar Sci 9:823006. doi:10.3389/fmars.2022.823006.
- Kulke R 2018. PhD thesis, Univ. Hamburg. https://ediss.sub.uni-hamburg.de/bitstream/ediss/7589/1/Dissertation.pdf
- Kvaavik C, Óskarsson GJ, Daníelsdóttir AK, Marteinsdóttir G 2019. PLoS ONE 14:e0225552.
  doi:10.1371/journal.pone.0225552.
- Langøy H et al. 2012. Mar Biol Res 8:442-460. doi:10.1080/17451000.2011.642803 (abstract).
- Livingston PA 1983. Fish Bull 81:629 (via "Krillintag och jaktsätt").
- Mackinson S, Daskalov G 2007. Cefas Sci Ser Tech Rep 142 (via "Mättnad hos rovfisk").
- Middlemas SJ, Barton TR, Armstrong JD, Thompson PM 2006. Proc R Soc B 273:193-198. doi:10.1098/rspb.2005.3215.
- Moustahfid H et al. 2010. Oecologia 163:1059-1067. doi:10.1007/s00442-010-1596-2 (abstract).
- Onsrud MSR et al. 2004. ICES J Mar Sci 61:1278. doi:10.1016/j.icesjms.2004.09.005 (via notes).
- Persson A et al. 2012. MEPS 456:245. doi:10.3354/meps09752 (via notes).
- Prokopchuk I, Sentyabov E 2006. ICES J Mar Sci 63:117-127. doi:10.1016/j.icesjms.2005.08.005.
- Ransijn JM et al. 2021. Ecol Evol 11:17458. doi:10.1002/ece3.8380 (via "Hollingtyp per par").
- Rindorf A, Gislason H 2005. JEMBE 324:1-19. doi:10.1016/j.jembe.2005.04.013 (via notes).
- Rindorf A, Gislason H, Lewy P 2006. MEPS 325:243-253. doi:10.3354/meps325243.
- Rojano-Donate L et al. 2024. Sci Adv 10:eadj7132. doi:10.1126/sciadv.adj7132 (via notes).
- Smith BE, Smith LA 2020. Fish Fish 21:891-905. doi:10.1111/faf.12468.
- Temming A, Götz S, Mergardt N, Ehrich S 2004. J Fish Biol 64:1351-1372. doi:10.1111/j.0022-1112.2004.00400.x
  (the PDF header reads doi:10.1111/j.1095-8649.2004.00400.x).
- Varpe Ø, Fiksen Ø 2010. Ecology 91:311. doi:10.1890/08-1817.1 (abstract, via notes).
- Wisniewska DM et al. 2016. Curr Biol 26:1441-1446. doi:10.1016/j.cub.2016.03.069.
- Yaragina NA, Marshall CT 2000. ICES J Mar Sci 57:42-55. doi:10.1006/jmsc.1999.0493 (via notes).
- Secondary, through the named notes: Johnson et al. 2015, Hinz et al. 2017 and Smith et al. 2013 ("Mättnad hos
  bottenbyten"); Høines 1992 ("Aptit eller fångst i krillskiktet"); Tollit et al. 1997, Smout et al. 2014 and
  Ransijn 2023 ("Hollingtyp per par"); Bernreuther 2007 ("Krillparen mot vintermagar").
