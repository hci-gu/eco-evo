# Evidence items: the benthivores' energy budget at the field ration (2026-12-04)

Compiled from the project's earlier notes (folder names given) and checked against the library and
the sources they cite. DOIs below were checked against OpenAlex on 2026-12-04. Grades: **M**
measured, **D** derived (arithmetic or a conversion on measured data), **A** analogy (another species
or stock), **J** judgement. Model units: MJ per tonne of benthivores; per year unless stated
(1 MJ/t/tick = 1460 MJ/t/yr at 6 h). Group = haddock 0.386, cod 0.314, long rough dab 0.126, dab
0.045, plaice 0.038, witch 0.017, starry ray 0.015, hagfish 0.013, others 0.047.

## Library values (read, not edited)

E0. `fgconfig/fg_library.yaml`, benthivorous_fish: resting_metabolism 3.33 MJ/t/tick (4 862 /yr;
annual-mean q10 multiplier 1.000), feeding_cost 1.02, sda_fraction 0.10, growth_cost c 0.69,
somatic_production P 0.74, energy_content 3 600 (lean), max_energy_reserve 1 800,
growth_reference_fill 0.62 (so a new tonne holds E_t = 3 600 + 0.62 x 1 800 = 4 716 MJ), spawning
entries summing to 181 MJ/t/yr. Field Q/B 4.46 (`lib/diagnostics/field_diet.FIELD_QB`, "223.9
budget"). Booked diet (M2 x B at the manifest start densities): infauna 0.563, epifauna 0.310,
planktivores 0.073, krill 0.027, Nephrops 0.016, whiting 0.012 by mass; gross 3 348, assimilated
2 532 (AE 0.756), kept 2 197 MJ per tonne of food (`tables/budget_351_stdout.txt`).

## Metabolism

E1. **Standard metabolic rate.** Weighted group SMR 2.69 MJ/t/tick (3 925 /yr) at 7-8 C
(`Tillväxt mot ranson`; `Fältmetabolism kolja och plattfisk` section 2). Cod 35.5 / 57.0 mg O2/kg/h
at 5 / 10 C (Schurmann & Steffensen 1997, doi:10.1111/j.1095-8649.1997.tb01645.x) [M]; haddock/cod
0.54 at 12 C (Norin et al. 2019, doi:10.7717/peerj.7784) [M], 0.64-0.75 (Perez-Casanova 2009) [S];
Tytler 1969 via Jones 1978 gives haddock 3.6 MJ/t/tick at 275 g and 8 C, 1.44 x the judged 2.50 [M];
plaice DOCmin 2.6-3.25 (Fonds et al. 1985, ICES CM 1985/G:54) [M]; long rough dab none (its 1.50 is
a field fasting rate) [gap]. Grade: M for cod and plaice, A for haddock via the cod ratio, J for long
rough dab.

E2. **Routine metabolism (RM).** Library RM = 1.2 x SMR 2.78 at the bottom layer (section 223.26).
The 1.2 is a judgement; fed routine / SMR in cod is 1.55 (1.44-1.65) (Jordan, cited by Chung et al.
2019) [S]. RM does NOT enter the budget total at the field ration (E7): feeding_cost was derived
by dividing a field-metabolism remainder by RM, so RM cancels.

E3. **Field metabolic rate (FMR), otolith carbon.** Group 8 891 (7 922-9 979) MJ/t/yr = 2.27 x SMR,
own-species weight 0.90 (`Fältmetabolism kolja och plattfisk`, tables/group_fmr_stdout.txt).
Cod anchored at 11 338 = 2.2 x SMR (Chung et al. 2019, doi:10.1038/s42003-018-0266-5; wild cod
1.9-3.5 x SMR) [M isotope / D conversion]; haddock/cod 0.72-0.76 and long rough dab/cod 0.84-0.95
(n 8 adults) at one Barents site (Alewijnse 2022 dataset, doi:10.6084/m9.figshare.22110335) [M/D];
North Sea plaice 6 430 at 8 C (Jones et al. 2023, doi:10.3389/fevo.2023.1161105), flagged by its
authors as "similar to standard metabolic rates ... lower than expected" [M/D]; witch 4 290 (n 5)
[M/D]. All conversions rest on the one cod calibration. Otolith FMR is total respiration: it holds
SMR, activity, SDA and the synthesis of the fish's own field growth and spawning metabolism, but not
the energy deposited in tissue or gametes.

E4. **FMR, field-ration route (independent of the otolith calibration).** Haddock, Jones 1978
(doi:10.1093/icesjms/38.1.18): R = 0.8 C - P = 9 400-13 300 MJ/t/yr = 2.0-2.5 x SMR with continuous
evacuation; 4 900-6 900 with single-meal evacuation (a lower bound) [M/D]. Plaice winter spawning
fast 5 330-7 590 at 6.8 C (Rijnsdorp & Ibelings 1989, doi:10.1111/j.1095-8649.1989.tb02992.x) [M].
The 223.9 note's FMR was a judged 2.0 x SMR = 8 200 (6 100-10 200) [J].

E5. **SDA.** Library 0.10 of ingested energy. Cod fed to satiation with repeated meals: 12.9 % at
7 C, 16-21 % at 15-18 C, including excited feeding activity (Soofiani & Hawkins 1982,
doi:10.1111/j.1095-8649.1982.tb02861.x) [M]; cod 2.5 and 5 %BM meals equal coefficients (Jordan &
Steffensen 2007, doi:10.1086/510565) [M]; juvenile cod 5.4-6.3 % at 2 and 10 C, 10.4-12.4 % at 5-20 C
(Tirsgaard et al. 2015) [A, abstract]; haddock small meals 2.3-5.2 % (Perez-Casanova 2009) [M, small
meals]; plaice 10-16 % (Fonds 1985, at satiation) [M]; FB4 cod 0.14 of C [D]. No haddock or flatfish
value at realistic meals [gap]. Grade M (cod), A (others). SDA enters both sides of the engine's
budget (E7) and moves the ratio by < 0.01 per 0.03.

E6. **Growth (synthesis) cost c.** Library 0.69 (0.46-1.01): biomass-weighted residual of lab
growth-ration slopes beyond assimilation losses and SDA, on the engine's own losses: cod 0.49
(0.30-0.75), haddock 0.84 (0.52-1.33), plaice as flatfish proxy 0.75 (0.61-0.95)
(`Tillväxt mot ranson`/slope_decomposition; Jones & Hislop 1978, doi:10.1093/icesjms/38.2.244 [A];
Braaten 1984, Flødevigen rapportser. 1:677-710 [M]; Fonds 1985 [M]) [D]. The source reads the haddock
and plaice residuals as "more likely an unmeasured feeding cost". Bottom-up synthesis: protein
synthesis 23-44 % of the cod post-meal O2 rise (Lyndon et al. 1992, doi:10.1007/BF00357525) [A];
0.37-0.80 J per J of protein deposited as an upper bound (Houlihan et al. 1988,
doi:10.1139/f88-117) [D]; SDA read as synthesis and turnover (Goodrich et al. 2024,
doi:10.1242/jeb.246722) [M review]. Grade D (lab residual), with J in the attribution.

E7. **Collapse of the cost side (this note, scripts/budget_351.py section 2) [D].** Section 267.3
set feeding_cost = (FMR 8 891 - SDA 0.10 x 4.46 x 3 440 - c P E_t) / RM = 1.018 (library 1.02).
Substituted, the engine's need at the field ration is cost + (1 + c) P E_t + gametes =
FMR - SDA + P E_t + gametes = 8 891 - 1 534 + 3 490 + 181 = 11 028 (library 11 038; the 10 MJ is
the rounding of 1.02). RM, feeding_cost and c only split FMR between "cost" and "growth": 2 408 of
the 5 898 "growth" is field metabolism moved there. With feeding_cost re-derived, c = 0, 0.46, 0.69
or 1.01 all give need/income 1.125. Changed ALONE (feeding_cost kept at 1.02), c gives 0.88 / 1.04 /
1.13 / 1.24. c does bound activity: feeding_cost >= 1 (no activity below routine) needs
c <= 0.71 at the central FMR, <= 0.44 at the low FMR 7 922, <= 1.03 at the high 9 979. This is a
routine floor (RM = 1.24 x SMR); the SMR floor is feeding_cost ~0.81, so the low FMR at c 0.69
(0.82) is marginal, not excluded [D].

## Consumption

E8. **The library's field Q/B 4.46 is a closure, not a measurement.** Section 223.10
(`Bentivorernas energi och diet` section 2; `Bentivorernas energibudget` Q1-Q2): an energy budget
FMR 8 200 (judged 2.0 x SMR, SDA inside) + P 0.64 (stock Z) x 4 500 (whole body) = ~11 000 MJ/t/yr
assimilated, i.e. Q/B 4.2 on the mixed diet (2 623 assimilated per t of food) and 4.46 on the
redistributed diet (2 472). Grade D, built from E4's judged FMR and the stock's P.

E9. **Published / measured consumption (mass Q/B, wet prey as eaten).** Pooled biomass-weighted
EcoBase / Greenstreet / FishBase 3.48 (2.47-4.71) [D on M and A]; SMS evacuation rations at the
box's size mix: cod 4.57, haddock 2.84, gadoid 70 % 3.6 (ICES WGSAM 2024, SMS key run 2023,
doi:10.17895/ices.pub.25020968; Andersen & Beyer cylinder model, bias-corrected) [M/D]; Greenstreet
et al. 1997 (doi:10.1006/jmsc.1996.0183) rations x 365: cod 5.26, haddock 4.75, flatfish guild
1.47 %BW/d = 5.4 [M/D, Jones 1974 digestion model]; Mackinson & Daskalov 2007 adults haddock 4.4,
cod 3.5 before balancing (Cefas Sci. Ser. Tech. Rep. 142) [D]; field haddock at 15-22 % of maximum
capacity (Hall 1987, doi:10.1111/j.1095-8649.1987.tb05253.x) [A]. Jones 1978 haddock intake
1 218 / 1 572 / 2 352 kcal/yr at 250 / 450 / 600 g with continuous evacuation = 20 400 / 14 600 /
16 400 MJ/t/yr gross (mass Q/B 8.1 / 5.8 / 6.5 at his 0.6 kcal/g food); x0.61 with single-meal
evacuation [M/D]. Jones's own caveat: "for haddock, the estimates of energy intake on the basis of
mean stomach contents were mostly lower than the estimates based on the energy requirements". The
SMS haddock ration implies R 0.53 x SMR, impossible for a growing fish (`Fältmetabolism`, E8 there)
[D]. Conversion caveat: the mass values are converted at the booked diet's 3 348 MJ/t gross; cod's
SMS diet is fish-richer, so its energy ration is if anything higher. Haddock's own prey energy (~2.5 kJ/g,
Jones 1978) is below 3 348, so its SMS share is if anything lower.

E10. **Diet energy and assimilation (income side).** Infauna 2 600 MJ/t wet (realistic 1 900-3 300)
from AFDW/WW (Ricciardi & Bourget 1998, doi:10.3354/meps163245) x kJ/g AFDW (Steimle & Terranova
1985, doi:10.2960/J.v6.a11), weighted by fish intake [D]; epifauna 3 750, krill 5 000, prey fish at
their lean + reserve [D/J]. Assimilation: carnivorous fish on soft prey 0.8-0.85, ~0.75 net of
excretion (FB4 cod 0.755) [M/A]; infauna 0.7 (0.65-0.75) [J]. The infauna is 56 % of the booked
mass, so its energy density is the largest income-side lever.

## Production

E11. **Somatic production P.** Library 0.74 /yr = SMS 2013-22 weight-at-age growth of cod and
haddock read at the box J/B 0.15 with stage rates 2.06 (J) / 0.50 (A) (section 250; `Öppen
population` closure_249; `Stadieberoende tillvaxt` design: g_A 0.50, g_J 2.06) [D]. Flatfish,
rays and hagfish (0.30 of B) take the same value [A]. Other field values: haddock 0.61 / 0.43 / 0.31 /yr
at mean weights 217 / 362 / 521 g (Jones 1978 Table 2: 132 / 157 / 162 g/yr) [M] (the box haddock's ration-weighted
W_eff is 0.27 kg, `Bentivorernas energibudget` literature_evidence Q1, so these sizes fit the box;
the judgement in using them is haddock for the whole group and 1970s growth for 2013-22); adult female plaice ~0.34 /yr somatic in
energy plus eggs (Rijnsdorp & Ibelings 1989) [M]; stock steady state Z 0.64 (the 223.9 closure's P)
[D]; on the SMS age basis the box is a high-turnover population, J/B 0.4-0.7, P 1.1-1.6
(`Bottenfiskens budgetslutning` section 6) [D]. P moves ~1.5 per unit of J/B, so P cannot be moved
without the J/B basis and with it the ration's size mix (SMS rations and P share the size mix).

E12. **Energy per tonne of new tissue.** Library E_t = lean 3 600 + fill 0.62 x 1 800 = 4 716.
Weighted whole body 4 486 at the 223.10 species table (implied fill 0.476): cod 4.75 kJ/g (Ryberg et
al. 2020, doi:10.1093/conphys/coaa093; Lambert & Dutil 1997, doi:10.1139/f97-145) [M/D], haddock 4.6
(cod proxy) [A], long rough dab 3.2 [J], plaice 4.6 [M] (`Bentivorernas energi och diet` section 1;
`Torskfiskars energiinnehåll`). Small whole cod 4.2 kJ/g, size-independent in that sample (Lawson et
al. 1998, doi:10.3354/meps164013) [M]. Gadoid ED rises with length (Pedersen & Hislop 2001,
doi:10.1111/j.1095-8649.2001.tb00137.x, abstract: ED = -3.1492 + 0.3459 x dry %) [A; not open
access, values not obtained]. Production at J/B 0.15 is ~42 % juvenile tissue (0.15 x 2.06 / 0.74),
so the production-weighted E_t is likely below the adult whole-body value [J].

E13. **Gametes.** Library 181 MJ/t of group/yr (97-322): spawning share 0.40 of the group (0.19
confirmed spawning in the box), gonad energy per mature tonne cod 430 (170-1 000), haddock 270
(100-500), long rough dab ~600 (proxy, J), dab 640, plaice 750 (650-850), witch 250 (`Lek i rutan`
section Benthivores) [M egg energy, Hislop & Bell 1987, doi:10.1111/j.1095-8649.1987.tb05209.x;
plaice Rijnsdorp & Ibelings 1989; D maturity from DATRAS; J in-box shares]. SMS weights do not show
the spawning loss, so the gametes are not in P [D]; otolith FMR holds the spawning metabolism but
not the gonad energy [D]. Not a double count.

## The circularity

E14. **Vintage of the comparison (scripts/budget_351.py section 3) [D].** Re-running the 223.10
closure with each input it was built on replaced by today's library value (cumulative): as built
1.005 of 4.46; FMR 8 200 -> 8 891 (section 267) 1.068; P 0.64 -> 0.74 (section 250) 1.108; E_t
4 500 -> 4 716 (lean + 0.62 reserve, sections 223.10 and 340) 1.123; gametes 0 -> 181 (section 279)
1.139; booked diet 2 472 -> 2 532 assimilated per t of food 1.112 (closing Q/B 4.96). Netting SDA
(0.10 of gross) on both sides as the engine does turns 1.112 into 1.13 = the cost_vs_ration ratio.
The closure WAS re-done once: resume 267.4 gives 4.94 = (8 891 + 0.74 x 4 500) / 2 472 (old tissue
energy, old diet, no gametes), and 267.3 states "the booked 4.46 kept, as the pair M2s use it". So
FIELD_QB and the pair M2 bookings deliberately stayed at 4.46, and cost_vs_ration.py compares the
present cost side against that kept value. Today's inputs without the gametes give 4.89; with them
4.96; the near-match of 4.94 and 4.96 is three differences (tissue energy +, gametes +, diet energy -)
that roughly cancel. The 13 % is the distance between the kept 4.46 and the re-closed value; it is
not a conflict between independent measurements.
Assumption in the collapse (E7): the otolith fish paid their synthesis inside FMR at their own
growth, mostly adults below P 0.74, while 267.3 subtracts synthesis at the box's P 0.74. If the
measured fish grew slower, part of the box's synthesis is not inside the measured FMR [J].

E15. **The independent test that remains (section 4 of the script) [D].** Bottom-up assimilated
need FMR + P E_t + gametes = 12 562 MJ/t/yr = 16 610 gross at AE 0.756 = Q/B 4.96 on the booked diet
(4.36-5.39 over FMR 7 922-9 979 and P 0.62-0.74). Measured consumption as a share of that gross:
pooled published 0.70, SMS gadoids 0.73, Mackinson & Daskalov adults 0.81, Greenstreet gadoids 1.00,
flatfish guild 1.08, Jones haddock continuous evacuation 0.88-1.23, single-meal 0.54-0.75. The
method-dependence of consumption estimates (factor ~1.5) is larger than the 13 %.
