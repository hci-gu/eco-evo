# Benthivore energy budget: which term gives way (2026-12-04, user: "Ta fram faltunderlaget for kostnad, Q/B och P")

Research subagent; saved by the main agent from its report (the subagent could not write this file). Nothing in
lib/, fgconfig/, tests, the manifest or the resume was changed. No value is set or recommended from model output.
Files: scripts/budget_351.py -> tables/budget_351_stdout.txt (null test reproduces cost_vs_ration.py exactly:
income 9 800, cost 4 959, growth 5 898, gametes 181, need/income 1.126); evidence.md E0-E15 (DOIs checked against
OpenAlex); data/README.md (metadata queries only). Main agent checked: resume 267.4 (closure 4.94) and 346.8.

## 1. Terms (MJ per tonne of benthivores per year)

| term | library | field central | range | grade | key source |
|---|---|---|---|---|---|
| resting_metabolism | 3.33/tick = 4 862 (1.24 x SMR) | SMR 3 925; fed routine cod 1.55 x SMR | haddock SMR 2.2-3.8/tick; plaice 2.6-3.25; long rough dab none | measured cod/plaice; analogy haddock; judgement x1.2 | Schurmann & Steffensen 1997 doi:10.1111/j.1095-8649.1997.tb01645.x; Norin 2019 doi:10.7717/peerj.7784 |
| feeding_cost | 1.02 | a remainder, not measured | 0.82-1.24 over the FMR range | derived (FMR - SDA - c P E_t)/RM (267.3) | - |
| field metabolism (incl. SDA, synthesis, activity) | 8 891 (inside feeding_cost) | 8 891 = 2.27 x SMR | 7 922-9 979; haddock ration route 9 400-13 300; plaice 6 430 (authors: probably low) | measured isotope, derived conversion (one cod calibration) | Chung 2019 doi:10.1038/s42003-018-0266-5; Alewijnse doi:10.6084/m9.figshare.22110335; Jones 2023 doi:10.3389/fevo.2023.1161105 |
| SDA (share of ingested) | 0.10 | cod 0.129 (satiation, 7 C) | 0.05-0.21 | measured cod; analogy rest | Soofiani & Hawkins 1982 doi:10.1111/j.1095-8649.1982.tb02861.x; Jordan & Steffensen 2007 doi:10.1086/510565 |
| Q/B | 4.46 | none measured at 4.46; published 3.48; SMS gadoids 3.6; Greenstreet gadoids 5.0, flatfish 5.4 | 2.5-5.4; Jones haddock 5.8-8.1 (continuous evacuation) | 4.46 derived (a closure); others measured/derived | Greenstreet 1997 doi:10.1006/jmsc.1996.0183; ICES WGSAM 2024 doi:10.17895/ices.pub.25020968; Jones 1978 doi:10.1093/icesjms/38.1.18 |
| diet energy x assimilation | 3 348 gross x 0.756 = 2 532 per t food | infauna 2 600 MJ/t; AE fish 0.8, infauna 0.7 | infauna 1 900-3 300; AE 0.65-0.85 | derived; judgement infauna AE | Steimle & Terranova 1985 doi:10.2960/J.v6.a11; Ricciardi & Bourget 1998 doi:10.3354/meps163245 |
| P | 0.74 | 0.74 at the box J share 0.15 (SMS stage rates) | haddock 0.31-0.61 at 217-521 g; adult plaice ~0.34; stock Z 0.64; 1.1-1.6 SMS age basis | derived cod/haddock; analogy flatfish (30 % of biomass) | SMS 2023; Jones 1978; Rijnsdorp & Ibelings 1989 doi:10.1111/j.1095-8649.1989.tb02992.x |
| growth_cost c | 0.69 | cod 0.49 | 0.46-1.01 | derived lab residual; judgement on synthesis share | Jones & Hislop 1978 doi:10.1093/icesjms/38.2.244; Houlihan 1988 doi:10.1139/f88-117 |
| energy per new tonne E_t | 4 716 (3 600 + 0.62 x 1 800) | measured whole body, weighted 4 486 | 4 200 (small cod) - 4 750 (cod) | measured cod; analogy haddock | Lawson 1998 doi:10.3354/meps164013; Ryberg 2020 doi:10.1093/conphys/coaa093 |
| gametes | 181 | 181 | 97-322 | measured egg energy; judgement in-box shares | Hislop & Bell 1987 doi:10.1111/j.1095-8649.1987.tb05209.x |

## 2. Circularity

(a) RM, feeding_cost and c cancel in the total: 267.3 derived feeding_cost = (FMR - SDA - c P E_t)/RM, so at the
field ration need = FMR - SDA + P E_t + gametes = 8 891 - 1 534 + 3 490 + 181 = 11 028 (library 11 038, rounding of
1.02). "Growth larger than metabolism" is a bookkeeping split (2 408 of the 5 898 growth is FMR moved into c). With
feeding_cost re-derived any c in 0-1.01 gives 1.125; c alone without re-derivation 0.88-1.24. c sets only an activity
floor: feeding_cost >= 1 needs c <= 0.71 at central FMR (<= 0.44 low, <= 1.03 high). Assumption: the otolith fish
(mostly adults) paid their synthesis inside their FMR at their own slower growth; 267.3 subtracts it at P 0.74.

(b) The 13 % is the kept Q/B 4.46 against a re-closed value. 4.46 = the 223.10 closure (FMR 8 200 + P 0.64 x 4 500)
/ 2 472 per t food. Cumulative ratio to 4.46 replacing inputs with today's: as built 1.005; FMR 8 891 (267) 1.068;
P 0.74 (250) 1.108; E_t 4 716 (340) 1.123; gametes 181 (279) 1.139; today's diet 2 532 per t 1.112. Re-closed Q/B
4.96; with SDA netted on both sides as the engine does, 1.112 -> 1.13. Resume 267.4 had re-closed it at 4.94 and
267.3 kept 4.46 deliberately "as the pair M2s use it"; cost_vs_ration.py compares against that kept value.

(c) No double count left: synthesis once (c, out of feeding_cost); SDA once per side; reserve once (E_t); gametes in
neither SMS P nor the otolith FMR. One small inconsistency: E_t at fill 0.62 while the measured whole body implies
0.48 (0.14 of the gap).

(d) The independent conflict: bottom-up need (FMR + growth: 16 610 gross = Q/B 4.96, range 4.36-5.39) against
measured consumption, which covers 0.70 (published), 0.73 (SMS), 0.81 (Mackinson & Daskalov), 1.00 (Greenstreet
gadoids), 1.08 (Greenstreet flatfish); Jones haddock 0.88-1.23 continuous, 0.54-0.75 single-meal evacuation.
Method spread x1.5 > 13 %. Evacuation rations are known to be low for growing fish (Jones 1978; the SMS haddock
ration implies respiration 0.53 x SMR).

## 3. What each term can carry alone (share of the gap; arithmetic, not candidates)

comparison Q/B re-closed 4.94-4.96 or Greenstreet 5.0: 0.87-0.94; Q/B 3.48 / 3.6: -2.5 / -2.1; FMR 7 922: 0.79;
FMR 8 200: 0.56; FMR 8 480 (flatfish at own otolith values): 0.33; P 0.52 (haddock 217-362 g, effective weight
0.27 kg; judgement): 0.84; P flatfish at plaice 0.34 (group 0.62): 0.46; P 0.64 (stock Z): 0.38; P 1.1: -1.4;
infauna energy 3 300 / 1 900: 0.87 / -1.1; AE +0.05 every prey: 0.64; E_t 4 486 / 4 200: 0.14 / 0.31; gametes
+-0.1; SDA < 0.05; c (feeding_cost re-derived): 0.

## Verdict

1. The 1.13 is an accounting mismatch: Q/B 4.46 is a closure of FMR and growth, kept in 267.3 after its inputs
   moved; re-closed on today's inputs it is 4.96, the whole 13 %.
2. RM, feeding_cost and c are splits of FMR and do not move the total; c matters only via the activity floor.
3. Live terms: FMR (one cod calibration, +-12 %), P (analogy for 30 % of biomass, steep in J share), E_t and
   gametes (need side); diet energy and assimilation, infauna above all (income side).
4. No measured term is outside its range; FMR low, P at haddock field values, infauna energy at top each reach
   0.8-0.9 of the gap only at the edge of their evidence.
5. The independent conflict is consumption measurements (0.70-1.08 of the bottom-up need) vs FMR + growth, wider
   than 13 %; the library compares against neither.
6. Re-closing the comparison at 4.96 changes no parameter but is not free: the 346-350 ration target (4.46 x 3 348
   = 14 931 MJ/t/yr) and the benthivores' pair M2 bookings (which the prey's g pays) are calibrated on 4.46 and
   would rise ~11 %.
7. Moving a measured term needs its own evidence first: flatfish P (pure analogy), the cod-only otolith
   calibration (flagged low for plaice), infauna energy and assimilation (56 % of the diet by mass).
