# Postprandial and digestive recovery: does lab Cmax already contain it? (2026-12-01)

Research subagent, research only. Nothing in the library, code, tests, AGENTS.md or the resume was changed,
and no model was run. Downloads are in `papers/digestion/` and are untrusted; text was extracted with
pdftotext only. Arithmetic was run inline with `python3 -I`; every step is shown here.

Grades:
- [F] full text read;
- [F*] full text read through a fetch summary, not by eye;
- [A] abstract read;
- [S] secondary: a search-result snippet, a citing paper, or an earlier project note;
- [D] derived here;
- [J] judgement.

Every number is marked lab or wild. Proxy species are named as proxies.

## Question

The model's fish could eat 1.4-4.8x their field ration, and in most groups the ceiling 1/h, set from lab
Cmax, gives 0.5-0.99 of that potential. Wild fish eat about 0.22-0.53 of Cmax.

The user's hypothesis is that fish need rest or recovery after real meals, which takes time from foraging.
If wild recovery is longer than what lab Cmax already contains, the field ceiling sits below lab Cmax.

This note asks three things:
- what postprandial physiology (SDA, appetite return, aerobic scope shared with swimming) does to intake;
- what lab Cmax protocols already contain;
- whether any of it gives a measurable field ceiling below lab Cmax, and for which groups.

Not redone here:
- gastric evacuation and the energy exponent ("Magtömning och energitak");
- encounter, capture and meal dynamics ("Intag under födosök" E5);
- field feeding levels ("Födonivå och mättnad i fält");
- fish sleep ("Mättnad året runt"/sleep.md section 5: no fish sleep state that takes foraging time).

## Three meanings of "recovery"

1. **Gut clearance.** The stomach must empty before appetite returns. Under steady-state satiation
   (Jeschke et al. 2002, prior notes) this is the Holling h = E/Cmax itself.
2. **SDA duration.** Metabolism stays raised for 1-10 days after a meal. This is a time cost on foraging
   only if feeding stops until SDA ends.
3. **Aerobic scope shared with activity.** SDA, swimming and SMR must fit under MMR together. This is the
   only route by which a free-swimming wild fish could have a lower sustained ceiling than a tank fish.

## Key numbers

| Quantity | Value | Species | Lab/wild | Grade | Source |
|---|---|---|---|---|---|
| SDA duration, 5 % BW herring meal | 80 h at 10 C; 130-160 h at 2, 15, 20 C; 250 h at 5 C | cod 174 g | lab | [F] | Tirsgaard, Svendsen & Steffensen 2015, Fish Physiol Biochem 41:41, doi:10.1007/s10695-014-0004-y |
| SDA peak, same meal | SMR 63.1 + 33.5 = 1.53x SMR at 10 C; t_peak 13 h, not temperature dependent | cod | lab | [F] Fig. 1 | Tirsgaard 2015 |
| SDA coefficient | 5.4-6.3 % at 2 and 10 C; 10.4-12.4 % at 5, 15, 20 C | cod | lab | [F] | Tirsgaard 2015 |
| SMR / SMR+SDA peak / MMR | 5 C: ~48 / ~85 / ~180; 10 C: ~62 / ~100 / ~240 mg O2/kg/h | cod | lab | [F] read off Fig. 2 (+-5) | Tirsgaard 2015 (MMR from Tirsgaard et al. 2014) |
| SDA peak as a share of aerobic scope, 5 % meal | 0.28 at 5 C, 0.21 at 10 C | cod | lab | [D] from Fig. 2: (peak - SMR)/(MMR - SMR) | |
| Same quantity in a second study | 5 % meal cut scope for activity by 55 % (normoxia) and 69 % (hypoxia); SDA 95 h normoxia, 212 h hypoxia; peak at 10 h vs 29 h | cod ~150 g, 10 C | lab | [S] search snippets of a 2010 conference abstract and a KU page | Jordan & Steffensen 2007, Physiol Biochem Zool 80:178, doi:10.1086/510565 (closed); conflicts with the 0.21 above, see point 1 |
| SDA, 2 % BW pollock meal (gavage) | peak 54.2 vs 37.5 pre-feeding = 1.45x at 32 h; duration 65 h; coefficient 14.9 %; cardiac output 150-170 % of baseline until 54-57 h; mesenteric flow ~2x until ~56 h | cod 650 g, 6.5 C | lab | [F*] (ratio [D]) | Behrens, Axelsson, Neuenfeldt & Seth 2012, PLoS ONE 7:e46227, doi:10.1371/journal.pone.0046227 |
| Repeated satiation feeding | MO2 rose cumulatively over 3-4 meals and reached or exceeded the MO2 at Ucrit | juvenile cod (size not obtained) | lab | [S] via Alsop & Wood 1997 and search snippets | Soofiani & Hawkins 1982, J Fish Biol 21:577, doi:10.1111/j.1095-8649.1982.tb02861.x; Soofiani & Priede 1985, J Fish Biol 26:127, doi:10.1111/j.1095-8649.1985.tb04249.x |
| SDA, single pellet meal ~2 % BW | peak 30-50 % above RMR; duration 55-85 h; 2.3-5.2 % of the meal energy | haddock and cod 40-50 g | lab | [F] prior note | Perez-Casanova 2009, MUN PhD thesis (chapter 2 = Aquaculture 294:228; DOI not verified) |
| Apparent SDA share of relative aerobic scope | > 98 % | cod 1-8 g | lab | [S] snippet | von Herbing & White 2002, J Fish Biol 61:945, doi:10.1111/j.1095-8649.2002.tb01854.x |
| Mean peak SDA rise across fishes | +136 % (2.36x SMR) | fishes (review) | lab | [S] abstract via search | Secor 2009, J Comp Physiol B 179:1, doi:10.1007/s00360-008-0283-7 |
| Peak SDA | ~2x resting MO2, rising with intake | plaice | lab | [S] | Jobling & Davies 1980, J Fish Biol 16:629, doi:10.1111/j.1095-8649.1980.tb03742.x |
| SDA coefficient (proxy) | 9.2 +- 0.7 %; duration 21-33 h; peak 1.5-2.3x routine at 1 BL/s, 20 C | Pacific bluefin tuna 10 kg (mackerel proxy) | lab | [S] | Clark et al. 2010, J Exp Biol 213:2379 (DOI not verified) |
| Post-feeding swimming (proxy) | tail-beat +0.2 Hz over 1.5-1.75 Hz pre-feeding; 5.5-6.8 % of peak-SDA O2; read as faster gut clearance | Pacific bluefin tuna (mackerel proxy) | lab | [S] | Gleiss et al. 2019, Comp Biochem Physiol A 231:131 (DOI not verified) |
| Satiation feeding vs swimming (proxy) | in-tank MO2 of satiation-fed fish ~70 % of MO2max, i.e. q ~0.6 of aerobic scope ([D], point 3); SDA additive at every speed; MO2max unchanged; Ucrit -15 % in satiation-fed fish; satiation ration ~3 % BW/d, 15 C | rainbow trout 4-8 g | lab | [F] | Alsop & Wood 1997, J Exp Biol 200:2337 (DOI not verified) |
| Fed vs fasted Ucrit (proxy) | no difference in normoxia, 20 C; SDA +47 % of SMR at 3 h; in hypoxia SDA deferred to keep Ucrit | European sea bass | lab | [S] | Jourdan-Pineau et al. 2010, Physiol Biochem Zool 83:68, doi:10.1086/648485 |
| Ucrit after a large meal (proxies) | falls profoundly in sedentary or ambush species, little or not at all in active foragers | 4 Yangtze species | lab | [S] | Fu et al. 2009, J Exp Biol 212:2296 (DOI not verified) |
| Swimming and gastric evacuation | only the highest speed slowed gastric emptying, and too little to matter for ration estimates; that speed could not be held > 2 d | juvenile cod | lab | [S] | Tyler 1977, J Fish Res Board Can 34:2411, doi:10.1139/f77-325 |
| Gut blood flow | falls during exercise and hypoxia; coeliac + mesenteric flow ~40 % of cardiac output at rest; raised 24 h after feeding | cod | lab | [S] abstract via search | Axelsson & Fritsche 1991, J Exp Biol 158:181, doi:10.1242/jeb.158.1.181 |
| Appetite return | follows the gastric emptying curve; with demand feeders, feeding resumes at ~40 % stomach fill, every ~21 h; lab ad lib 3.41 % BW/d | whiting | lab | [S] | Seyhan, Grove & King 1998, Fish Res 34:39 (DOI not verified) |
| Inter-meal interval | ~= gastric evacuation time (P = 1.09 GET - 2.6); appetite suppressed at 6.5 C | dab 35-225 g, demand feeders | lab | [A] via prior note | Gwyther & Grove 1981, J Fish Biol 18:245, doi:10.1111/j.1095-8649.1981.tb03767.x |
| Appetite return (proxy) | "Appetite after deprivation returned in close conjunction with gastric emptying" | rainbow trout | lab | [A] via prior note | Grove, Loizides & Nott 1978, J Fish Biol 12:507, doi:10.1111/j.1095-8649.1978.tb04195.x |
| Lab Cmax protocol (the gadoid anchor) | hand-fed to satiation, capelin 4 d + shrimp 2 d a week (or capelin 3x a week); leftovers subtracted; 103-261 d; tanks 2.9 m across, 0.8 m deep; 25 lux | wild-caught cod 447-2213 g | lab | [F] | Björnsson, Steinarsson & Oddgeirsson 2001, ICES J Mar Sci 58:29, doi:10.1006/jmsc.2000.0986 (local copy in `../Tillväxt mot ranson/data/bjornsson2001/`) |
| Lab activity at Cmax | satiated (or unfed) cod swim 0.2 BL/s; half-ration cod 0.6 BL/s | cod | lab | [S] prior note | Björnsson 1993, doi:10.1139/f93-277 (via prior note) |
| Continuous-access maximum vs wild | wild haddock eat 15-22 % of the lab maximum daily ration (continuous food) | haddock | lab max vs wild | [A] | Hall 1987, J Fish Biol 31:479, doi:10.1111/j.1095-8649.1987.tb05253.x |
| Wild mean vs Cmax | load:capacity E(C)/Cmax ~0.33-0.5 typical (639 estimates, 38 species); explained by variable prey (CV 70-150 % gives an optimum ~0.4), not by physiology | fishes | wild vs lab | [S] | Armstrong & Schindler 2011, Nature 476:84, doi:10.1038/nature10240 |
| Wild field FMR | FMR/SMR 1.9-3.5 in wild cod; activity 0.73-2.0x SMR; FMR always above SMR + SDA even at SDA = 0.4 of intake | cod, Newfoundland | wild | [F] prior note | Chung et al. 2019, Commun Biol 2:24, doi:10.1038/s42003-018-0266-5 |
| Group field metabolism | 2.27 (2.02-2.54) x SMR | benthivores (biomass-weighted otoliths) | wild | [D] prior note | "Fältmetabolism kolja och plattfisk" |
| MMR/SMR | haddock 3.4; cod 2.0 (68 g, 12 C, cod SMR 156.7) | haddock, cod | lab | [F] prior note | Norin et al. 2019, PeerJ 7:e7784 (PMC6777481; DOI not verified) |
| Wild maxima vs lab | whiting field maximum 3.1-6.2 % BW/d | whiting | wild | [F] prior note | Rindorf & Gislason 2005, JEMBE 324:1, doi:10.1016/j.jembe.2005.04.013 |
| Wild maxima vs lab | wild saithe eat 0.43-0.65 of what farm-associated wild saithe eat | saithe | wild | [S] prior note | Dempster et al. 2011 (DOI not verified) |
| Wild maxima vs lab | Norwegian Sea feeding-season ration 0.08 g/g/d ~290 kJ/kg/d (the library's field anchor) | mackerel | wild | [S] library comment | Bachiller et al. 2018 (DOI not verified) |
| Wild maxima vs lab | Wisconsin herring Cmax is 3-4x the twice-daily lab satiation rations it was built on; adult NSS field rations sit at the Wisconsin value | herring | lab vs wild | [S] prior note | De Silva & Balbontin 1974, J Fish Biol 6:645; Bachiller et al. 2018 (DOIs not verified) |
| Post-feeding thermotaxis (proxy) | lab: after a meal males prefer cooler water to rest and digest; wild: hunt warm at night, rest cool by day, ~4 % daily energy saving | lesser spotted dogfish (spurdog proxy) | lab + wild | [S] | Sims et al. 2006, J Anim Ecol 75:176 (DOI not verified) |
| Oxygen-budget mortality in a cod life-history model | M_resp = c (V/Vmax)^u x M_pred, c 11 /yr | NEA cod, model | model assumption | [F] | Holt & Jørgensen 2014, Conserv Physiol 2:cou050, doi:10.1093/conphys/cou050 |

## Point 1. SDA: size, duration, and whether it takes scope from activity

### Size and duration (cod, lab)

- **Single natural meals, juvenile to sub-adult cod.**
  - SDA peaks at 1.45-1.53x SMR, at 13-32 h ([F] Tirsgaard; [F*] Behrens).
  - It lasts 65 h for a 2 % meal at 6.5 C and 80-250 h for a 5 % meal, longest at 5 C.
  - It costs 5-15 % of the meal energy.
  - Jordan & Steffensen 2007 ([S], via Tirsgaard): going from a 2.5 % to a 5 % meal doubles the
    duration; the coefficient does not depend on ration.
- **Duration vs the stomach.** SDA includes post-absorptive protein synthesis (Tirsgaard discussion [F]),
  so it outlasts the gastric phase.
  - The only same-fish timing found is Behrens 2012 [F*]: coeliac (stomach) blood flow back to baseline
    at 25 h, mesenteric (intestinal) flow at ~56 h, SDA at 65 h.
  - No gastric evacuation time was measured in the same SDA fish.
- **Haddock** (Perez-Casanova 2009 [F], prior note): small pellet meals gave peaks 30-50 % above RMR,
  lasting 55-85 h.
- **The lab-meal benchmark** [D]. A 5 % BW herring meal at ~7 kJ/g is ~350 kJ/kg, i.e. 3.3 days of the
  library benthivore ceiling (104.7 kJ/kg/d).
- **Repeated meals overlap.** With repeated satiation feeding the SDAs add up: MO2 rises over 3-4 meals to
  a plateau (Soofiani & Hawkins 1982 [S]). The plateau is the time-averaged SDA of the ration, not a
  string of separate peaks.

### Does SDA take aerobic scope from activity?

- **Additive model (trout, proxy).** Alsop & Wood 1997 [F] found the SDA increment constant at every
  swimming speed. MO2max was unchanged, so Ucrit fell 15 % in satiation-fed fish.
- **Activity priority (sea bass).** Sea bass kept Ucrit when fed. In normoxia they paid both costs; in
  hypoxia they deferred SDA (Jourdan-Pineau et al. 2010 [S]).
- **By foraging mode.** Sedentary ambush species lose much Ucrit after a meal; active foragers lose
  little or none (Fu et al. 2009 [S]).
- **Cod.** No fed-vs-fasted Ucrit or MMR study was found (gap).
  - Swimming does not slow gastric evacuation except at speeds that cannot be held (Tyler 1977 [S]).
  - Exercise cuts gut blood flow (Axelsson & Fritsche 1991 [S]).
  - Cod therefore keep the gut's throughput at moderate activity, and pay for activity with blood flow
    only near maximum.
- **What a lower Ucrit means [J].** A 15 % lower Ucrit is a loss of top aerobic speed (escape, pursuit at
  the limit), not of cruising or search time.
  - Cruising haddock at Uopt (1.14 BL/s) cost 1.48x SMR (Norin 2019 [F], prior note).
  - Whiting search speed: 0.8 BL/s in the encounter chain, ~0.6 in situ (Onsrud et al. 2005 [S], via
    "Intag under födosök" E3).
  - At F 3.4-3.8, foraging therefore runs at about 0.2-0.3 of scope [D/J]. A Ucrit loss truncates only
    the top of the speed range.
- **How much scope the SDA peak takes after a large single meal (cod) - the sources conflict.**
  - Read from Tirsgaard Fig. 2 [D] (174 g, herring 5 % BW): (peak - SMR)/(MMR - SMR) = 0.28 at 5 C and
    0.21 at 10 C.
  - Jordan & Steffensen [S] (~150 g, the same meal, 10 C): 55 %.
  - The fish are the same size and the same lab, so the conflict is in MMR or peak definition, not in
    size. Unresolved without the full text.
  - von Herbing & White 2002 [S]: apparent SDA > 98 % of relative scope in 1-8 g cod.
  - Soofiani [S] (size not obtained): satiated MO2 near or above MO2 at Ucrit.
  - These apply to small juveniles, i.e. to the J compartment of the staged groups, not to the adult
    ceiling [J].
- **Postprandial quiescence.** No evidence of it in active fishes; the evidence points the other way.
  - Satiation-fed trout in tanks are more active ("excitability"; Alsop & Wood [F]).
  - Digesting rose bitterling move more ([S]).
  - Bluefin tuna raise their tail-beat after feeding ([S]; mackerel proxy, an obligate ram ventilator).
  - Postprandial sleep has been shown only in cavefish larvae, not adults ([S]).
  - The one rest-after-feeding behaviour found is the dogfish's choice of cool water to digest (spurdog
    proxy). It sits inside the diel cycle and saves ~4 % energy; it is not lost foraging time ([S]).

## Point 2. Time to resume feeding; meal intervals

- **In the lab, appetite tracks the stomach, not SDA.**
  - Whiting resume feeding at ~40 % stomach fill, about every 21 h (Seyhan et al. 1998 [S]).
  - In dab, the inter-meal interval equals the gastric evacuation time (Gwyther & Grove 1981 [A]).
  - Trout appetite returns with gastric emptying (Grove et al. 1978 [A]).
  - Appetite returns every ~21 h in whiting, against cod SDA of 65-250 h. Fish therefore feed again
    while the previous meal's SDA is still running; the cumulative MO2 over repeated meals (Soofiani &
    Hawkins [S]) shows the same.
  - No refractory period beyond gut clearance was found for any gadoid, flatfish or salmonid.
- **What a refeeding threshold costs in throughput** [D]. Under square-root evacuation (cod, whiting;
  dS/dt = -k S^0.5), a fish that refills at once to full whenever the stomach falls to fraction f
  achieves, over the cycle:

      mean throughput / full-stomach throughput = (1 - f) / (2 (1 - sqrt f))

  This gives 0.82 at f = 0.4 (whiting), 0.72 at f = 0.2 and 0.50 at f = 0 (refill only when empty).

  This is not an extra field factor. The library's gadoid ceilings are a gastric-evacuation steady state
  whose stomach fill was calibrated to reproduce lab ad-lib intake (FB4 cod, then x1.30 to Björnsson
  2001; `../Rovfiskens uppdelning/params_split_223.md` 2.3). Whatever appetite threshold lab cod used is
  already in the calibration.
- **In the wild.**
  - Feeding is concentrated at dawn and dusk (Rindorf & Gislason 2005, prior note).
  - Whiting with partly digested food are less likely to hold fresh prey (Rindorf 2002 [S]). This is the
    same gut-fill rule.
  - Wild maxima reach or exceed lab ad lib:
    - whiting 3.1-6.2 % BW/d in the field, against 3.41 % in the lab (Seyhan);
    - library whiting ceiling [D]: 31.34 MJ/t/tick x 4 = 125 kJ/kg/d, which is 2.8-3.1 % BW/d at
      4.0-4.5 kJ/g.

## Point 3. How lab Cmax is measured, and whether wild sustained intake is lower

### Protocols

- **Cod (the anchor of every gadoid ceiling).** Björnsson et al. 2001 [F]: groups F and G got capelin 4
  days and shrimp 2 days a week; group H got capelin 3 times a week. All were "handfed to satiation"; the
  number of meals per feeding day is not stated in the extract. Leftovers were removed and subtracted.
  The runs lasted 103-261 days, in tanks 2.9 m across at 25 lux. The library ration is G x FC over the run.
  - The ration is therefore a long-run 24-h mean over weeks to months.
  - It already contains every digestion pause, appetite return, SDA overlap and one to four unfed days a
    week.
  - It was measured at near-zero activity: satiated cod in tanks swim 0.2 BL/s.
- **Herring.** De Silva & Balbontin 1974: twice-daily satiation over 19 weeks; also a long-run mean.
- **Haddock and dab.** Hall 1987: continuous food availability (demand feeding), so no pause imposed by
  the protocol at all.
- **Whiting, saithe, hake.** The library ceiling is a gastric-evacuation steady state calibrated on the
  cod ad-lib point (above). No whiting or saithe ad-lib series exists.
- **Mackerel.** The ceiling is FIELD-anchored (Norwegian Sea feeding-season ration). It is already a wild
  sustained rate, so "lab vs wild" does not apply to it.
- **The protocol, if anything, under-feeds** [J]. Fixed meal times and fasting days should, if anything,
  push lab Cmax below the maximum under continuous access. dos Santos & Jobling 1995 ([F], prior note)
  found a single-meal evacuation model predicted only 0.41-0.50 of the intake cod achieved under
  repeated daily satiation.

### Is wild maximum sustained intake lower than lab Cmax for physiological reasons?

Evidence that wild fish eat LESS than lab Cmax: all of it is about food acquisition, not physiology.
- Wild haddock eat 15-22 % of the lab maximum (Hall 1987 [A]).
- Wild predators eat 0.33-0.5 of Cmax on average, which Armstrong & Schindler 2011 [S] explain as
  feast and famine; their optimum ~0.4 comes from prey variability alone.

Evidence that wild fish CAN eat at or above lab Cmax when food is there:
- whiting field maxima (above);
- herring field rations at the Wisconsin Cmax, 3-4x the lab rations;
- mackerel field rations high enough to set the ceiling;
- saithe near fish farms eating 1.5-2.3x normal wild saithe ([D] from 0.43-0.65);
- cod filling up within hours on capelin shoals (prior note).

Oxygen-budget arithmetic [D], benthivores (cod / haddock), the group with the best data. Everything is
in units of SMR:
- **Inputs.**
  - Library ceiling 104.7 kJ/kg/d at 7.4 C. With SDA 0.10 of intake (library `sda_fraction`) that is
    10.5 kJ/kg/d. SMR is 10.75 kJ/kg/d (group weighted, 3 925 MJ/t/yr) to 17.9 kJ/kg/d (Tirsgaard
    174 g at 7.4 C, 54.7 mg/kg/h x 24 x 13.6 J/mg). Time-averaged SDA at Cmax is therefore S_C = 0.6-1.0
    (coefficient range 0.06-0.15: 0.35-1.46).
  - Field ration as a share x_f of the ceiling:
    - booked Q/B 4.46 /yr x diet energy 3 500-4 500 kJ/kg = 42.8-55.0 kJ/kg/d, i.e. x_f 0.41-0.53;
    - "Födonivå och mättnad i fält" gives ~0.36 [J].
    - Range used: x_f 0.36-0.52.
  - Field activity A = FMR - SMR - field SDA = 2.27 - 1 - x_f x 0.97 = 0.77-0.92 (group FMR 2.27 SMR,
    otolith-based, prior note).
  - MMR/SMR F: 3.8 (Tirsgaard Fig. 2, interpolated to 7.4 C: SMR 54.7, MMR 208.8) or 3.4 (haddock,
    Norin). Norin's cod value of 2.0 is ruled out by the field: the group's mean FMR of 2.27 SMR could not
    exceed an MMR of 2.0 SMR.
- **At Cmax with unchanged field activity:** 1 + 0.97 + (0.77-0.92) = 2.74-2.89 SMR. That is 0.62-0.68
  (F 3.8) to 0.72-0.79 (F 3.4) of aerobic scope on a 24-h average. The intake at which the full scope
  binds is x_max = (F - 1 - A)/S_C = 1.5-2.1x the ceiling.
- **When does the full scope bind at Cmax?** Only above an activity of A* = F - 1 - S_C:
  - 1.43 SMR (F 3.4) to 1.83 (F 3.8);
  - the group's central field activity (0.77-0.92) sits well below it;
  - the upper part of Chung's wild-cod activity range (0.73-2.0 SMR, [F] prior note) sits above it.
  - So in the most active wild fish, a full aerobic scope could cap intake below Cmax. In the group mean
    it does not.
- **Limits if fish never exceed a share q of scope on average** (no measured q exists; [J]).
  x_max = (q (F - 1) - A)/S_C:
  - q 0.7: x_max 0.78-0.94 (F 3.4) and 1.07-1.23 (F 3.8);
  - q 0.6: x_max 0.54-0.70 (F 3.4) and 0.78-0.94 (F 3.8);
  - q 0.5: x_max 0.29-0.45 (F 3.4) and 0.49-0.65 (F 3.8). At F 3.4 this would cut the field ration itself,
    so q 0.5 with F 3.4 is inconsistent with the observed FMR.
- **Observed q.** Alsop & Wood [F] (trout, proxy), from their own figures [D]:
  - fasted in-tank MO2 = 3/0.68 = 4.41 µmol/g/h;
  - satiation-fed = 7.41;
  - MO2max = 7.41/0.70 = 10.6;
  - fasted MO2 at zero velocity = 1.4/0.59 = 2.37, taken as SMR.
  - So q = (7.41 - 2.37)/(10.6 - 2.37) = 0.61, with spontaneous ("excitability") activity included.
  - Tank fish at satiation therefore sustain about 0.6 of scope. A field ceiling below Cmax needs wild fish
    to stop at about 0.6-0.7 of scope while also swimming. That is neither shown nor refuted for any model
    species.
  - Holt & Jørgensen's cod model penalises scope use with mortality ((V/Vmax)^u) rather than capping
    intake. That is a modelling assumption, not a measurement [F].
- **Hypoxia and warm water.** The constraint becomes real when MMR falls:
  - in hypoxia, SDA peaks fall 44 %, SDA stretches to 212 h and uses 69 % of scope (Jordan & Steffensen
    [S]);
  - Bornholm cod may be unable to re-enter hypoxic water while digesting (Behrens 2012 [F*]).
  - Skagerrak bottom water is normally well oxygenated [J, not checked here]. This route matters only
    for scenarios with hypoxia or warming.

## Point 4. Effective field ceiling as a share of lab Cmax

| Group | Ceiling basis | Recovery contained in it? | Physiological field ceiling / lab Cmax |
|---|---|---|---|
| Benthivores (cod, haddock, flatfish) | cod lab ad lib (Björnsson 2001), with gastric-evacuation prey terms | Yes: a multi-week 24-h mean with daily and weekly pauses | 1.0 at the group's mean activity [D]. 0.55-0.95 only if fish keep 30-40 % of scope free (unmeasured q 0.6-0.7), or for the most active fish (A > 1.4-1.8 SMR). Lower in hypoxia or warming |
| Whiting | gastric-evacuation steady state calibrated to cod ad lib x1.30 | Yes (calibration) | 1.0: wild maxima (3.1-6.2 % BW/d) at or above the ceiling (2.8-3.1 % BW/d). The scope condition as for benthivores is untested (no whiting MMR) |
| Water column (saithe, spurdog, hake) | as whiting | Yes | 1.0: saithe at farms eat 1.5-2.3x normal wild saithe; the spurdog proxy shows only diel thermotaxis. Scope condition untested |
| Planktivores (herring, pout, sprat) | Wisconsin herring Cmax, 3-4x lab ad lib | Exceeds lab | field rations at the ceiling: no case for < 1 |
| Mackerel | field ration | It is a wild rate | 1.0 by construction; tuna proxy speeds up after feeding |

## Does lab Cmax already contain the recovery?

**Yes, for gut clearance and SDA timing.** Lab Cmax for cod is a weeks-to-months 24-h mean of
satiation feeding. The ceilings derived from it are calibrated to that mean.
- Appetite returns with gastric emptying (whiting, dab, trout), not with the end of SDA.
- SDA from successive meals overlaps into a plateau.
- A "rest after feeding" that is the gut being full is exactly h = E/Cmax (steady-state satiation).
- Adding a separate recovery time on top would count digestion twice.

**Not contained: the oxygen cost of field activity**, because lab cod at Cmax barely swim (0.2 BL/s).
That is the one physiological difference between tank and field. On the cod numbers, the full ration
at the group's field activity needs 0.62-0.79 of aerobic scope in normoxia at 7 C, against about 0.6
sustained by satiated tank fish (trout proxy).

## Judgement [J]

Not shown that postprandial recovery makes the wild sustained ceiling clearly lower than lab Cmax, for
any model group in normoxic water.
- The recovery parts (gut clearance, SDA timing) are already inside lab Cmax and the ceilings calibrated
  to it.
- What remains is aerobic scope shared with field swimming. At most it gives 0.55-0.95 of Cmax, for the
  benthivores and the gadoid predators only, and only if wild fish keep 30-40 % of their scope free (an
  unmeasured rule) or are among the most active.
- Even that range only touches the 0.22-0.53 field feeding level at its low corner.
- Planktivores and mackerel: no case for a reduction; their ceilings already sit at field rations.

The field gap is acquisition (patchy prey, encounter and vulnerability windows, Armstrong & Schindler's
feast and famine; see "Intag under födosök"), not digestion.

The hypothesis is measurable. The measurement that would settle it is the share of aerobic scope that
wild gadoids sustain while feeding, from tags (heart rate or acceleration with heat increment). Two
conditions make the scope route real:
- hypoxia or high temperature;
- small juveniles (the staged groups' J), where SDA at Cmax nearly fills the scope.

## Gaps (searched, not found)

- **Missing measurements:**
  - SDA in adult herring, sprat, Norway pout, mackerel (any Scomber), saithe, whiting or plaice/dab beyond
    Jobling & Davies 1980 (plaice peak ~2x resting, [S]);
  - SDA in adult haddock: only 40-50 g pellet-fed juveniles exist (Perez-Casanova);
  - fed-vs-fasted Ucrit or MMR in any gadoid;
  - postprandial activity from tags in any model species;
  - a measured "protected" share of aerobic scope in any fish;
  - quantified wild meal intervals or meal frequency for any model species (only the dawn-dusk timing
    and whiting's fresh-food probability).
- **Full texts not obtained:**
  - Jordan & Steffensen 2007 (closed; the 55 % vs ~21 % conflict is unresolved);
  - Soofiani & Hawkins 1982 and Soofiani & Priede 1985 (closed);
  - Secor 2009 (closed);
  - Chabot, Koenker & Farrell 2016, J Fish Biol 88:152, doi:10.1111/jfb.12836 (Unpaywall lists it as
    OA; the download was refused here);
  - Rindorf 2002 (blocked);
  - Hall 1987 and Seyhan 1998 (abstracts only);
  - Bangor repository copies (bot wall).
- **Not checked:** Skagerrak bottom-water oxygen saturation.

## Files

- `papers/digestion/tirsgaard_2015_fpb_cod_sda_temperature.pdf` (Fig. 2 rendered and read by eye)
- `papers/digestion/alsop_wood_1997_jeb200_2337.pdf`
- `papers/digestion/holt_jorgensen_2014_climate_warming.pdf`
- `papers/digestion/*.json`: Unpaywall records.
  - No OA copy: Soofiani & Priede 1985, Soofiani & Hawkins 1982, Jordan & Steffensen 2007, Secor 2009,
    Jobling 1981, Jobling & Davies 1980, Armstrong & Schindler 2011, Björnsson & Steinarsson 2002,
    Jourdan-Pineau 2010.
  - Listed as OA but not downloaded: Chabot et al. 2016 (publisher) and Bajer et al. 2004 (repository,
    no PDF link).
