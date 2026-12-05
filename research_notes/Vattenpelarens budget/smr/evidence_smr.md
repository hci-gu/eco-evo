# Measured metabolic rates for saithe (and hake, spurdog): a test of the water column's cost term

Research agent, 2026-12-04. Research only: nothing in lib/, fgconfig/, tests/, mareld2.yaml, AGENTS.md or
mareld_resume.txt was edited, no model was run, nothing was fitted to model output. Builds on
`../evidence.md` C1-C6 and `../../Mättnad hos rovfisk/lit_costs_sinks.md`, which are not repeated.
Arithmetic: `scripts/smr_convert.py` (python3 -I), output `smr_convert_stdout.txt`. Downloads: `data/README.md`.

Tags: [F] full text read, [A] abstract only, [S] secondary (snippet or other paper), [D] derived here,
[J] judgement. Grades: measured / derived / analogy / judgement / closure.

Conventions [D]: oxycalorific 13.6 J/mg O2; 1 ml O2 = 1.429 mg; 1 mg O2/kg/h = 0.0816 MJ/t/tick (6 h);
1 MJ/t/tick = 12.25 mg O2/kg/h. Temperature to 8.37 C (at_50m annual mean) at Q10 2.3 (the library's
metabolism_q10; cod SMR 2.2-2.6, Schurmann & Steffensen 1997, via `../../Fiskgrupper i rutan/predators/
evidence_A_physiology.md` Q2). Mass to 1.2 kg (box median ~50 cm) at mass-specific exponent -0.27 (Sundnes
1957's own pooled b 0.73). Model: RM 3.29 MJ/t/tick = 40.3 mg O2/kg/h (library comment: "Measured SMR at the
at_50m annual mean 8.37 C: saithe 3.5, spurdog 2.1, hake 3.5, anglerfish 1.2"); RM x feeding_cost 2.14 =
7.04 MJ/t/tick = 86.3 mg O2/kg/h.

---

## 1. Saithe SMR / RMR

**S1. Sundnes 1957 - the only saithe (coalfish) respirometry read in full. NEW.** [F]
Sundnes G (1957) Notes on the energy metabolism of the cod (Gadus callarias L.) and the coalfish (Gadus virens
L.) in relation to body size. FiskDir. Skr. Ser. HavUnders. 11(9). No DOI; https://hdl.handle.net/11250/114532.
- Method: fish "caught off the west coast of Norway", 2.8-1750 g; "All fish were starved 3 to 4 days before
  they were placed in the experimental aquarium. The experimental period lasted up to 10 days"; Winkler
  (Krogh modification), "measured in closed aquariums"; unrestrained, activity not recorded. Rates fall over
  1-4 days after transfer and level off; the level is the author's "energy metabolism under standard
  conditions" = a steady fasted ROUTINE rate (spontaneous activity included), an upper bound on SMR [J].
- Steady levels read from the figures (ml O2/kg/h, read to about +-1) [D]:
  - coalfish 1020 g (Fig. 3): 47.5 (points 46-48) = 67.9 mg O2/kg/h
  - coalfish 230 g (Fig. 4): 58.5 (56-63) = 83.6 mg O2/kg/h
  - cod 1750 g (Fig. 1): 36.5 = 52.2; cod 280 g (Fig. 2): 51 = 72.9 mg O2/kg/h
  - Pooled regression (Fig. 5, 30 fish, cod and coalfish lumped; corrigendum: ordinate is log ml O2/h + 1):
    y = 0.73 x + 0.52 -> 51.0 ml/kg/h at 1020 g (Fig. 3 fish 47.5: consistent) but 76.3 at 230 g (Fig. 4 fish
    58.5: the line over-reads small coalfish by 30 %), 48.8 ml/kg/h = 69.8 mg at 1.2 kg. The two coalfish alone
    imply a mass-specific slope of -0.14 (pooled -0.27). Coalfish ~1.1x cod at equal mass [D].
- **Temperature is not stated in the paper.** Kirkerud 1998 (NIVA 3917-98, hdl 11250/210074, Tab. 1) [F]
  lists "Pollachius virens, saithe ... 34 [psu] 10 [C] Sundnes -57" and cod likewise, but cites Sundnes 1957
  J. Cons. 22:191 (doi:10.1093/icesjms/22.2.191, "On the transport of live cod and coalfish"; closed, not
  read), a DIFFERENT paper from the same lab and year. 10 C is therefore [S] for this paper.
- At the box (1.2 kg, 8.37 C), coalfish 1020 g [D]:

  | assumed T of measurement | mg O2/kg/h | MJ/t/tick | x RM 3.29 |
  |---|---|---|---|
  | 7 C | 72.8 | 5.94 | 1.81 |
  | 8 C | 67.0 | 5.47 | 1.66 |
  | 10 C (Kirkerud, [S]) | 56.7 | 4.63 | 1.41 |
  | 12 C | 48.0 | 3.92 | 1.19 |

- Grade: measured (routine, fasted), temperature secondary; every 8.37 C value above is CONDITIONAL on the
  assumed temperature. Reading [J], two readings of RM:
  - RM as SMR (library comment): with routine/SMR 1.2-1.5 [J; the one measured ratio in the group is spurdog
    routine/resting 1.52, an elasmobranch], the 10 C row implies SMR ~3.1-3.9 MJ/t/tick: RM 3.29 consistent.
  - RM as a resting charge already 1.24 x SMR (the caller's brief): Sundnes reads 1.41 x RM at 10 C, i.e.
    ~40 % above it, and equals RM only if measured near 14 C (unlikely for Bergen aquarium water [J]).
  - The library comment and the brief disagree on what RM is; this should be settled before using S1.
  Bergen fish of 1957 (Winkler, closed vessels, no activity control) are a weak SMR source; read as a bound.

**S2. Steinhausen, Steffensen & Andersen 2005, Mar Biol 148:197, doi:10.1007/s00227-005-0055-9.** [S]
- Full text still not obtained (Springer, Academia.edu, ResearchGate 403; CiteSeerX dead; OpenAlex
  is_oa false, any_repository_has_fulltext false; Semantic Scholar abstract elided). Crossref reference list
  [F]: SMR context from Schurmann & Steffensen 1997, Bushnell et al. 1994, Tytler 1978, Saunders 1963.
- Search summaries of an Academia.edu copy: "roughly 58.6 mgO2 kg-1 h-1 for saithe and 59.2 ... for whiting"
  (extrapolated SMR, swim tunnel, intermittent-flow) [S]. The 59.2 for whiting matches the repo's earlier
  snippet; the 58.6 is new but unconfirmed. Temperature and mass remain unknown.
- The library's saithe 3.5 MJ/t/tick is numerically equal to 58.6 measured at 12.1 C (Q10 2.3) [D]; the
  derivation of 3.5 was not found (an earlier note put whiting's 59 at ~10 C). Unscaled for mass: at 10 C
  4.17 (1.27 x RM), at 14 C 2.99 (0.91 x RM).
- Mass: the tunnel fish were probably small [J]: COT 0.14 J/N/m at 1.4 BL/s is 153 mg O2/kg/h at 30 cm
  (2.6 x 58.6, matching "2.0-2.5 at Uopt") but 254 at 50 cm (4.3 x). If they were ~0.25 kg, scaling to 1.2 kg
  gives (8-14 C; mass-specific slope -0.27 / -0.14): 0.60-0.98 / 0.73-1.20 x RM [D/J]. With the mass unknown
  the Steinhausen row spans ~0.6-1.5 x RM.
- Uopt 1.4 BL/s, COT 0.14 J/N/m [S, attribution unconfirmed, prior notes].
- Grade: measured but unverified (T, mass unknown) -> judgement when converted.

**S3. Not found / not obtainable**: Tytler 1978 (book chapter; no copy); Saunders 1963 is cod only; no
Norwegian aquaculture respirometry of saithe was found (OpenAlex: saithe/coalfish/Pollachius virens x oxygen
consumption / metabolic rate / respiration / hypoxia / SDA / heart rate; Europe PMC full text). Bratland,
Krishnan & Sundnes 1976 (long-term starvation of saithe, hdl 11250/114388) [A] is body composition only.
FishBase oxygen table: no P. virens rows (`../tables/fb_members_stdout.txt`). **No saithe SMR at a stated
temperature and mass is available.** SDA for saithe: none found (the library's 0.12 is cod [J]).

## 2. Swimming energetics and activity

**A1. Broell & Taggart 2015, PLoS ONE 10:e0144875, doi:10.1371/journal.pone.0144875. NEW.** [F]
- 18 saithe, 0.26-0.56 m FL (0.41), 0.18-1.6 kg, Nova Scotia; accelerometers; "large mesocosm with a diameter
  of 15.24 m, a depth of 3.54 m ... natural seawater held at 9 C +- 2"; "Fish swam ad libitum for 48 hours";
  845 h of data.
- Dominant tail-beat frequency TBF = 0.43 l^-0.99 Hz (median 1 +- 0.3 Hz); estimated steady speed (Videler &
  Hess 1984 kinematics) "average speeds of 0.41 +- 0.05 ms-1 for the saithe", independent of length
  (u ~ l^0.12).
- = 1.0 BL/s at 41 cm, 0.82 BL/s at 50 cm: below Uopt 1.4 BL/s [D]. It is the speed of the longest steady
  segments, not a time average with rest; a tank, not the sea. Grade: measured TBF, derived speed.

**A2. Pedersen 1999 (JASA, doi:10.1121/1.425206) and Pedersen 2001 (J Fish Biol, doi:10.1111/j.1095-8649.2001.
tb00556.x): split-beam tracking of North Sea saithe.** [A]
- 1999 (Eigersundbank; 36-56 min of observation per 4 h; 278 tracks of >= 2 pings): "approximately 4 and 1
  body lengths per second for small saithe (20-30 cm) and saithe >70 cm"; faster at night.
- 2001: "average and the median swimming speeds were 1.05 m s-1 (+-0.09) and 0.93 m s-1", "no relationship
  between size and swimming speed"; 25-29 cm fish 1.08 m/s at night, 0.72 by day; "uncertainty of target
  location ... resulted in calculated average swimming speeds of 0.15 m s-1 even for a stationary target".
- [D] 0.93-1.05 m/s = 1.9-2.1 BL/s for a 50 cm fish, i.e. ABOVE Uopt and at the maximum sustained speed
  of He & Wardle 1988 (doi:10.1111/j.1095-8649.1988.tb05468.x [A]: Ums 3.5 BL/s at 25 cm, 2.2 BL/s at 50 cm,
  14.4 C, = 1.10 m/s). A daily mean at Ums is not credible [J]: tracking selects moving targets, plus the
  positional error (the 25-29 cm fish: 2.7 BL/s by day, 4.0 at night). The author himself relates it to "the
  foraging or streaming part of the population".
- This CONFLICTS with `../evidence.md` C4's reading ("wild saithe do NOT cruise at Uopt all day"): the only
  at-sea speeds measured for North Sea saithe are at or above Uopt while swimming. They do not give the share
  of time swimming. A&RV 2004 cite this paper (Crossref reference list [F]), so their "2.0-2.5 at Uopt" is
  probably built on it [J].
- Grade: measured (biased), abstract only.

**A3. Tags (prior notes, unchanged)**: Armannsson & Jonsson 2012, Skilbrei & Otterå 2016 (diel and seasonal
activity, no speed); Smith et al. 1993 J Fish Biol doi:10.1111/j.1095-8649.1993.tb01195.x [A]: acoustic
tracks of six 35-43 cm saithe, schooling by day, looser at night, no speed in the abstract. No accelerometer
or heart-rate record of wild saithe at sea exists [J, after these searches].

**A4. What the speeds say about the multiplier** [J, qualitative; no measured saithe MO2-U curve, and Uopt
1.4 BL/s comes from probably small tunnel fish, so it cannot be applied to a 50 cm fish with confidence]:
under a judged exponential form MO2 = SMR exp(U/Uopt), steady swimming at the mesocosm 0.41 m/s would cost
~1.8-2.0 x SMR while swimming, the at-sea median ~3.8 x. A time-averaged 2.14 needs ~continuous swimming near
1 BL/s, or part of the day near Uopt and the rest at rest. The data exclude neither.

## 3. Field metabolic rate

No new otolith (C_resp) data for North Sea or Norwegian saithe (OpenAlex; Europe PMC full text: otolith x
Pollachius virens x metabolic). The Alewijnse 2023 five fish (Celtic Sea, `../evidence.md` C3) stay the only
FMR: 82-98 mg O2/kg/h at the box (activity 1.6-2.0 after SDA). Chung et al. 2019 doi:10.1038/s42003-018-0266-5.

## 4. Secondary members

- **Spurdog** (Brett & Blackburn 1978, doi:10.1139/f78-131, 10 C, 1.85-2.06 kg) [A + FishBase rows]:
  resting 32.4, routine 49.2, active 88.4 mg O2/kg/h -> at 8.37 C 2.31 / 3.51 / 6.30 MJ/t/tick [D]. Measured.
  Routine/resting 1.52. Pacific S. suckleyi 20.9-21.9 at 9 C (1.6-1.8 kg) and 46-63 at 13 C (FishBase).
- **Hake**: no respirometry for M. merluccius at any size. Bodiguel et al. 2009 (doi:10.1016/j.seares.2009.02.006,
  [F], archimer OA) is a DEB model whose temperature term is taken from cod respiration (Peck et al. 2003,
  T_A 6923 K): analogy, no measured rate. Gap (group weight 0.048).

---

## Bottom line

1. RM 3.29 (CONDITIONAL on assumed temperatures and masses throughout). Sundnes 1957 (fasted routine, 1 kg
   coalfish) gives 4.6 MJ/t/tick at the box if measured at 10 C (1.41 x RM), 3.9-5.9 for 12-7 C. Read as SMR,
   RM is consistent with it (routine/SMR 1.2-1.5 -> SMR 3.1-3.9). Read as 1.24 x SMR (the brief), Sundnes sits
   ~40 % above RM. Steinhausen's 58.6 [S] spans ~0.6-1.5 x RM over the unknown temperature (8-14 C) and mass
   (0.25-1.2 kg). The measured evidence brackets RM from ~0.6 to ~1.8 x; it neither confirms nor refutes it.
2. Activity 2.14 is A&RV's multiplier on their own SMR function (from cod, by their reference list [J]), so
   only the product RM x activity is testable. No saithe MO2-speed curve was obtained. 2.14 sits above the
   mesocosm-speed reading (~1.8-2.0 while swimming, [J]) and the otolith 1.6-2.0, and below the at-sea speed
   reading (~3.8, biased to moving fish).
3. The independent quantity is the total: otolith FMR 82-98 mg O2/kg/h at the box (SDA included) against the
   model's 86 + SDA 16 = 103. New SMR evidence only re-partitions RM x activity between the two factors; it
   does not move the total. A 14 % cut of the cost (activity 1.82) is within the spread, as is no cut.

## Gaps
Steinhausen 2005 full text (T, mass, MO2-U regression: would turn A4 into a measured curve; two OA citing
works checked, Horodysky et al. 2011 J Fish Biol doi:10.1111/j.1095-8649.2011.03017.x and the VIMS dissertation
doi:10.25773/v5-wdtk-qy37, only cite it qualitatively); Sundnes 1957 J.
Cons. transport paper (confirms the 10 C); Tytler 1978; any saithe accelerometer/heart-rate record at sea;
Pedersen 2001 full text (track durations, depth, length mix); hake respirometry; saithe SDA.
