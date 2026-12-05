# Evidence - the water column's budget terms (cost, Q/B, P)

Research agent, 2026-12-04. Nothing in lib/, fgconfig/, tests/, the manifest, AGENTS.md or the resume was
edited; no model was run and nothing was fitted to model output. The model budget is the one in
`../Mötestakt ur magar/rule348/acceptance/cost_vs_ration.md` (need/income 1.14), reproduced in
`tables/budget_terms_stdout.txt` section 0.

Tags: [F] full text or data file read, [A] abstract only, [S] secondary (prior repo note or search snippet),
[D] derived here (script and table named), [J] judgement. Grades in the summary: measured / derived /
analogy / judgement / closure.

Group = saithe 0.797, spurdog 0.097, hake 0.048, anglerfish 0.027, ling 0.014, velvet belly 0.009, pollack
0.008. Units: 1 mg O2/kg/h = 119.1 MJ/t/yr = 0.0816 MJ/t/tick.

What the terms must move (section 0) [D]: alone, Q/B 2.83 -> 3.22, or the activity multiplier 2.14 -> 1.82,
or P 0.42 -> 0.14 /yr (not 0.07: with P = 0 the budget is 0.93 of income, so P alone needs 0.14).

---

## C. Cost (resting_metabolism x feeding_cost x temperature)

**C1. resting_metabolism 3.29 MJ/t/tick (40.3 mg O2/kg/h at 8.37 C) - judgement on a snippet.**
- Library comment: "Measured SMR at the at_50m annual mean 8.37 C: saithe 3.5, spurdog 2.1, hake 3.5,
  anglerfish 1.2 -> 3.29 (2.7-4.7)".
- The saithe 3.5 traces to Steinhausen, Steffensen & Andersen 2005, Mar Biol 148:197,
  doi:10.1007/s00227-005-0055-9: "extrapolated SMR were similar for saithe and whiting, whereas AMR was twice
  as high for saithe" [S: quoted in prior notes; the 2026-12-04 fetch of marineinfo.org/doc/publication/260233
  returned a paraphrase of the abstract with the same content, Uopt 1.4 BL/s and COT 0.14 J/N/m]. The whiting value
  59.2 mg O2/kg/h (4.83 MJ/t/tick) is [S] (`../Vintermetabolism sill och tumlare/q10_metabolism.md`), and its
  temperature and body mass are not in the abstract. Full text: no OA copy (Unpaywall, VLIZ "non-open
  access"). Prior notes record four failed routes too (`../Mättnad hos rovfisk/lit_costs_sinks.md`).
  **No saithe SMR with a known temperature and mass exists in the repo.**
- Spurdog 2.1 is measured: Brett & Blackburn 1978, doi:10.1139/f78-131, 32.4 resting / 49.2 routine / 88.4
  active mg O2/kg/h at 10 C, 1.9-2.1 kg [A; FishBase oxygen rows, `tables/fb_members_stdout.txt`].
- Analogues at 1.2 kg (the box saithe biomass median is 50 cm, about 1.2 kg) [D, `tables/budget_terms_stdout.txt` 5]:
  - FB4 North Sea cod (Hansson et al. 1996) resting term: 59 mg/kg/h at 8.37 C = 4.84 MJ/t/tick (1.47 x RM);
    the earlier note judged the FB4 cod term above measured cod SMR.
  - Measured juvenile cod SMR 49 mg/kg/h at 8.4 C = 4.0 (Schurmann & Steffensen 1997 [S, prior note]).
  - FB4 walleye pollock > 400 g (Buckley & Livingston 1996): 40 mg/kg/h = 3.27 (1.00 x RM); adult set
    (Mason et al. unpublished): 56 mg/kg/h = 4.57 (1.39 x RM). ANALOGY (a different genus).
- Reading [J]: the saithe SMR is unmeasured at a known T and mass, and the gadoid analogues span 3.3-4.8
  MJ/t/tick. The library sits at the bottom of that span. A multiplier only has a meaning together with its
  SMR, so C2-C3 are compared below on the product (RM x activity = 7.04 MJ/t/tick = 86 mg O2/kg/h), not on
  the multiplier.

**C2. feeding_cost 2.14 - a budget closure plus a swim-tunnel value. Not independent of Q/B and P.**
- Andersen & Riis-Vestergaard 2004, CJFAS 61, doi:10.1139/f04-153 [A]: "Swimming costs of North Sea saithe
  ... were estimated from a balanced energy budget equation using field estimates of food ration and growth
  together with two alternative food conversion functions. Food ration estimates were obtained by application
  of a gastric evacuation model to field data on amount and composition of stomach contents." "estimates of
  1.44-3.27 were obtained from ... kappa_wild"; "The activity multiplier ranged from 2.0 to 2.5 at optimum
  cruising speed."
  - The 1.44-3.27 range is ration - growth - SMR solved for activity: a CLOSURE on a field ration of the same
    stomach-plus-evacuation lineage as SMS (Q/B, item Q2) and a field growth (P). Using it to arbitrate
    between Q/B and P is circular.
  - The 2.0-2.5 "at optimum cruising speed" is the swim-tunnel cost of continuous cruising at Uopt
    (Steinhausen 2005: Uopt 1.4 BL/s, COT 0.14 J/N/m [A]). It is an upper reference for a fish that
    cruises all day, not a field activity.
  - Full text not obtained (Unpaywall: closed; DTU Orbit record has no file). Their SMR function, ration
    and growth are therefore unknown here.
- The library's 2.14 is the SMR-weighted group of saithe 2.25 (central of 2.0-2.5) with spurdog 1.52 [A],
  hake, ling 1.5 [J] and anglerfish 1.0 [J] (`../Bioenergetik för alla fiskgrupper/evidence.md` F.2).
  Saithe alone: 2.25; the minor members pull it down by 0.11.

**C3. Otolith field metabolic rate, five saithe - the one cost measurement not built from a ration.**
- Alewijnse et al. 2023 dataset (doi:10.6084/m9.figshare.22110335) [F data]: five saithe, Cefas 2010, outer
  otolith edge, 50.25 N 8.5 W (Celtic Sea shelf; earlier notes label them "Channel"), 1.9-3.9 kg, experienced
  temperature 9.3-12.0 C, C_resp 0.106-0.164.
- Conversion: Chung et al. 2019 cod calibration, doi:10.1038/s42003-018-0266-5 [F, prior note]:
  VO2 = -ln(1 - C/0.243)/0.0088 -> 65-128, mean 104 mg O2/kg/h [D].
- At the box (1.2 kg, Q10 2.3) [D, `tables/budget_terms_stdout.txt` 4]:

  | temperature | mass exponent | FMR mg/kg/h (5 fish) | activity multiplier after SDA | FMR / model FMR |
  |---|---|---|---|---|
  | at_50m 8.37 C | 0 | 82 (60-98) | 1.62 (1.09-2.01) | 0.80 |
  | at_50m 8.37 C | -0.10 | 89 (63-107) | 1.81 (1.16-2.25) | 0.87 |
  | at_50m 8.37 C | -0.20 | 98 (66-118) | 2.02 (1.24-2.51) | 0.95 |
  | A17 150-200 m 7.40 C | -0.10 | 83 (58-99) | 1.78 (1.13-2.22) | 0.86 |

  The model FMR is 102.7 mg/kg/h (activity 86.3 + SDA 16.4 at the field ration). The mass exponent for
  mass-specific rate is [J] (0 to -0.2; the otolith studies find small mass effects, Jones et al. 2023).
- Caveats: n = 5, another region, a cod calibration made against fed routine metabolism (RMR_fed 1.55 x
  SMR). The same calibration read plaice at about SMR (`../Fältmetabolism kolja och plattfisk` E3), so a
  low reading is possible [J]. The FMR contains SDA and the synthesis cost of growth, so the activity
  multiplier above is if anything an upper reading of the non-SDA, non-growth part.
- Grade: measured isotope, derived conversion (analogy calibration). Prior reading of the same five fish:
  "FMR / model non-SDA charge 0.93 (0.60-1.18)" (`../Mättnad hos rovfisk/lit_costs_sinks.md`).
- Hake rows in the dataset are small Mediterranean fish (103-174 g) and the Molva rows are blue ling, not
  ling: no use for the minor members.

**C4. Activity from tags - qualitative only.**
- Armannsson & Jonsson 2012, ICES JMS 69:1372, doi:10.1093/icesjms/fss121 [F, prior note]: 51 DSTs, Iceland,
  "nocturnal activities were much reduced in winter", "activity is lowest in July".
- Skilbrei & Otterå 2016, ICES JMS 73:1186, doi:10.1093/icesjms/fsv261 [A, prior note]: "reduced activity
  level at night".
- Uglem et al. 2009, MEPS 384:251, doi:10.3354/meps08001 [F, prior note]: "mean movement speed of 1.7 km h-1"
  between farms; 8-10 h/d close to cages.
- No accelerometer, tail-beat or heart-rate study of wild saithe exists [J, after the searches of
  `../Vilans avkastning/lit_activity_budgets.md` and `../Mättnad hos rovfisk/lit_costs_sinks.md`]. The
  tag studies say wild saithe do NOT cruise at Uopt all day, so the field activity sits below the 2.0-2.5
  tunnel value [J].

**C5. Temperature basis of the cost.**
- The model charges the cost on `at_50m` (annual 8.37 C, Oct 11.7 C) with RM defined at its annual mean.
- Adult saithe stand within ~35 m of 150-250 m beds (`../Sejens djupläge/summary.md`); at A17 the water at
  150-200 m is 6.8-8.3 C, annual 7.40 C (`../Sejens djupläge/tables/hydro_by_depth_stdout.txt`) [F data].
  At Q10 2.3 the cost there is x0.922 of the at_50m annual cost [D].
- Per tonne PRESENT (presence = the library's outside_season): at_50m x1.050 (the fish are in the box when
  the 50 m layer is warm); bed water x0.922 (no season at depth) [D].
- Grade: measured temperatures; the depth of the fish is measured for saithe only (GOV, DAY hauls; at night
  and in summer saithe use about 100 m of column and Icelandic / farm fish of this size stand at 25-50 m in
  summer, "Sejens djupläge" mechanism 4-5), and assumed for the other 20 % of the group [J]. The layer choice
  is the model's [J: the earlier note already flagged it as a structural check]. Read the x0.922 as an upper
  bound on the saving.

**C6. Spawning and migration costs** - outside the box: saithe spawning-migration locomotion at most ~3 % of
the annual ration (`../Mättnad hos rovfisk/lit_costs_sinks.md`) [S]. Not a lever here.

---

## Q. Consumption Q/B

**Q1. The library value 2.83 and today's members.** `field_diet.FIELD_QB` 2.83 cites params_split_223
(2.6-3.6), a 223 membership. The species values with today's shares (`../Fiskgrupper i rutan/predators/
inputs/species_values.csv`: saithe 3.0, spurdog 2.0, hake 3.5, anglerfish 1.8, ling 2.0, velvet belly 2.0,
pollack 3.0) give 2.87 [D]. The non-saithe members together: 2.37; they move the group 0.10 below saithe.

**Q2. SMS 2023 key run, saithe** (ICES 2024 WGSAM, doi:10.17895/ices.pub.25020968; ration = a W^b per quarter,
"estimated as part of the 2020 key run", no temperature term) [F data, D `tables/budget_terms_stdout.txt` 2]:
- stock 2013-22: annual C / mean B 2.88; quarterly C/B 0.40 / 1.16 / 0.61 / 0.72;
- the box's age mix (GOV lengths mapped to SMS ages by Lsea; 0.37 age 4, 0.19 age 5): 2.90; per-age 2.5 (age
  1) - 3.1 (age 10), so size barely matters;
- per tonne PRESENT (quarters weighted 0.20 / 1.00 / 1.79 / 1.01): 3.06-3.07; group with the members at
  their annual values: 2.92-2.93.
- WGSAM caveat [F, prior note]: for "mackerel, saithe and horse mackerel ... the estimates may be a result of
  an underestimation of zooplankton consumption".
- Lineage: ICES North Sea stomach programmes and a gastric evacuation model [J: the stomach years, 1981 and
  1991, are from recall, not checked in the WGSAM text]. Not independent of Q3 or Q4, and A&RV 2004 (C2)
  used "a gastric evacuation model ... [on] field data on amount and composition of stomach contents" of
  North Sea saithe [A]; that it is the same stomach data is [J].
- Convention: mackerel's field ration is already per tonne PRESENT (4.99, section 340; cost_vs_ration.py),
  while the water column's 2.83 is an annual stock value. The fix120 assessment already noted "WC target
  unweighted (mackerel presence-weighted)". Per tonne present is therefore the uniform convention, applied
  to all three terms here (Q2, C5, P3).

**Q3. Cormon et al. 2016, ICES JMS 73:1370, doi:10.1093/icesjms/fsw050** [F, prior note]: SMS-style quarterly
rations c_q w^d (c 0.453 / 1.313 / 0.699 / 0.823, d ~1.01-1.03); about 3.3 /yr if kg per quarter [D, units not
stated]. Same lineage as Q2.

**Q4. Ecopath, North Sea** (EcoBase XMLs, `tables/ecobase_saithe_stdout.txt`) [F data]: 1974 saithe 3.0
(Christensen), 1981 3.29 (Christensen), 1991 adult (>= 4 yr, > 40 cm) 3.6 and juveniles 8.29 in the XML
(4.94 in the report table) (Mackinson & Daskalov 2007, Cefas Tech Rep 142: "Consumption rates (Q/B) of
commercial species were estimated from mean daily rations by quarters ... from MSVPA" [F, prior note]).
Same lineage as Q2 (MSVPA rations).

**Q5. Ecopath, other North Atlantic systems** (own ration sources, mostly literature or empirical) [F data]:

| model | group | Q/B | P/B (= Z) |
|---|---|---|---|
| Iceland 1950 (Buchary) | saithe | 2.33 | 0.47 |
| Icelandic shelf 1997 (Samb) | saithe | 3.3 | 0.69 |
| Faroe Islands 1997 (Zeller) | saithe | 3.3 | 0.44 |
| West Scotland 2000 (Morissette) | saithe | 4.02 | 0.87 |
| Barents Sea 1990, 1995 (Blanchard) | adult saithe | 2.0 | 0.70 |
| Porsangerfjord (Pedersen) | large saithe | 3.0 | 0.53 |
| E Scotian Shelf 1980, 1995 (Bundy) | pollock (= saithe) | 3.0 | 0.35, 0.31 |
| Gulf of Maine 1977 (Heymans) | pollock | 4.0 | 0.42 |
| FishBase popqb, Georges Bank, 8 C | P. virens | 4.76 | - |

Median of the saithe/pollock adult rows 3.15, range 2.0-4.0 (4.76 FishBase). Many are borrowed values (e.g.
3.0 recurs) [J]. Minor members: hake adult 2.2-2.6 (NS 1991, Celtic / Biscay), 3.87 (W Channel); monkfish /
anglerfish 1.3-2.8; spurdog / dogfish 1.93-2.0 (4.77 W Channel); ling 1.8 [F data].

**Q6. Empirical formula** (Palomares & Pauly 1998, Mar Freshw Res 49:447): log10 Q/B = 7.964 - 0.204 log10
Winf - 1.965 T' + 0.083 A. Saithe Winf 11.3-16.5 kg (FishBase Linf 106-120 cm), T 7.4-8.4 C, caudal aspect
ratio A 1.3-2.2 [J, not looked up]: Q/B 1.6-2.2 [D]. A population-level (all ages) prediction; low.

**Q8. Prior ledger, "Ransonen i energi"** (`../Ransonen i energi/summary.md`, fix97 era library) [S]: "The
costs alone (eat cost 2.14 RM, 10.9 GJ/t/yr) use the whole field energy ration (11.0). Its need on the field
fill corresponds to Q/B 3.33, inside the source range 2.6-3.6"; the fix97 policies realised 3.25 t/t/yr
(x1.15). Reconciled [D]: today's closing Q/B is 3.22 (growth now paid at fill 0.71, not 1), the same
reading - only the top of the source range closes the budget on Q/B alone.

**Q9. Named sources not obtained.** Bergstad 1991 (Norwegian Deep gadoids, Sarsia), Du Buit 1991 (saithe diet
and ration), Jakobsen / Mehl / Olsen (Norwegian coast and Barents saithe rations) were listed as "NOT CHECKED /
not opened" by the earlier search (`../Sejens mötesfaktor/lit_evidence.md` section 9), and OpenAlex was out of
its shared budget on 2026-12-04 (HTTP 429), so they are still not read here. Gap. No Kattegat-Skagerrak
Ecopath model with a saithe group was among the EcoBase models listed (list.xml: no Kattegat or Skagerrak
entry). Saithe IS in the SMS key run (species 19, M2 0, its predators not modelled), so section 250's P and
the SMS Q/B are both SMS 2023 values.

**Q7. Temperature of the rations.** SMS rations carry the stomach years' temperatures; the evacuation exponent
0.081 /C means about -8 % per degree colder. North Sea saithe live at 100-200 m in the northern North Sea, at
a bed temperature close to the box's 7.4 C [J]: no correction is supported in either direction beyond ~+-10 %.

---

## P. Somatic production per tonne

**P1. The library 0.42** = SMS 2023 key run, 2013-22, stock-biomass-weighted quarterly log growth of ages 2+
(`../Öppen population/scripts/closure_249.py`), saithe for the whole group. Reproduced: 0.417 [D,
`tables/saithe_P_stdout.txt`]. Other periods: 2000-22 0.364, 1991-2022 0.372.
- Per age (Q3 -> Q3 one year later, 2013-22): age 2 0.79, 3 0.31, 4 0.30, 5 0.30, 6 0.28, 7 0.27, 8 0.19.
  Age 3 swings 0.08-0.31 between periods while the Lsea route gives 0.49: the weights at ages 0-2 are the
  same in every period (a fixed table) and the older ones annual catch weights, so the splice sits where
  ~0.4 of the box biomass is (40-55 cm) [D/J]. Catch weights at young ages are also selection-biased upward
  (fast growers recruit first), which biases the 3 -> 4 growth DOWN [J].
- Box size mix (GOV saithe biomass by length, Q3): with W from L-W 0.40-0.43, with age by Lsea 0.35-0.40;
  only fish >= 45 cm (0.83 of the biomass) 0.23-0.33.
- Grade: measured weights at age (assessment input), derived growth.

**P2. Von Bertalanffy, FishBase saithe rows** (11 rows after dropping 'doubtful' and duplicates; Linf 88-137 cm,
K 0.10-0.21): G(L) = 3K(Linf/L - 1) weighted by the box length biomass: median 0.51, p10-p90 0.40-0.56 [D,
`tables/members_P_stdout.txt`, `tables/saithe_P_stdout.txt` C]. None are North Sea fits after 2000; growth
curves from other areas [J].

**P3. Per tonne present.** Quarterly weight growth (SMS 2013-22) weighted by presence: ages 3-7 0.27-0.36
against 0.28-0.42 annual, about x0.95 [D]. Saithe grow most in Q1-Q2, before most of them arrive.

**P4. The other members' own growth** (VBGF at their box lengths): spurdog 0.12 (0.06-0.33), hake 0.28,
anglerfish 0.28, ling 0.35, velvet belly 0.05, pollack 0.24; together 0.195 [D]. With saithe at 0.40 the
group is 0.36; with saithe at the VBGF 0.51 it is 0.45. The library convention (members take saithe's value)
overstates group P by about 0.04-0.06.

**P5. Ecopath P/B is Z, not somatic growth**: adult saithe 0.44-0.95 (Q5 table) includes the inflow of
recruits into the adult stanza and fishing; not comparable with P [J].

---

## X. Outside the three terms (flagged, not assessed)

**X1. Energy kept per tonne eaten.** Income uses kept/gross 0.68 (pair assimilation_factor 0.8, which "nets
egestion (and excretion, Ecopath reading)" per lib/world/energy_balance.py, minus SDA 0.12 of intake). FB4 cod
(Hansson et al. 1996: egestion 0.17 of C, excretion 0.09 and SDA 0.17 of C - F) nets egestion + excretion to
0.755 and keeps 0.61; FB4 walleye pollock 0.71 and 0.61 [D from FB4 rows]. Against these sets the model's
income is ~10 % generous, which would WIDEN the gap. A&RV 2003 kappa_wild 0.43-0.50 ("net energy
fraction of ingested energy") points the same way if it is defined on the same base [A; definition not seen].
Not assessed here; a fourth lever the user should know exists.
