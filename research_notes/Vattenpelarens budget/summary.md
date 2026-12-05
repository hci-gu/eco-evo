# The water column's budget: field evidence for cost, Q/B and P (2026-12-04, user: "Ta fram faltunderlaget for kostnad, Q/B och P")

Research subagent; saved by the main agent from its report (the harness refused the subagent's write). Nothing in
lib/, fgconfig/, tests/, the manifest, AGENTS.md or the resume was changed, no model was run, nothing was fitted to
model output. Every number is traced in evidence.md (C1-C6, Q1-Q9, P1-P5, X1); scripts in scripts/ (python3 -I from
research_notes/; the two parquet readers need pyarrow); output in tables/; downloads in data/README.md.

Question: at the field ration the model's need exceeds income by 1.14 for predatory_fish
(../Mötestakt ur magar/rule348/acceptance/cost_vs_ration.md). One term alone closes it at Q/B 3.22 (library 2.83),
activity multiplier 1.82 (2.14) or P 0.14 /yr (0.42; at P = 0 the need is still 0.93 of income).

## Table (per tonne of the group per year)

| term | library | field central | field envelope | saithe alone | grade | key source |
|---|---|---|---|---|---|---|
| resting_metabolism (MJ/t/tick at 8.37 C) | 3.29 | none measured for saithe; gadoid analogues 3.3-4.8 | 2.7-4.8 | 3.5 | judgement (a snippet without temperature or mass) | Steinhausen 2005 doi:10.1007/s00227-005-0055-9 [S]; FB4 cod, walleye pollock (analogy) |
| activity multiplier (non-SDA) | 2.14 | ~1.8 (otolith FMR, 5 fish) | 1.1-2.5 (2.0-2.5 = tunnel at Uopt, a ceiling) | 2.25 | closure (Andersen & Riis-Vestergaard 2004 solved a balanced budget from field ration and growth) + tunnel value; otolith measured, cod-calibrated | doi:10.1139/f04-153 [A]; Alewijnse data doi:10.6084/m9.figshare.22110335; Chung 2019 |
| Q/B (/yr) | 2.83 (2.87 with today's members) | 2.9 annual; 3.06 saithe / 2.92 group per tonne present | 1.6-4.0 (NS lineage 2.9-3.6; other Ecopath 2.0-4.0; empirical formula 1.6-2.2) | 2.88 annual, 3.06 present | measured (stomachs + evacuation) but one lineage | WGSAM 2024 SMS doi:10.17895/ices.pub.25020968; Mackinson & Daskalov 2007; EcoBase |
| P somatic (/yr) | 0.42 (saithe for all members) | 0.40 saithe at box sizes; 0.36 group (members' own growth) | 0.23-0.56 | 0.40 (0.35-0.43) | measured catch weights at age, derived; VB curves other areas | SMS 2023; FishBase popgrowth |

The field cost (RM x activity x temperature) from the otolith data is 0.80-0.95 of the model's total field
metabolism, and x0.922 at the bed water. Minor members move: activity -0.11, Q/B -0.10, P -0.04 to -0.06.

## Verdict

1. P cannot carry the 14 %: it would need 0.14; every field route gives 0.23-0.56 (Ecopath P/B 0.44-0.95 is Z, not
   comparable). Members' own growth and per-tonne-present weighting take it to ~0.36 (~2 of the 14 points).
2. Q/B alone only at the top of the North Sea range (3.22 vs 2.9-3.6; above SMS 2.88). SMS, MSVPA/Ecopath NS,
   Cormon 2016 and A&RV 2004 share one stomach/evacuation lineage = one estimate. Mackerel is booked per tonne
   present, the water column not: uniform gives 3.06 saithe / 2.92 group, but the at_50m cost rises 5 % on that
   basis too, so alone neutral (1.139). "Ransonen i energi" read the same on the fix97 library (3.33 needed).
3. Cost is the weakest-evidenced and most circular term: feeding_cost 2.14 = A&RV's activity solved from a balanced
   budget on a ration of the Q/B lineage, plus tunnel cruising at Uopt that tags say wild saithe do not sustain;
   RM 3.29 has no measured saithe SMR. The one independent measurement (5 otolith FMRs, Celtic Sea, cod calibration)
   gives 0.80-0.95 of the model's FMR, activity 1.6-2.0. Box saithe stand over 150-250 m beds in 7.4 C water, not
   at_50m (8.37 C mean, October 11.7 C): up to -8 % of cost (day hauls, saithe only; assumed for the other 20 %).
4. Plausible combination, not fitted: per tonne present on all three terms + bed temperature + members' own P gives
   need/income ~1.00-1.02 (tables/closure_grid_stdout.txt); the otolith multiplier alone 0.996 at at_50m, 0.85 with
   the bed temperature. Ranges the evidence admits; cost side graded low (n 5, analogy calibration, no SMR).
5. Outside the three terms (X1): income keeps 0.68 of eaten energy (AE 0.8 - SDA 0.12); FB4 cod / pollock keep
   0.61, which would widen the gap ~10 %. Not assessed.

## Gaps that would move the answer
Saithe SMR at known T and mass (Steinhausen 2005 full text, Tytler 1978); A&RV 2004 full text (turns the closure
into a check); otolith C_resp for North Sea / Skagerrak saithe; post-2000 survey length at age (DATRAS) for ages 2-4;
Bergstad 1991, Du Buit 1991, Jakobsen / Mehl not read (OpenAlex quota, HTTP 429).

## Files
evidence.md; scripts/budget_terms.py, saithe_P.py, members_P.py, ecobase_saithe.py, fb_members.py, closure_grid.py;
tables/*_stdout.txt; data/ecobase_models/ (24 Ecopath XMLs), data/fishbase_popgrowth/, data/README.md.
