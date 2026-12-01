# Feast and famine: synthesis (B2; 2026-12-01, resume 336)

Question (user: "Ja, starta fest och svält"): wild fish average ~0.4 of lab Cmax while single meals reach it
(335). Is the gap food arriving in pulses at gaps longer than the stomach bridges, or steady low-rate feeding?
Research only; nothing in the library, code, tests or AGENTS.md changed. Parts: `stomach_meals.md` (ICES single-fish
stomach distributions fitted with a stochastic meal + square-root evacuation model; agent), `literature.md` (meal
intervals, stochastic-encounter theory, pulse scales; agent).

## Findings
1. Steady feeding (one fill per fish, even varying among fish) is rejected wherever testable (dAIC +36 to +288;
   Baltic cod +2 700 to +15 000) [D]. Satiation-sized feasts are rejected too: fitted meals are 0.04-1.1 % BW
   (bootstrap max 2.8 %) against 5-8 % satiation meals; a typical meal empties in 10-35 h [D].
2. Empty share: cod 8-27 %, whiting 31-39 %, haddock 35 %, plaice 59-78 % (low confidence), mackerel 1 %.
   Time with an empty stomach explains ~1/3 of the log gap to Cmax (cod 0.25-0.39, whiting ~0.32, haddock 0.31,
   plaice ~0.35; mackerel 0); plaice Q1 and Baltic Q2 look like seasonal fasting. The fed fish eat 0.63-0.84 of
   Cmax (cod) or ~0.4 (whiting, haddock) [D].
3. Theory: Poisson meals cost nothing beyond Holling II (it is the mean of Poisson search plus handling); with the
   gadoid stomach (gorge 4-6 Cmax-days) intake equals availability within 0-6 % for meals <= 2 Cmax-days.
   Feast-and-famine reaches 0.4 only with 7-14 day feast gaps, which predicts 50-75 % empty stomachs - not seen
   (cod 16.5 %, whiting 46 %) [D on F]. Regional famine needs a between-haul variance share 0.34-0.67; field 0.12-0.17.
   Whiting with weekly feasts is closed by the full text (below): field whiting gorge on patches. Planktivores / mackerel: food in 85-100 % of stomachs
   in season (seasonal famine only). No feeding telemetry for any model species; no study partitions the gap.

## Result [J]
The field gap is not feast and famine in the stomach-overflow sense. Wild gadoids and flatfish eat many SMALL meals
(0.04-1.1 % BW) and spend part of their time empty: encounter-limited feeding with a soft fullness brake (Rindorf
2002 [A]). In Holling terms the field X is ~0.25-0.6 (large cod ~1.5; this is the feeding level restated with Cmax as
the ceiling, not an independent measure - the independent part is the small-meal shape), against the model's
30-128 on the bed pairs:
the fish meets far less food per unit time than lab a x field B predicts. That is the acquisition step itself,
seen directly in the shape of the stomach distributions - consistent with 289-296 (measured-a factors) and with
B1's premise. It does not name the physical mechanism; every separable candidate is out (325-336).

## B2 ledger (325-336)
Out: patchiness at 1 km, time budgets, sleep / rest / recovery, digestion, feeding windows, field functional
response over density (no adult bound), handling of cropped parts, risk, wild Cmax, feast and famine.
Measured: the field acquisition rate per group from stomach distributions (meal size x meal rate, empty share),
independent of the model. Papers needing a user fetch: Beyer 1998, Magnusson & Aspelund 1997, Temming & Mergardt
2002, Rindorf 2002, Fall et al. 2021, Bestley 2008, Horne & Schneider 1994, Morrisey 1992.

## Full-text update (4 papers fetched by the user; literature.md section 8) [F]
- Temming & Mergardt 2002 (whiting on 12-g sandeel, 7 % BW): a rich site - ration 1.7 % BW/d, ~0.85 of the
  authors' Cmax; 3.9-d interval between 2.7-3.5 Cmax-day meals; stomachs > 10 % BW, up to 19 % (> 2 satiation
  meals); 22 % empty despite near-Cmax feeding; appetite-only runs fail, encounter p ~0.3 per night is needed.
  So satiation-sized meals do occur where prey is met; "rejected" holds for the TYPICAL pooled meal only, and the
  empty share is famine only for small-meal feeders. Whiting's feast-famine branch closes at ~0-10 % of the gap,
  like cod's. Even on a rich patch intake is encounter-limited.
- Fall et al. 2021 (Barents cod on capelin): capelin in 38 % of stomachs, capelin-fed cod a median 0.73 % BW/d;
  intake set by vertical access (capelin height above the bed), not by prey or cod density. Confirms.
- Bestley et al. 2008 (tuna, mackerel proxy): feeds on 76 % of days, ~4.3 % BW per feed; 7 % of days in 5-24 d
  fasts, 99.5 % of them in water > 15 C (residency). No Cmax. Confirms.
- Morrisey et al. 1992 (benthos): 75 % of the variance in total counts at <= 100 m, 5 % at 1 km - bed patchiness
  is real but far below the cell and averaged within hours. Conclusion unchanged.
Central result unchanged: the gap is availability per fish-day (encounter and access), not wasted feasts.
