# Cmax of wild fish: synthesis (B2; 2026-12-01, resume 335)

Question (user: "Ta Cmax för vild fisk"): is the wild fish's maximum consumption below the lab Cmax the model's
ceilings use (a density-independent field ceiling), or do wild fish reach lab Cmax at times and feed lower on
average for other reasons? Research only; nothing in the library, code, tests or AGENTS.md changed. Part:
`literature.md` (agent; scripts/, tables/). Builds on "Vila och återhämtning"/digestion_recovery.md.

## Findings (grades in literature.md)
1. Wild gadoids reach lab Cmax in single meals. Cod in the North Sea, Skagerrak and Kattegat (ICES stomachs on
   disk, evacuation model [D]): 4.5 % of stomachs above the fill that sustains Bjornsson's Cmax (P95 0.94);
   cod >= 40 cm 7.5-19 % (P95 1.10-1.27); against the FB4 Cmax 16 %. Barents cod (Andersen et al. 2021, 121 877
   stomachs): 4-16 % above, bursts of 1.45-2.7x the sustained Cmax; whiting 1.3-1.9x; whiting here 2.6 %.
2. A lower ceiling through aerobic scope is unresolved but unlikely for the group: wild Barents cod use 0.54-0.79
   of scope at the field ration (0.64-1.01 at Cmax: binds only for the most active); haddock 0.33-0.45, plaice
   0.20-0.37 over the year. Plaice in peak season: field metabolism near lab MMR (Jones et al. 2025, abstract) -
   the only model-species claim of a respiratory feeding limit. Whiting, saithe, herring, mackerel: no data.
3. Feast and famine is the usual reading of the mean-vs-Cmax gap (Armstrong & Schindler: median 0.43 of Cmax over
   66 populations, < 5 % above 0.8; Essington, Hodgson & Kitchell 2000, doi 10.1139/f99-289: mean 0.4 of Cmax,
   13 % of stomachs above the Cmax fill), but no study splits it. ~80 % of the variance in stomach-based intake is
   between fish of one haul; haul means (~10 fish) exceed Cmax in 2.5-4.5 % of cod hauls, none of whiting. The
   time scale that matters is gaps > ~2-5 days (stomachs empty in 48-90 h).

## Result [J]
The wild Cmax is the lab Cmax for the gadoids (single meals reach and exceed it); a scope ceiling is at most a
plaice peak-season item. Not the B2 mechanism; the model's ceilings stand. The gap between mean intake and Cmax
is the field's: wild fish meet food unevenly in time, at gaps longer than the stomach can bridge, which the
model's mean-field Holling at X 30-128 never produces.

## B2 ledger after 325-335
Out: sub-km patchiness, time budgets, sleep / rest / recovery, digestion, feeding windows, field functional
response (no adult bound), handling of cropped parts, risk, wild Cmax. Left: (1) temporal variability of food at
> 2-5 day gaps (feast and famine) - the reading every field source gives, unmeasured as a split; (2) the field
ration estimates themselves.
Papers needing a manual fetch: Jones et al. 2025 (doi 10.1016/j.fishres.2025.107476), Armstrong & Schindler 2011
Table S1, Essington et al. 2000, Furey et al. 2016, Clark et al. 2010, Norin & Clark 2016, Andersen et al. 2021 S2.

## Addendum: Jones, Hunter & Trueman 2025 full text (user-supplied; papers/jones2025/) [F]
- 272 northern North Sea plaice, otolith-carbon field metabolism (Cresp, a generic Cresp -> O2 conversion; no
  plaice calibration): FMR 0-180 mg O2/kg/h, median 70 (IQR 44); peaks in early summer before spawning, with the
  opaque zone and rising condition, decoupled from temperature.
- Their "respiratory capacity limits feeding" rests on the MAXIMUM individual FMR in high-FMR years (1999)
  approaching the lab MMR of 180 mg O2/kg/h measured at 15 C (Priede & Holliday 1980; RMR 51).
- Reading [D/J]: at the median the share of scope used is ~(70 - 51)/(180 - 51) = 0.15 on the 15 C scope (higher
  at the colder field temperatures, but still well inside it); only the upper tail in peak months and years nears
  MMR, and that tail carries the Monte Carlo and conversion error. It supports a seasonal ceiling for the most
  active plaice in early summer, not a year-round group ceiling below Cmax. The result above stands.
