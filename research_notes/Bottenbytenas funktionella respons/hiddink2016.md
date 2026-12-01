# Hiddink et al. 2016 (Kattegat, August 2013): station-level response of plaice and dab stomach fullness

Source: Hiddink et al. 2016, J Appl Ecol 53:1500-1510, doi 10.1111/1365-2664.12697 [F] (PDF supplied by the user,
papers/hiddink2016/). Their stomach data are said to be in DAPSTOM, but the public portal has no IIIa flatfish
(data/dapstom/README.txt). Method: `scripts/hiddink2016_response.py`, output `tables/hiddink2016_response_stdout.txt`.

## Data
- Fullness per station (% BW, stomachs with content; plaice 18-30 cm n 200, dab 17-27 cm n 295) digitised from
  Fig. 7c/d [D]; 13 plaice and 15 dab stations, matched by trawling frequency, ties enumerated (24 / 16 ways).
- Prey per station recomputed from the Dryad infauna: individuals < 0.20 g (plaice prey) / < 0.63 g (dab prey);
  reproduces Fig. 4b/c exactly. Plaice prey 12-79 t/km2 (x6.6), dab prey 80-295 (x3.7).
- Consumers (plaice + dab + long rough dab + Nephrops kg/haul, the paper's measure) x6.5.

## Result (slopes of ln fullness = elasticity of intake at constant evacuation)

First pass, fullness of stomachs WITH content only (`tables/hiddink2016_response_stdout.txt`):
| | on ln B (own prey) | on ln P (consumers) | on ln B/P |
|---|---|---|---|
| plaice | -0.26..-0.32 (CI -0.69..+0.13) | -0.39..-0.43 (CI -0.78..-0.02), R2 0.33-0.40 | +0.04..+0.11, R2 <= 0.03 |
| dab | +0.17..+0.35 (CI -0.40..+0.89) | -0.18..-0.29 (CI -0.66..+0.21) | +0.19..+0.30 (CI -0.12..+0.58) |

That table is NOT the intake response (review): fullness excludes empty stomachs, whose share runs 0-0.39
(plaice) and 0-0.52 (dab) across stations. Second pass (`tables/hiddink2016_response2_stdout.txt`): intake index
= fullness x (1 - fraction empty) (Fig. 7a/b digitised, ties enumerated in both panels), trawling as a covariate,
leave-one-out, and the between-grab reliability of ln B (5 x 0.1 m2 grabs: plaice 0.63, dab 0.70; the slope on
ln B is attenuated by that factor):
- plaice: ln B alone -0.29..-0.18 (CI -0.72..+0.28); with trawling -0.06..+0.15 (CI -0.64..+0.73); leave-one-out
  -0.15..+0.24 (CI -0.90..+0.98); trawling +0.09 per pass/yr (R2 0.28-0.32); B/P nothing (R2 <= 0.06).
- dab: every slope on ln B spans roughly -1 .. +1.3.
- After the reliability correction NO X is excluded (upper CIs 0.45-2.5 on the elasticity) for either species.

## Reading [J]
- The paper's "stomach contents mirror the prey-to-consumer ratio" is not reproduced at station level.
- Plaice intake rises along the trawling gradient (where consumers fall, r -0.72), not with standing prey; whether
  that is competitor release or feeding on trawl-damaged animals cannot be told apart on 13 stations.
- The set bounds neither the bed pairs' X nor a: it neither supports nor excludes the library a or a several-fold
  lower one. With 13-15 stations, one season and 5 grabs per station it lacks the power.
- Level: fullness 0.06-0.24 % BW (plaice, stomachs with content). Converting it to ration needs a plaice
  evacuation rate not in hand; with R 0.08-0.15 /h [J] the ration would be ~0.1-0.7 % BW/d, i.e. anywhere from
  ~0.05 to ~0.35 of a 2-3 % BW/d Cmax [J] - unresolved, and the October note put plaice at 0.5-0.9 of Cmax in the
  feeding season. No level claim is made from this set.
- Fish are 17-30 cm (subadult to adult).
