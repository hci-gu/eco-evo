# B1 test with the 337 factors on frozen fix116 (2026-12-01, resume 338)

User: "Ja, kör B1-testet." Test only; nothing applied. The levels tested here are test corners. The level at which
frozen policies hold is NOT a value for the library.

**Rig.**
- Library copies (`scripts/make_b1_lib.py`) change the factors on a per prey class; h is unchanged.
- Frozen fix116 u143, 60x60, seed 123, currents on, 5 yr, fished and unfished; resume 328's kbooks.py.
- A means `--fill-a benthivorous_fish=0.62,whiting=0.56`.
- Baseline: 328's fin_base / ufin_base.
- `scripts/judge.py` compares the fill cycle in years 3-5 with the field `start_fill` table, and diet shares in
  year 5 (realised M2 x start B x B ratio) with the booked shares (M2 x start B).
- Outputs: `tables/b1_test/`, judged in `judge_stdout.txt`.

**Potential.** `scripts/potential_lib.py` gives the engine potential: budget_gate section 298 at T = 1, the field
spread and start densities, in t prey per t predator per year. Field Q/B is 4.46 for the benthivores and 4.2 for
whiting.

## 1. First corners (my design error)

The first corners used the 337 R1 factors per quarter:
- Q1: benthivores bed 1/679, fish 1/74, krill 1/235; whiting bed 0.137, fish 0.19.
- Q3: benthivores bed 1/379, fish 1/36, krill 1/406; whiting bed 0.517, fish 0.257.
- Whiting -> krill and -> zooplankton: the 0.0099 anchor [J].

The potential is benthivores 2.32 (Q1) / 3.38 (Q3) and whiting 2.16 / 3.00 (base 8.43 / 7.48). That is below the
field Q/B before any run, so the groups had to starve whatever the policy did. They did:
- benthivores fell to 0.02-0.07 of start;
- whiting fell to 0.06-0.48;
- starvation was 1.3-3.0 /yr in year 1;
- A made no difference.

Two causes:
1. R1 puts the field ration in as the engine's encounter, so the engine's Holling gives only I / (1 + hI).
2. A quarter's ration does not bracket the annual need: Q1 gives 3.2 against 4.46.

These runs say nothing about B1. Per-quarter R2 is no usable alternative, because the Q3 load is 0.90 and the
factor goes unstable. The only stable form is a level that meets the annual Q/B at T = 1. So the stomachs
contribute the CLASS SPLIT (bed x9-17 below fish) and nothing else; the level is B1 from Q/B.

## 2. Scaled corners (the 337 Q1 class split kept, each group's level scaled)

| level | potential, benthivores / whiting (x field Q/B) |
|---|---|
| s10 (benthivores x3.3, whiting x2.95 on the Q1 factors) | 4.48 / 4.17 (1.00 / 0.99) |
| s15 (benthivores x15.3, whiting x9.4) | 6.67 / 6.24 (1.50 / 1.49) |

Biomass in year 5 as a share of start; fill is the year 3-5 mean against the field (benthivores 0.62, whiting 0.56);
r is the correlation of the monthly fill with start_fill; amplitude is against the field's (0.48 benthivores,
0.43 whiting).

| run | benthivores yr 5, fished / unfished | benthivore ration | benthivore fill, r, amplitude | whiting yr 5, fished / unfished | whiting ration | whiting fill, r, amplitude |
|---|---|---|---|---|---|---|
| base | 0.45 / 1.16 | 6.2-6.8 | 0.97, +0.02-0.09, 0.08 | 0.97 / 1.04 | 3.4 | 0.97, +0.75, 0.04 |
| s10 | 0.06 / 0.10 | 2.9-3.0 | 0.34, +0.80-0.86, 0.16-0.21 | 0.49 / 0.58 | 2.5-2.6 | 0.70-0.72, +0.98, 0.31 |
| s10 + A | 0.06 / 0.10 | 2.9-3.0 | 0.29-0.30, +0.71-0.78, 0.19-0.23 | 0.53 / 0.64 | 2.6-2.7 | 0.54-0.57, +0.97-0.98, 0.30-0.31 |
| s15 | 0.19 / 0.49 | 4.4-4.7 | 0.79-0.86, +0.92-0.93, 0.08-0.09 | 0.78 / 0.90 | 3.4-3.6 | 0.94-0.95, +0.91-0.95, 0.11 |
| s15 + A | 0.18 / 0.52 | 4.4-4.7 | 0.62-0.68, +0.95, 0.09-0.10 | 1.30 / 1.45 | 3.8 | 0.82, +0.95, 0.27-0.28 |

**Diets in year 5, realised against booked share.**
- Benthivores:
  - s10: infauna 0.51-0.52 / 0.57, epifauna 0.32-0.34 / 0.31, Nephrops 0.03 / 0.02, planktivores 0.09-0.10 / 0.07.
    This is the first run that meets the booked diet.
  - s15 and base: infauna 0.77-0.88, epifauna 0.02-0.05 against 0.31.
- Whiting, every scaled run:
  - krill 0.15-0.35 against 0.57, so the 0.0099 krill anchor is too deep for the booking;
  - epifauna x2.3-3.0;
  - planktivores x1.2-2.7;
  - benthivores x0.1-0.2.

## Reading [J]

1. **The frozen policies realise ~0.6-0.7 of the T = 1 potential** at every level: benthivores 2.9 / 4.48 and
   4.4-4.7 / 6.67, whiting 2.6 / 4.17.
   - This is not mainly the eat share. In fix114 the benthivores already ate 0.79-0.92 of the ticks and whiting
     0.92-0.95 ("Mättnad året runt" section 5).
   - The remaining candidates are the move time (tau 0.20), fix116's placement (deep beds, half the infauna K)
     against the field spread, and stage access. They are not separated here.
   - So a retrain need not recover the shortfall. A factor defined at T = 1 is a lower bound on what an engine
     group realises, and to eat its field Q/B a group needs a potential of ~1.5x Q/B.
2. **Benthivores do not hold even at the field ration with the field fill.** At s15 + A they eat 4.4-4.7 t/t/yr
   (field 4.46) at a mean fill of 0.62-0.68 (field 0.62), and still fall to 0.18 fished / 0.52 unfished by year 5.
   - Growth runs 0.47-0.64 /yr, below the P (0.74) that A pays at the field fill.
   - Their M2 rises as they thin, 0.16 -> 0.30-0.61, because the predators are open pools at fixed biomass.
   - The fill phase is right (r +0.95), but the cycle is flat: amplitude 0.10 against 0.48.
3. **Whiting comes closest.** At s10 + A the fill cycle matches the field (mean 0.54-0.57 vs 0.56, r +0.97-0.98,
   amplitude 0.30 vs 0.43), but whiting declines ~3 %/yr by year 5 (0.53 / 0.64). At s15 + A it grows (x1.3-1.45):
   A without binding food is growth, as in 328.
4. **What this means for B1 + A.** With frozen fix116 they give a working whiting near ~1.0-1.2x potential and a
   declining benthivore group at any level tested. The benthivore problem at s15 + A is on the growth / loss side
   (growth below P at the field fill and ration, predation depensation), not the intake side.
5. **Not judged:** whether a retrained policy places the benthivores where the field spread puts them (realisation
   closer to 1), which would lower the level needed and might change point 2.
