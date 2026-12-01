# Why the benthivores decline at the field ration with A (2026-12-01, resume 339)

User: "Gör analysen." This follows 338, where s15 + A had the benthivores eating 4.4-4.7 t/t/yr (field 4.46) at a
mean fill of 0.62-0.68 (field 0.62) and still falling to 0.18 fished / 0.52 unfished.

**Method.** `scripts/kgrowth.py` is 328's kbooks.py with `TensorEcosystem.income_growth` wrapped.
- Per tick and decision maker it sums the four caps of the material law (244.10): the g ceiling B g (s - u) p, the
  material cap kappa_m I p / ec, the net income max(I - C, 0), and the reserve above the starvation line.
- It also sums what was paid, and the paid energy at the cell-ticks where each cap was the binding one.
- It sums the unclamped (I - C), the biomass at cell-ticks with I < C and at fill > 0.95, and the assimilated
  intake per tonne.
- Every 5 days it records the benthivore-weighted local prey (epifauna, exposed infauna, Nephrops) over the box mean.
- The logged growth agrees with the books (0.643 against 0.639 /yr).

Rig: frozen fix116 u143, 60x60, seed 123, currents on, 5 yr. Runs: benthivores at 1.5x Q/B potential, whiting at
1.0x, A on both ("mix + A"), against the satiated base; both unfished. Outputs: `tables/b1_test/h_*.txt`. The earlier
`g_*.txt` runs include `NONET=1` (net cap dropped), which is not a gut-buffer bound (see the correction).

## Results [D]

| | base yr 1 | base yr 2-5 | mix + A yr 1 | mix + A yr 2-5 |
|---|---|---|---|---|
| benthivores (x start, end of year) | 1.06 | 1.11-1.16 | 1.02 | 0.85 -> 0.51 |
| ration t/t/yr | 6.03 | 5.8-6.05 | 4.98 | 4.09-4.25 |
| assimilated intake MJ/t/yr | 11 889 | 10 840-11 040 | 10 766 | 8 270-8 530 |
| growth payable from summed (I - C) /yr | 0.95 | 0.78-0.82 | 0.83 | 0.47-0.51 |
| g ceiling /yr | 0.67 | 0.63-0.66 | 0.78 | 0.66-0.68 |
| realised growth /yr | 0.66 | 0.59-0.63 | 0.64 | 0.37-0.41 |
| biomass share at I < C | 0.01 | 0.01-0.02 | 0.01 | 0.03-0.06 |
| biomass share at fill > 0.95 | 0.68 | 0.78 | 0.00 | 0.00-0.02 |
| local epifauna / box mean | 0.41 | 0.08-0.18 | 0.41 | 0.09-0.14 |
| local exposed infauna / box mean | 0.57 | 0.38-0.47 | 0.56 | 0.39-0.42 |
| local Nephrops / box mean | 0.79 | 0.26-0.67 | 0.78 | 0.18-0.49 |

- The box-mean epifauna stays near its start (1.0-1.1) in every run. The material cap and the reserve cap never bind.
- The benthivore M2 rises from 0.15 to 0.24 as the group thins (g_u_mix_A).

## Reading [J]

1. **Energy shortfall, not tick timing.** From year 2, the summed positive net income can pay only 0.47-0.51 /yr of
   growth. That is below the g ceiling (0.66-0.68) and below P (0.74).
   - Only 3-6 % of the biomass sits at cell-ticks with I < C.
   - So a gut buffer, which can at most pay the summed net income, cannot recover the decline.
2. **The shortfall is eaten-down beds under the frozen clumps.**
   - Year 1 holds at 1.11x the field ration on fresh beds. After that the fish stand on beds they have drawn down:
     epifauna 0.41 -> 0.09, Nephrops 0.78 -> 0.18-0.24, exposed infauna 0.56 -> 0.40 of the box mean.
   - The box mean meanwhile is unchanged.
   - Assimilated intake falls 21 %: the ration falls 16 %, and the energy per tonne eaten falls 8 % as the diet
     shifts to infauna.
   - The satiated base shows the same draw-down (epifauna 0.41 -> 0.08), but there it costs nothing: 70-80 % of the
     biomass is at fill > 0.95.
3. **This is the clumping and placement of 278-282 ("DM clumping is policy-made"; fresh-bed clumps paid nothing in
   a satiated world).**
   - Under B1 it costs about 20 % of the energy intake and carries the decline. Rising M2 as the group thins adds
     to it.
   - Whether policies trained under binding food leave eaten beds is a retraining question. It cannot be answered
     on frozen fix116.
4. **No energy-budget contradiction in the library is shown.** On fresh beds, at the field ration with A, the
   group holds (year 1).

## Correction of the first reading (same day)

The first version of this note blamed the per-tick net-income cap and proposed a gut buffer. It also read the
`NONET` run as an upper bound of a perfect buffer. Both were wrong:
- The logged ratios already showed that the summed net income could not pay P from year 2.
- `NONET` lets the reserve build tissue beyond income; that is not a buffer.
