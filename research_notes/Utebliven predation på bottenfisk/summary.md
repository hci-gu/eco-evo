# The benthivores' unrealised predation: whiting and porpoises (2026-11-29)

Investigation only. Nothing in lib/, fgconfig/, tests or the manifest was changed. Follows
research_notes/"Stadieberoende tillvaxt" design.md section 4, option 3.

**The question.** fix113's predators realise 0.11-0.13 /yr of the benthivores' booked M2 of 0.25
(resume 314.8). The shortfall sits in two pairs: whiting realises 0.16x of its booking, porpoises
about 0. Can that predation be delivered by the library's encounter physics, and is it the brake on
the unfished benthivores that option 3 assumed?

Files:
- `tables/budget_gate_stdout.txt` (the library's encounter-implied M2, no policy).
- SMS shares from `../Årsungarnas andel/tables/sms_juvenile_diet_stdout.txt`.
- SMS biomass from `../Fiskgrupper i rutan/benthivores/data/sms2023/summary.out`.

## 1. The three levels per pair

| pair | booked M2 | encounter-implied, equal cells / field spread (budget_gate) | independent field source | realised, fix113 u450 (probe; 60x60 books) |
|---|---|---|---|---|
| whiting -> benthivores | 0.107 | 0.030 / 0.037 | SMS partial M2 scaled to the box: 0.011-0.024 | 0.016 / 0.017 |
| porpoises -> benthivores | 0.048 | 0.0068 | derived offshore diet: demersal ~3 % against a booked 15 % ("Daggdjurens attackrater" section 7.3) | 0.0004 / 0.0003 |
| (porpoises -> whiting) | 0.141 | 0.016 | as above | ~0 |

## 2. Whiting -> benthivores: the booking is the outlier

- **The booking.**
  - It is predator-side: whiting's ration 3.77 t/t/yr x a benthivore diet share 0.080-0.097, from
    stomachs (223.26 `params_split_223.md` 3.1, x1.103 in 245).
  - On 1605 t of whiting against 5500 t of benthivores that is 0.107 /yr.
- **SMS 2023, 2013-22, the independent source.**
  - Whiting takes 0.268 of the haddock tonnes eaten and 0.044 of the cod tonnes, all of them
    juveniles. Stock M2 is 0.525 for haddock and 0.532 for cod.
  - That gives a stock-level partial M2 of 0.14 (haddock) and 0.023 (cod), so 0.062 /yr for the
    group (haddock 0.386, cod 0.314, flatfish none) at the stock's J/B.
  - Two scalings bring it to the box:
    - the box holds 0.39x the stock's whiting per tonne of haddock + cod (box 0.42, stock 1.07; SMS
      whiting 328 kt);
    - at the box's J/B 0.15 (stock 0.35 haddock, 0.19 cod) there are fewer juveniles.
  - Box value: **0.011-0.024 /yr** [D, from SMS shares and biomass; the box predator ratio from the
    library].
- **Encounter.** 0.030-0.037 /yr [D, budget_gate]. Its a is still flagged open (whiting's height above
  the bed, 269/270), and the pair's a range before the chain factors (0.064-0.81, 223.26) spans the
  booking. So the encounter alone does not settle the pair.
- **Reading.** SMS, the encounter and the realised value agree within x2-3: 0.011-0.037. The stomach
  booking is 3-10x above all three.
  - The booking's diet share may hold prey the benthivore group does not carry for whiting (other
    juvenile gadoids, flatfish 0-group).
  - It may also come from areas or periods with more juvenile haddock per whiting.
  - This is not resolved here; the direction is [D]. The pair's own a stays flagged.
- **Conditional, not a finding.** If the box's J/B were on the SMS basis (0.4-0.7; "Bottenfiskens
  budgetslutning" 6), the access-weighted visible prey would rise x2.3 (f_J 0.038, f_A 0.0064) and
  the encounter to ~0.07. That basis was judged undecidable, and f_J would move with it.

## 3. Porpoises -> benthivores and -> whiting: a coastal booking in an offshore box

- **The booking.** It is the diet split 0.65 / 0.15 / 0.13 (planktivores / benthivores / whiting)
  from coastal stomach sets: bycatch and strandings in 13-40 m water.
  - "Tumlarens byten" summary.md: every stomach set is coastal.
  - "Daggdjurens attackrater" summary.md 7.3: the booking was "transferred from coastal stomach sets
    ... a booking question, not a reason to raise the bed a".
- **Encounter derivation, the same note.**
  - The derived bed-pair a is 0.135 (0.03-0.35) for benthivores and 0.45 for whiting, against 0.12 /
    0.2 in the library.
  - The porpoise reaches the bed over only ~45 % of the box's cells, and there spends 6-25 % of its
    foraging time at it.
  - The derived diet is planktivores 0.94, benthivores 0.03, whiting 0.03.
- **Not applied.** The proposed `depth_access_table` rows (2.86 / 1.74 / 0.41 / 0 / 0 / 0) are
  unapplied: the library has no table on these pairs [checked].
- **The size is a range.** The 3 % rides on the planktivore a 1.12 (MC 0.2-3.0) and on that note's
  open point 1 (night herring within reach). The direction (booking too high for the box) is [D/J].
- **The policy.** Realised is 0.04x the implied value. Trained porpoises eat 0.998 planktivores. Even
  at the implied value the pair gives only 0.007 /yr.

## 4. What this changes

1. **Option 3 of "Stadieberoende tillvaxt" is no brake. RETRACTED.**
   - What the encounter could add over what is realised: whiting ~0.013-0.02, porpoises ~0.007,
     together about **+0.02 /yr**.
   - The chat of 2026-11-29 and design.md section 4 said "+0.12, about the whole unfished surplus".
     That counted the over-booked part as realisable.
2. **The booked M2 on the benthivores is ~0.12 too high.**
   - With the two OFF pairs at their implied values and the others at booking (water column 0.058,
     seals 0.037), M2 is 0.13, which is about what the model realises (0.12).
   - The paper budget of resume 314.9(1) then reads fished **-0.02** (within the +-0.1 resolution),
     unfished +0.13.
   - Other conventions give fished -0.07 (budget_gate's total implied 0.185, which carries water
     column -> benthivores at 2x its booking) to -0.10 (porpoises corrected alone).
   - So 314.9(1)'s "the library's budget closes only unfished" was largely the over-booked M2.
3. **Re-booking moves no run.**
   - The benthivores and whiting pay P, so a prey's `predation_mortality` is not in its g (sections
     250, 306).
   - Correcting these bookings changes the paper budget, the diet gate and the diagnostics only.
   - The engine levers are a and the depth tables; the realised values already match the
     independent sources.
4. **The unfished growth has no booked or encounter brake.**
   - With a consistent M2 the open population's L - P is about 0 unfished (0.29 + 0.13 + 0.31 - 0.74
     = -0.01). It then grows at about its import plus F's absence, with no level.
   - Food does not limit it: fill 0.98, ration 6.2 against the field 4.46.
   - What would regulate it in the field is not in the model's terms. The field source (SMS)
     shows no density-dependent adult growth for these species (Oppen population 1).

## 5. The levers across the four notes

(Fished and unfished effects are per year on the benthivores, unless stated.)

| lever | fished effect | unfished effect | grade | built |
|---|---|---|---|---|
| re-book whiting -> benthivores (0.107 -> ~0.02-0.03) and the porpoise bed pairs (coastal -> offshore) | paper budget -0.14 -> ~-0.02; engine 0 | paper +0.13; engine 0 | D (SMS + encounter) / D-J (porpoises) | no |
| unrealised M2 as a brake (option 3) | <= +0.02 | <= -0.02 | D | retracted |
| import on one scale (scale-free k (R/B)_SMS) | 0 to +0.14, central +0.06 | the same | D | no |
| flatfish recruitment (0.30 of B, none today) | unknown | unknown | none | no |
| deep placement / trawl exposure (depth cue; flat-depth sandbox) | about +0.07 at even exposure (year 3 0.70 -> 0.80) | small | D, sandbox; policy-made | no |
| stage-dependent growth alone | -0.03 by year 10 (0.30 -> 0.27) | 3.47 -> 1.10 at year 10; whiting runs away (2.5x) | D, sandbox | no, not alone |
| emigration within WP2's range | +-0.06 | +-0.06 | D, upper bound | not to adopt for closure |
| growth realised at 0.94 P | -0.04 | -0.04 | D (books) | - |
| box age-structure basis (J/B 0.15 vs SMS 0.4-0.7) | larger than the gap, sign open | the same | D, undecidable at +-0.1 | - |
