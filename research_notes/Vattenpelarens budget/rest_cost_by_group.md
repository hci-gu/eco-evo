# What a rest tick costs, per group (2026-12-04, section 351; survey only, nothing changed)

User: "Det beror val pa om fiskgruppen standigt maste vara i rorelse eller ej?" - the rest tick (Rest = hide, no
feeding; cost RM x resting_cost, resting_cost absent = 1.0 for every group) should cost SMR for a group that can
stop, and the obligate swimming floor for one that cannot. What each group's resting_metabolism (RM) is today, read
from the library comments:

| group | RM (MJ/t/tick) | what RM is | can the members stop? | fits the criterion? |
|---|---|---|---|---|
| mackerel | 4.59 | obligate swimming floor (routine at 1 BL/s, Bachiller 2018; 228.2) | no (no swim bladder) | yes - the precedent |
| water column | 3.036 (351) | SMR, biomass-weighted (saithe, spurdog, hake, anglerfish) | saithe, hake, anglerfish yes; spurdog swims continuously (340's active share 1.0) | yes for ~0.9 of it; spurdog part at SMR |
| whiting | 3.87 | SMR (Steinhausen 2005) | yes (swim bladder, demersal) | yes |
| benthivores | 2.773 (351; was 3.33) | SMR (was SMR x 1.2 "routine at rest", judgement), bottom layer | yes (cod, haddock on the bed; flatfish buried) | yes since 351 (user: "ja") |
| planktivores | 8.0 | Rudstam / Rose 2008 herring resting term at 14 C (an SMR-type term), Q10 1.5 | herring and sprat swim continuously by day (340: active share 1.0); overwintering herring are low-activity | open: SMR while the members swim |
| porpoises | 60 | lab rest (Reed 2000, 1.9 x Kleiber) | rest little (surfacing, continuous movement) | open |
| seals | 50 | rest after a meal (Paterson 2021); time ashore in ashore_share | yes | yes |

Effect sizes (rest ticks only; an eat tick is RM x feeding_cost and the benthivores' feeding_cost is derived from
FMR / RM, so their eat cost would follow only if feeding_cost were re-derived):
- benthivores at SMR: rest tick 3.33 -> 2.78 (-17 %); eat tick unchanged only with feeding_cost re-derived 1.02 -> ~1.22.
- planktivores at a swimming floor: rest tick x ~1.4-1.65 (feeding_cost 1.65 is the activity at 1 BL/s): large in
  winter, when they barely feed; overwintering herring are less active, so the floor is not obviously 1 BL/s.
- spurdog in the water column (a minor member): rest share x ~1.5 on its part.
None is applied; the user decides.
