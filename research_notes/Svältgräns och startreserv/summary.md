# Starvation line u and the start reserve for every decision maker (2026-11-07)

Investigation only: library, engine and tests untouched (the uncommitted section 246 build stays as
it is). Files: engine_audit.md (where u acts, the starve_rate conventions, the start reserve, the
mackerel probe), fish.md and mammals_copepods.md (literature subagents, saved by the main agent),
model/derive_u.py and its stdout (the numbers below).

## 1. Findings

1. u has two biologically different jobs. For the five fish (`appetite: reserve_room` since 244.11)
   it is only the starvation onset and the growth floor: the 187.4 reason for keeping it at 0.5 (the
   hunger knee) is gone. For zooplankton and the mammals (on the gate) it is still also the hunger
   knee and the set point s* of the reserve (engine_audit.md section 2).
2. u 0.5 contradicts the field for every group with data. Living, feeding animals sit below it for
   part of the year: planktivores in March-April (group fill ~0.2-0.26 [J]), mackerel arrivals in
   May (0.13), haddock in May-July (~0.3 [J]), harbour seals in September (~0.2 of ME if January is
   full [J]), porpoises in summer (blubber 15-18 mm against 32-42 mm in winter and 9-11 mm in starved
   animals [J]), the active surface copepod stock ("almost no lipid reserve", Hirche 1983).
3. starve_rate is a calibrated time to death (section 46), not an energy balance: below u the
   loss is catabolism plus starvation deaths and accelerates as the reserve empties, so losing
   2.5-5.4 RM at an empty reserve is intended (the routine is only a floor). Its size depends on u:
   the largest drain is starve_rate x u, so a lower u needs a proportionally larger starve_rate to
   keep the fasting time (engine_audit.md section 6). The 209 construction (routine pays at s = 0)
   was the deviation and is not used here.
4. No lipostat in the mammal data: no study gives a reserve level at which porpoise or seal intake
   falls; intake follows recent deficit, the calendar / water temperature and a gut ceiling, and
   seals eat least (moult) when thinnest. Active copepods show no graded feeding against lipid; they
   stop feeding only in diapause.
5. The training start U[u - 0.3, u + 0.3] was centred on u for a break-even E[s(0) - u] = 0 that
   drove reserve-funded growth (section 43). The fish no longer grow that way (material law), so
   only the observation-support argument is left; with a field u (~0.06-0.08) the interval becomes
   [0, ~0.37], below the field fill of most months. Inference and the long-run probe start every
   group at 0.7, whatever the season.

## 2. Per group

Conventions (model/derive_u.py): fat fish u = storage lipid at 2 % whole-body fat (1 % structural
lipid in the lean tonne; herring, blue whiting and mackerel live down to ~2 %, herring die at a mean
1.3 %); liver fish u = the gadoid danger level, ~140 MJ/t liver lipid per tonne (cod danger 0.07 of a
2000 MJ/t liver, Hemre 1993 onset ~100, NIFES live haddock minimum ~166); starve_rate = routine / ec /
u; starve_rate re-calibrated so that a resting fast from fill 0.7 reaches 95 % loss in today's
time (engine_audit.md section 6; the section 46 convention).

| group | appetite | ME means | u today | u from data | starve_rate today -> same fasting time | field fill by season [J unless noted] |
|---|---|---|---|---|---|---|
| planktivorous_fish | reserve_room | lipid store (weighted max 5010) | 0.2 | 0.079 | 0.025 -> 0.068 | Jan 0.50, Mar 0.26, Apr 0.20, Jun 0.81, Aug 0.96, Oct 0.88, Dec 0.68 (pout a proxy) |
| benthivorous_fish | reserve_room | liver (gadoids 0.70; flatfish store in the carcass) | 0.5 | 0.078 | 0.010 -> 0.079 | haddock: May-Jul ~0.33, Sep-Nov ~0.8, Jan-Feb ~0.76 |
| whiting | reserve_room | liver | 0.5 | 0.070 (cod / haddock proxy) | 0.0099 -> 0.087 | no seasonal data; haddock proxy |
| predatory_fish | reserve_room | liver | 0.5 | 0.070 (proxy) | 0.0079 -> 0.068 | saithe ~0.7, little season (NIFES) |
| mackerel | reserve_room | lipid store | 0.5 | 0.057 | 0.0067 -> 0.094 | `outside_fill` (May 0.13 ... Sep-Oct 1.0) [F-derived] |
| zooplankton | gate | ~9 % of dry weight as storage lipid, incl. some protein (sections 46, 124) | 0.5 | not determinable (Feb CV ~0.35-0.45; active stock ~0) | 0.2 (section 46) | no Skagerrak series |
| porpoises | gate | ~7-8 % of body mass, ~the seasonal swing plus a protein phase (section 46) | 0.5 | ~0.1-0.3 [J] from blubber thickness | 0.5 (section 46) | summer low, winter high |
| seals | gate | ~14 % of body mass, half the blubber | 0.5 | ~0.1-0.2 [J] (September low, lactation to 7 % fat) | 0.03 (section 147) | Sep ~0.2, Jan ~1 |
| seabirds (muted) | gate | - | 0.5 | no data | 0.2 | - |

Notes on the table:
- Planktivores: today's u 0.2 (140.6) was 0.2 x 7000 / 39.5 = 3.5 % STORAGE fat at ME 7000, i.e.
  ~4.5 % whole body with the structural 1 %; the 2 % whole-body rule gives 0.079. The 140.5
  overwinter table already showed winter survival improving as u fell (0.3 -> 0.2 -> 0.15).
- Today's fasting times (95 % loss in 210-260 d for the liver fish, 243 d for the planktivores)
  are near the field values for the gadoids (181-201 d) and too slow for the planktivores (section
  46 target 30-90 d); the table keeps them, it does not re-tune them.
- Trained reserve_room fish hold fill ~1 (fix89 probes), so a lower u acts mainly on lean arrivals,
  spring lows under weak policies and the growth floor.

What a change moves (engine_audit.md section 2): reserve_room fish g x (1 - u_old)/(1 - u_new) with
production at a full reserve unchanged (u 0.5 -> 0.07: g x 0.54); the growth floor R - u ME B falls;
gate groups' s* falls with u (porpoises 0.78 -> 0.60 at u 0.1), so appetite falls with it.

## 3. Options

u, fish (reserve_room):
- (a) Field u for all five fish with starve_rate re-calibrated to today's fasting time (table).
- (b) Mackerel only (the forcing contradiction of 246), the rest later.
- (c) Leave 0.5; document the contradiction.

u, gate groups:
- (d) Leave zooplankton, porpoises and seals at 0.5 (the 187.4 coupling, section 240's collapse).
- (e) Decouple: a separate starvation level from the hunger knee (structural, 187.5c).
- (f) Mammals to `reserve_room` (no lipostat in the data) and a field u; section 240's rule
  applies: a frozen-policy probe must first show their realised fill rising to ~1.

Start reserve:
- (g) Keep U[u - 0.3, u + 0.3] (with a field u: fish start in [0, ~0.37]).
- (h) Decouple from u: a fixed training interval for observation support, or centred on a
  per-DM field annual-mean fill (a scalar key, no start-day plumbing).
- (i) Field start fill: a 12-month `start_fill` per DM (mackerel: its `outside_fill`), training
  draws around the start day's value (+- 0.3, clipped), inference takes the value. Needs the start
  day in `FunctionalGroup.initialize_state` and `spawn.reserves` (a mechanism change, both engines).
  Monthly tables exist for mackerel and (with a pout proxy) the planktivores, seasonal ones for the
  benthivores; whiting and the water column by proxy; mammals and zooplankton [J] only.

(a) without (h) or (i) starts every training world's fish in [0, ~0.37], in or near the starvation
zone: the two have to be decided together.

## 4. Recommendation (the user decides)

(a) for the five fish, starve_rate re-calibrated to the fasting time; (d) for zooplankton and the mammals for now, recorded
as contradicted by the field, with (f) as the data-supported path after a section-240 style
frozen-policy probe; (i) for the start reserve (a both-engine mechanism change), or (h) with a
field annual-mean centre as the smaller step.

## 5. Applied (user, 2026-11-07: the recommendation for the fish and the start reserve)

- Five fish: u and starve_rate as in section 2 (starve_rate keeping today's resting fast), growth_rate
  re-derived; `start_fill` tables on the four resident fish, mackerel from its `outside_fill`.
- Engine, both engines: option (i), the start reserve centred on the start day's field fill
  (training +- 0.3, inference the value); groups without a table unchanged.
- Zooplankton and the mammals unchanged (option d).
- Resume section 247; tests/test_start_fill.py.
