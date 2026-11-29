# Whiting and the planktivores: the review the benthivores got (2026-11-29)

User: "Alla grupper med juvenilfack och import och export behöver samma genomlysning som bottenfisken fick." The
groups with a juvenile compartment and an outside exchange are whiting and the planktivores (the benthivores:
resume 314-319). The water column and mackerel have no juvenile stage. Investigation only, with no library or
code change.

Each step repeats the benthivore arc on these two groups, with the same tools:
- engine books (`../Bottenfiskens budgetslutning/scripts/engine_books.py`, books2 in `../Stadieberoende tillvaxt`);
- one-basis closure (`box_closure.py`);
- import scale;
- M2 per pair (`sms_pair_m2.py`, budget_gate, probe_diets);
- stage M1 (`../Stadieberoende tillvaxt/scripts/juvenile_m1.py`);
- payoff map (`tables/payoff_map_generic.py`);
- the stage package (`../Stadieberoende tillvaxt` design.md 5).

The runs use frozen fix113 u450, 60x60, currents on, seed 123. Outputs are in `tables/`.

## 1. Engine books (10 years; rates per mean B per year)

| group, case | year 1: growth / import / M2 / M1 / exchange out / F / net | year 10 level | reading |
|---|---|---|---|
| whiting, fished | 0.54 / 0.38 / 0.27 / 0.25 / 0.28 / 0.08 / 0.00 | 1.13 | stationary, a level |
| whiting, unfished | 0.55 / 0.37 / 0.31 / 0.25 / 0.28 / 0 / +0.08 | **0.11** | stable to year 4, then the 3.5x benthivores eat it: M2 from benthivores 0.04 -> 2.28 |
| planktivores, fished | 0.72 / 0.42 / 0.57 / 0.27 / 0.33 / 0.10 / -0.12 | 0.70 | brakes: net -0.02 by year 6 |
| planktivores, unfished | 0.72 / 0.38 / 0.57 / 0.27 / 0.36 / 0 / -0.11 | 0.60 | falls as the growing benthivores (0.02 -> 0.58) and porpoises (0.12 -> 0.61) eat more |

- **Whiting** has no budget defect of its own fished. Realised gains 0.91 match its losses 0.92. Its unfished
  collapse is the benthivores' unbounded growth: under the stage package (variant E) whiting is 0.88 unfished and
  0.99 fished at year 10.
- **The planktivores' level is set by their window.** The adults relax at 36.5 /yr to 2.111 t/km2 x the WP2
  presence. The start reads 4.72 as the summer peak, and the year ends are low season. So ~0.7-0.8 is largely the
  design (250.4: 0.82 in the open form), not a decline. The realised M2 is 1.3x the booking (section 4).

## 2. The terms and their bases

| term | whiting | planktivores |
|---|---|---|
| P | 0.61, SMS weight at age at the box J/B 0.165 (g_J 1.73, g_A 0.39) | 0.66, SMS (herring, pout, sprat; blue whiting takes their value) |
| M1 | 0.25 = SMS M0 0.20 + grey seal and birds 0.05 | 0.273 = library M0 (herring 0.25, sprat 0.42, pout 0.30) + outside predators. SMS's own M1 is herring 0.10, pout and sprat 0.20: **a source conflict**, library ~0.08 higher |
| booked M2 | 0.49: benthivores 0.18, water column 0.157, porpoises 0.141, seals 0.014 | 0.44: water column 0.174, benthivores 0.102, porpoises 0.066, whiting 0.055, mackerel 0.019, seabirds 0.017 (muted), seals 0.005 |
| E | e_J 0.2, e_A 0.3 (WP2, upper bounds) | e_J 0.1, e_A 0; the adults' exchange is the window (migrate) |
| I | 0.172 t/km2/yr = 0.0545 recruits + 0.1175 adults (305), I/B 0.39 | 0.527 recruits, I/B 0.11, plus the window's arrivals |
| F | 0.08 local | 0.089 local |

## 3. One-basis closure (box biomass at age = GOV ratio at age x SMS biomass; null test unit = stock)

- **Whiting.**
  - The null test passes: stock net minus trend is -0.10 for 2001-22 and -0.085 for 2013-22.
  - Bias-corrected: BOX +0.02 to +0.07 (closes), SKA50 -0.19 to -0.20 (does not). The BOX - SKA50 spread of
    0.22-0.27 makes it **not decidable**, as for the benthivores.
  - On the SMS basis the box J/B is 0.39-0.49, against the library's 0.165: the same basis split.
- **Planktivores.**
  - The method fails its null test for Norway pout (stock net -0.41 to -0.44 against a trend of +0.01 to +0.05)
    and sprat (-1.06 to -1.22). These are short-lived, recruit as age 0 and have seasonal weights, so the
    recruit-stage standing biomass is not the inflow.
  - Herring is borderline (-0.12 to -0.14 off).
  - Not usable for this group. Its level is window-set anyway.

## 4. M2 per pair: booked / encounter-implied (budget_gate, equal cells, field) / SMS scaled to the box / realised

SMS 2013-22 partial M2 on the prey's whole biomass, times the box/stock predator:prey ratio (`sms_pair_m2.py`;
stock J/B, so the stage composition is ignored). Realised values are the 60x60 books (year 1-3) and fix113 probe 46.

| prey <- predator | booked | implied | SMS, box | realised | reading |
|---|---|---|---|---|---|
| whiting <- benthivores | 0.18 | 0.113 | 0.214 | 0.04-0.06 | under-realised (benthivores deep, whiting partly shallow: placement) |
| whiting <- water column | 0.157 | 0.198 / 0.158 | 0.111 | 0.25-0.27 | over-realised x2.3 against SMS (the 304 pursuit excess) |
| whiting <- porpoises | 0.141 | 0.016 | (coastal booking, "Daggdjurens attackrater") | ~0.001 | over-booked, as on the benthivores |
| whiting <- seals | 0.014 | 0.025 | - | 0.004-0.01 | small |
| planktivores <- water column | 0.174 | 0.155 / 0.151 | 0.139 | 0.26-0.29 | over-realised x1.9 against SMS |
| planktivores <- benthivores | 0.102 | 0.083 | 0.097 | 0.02-0.05 fished | under-realised (placement) |
| planktivores <- porpoises | 0.066 | 0.093 | - | 0.12, rising to 0.45 as porpoises grow | over-realised; porpoises grow without K |
| planktivores <- whiting | 0.055 | 0.050 / 0.041 | 0.06 (herring + pout; 0.13 with sprat, ratio-sensitive) | 0.04-0.08 | consistent |
| planktivores <- mackerel | 0.019 | 0.025 | 0.011 | 0.08-0.10 | over-realised x5-8 |
| planktivores <- seals | 0.005 | 0.006 | - | 0.004-0.015 | small |

- Whiting's total realised M2 (~0.31) is about the SMS-consistent total (0.34), but its split is wrong: the water
  column takes 2.3x, the benthivores 0.2-0.3x.
- The planktivores' total realised (0.57) is 1.3x the booking, from the water column, porpoises and mackerel.

## 5. Stage M1 (SMS M0 + partial M2 of predators without a model pair, grey seal out; `juvenile_m1_stdout.txt`)

- **Whiting:** J 0.626, A 0.227 (library flat 0.25). Whiting cannibalism is 0.32 on J and guillemot 0.08. This is
  in the package (variant E).
- **Planktivores:** J 0.195, A 0.154, against the library's flat 0.273. SMS's M0 is lower than the library's
  (herring 0.10 vs 0.25). Stage growth had no effect on this group ("Stadieberoende tillvaxt" 2). Not in the
  package; the M0 conflict is its own item.

## 6. Payoff maps by bed class (fished, 3 years; field shares < 100 / 100-150 / 150-250 / >= 250 m)

| group | B share (field) | food MJ/t/d | fill | M2 by class (main predators) |
|---|---|---|---|---|
| whiting | 0.18 / 0.44 / 0.33 / 0.06 (GOV 0.77 / 0.20 / 0.03 / 0.00) | 48 / 50 / 34 / 26 | 0.98 / 0.99 / 0.96 / 0.76 | water column 0.38 / 0.27 / 0.19 / 0.20; benthivores 0.02 / 0.03 / 0.07 / 0.18 |
| planktivores | 0.15 / 0.29 / 0.39 / 0.16 (HERAS backscatter 0.53 / 0.29 / 0.15 / 0.04) | 96 / 95 / 90 / 97 | 0.89-0.92 | water column 0.54 / 0.32 / 0.17 / 0.10; porpoises 0.25 / 0.22 / 0.11 / 0.01; mackerel 0.20 / 0.03 / 0.04 / 0.17 |

- Both stand too deep, with the same chain as the benthivores ("Bottenfiskens vinstkarta").
- The water column (and, for the planktivores, porpoises) takes 2-5x more per tonne over shallow beds. Interior
  cells (>= 6 from the edge) show the same pattern: not walls.
- The gradient is weaker than the benthivores' 20-40x.
- Whiting's food favours the shallow beds strongly, so it ends up partly shallow, still far from the field.
- The root is the water column's shallow placement (298.1, vision gradient, "Djupgradientens bärare"). It is open,
  with no field-tied fix.

## 7. Levers for these two groups

| lever | whiting | planktivores | grade |
|---|---|---|---|
| stage package (stage growth + stage M1 without grey seal; benthivore import x1.47) | unfished 0.11 -> 0.88, fished 1.13 -> 0.99 at year 10: needed, via the benthivores and its own J | no effect from stage growth; stage M1 lower than the library (M0 conflict) | D, sandbox |
| import on one scale | x1.2 (0.8-1.6) on the total; recruit vs adult split from 305 | not estimable (method fails for pout and sprat) | D / none |
| re-book porpoises -> whiting (coastal booking) | paper only (prey pays P) | - | D/J |
| water-column over-realisation (x2.3 on whiting, x1.9 on planktivores) | pursuit (304) | | D |
| mackerel over-realisation on planktivores (x5-8 against SMS) | | not examined here | D |
| porpoises without K (realised M2 on planktivores rising 0.12 -> 0.45) | | the next unfished imbalance | D |
| depth placement (water column shallow) | too deep, partly food-held | too deep | open (298.1) |
| planktivore M1 source (library M0 vs SMS M0) | | ~0.08 /yr lower in SMS | F, a conflict to settle |

## Findings in short

1. **Whiting closes fished.** Its unfished collapse is the benthivores', and the stage package fixes it.
2. **The planktivores are a window, and their level is design.** Their defects are over-predation (water column,
   porpoises, mackerel) and an M0 source conflict, not import or stage.
3. **All three staged groups stand too deep for the same reason:** the water column's shallow placement.
4. **Porpoises without K** are the next unfished imbalance. Their predation on the planktivores grows with them.

## 8. Planktivore M1 harmonised (2026-11-29; user: "Ja, harmonisera till SMS med lekdöden kvar")

The library M1 0.273 (Ecopath M0, section 209 / 243.3) becomes **0.211 /yr**, on the SMS convention the
benthivores and whiting use: SMS M0 + the partial M2 of predators without a model pair (birds while seabirds are
muted; grey seal out), with Norway pout's spawning death kept.

| member | weight | M1 | from |
|---|---|---|---|
| herring | 0.554 | 0.145 | SMS M0 0.10 + birds 0.035 + squid / baleen whales 0.01 |
| Norway pout | 0.35 | 0.307 | SMS 0.20 + spawning death (Sparholt et al. 2002) 0.10 + birds 0.007 |
| sprat | 0.021 | 0.40 | SMS 0.20 + birds 0.20 |
| blue whiting | 0.075 | 0.20 | stock M (not in SMS) |

- Birds are SMS 2013-22 bird M2 at the group J/B 0.417.
- The M1 stays flat: no stage package on this group.
- g is unchanged (P-paid): the change is a pure loss term, ~0.06 /yr less.
