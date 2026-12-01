# Handling (bite-rate) ceiling on bed prey: synthesis (B2; 2026-12-01, resume 333)

Question (user: "Ja, starta det"): can a handling ceiling below the digestive Cmax - many few-mg cropped parts
(arm tips, siphon tips, polychaete parts) needing thousands of bites a day - hold the benthivores' intake at the
field level (0.1-0.5 of Cmax) independently of prey density? Research only; nothing in the library, code, tests or
AGENTS.md changed. Parts: `literature.md` (handling times, bite masses; agent), `stomach_parts.md` (parts share in
ICES / DAPSTOM stomachs; agent), my `scripts/model_effect.py`, `scripts/infauna_k.py`. Grades as in the parts.

## What the model needs [D]
Fixed attack and shared handling: a factor k on the infauna pair's h lowers the whole intake (infauna 0.42-0.66 of
the bed encounters): k 1.5 -> 0.76-0.83 of today, 2 -> 0.61-0.71, 3 -> 0.44-0.55 (`model_effect_stdout.txt`).
The potential is 1.89x the field ration, so k ~2-3 on the WHOLE infauna pair would be needed.

## What the field gives
- Handling per item measured at 2.6-6.8 s (15 C, 10-18 cm flatfish on worms; Holmes 1979 [F]), ~3.5-14 s at
  7.4 C with a judged Q10; bite masses: arm tip 2 mg (Duineveld 1986 [A]), siphon tips 0.2-15 mg rising with fish
  size and levelling off, lugworm tail nip ~21-37 mg [D]. The old 3 s / 2 mg judgement stands.
- Parts share of bed-prey mass: plaice 0.53 (0.88 with bivalve tissue) in the box (61 stomachs, 180 g fish);
  cod < 0.01 (75 % decapods); long rough dab none; haddock (largest member, 0.386) unresolved 0.005-0.64.
  Group, biomass-weighted: 0.02-0.03, 0.17 if haddock's brittle stars are arms [J], max 0.32.
- A 180-g plaice handles 1-3 h/d: not binding. Handling binds only for a >= 1 kg fish living on 2-mg parts, and the
  large member (cod) does not crop.

## Result [D/J]
Effective k on the infauna pair (`infauna_k_stdout.txt`): 1.00-1.09 for 0.1-0.5 kg fish at any parts share and a
half-day foraging window; 1.2-3.2 only for 2 kg fish with fixed 2-mg bites, a half-day window and the high parts
shares - a combination the stomachs do not show (the croppers are small, the large fish do not crop).
A handling ceiling caps the cropped PART of the diet (a cropping specialist's intake), not the group's ration.
It is not the B2 mechanism for the field level. Not applied.

## Left for B2 (judgement)
The field level below Cmax is still unexplained by a measured, density-independent mechanism: time budget, sleep
/ rest and recovery (325-330), feeding windows (331), field functional response (332) and handling (333) are out.
Remaining candidates: risk (predator cue cut cod intake to 0.22-0.44 in the lab, Persson 2012), the lab Cmax
itself for wild fish (aerobic scope kept free, 330: benthivores 0.55-0.95), and prey activity / exposure windows.
