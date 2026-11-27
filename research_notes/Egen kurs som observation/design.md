# Own heading as an observation - design

Status: design only, nothing built (2026-11-27). Background: `mareld_resume.txt` 310.9-311 and the
fix111 assessment (frozen u550, scratchpad `frameavg.py`; summarised in section 2).

## 1. Why

Under `--orientations dihedral` (section 311) every compass direction pays the same on average, yet the
fix111 policies still carry a strong fixed preference **in their own frame**. The benthivores' moves at
identity are S 0.22-0.39 against N 0.01-0.04, the seals' W 0.21-0.25, and the porpoises' E 0.07-0.12.
Rotation makes it arbitrary *which* direction a policy prefers. It does not make *having* one worthless.

The policies are memoryless: one tick's observation in, one action distribution out. A policy that wants
its biomass to keep travelling the same way for several ticks (leave an eaten bed, sweep for prey
patches, track a moving school) has exactly one way to say so: always prefer the same policy-frame
direction. This is a correlated random walk expressed as a compass bias, because the policy cannot
express "keep going the way I was going".

The fix is to give the policy that one piece of self-knowledge. With its own heading it can express
persistence in a form that rotates with the frame, so a compass bias is no longer needed to get it. An
animal knowing its own swimming direction is biology, not an action hack: no reward term and no forced
persistence, only an input.

## 2. Evidence so far (frozen fix111 u550, 60x60; scratchpad `frameavg.py`, `mx_*.log`)

- **Frame averaging.** Each tick's action distribution is the mean over the eight D4 frames, which makes
  it exactly equivariant. Unfished over 10 years the NE-corner clump is gone (max cell 26-57 t against
  1.3-2.1 kt, Lloyd 3.5-3.9 against 60-72). Fished over 3 years the seals die in every seed (0.01-0.04):
  their prey finding *is* the bias. The averaging shifts the eat shares by at most 0.008, so it changes
  the moves only.
- **Mixed frames.** One group's frame is changed while the others stay put. The benthivores' bed classes
  follow their own frame against the map (< 100 m: 0.03 when only they are rotated, 0.27-0.29 when only
  the others are). The seals need both themselves and their prey at identity. The porpoises follow the
  others' frames (prey placement). Rotating every group together keeps the between-species directions
  and still changes the outcome, so a shared between-species compass is **not** the main mechanism.
  What drives the outcome is each group's own-frame bias acting on an asymmetric map (shallow beds along
  the S and E edges and in three corners; entry edges W/NW).
- **Not yet shown:** that persistence is what the bias buys (mechanism 1, section 1). Neutral drift of
  an untrained asymmetry is the alternative. Stage 0 (section 6) tests it before anything is built.

## 3. The observation

For each decision maker and cell, four inputs `h_N, h_E, h_S, h_W`: the share of the cell's biomass that
arrived **moving north / east / south / west** in the previous tick's movement step:

    h_d(c) = (tonnes that entered c moving in direction d) / B(c),   0 <= sum_d h_d <= 1

`1 - sum_d h_d` is the share that stayed (rest or eat) or entered without a direction.

- **Stage 1: one-tick memory (lambda = 0).** The shares are recomputed every movement step from that
  step's per-direction outflow `b_out` (GPU `TensorEcosystem.movement`). The inflow moving `d` into
  cell `c` is `b_out[:, :, d]` taken from the neighbour on the opposite side, `neighbors[(d + 2) % 4]`.
  This is the same transfer `_settle` makes, where "the second quantity follows linearly". Run `_settle`
  with a passenger equal to the one direction's outflow and stayers 0, and divide by `b_total`. The
  state is one buffer `[E, D, 4, C]` per runner. It needs no loss bookkeeping: predation, M1, fishing,
  growth and the exchange act on B and leave the shares to the next movement step.
- **Stage 2, only if stage 1 is too short: heading memory.** Each tonne carries a heading that a pause
  keeps with retention `lambda_s` per tick (moving sets it to the move's direction). The shares then
  ride along with biomass like the reserve or J (passenger quantities in `_settle`, kept pro rata
  through every loss and gain). A library value per DM (`heading_retention`, default 0) should come
  from the turning-rate evidence behind the encounter rule's correlated random walk (section 275).
  Unmeasured for now, so stage 1 stays at 0.

Edge cases (stage 1):
- Biomass that re-enters over an edge (mammals, `--migration on`), imported recruits or immigrants
  (open pools, `recruit_import`), and spawned or re-anchored worlds count as **no heading**.
- Unit merges and cancellations of the split threshold (section 159) use the settled transfer, so the
  shares describe what actually arrived.
- A cell with `B = 0` reads 0.
- The warm-up builds the buffer like any rollout; tick 0 of a world is all zeros.

**Placement in the layout:** four own-cell inputs per observing DM, appended **last**, after the depth
block (section 311). Own state needs no encounter draw (the draw is for other groups, section 275), and
there are no neighbour slots. A manifest switch, `simulation_settings.heading_observation: {enabled,
observers}`, copies `depth_observation`: absent observers = every DM, and zooplankton can be left out
since its moves are masked.

**Orientation:** the four inputs are a direction channel and must rotate with the frame. Policy slot `d`
reads world heading `g(d)`, exactly as for a neighbour channel. `orientation.feature_tables` today finds
slots by cell offset (`neighbour_slots`), so the heading block has to be registered explicitly. Then
`transform_policies`, the orientation probe and the training gather cover it automatically.

## 4. What it allows and what it predicts

With `h`, rules such as "keep moving `d` while `h_d` is high", "turn back when the bed is poor" and
"stop when food is found" are D4-equivariant. They pay in every frame, while a fixed bias pays only on
average. Under `dihedral`, ARS then has a strictly better route to persistence than the bias. Nothing
forces it to give up the bias, though, because a bias already gives unconditional persistence and the
run may be stuck near it. Hence the measurements in section 7, and the option in 5.B.

It is a population-level heading: a cell holds arrivals and stayers, and the policy sets one distribution
for all of them. Persistence therefore shows as flow ("cells receiving from the west send east"), a
local travelling wave, not individual tracks. That is the resolution the model has.

## 5. Decisions for the user

**A. Memory length.** Stage 1 (lambda 0) first. It is nearly stateless, cheap and cannot misbook mass.
Stage 2 only if the probes show persistence breaking at pauses (benthivores eat 70-80 % of the tick).

**B. Training-time frame averaging (optional, `--frame-average`).** The mean of the eight frames'
masked softmax per tick, as in `frameavg.py`. It makes the policy exactly equivariant, so no bias can
exist at all and the heading becomes the only source of persistence. Cost: eight policy forward passes
per tick instead of one, to be measured (the decision is a small part of the tick). A guarantee
instead of a hope. Recommendation: build the heading first, train with `dihedral`, and track the bias
index (section 7). Add frame averaging if the index does not fall within a few hundred updates.

**C. Start point.** Pad fix111 (zero columns for the new inputs, behaviour identical at the start; a
generalised `tools/pad_depth_inputs.py`), or start fresh. A padded run starts *on* the bias and may stay
there; a fresh run with frame averaging cannot have one. Recommendation: fresh with B, or padded without
B, depending on B.

## 6. Stage 0: a sandboxed test before building (frozen u550, `frameavg.py`)

Is persistence what the bias buys? On the frame-averaged u550 (no compass possible), add hand-made
persistence: move a share `kappa` of each cell's averaged move mass onto the cell's arrival direction
`h` (computed in the script from the previous tick's action probabilities and biomass, as in section 3),
for `kappa` in {0, 0.3, 0.6}. Fished 3 years and unfished 10 years, seeds 123 and 1.
- If the seals survive and the benthivores move without clumping at `kappa > 0`, persistence is the
  missing ingredient and the heading observation is worth building.
- If not, the bias carries something other than persistence, and this design does not address it.

This is a diagnostic of the hypothesis, never a behaviour for the model (behaviour must be learned).

## 7. Acceptance after training

1. **Bias index** per checkpoint: total-variation distance between the identity frame's and the
   frame-averaged move shares, biomass-weighted (`frameavg.py`). Today benthivores ~0.3, seals ~0.25.
   Target: falling towards 0.
2. **Persistence index**: P(move d | h_d high) / P(move d). Above 1 shows the heading is used.
3. **Travel consistency** across the eight frames of the orientation probe, |mean| / rms of the
   policy-frame travel. Today 0.55-0.73; eight random directions give ~0.35.
4. The 311 acceptance: orientation-probe spread (bed classes +-0.05, totals +-5 %, seals alive in every
   frame), unfished 10-year clump and wall tests, fished bed classes against the field.

## 8. Implementation points

1. GPU (`lib/gpu/ecosystem.py`): `movement` returns the per-direction arrival shares (passenger settle,
   or one batched settle over the four directions). The runner keeps `heading` `[E, D, 4, C]` and passes
   it to `observations`. CUDA-graph safe: in place, fixed shapes.
2. CPU (`lib/environments/ecosystem_env/movement.py`, `observations.py`): the same shares from
   `_transfer_to_neighbours`, and the same layout. Both engines, float-equal.
3. Layout and loader: `lib/world/heading_observation.py` (settings, observers, in_dim). Checkpoints
   without it are refused, as for depth. Padding tool. FG editor Project Info row.
4. `orientation.feature_tables`: register the heading block as a direction channel.
5. Tests: off = bitwise unchanged; shares in [0, 1] summing to <= 1; a hand-checked 3x3 move; CPU ==
   GPU; D4 equivariance (rotated world + rotated policy = same trajectory statistics); padded checkpoint
   == original; re-entry and imports give no heading.

## 9. Risks

- It may not be used. If ARS keeps the bias, the input is dead weight (5.B is the remedy).
- Flow-following can create travelling fronts that run into walls: the heading says "keep going", and
  the wall's off-grid zeros must still teach "turn". Edge starts (308) keep the wall in training.
- One more layout change: fix111 and older checkpoints need padding.

## 10. Stage 0 result (2026-11-27, frozen u550, scratchpad `frameavg.py --kappa`, `s0_*.log`)

Persistence put on the frame-averaged policies (no compass possible). Variant "cell": the whole cell's
move mass is moved, by the share kappa, onto its inflow direction h / sum h. This is what a policy
reading h could do. The weaker variant, where only the arrivals' share is moved, barely changed the
alignment (0.26 -> 0.27-0.41, isotropic 0.25) and was dropped.

| run | seals | benthivores | benthivores in outer ring (7 % of area) | whiting |
|---|---|---|---|---|
| kappa 0, fished 3 yr (seeds 123 / 1 / 2) | 0.01-0.04 | 0.74-0.78 | 0.4x area | 0.73-0.77 |
| kappa 0.5, fished 3 yr | 0.01-0.03 | 0.73-0.74 | 0.7-0.8x | 0.64-0.67 |
| kappa 1, all groups, fished 3 yr | 1.33-1.37 | 0.51-0.61 | 0.81-0.93 of the biomass | 1.45-1.51 |
| kappa 1, all groups, unfished 10 yr | 2.70-2.88 | 0.60-0.69 | 0.70-0.75 of the biomass | 2.39-2.40 |
| kappa 0.5, unfished 10 yr | 0.07-0.14 | 3.35-3.44 | ~1x | 0.12-0.16 |
| **kappa 1, seals only**, fished 3 yr | **0.01-0.03** | 0.74-0.80 | 0.4x | 0.73-0.78 |

- At kappa 0.5 inflow from several sides cancels (benthivore alignment 0.27-0.28): no coherent flow.
- At kappa 1 the benthivores run into the walls during the 60-day warm-up (58-73 % in the outer ring at
  day 0) and travel along them for the rest of the run. That is the risk of section 9: a hand-made
  "keep going" cannot learn to turn.
- The seals survive at kappa 1 only when the **benthivores** also persist and pack along the walls.
  With persistence on the seals alone they die as fast as without it. **Persistence is not what the
  seals' bias buys.** Their success follows the concentration of their main prey (64 % of the diet):
  packed benthivores (identity frame, ring 2.3x; kappa 1, wall band) feed them, and a spread at Lloyd
  ~5.5 (frame-averaged, above the field's 3.1) does not.

Verdict by the criterion of section 6: not confirmed. Own heading would let a policy persist without a
compass, but this test does not show that persistence is what the bias carries. For the seals it is
not. For the benthivores, persistence without a learned turn is a wall trap. The open question has
moved: whether the seals can feed at a field-like benthivore spread at all (a library question, the
seals' encounter a against dispersed prey, to be judged with biology, not by fit). This design stays
unbuilt until that is answered.
