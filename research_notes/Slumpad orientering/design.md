# Random orientation of the training worlds - design

Status: built 2026-11-27 (section 311): `--orientations` and `simulation_settings.depth_observation`, see `mareld_resume.txt` 311. `--orientations` was removed in section 312 (replaced by `--frame-average`: random frames took away the payoff of a compass preference but not the preference; research_notes/Ramsnittning). Background: `mareld_resume.txt` sections 310.8-310.10.

## 1. Why

Section 310.9's mirror test (frozen fix110 u2050, 60x60) showed that the benthivores' west drift is a
learned **absolute direction**: with every policy mirrored east-west (which is the same as the original
policies in a mirrored world) the group drifts east and packs on the east wall. Mirroring only the
benthivores' policy flips the drift too. Every training world has the same map orientation, so "go west
when dense" is a usable map memory during a 30x30 training year, and nothing in training separates it
from following what the fish observe.

Section 310.10's orientation probe (below) shows that compass direction carries much more than the drift.
Today's policies use it for **depth placement** and the seals use it to **survive**.

## 2. Orientation probe of today's policies (310.10)

Frozen u2050, 60x60, seed 123, 3 years. Every decision maker's policy is put in one of the eight square
symmetries (D4) by permuting its four neighbour slots per channel and its four move logits
(scratchpad `mirror.py`, `ORIENT`). Checks: mirroring twice and rotating four times reproduce the
control exactly (max difference 0.0).

Fished (inference maps):

| frame | benthivores y1 / y2 / y3 | bed classes <100 / 100-150 / 150-250 / >=250 m | Lloyd | trawl x mean | seals y3 |
|---|---|---|---|---|---|
| identity | 0.85 / 0.74 / 0.66 | 0.00 / 0.09 / 0.69 / 0.22 | 19 | 1.61 | 0.96 |
| r1 (90 deg) | 0.95 / 0.88 / 0.88 | 0.13 / 0.30 / 0.32 / 0.25 | 43 | 0.91 | 0.07 |
| r2 (180 deg) | 1.02 / 0.98 / 0.95 | 0.38 / 0.37 / 0.25 / 0.00 | 39 | 0.62 | 1.07 |
| r3 (270 deg) | 1.00 / 0.92 / 0.88 | 0.53 / 0.21 / 0.11 / 0.16 | 43 | 0.86 | 0.51 |
| f0 (E-W) | 1.01 / 0.96 / 0.89 | 0.05 / 0.31 / 0.44 / 0.20 | 21 | 1.09 | 0.87 |
| f1 | 1.03 / 1.00 / 0.95 | 0.33 / 0.41 / 0.26 / 0.00 | 39 | 0.69 | 0.54 |
| f2 (N-S) | 1.02 / 0.93 / 0.78 | 0.42 / 0.30 / 0.22 / 0.06 | 58 | 0.89 | 0.89 |
| f3 | 0.87 / 0.78 / 0.71 | 0.01 / 0.15 / 0.59 / 0.25 | 21 | 1.52 | 0.00 |
| field (GOV) | - | 0.31 / 0.44 / 0.19 / 0.06 | 3.1 | 0.77 at field classes | - |

Unfished, the same pattern: benthivores at year 3 1.00-1.59; <100 m share 0.02 (identity) to 0.50;
Lloyd 19 (identity) to 108; seals at year 3 0.00-1.13 (0.00 in f3, 0.06 in r1).

What this says:
- The deep placement on the trawl grounds (150-250 m, the inverted depth placement of 298.1 / 308.4 /
  310.6) is largely a compass memory. In four of seven other frames the benthivores stand on shallow
  beds near the field shares, their trawl exposure falls from 1.6x to 0.6-0.9x, and the fished 3-year
  decline nearly disappears (0.88-0.95 against 0.66).
- The benthivores clump more in unfamiliar frames (Lloyd 39-108 against 19), and the seals die in two
  frames: their prey finding is compass-coded as well.
- The policies have no depth input. The box's depth runs mainly north-south, so compass direction is
  today the only depth cue they have.

These are frozen policies in a frame they were never trained in. They show what is coded as a
direction. They do not show what a policy trained without that cue would do.

## 3. Mechanism: transform the policy's frame, not the world

The engine stays untouched. Each training world `w` gets an element `g_w` of D4, a permutation of the
directions N0, E1, S2, W3: rotations `d -> (d + k) % 4` and reflections `d -> (k - d) % 4`, `k = 0..3`.
The policy acts in its own frame:

- **Input:** policy slot `d` of each channel reads the world neighbour `g(d)`. Per DM this is one index
  map over the feature axis, `obs_policy[..., f] = obs_world[..., perm[f]]`, built once from the tensor
  engine's `obs_indices` at an inner cell (each channel's four neighbour slots by their cell offset
  -W, +1, +W, -1; every other feature maps to itself). Every DM today has exactly four slots per
  neighbour channel (`mirror.py`'s assert).
- **Output:** policy move `d` executes world move `g(d)`, so `world_logit[g(d)] = policy_logit[d]`. The
  permutation is applied to logits 0-3 before `action_probabilities`, so the move mask (closed edges,
  zooplankton speed 0) and the softmax act in the world frame. Rest and the eat logits are untouched.

This trains the policy in `g_w^-1(W)`, the world seen rotated or mirrored, without transforming a single
map. Depth, K, the recruit and krill depth shapes, impact maps, the open-pool entry edges (W and NW), the
currents (E/S, plankton only) and the closed-edge rules all come along. A policy that prefers a fixed
compass direction then gains nothing on average over the eight frames. A policy that follows its own
readings (prey, predators, the off-grid zeros at an edge) gains in every frame. Any grid shape works.
The equivalence with a rotated world holds exactly where the engine is D4-equivariant. Where it is not
(encounter uniforms hashed per world-frame region, argmax ties in the unit merge), the rotated frame is
statistically equivalent, which is enough: the point is only that the policy's notion of "west" changes
per world.

Implementation points:
1. `lib/gpu/orientation.py`: the eight elements, `feature_permutation(model, g)` -> [D, F] long, and
   `move_permutation(g)` -> [4] long; identity = `arange`.
2. `RolloutRunner`: persistent buffers `obs_perm` [E, D, F] and `move_perm` [E, 4] (in-place, since
   ticks run as captured CUDA graphs), set in `reset(..., orientation=None)` (None = identity). In
   `_tick`, right after `m.observations(...)`: gather the features. The obs sums for ARS-V2 and the
   normalisation then act in the policy frame, so the four neighbour slots' statistics pool over the
   frames. After the logits reshape: gather logits 0-3 by the inverse move permutation.
3. Trainer: an orientation per world, `world_orientation` [worlds], drawn in `refresh_worlds`. The warm-up
   (`warm_runner`, E = worlds) and the scored rollout (E = candidates x worlds, index
   `candidate * worlds + world`) both use it, so every plus/minus pair sees the same frame (CRN). With
   `--worlds 1`, cycle instead of drawing: a shuffled order of the eight per block of eight updates, so
   every frame is met equally often. The edge starts, depleted patches and spawn mix stay in the world
   frame: they are world state, not orientation.
4. CLI: `train_gpu.py --orientations none|flips|dihedral` (default none). `flips` = {identity, E-W,
   N-S, 180 deg}, `dihedral` = all eight. Startup line, `gpu_run.json` key, `training.jsonl`
   `orientations` (per world, an index 0-7).
5. Probes, the viewer and `inference.py` stay at identity. A policy trained under `dihedral` should not
   care which frame it is in, and the orientation probe measures how far that holds.
6. The CPU trainer (`train.py`) is out of scope.

Cost: two gathers per tick, on [E, D, C, F] and [E, D, C, 4]; expected below 2 % of the tick, to be
measured.

## 4. Decisions for the user

**A. Which group of frames.** `dihedral` (8) removes every compass cue, including north-south.
`flips` keeps less symmetry but costs the same. Recommendation: `dihedral`. 310.10 shows the depth
placement is coded along north-south as well, and a 90-degree rotation is as cheap as a flip.

**B. A depth observation.** With every compass cue gone, the policies have no way to tell bed depth
except through proxies: prey density (K by depth), predator readings, and the recruits over
< 100 m beds in the juvenile channel. Fish do sense depth (hydrostatic pressure; the field placement by
bed depth is real behaviour). Options:
- B0: none. Placement by bed depth must emerge from the proxies. No layout change, checkpoints valid,
  fix110 can be resumed.
- B1: one new own-cell channel, the cell's bed depth (static, from `maps/depth.npz`), with its four
  neighbour slots, which rotate with the frame like every other channel. A layout change: today's
  checkpoints are invalid by the loader's rules. A conversion that pads a zero first-layer column (and
  starts that feature's obs statistics from the depth map) would keep the trained behaviour as a start;
  that is a choice of starting point, not of model.

Recommendation: B1. Under B0 the policies lose their only depth cue (310.10). Nothing guarantees that
the proxies carry the field's depth placement, and a fish that senses depth is biology, not an action
hack. The decision changes the observation layout, so it is the user's.

**C. Resume or fresh run.** Under B0, fix110 can be resumed. Expect a large transient: in unfamiliar
frames today's seals die in 2 of 7 and the benthivores clump at Lloyd 40-108. At lr 0.015 this may take
many hundreds of updates. Under B1, start fresh, or from padded fix110 weights.

## 5. Tests (`tests/test_orientations.py`)

- The identity orientation is bitwise unchanged (rollout and trainer, CPU-free tensor path).
- Group: every element is a permutation, `r1^4 = id`, `f_k o f_k = id`, composition is closed.
- Runtime gather == weight transform: for random observations and a policy, permuting features and
  logits at runtime gives the same logits as `mirror.py`'s permuted weights and obs statistics.
- The plus and minus candidates of a world share its orientation, and the warm-up uses it as well.
- The obs sums are accumulated after the permutation.
- Masked moves stay masked in the world frame (an edge cell never gets a move over the closed edge,
  whatever the frame).
- `--orientations none` leaves `training.jsonl` and every draw unchanged.

## 6. Acceptance after training

1. Orientation probe of the trained checkpoint, all eight frames, 60x60, fished and unfished, 3 years:
   the spread across frames of the benthivores' bed-class shares (target within +-0.05), year-3 totals
   (within +-5 %), Lloyd, the seals' year-3 ratio, and the centre of mass's direction of travel. Today's
   spread is the baseline: <100 m 0.00-0.53, seals 0.00-1.07.
2. `walls.py` on the unfished 10-year runs and the dense start (308.11): no preferred wall (west band
   against east band). Packing on some wall may remain. With all but the benthivores mirrored, part of
   the drift followed the other groups' positions (310.9), and the food-driven corner packing of
   310.8 is a separate mechanism.
3. Fished 60x60, one and ten years: bed-class shares against the field
   (0.31 / 0.44 / 0.19 / 0.06), trawl exposure, the benthivores' 10-year total (today 0.30),
   whiting and seals.
4. The long-run probe and the viability verdict as usual.

## 7. Risks

- Lost map knowledge: today's seals and benthivore placement lean on it. Under B0 a worse placement is
  possible until the proxies are learned.
- Variance: with one world per update, each update's gradient is one frame's. Cycling through the
  frames evens it out over eight updates. Several worlds per update would do it within one update, at
  that many times the cost.
- Real asymmetries in the box (the open-pool entry edges in the west and north-west) can no longer be
  learned as directions. They have to be read from the observations, which is what they should be.
