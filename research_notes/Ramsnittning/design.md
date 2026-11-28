# Frame averaging of the policies - design

Status: built 2026-11-27 (section 312) as `train_gpu.py --frame-average none|8|4` (the user named the
values; C4 = `4`); `--orientations` removed. See `mareld_resume.txt` 312.6-312.8. Background: `mareld_resume.txt` 310.9-311; the fix111
assessment (frozen u550); research_notes/"Egen kurs som observation"/design.md sections 2 and 10.
Sandbox code: scratchpad `frameavg.py` (rollouts) and `fa_bench.py` (cost).

## 1. Why

Section 311's random orientations take the *payoff* away from a compass direction, but nothing removes a
direction preference the policy already has. fix111 (trained from scratch under `dihedral`) still moves
benthivores S 0.22-0.39 against N 0.01-0.04 in its own frame, and seals W 0.21-0.25. Each group's
outcome follows that preference against the asymmetric map. Mixed-frame tests: the benthivores' bed
classes follow their own frame, the seals need both themselves and their prey at identity, and the
porpoises follow their prey's frames. Stage 0 showed that the preference does not buy persistence.

Averaging the frozen u550 policies over the eight frames removed the clumping at once:

| frozen u550, 60x60 | plain (identity) | frame-averaged |
|---|---|---|
| unfished 10 yr, benthivore max cell / corner 10x10 share / Lloyd | 1.3-2.1 kt / 0.32-0.44 / 60-72 | 26-57 t / <= 0.02 / 3.5-3.9 |
| fished 3 yr, benthivore Lloyd / ring | 16-56 over the frames / 0.5-3.2 | 5.5-6.3 / 0.4 |
| fished 3 yr, porpoises / seals | 0.12-1.20 / 0.00-1.13 over the frames | 1.37-1.41 / 0.01-0.04 |

It also exposed two problems that the preference had been hiding (section 8).

## 2. What it is

Each tick, every decision maker's action distribution is the mean of its policy's distribution in the
eight D4 frames:

    p(a | o) = 1/8 sum_g  g^-1 . softmax_masked( pi( g . o ) )

`g . o` permutes each neighbour channel's four slots (policy slot d reads world neighbour g(d)), and
`g^-1` puts the four move logits back in the world frame before the move mask and the softmax. This is
the transform of section 311 (`lib/gpu/orientation.py`), applied to all eight frames at once instead of
one frame per world.

Properties:
- **Exactly D4-equivariant**, whatever the weights: rotating or mirroring the world rotates or mirrors
  the behaviour. A fixed compass preference cannot exist. Following an observed gradient survives
  unchanged, because it points the same way after the back-rotation in every frame.
- **Rest and the eat shares** are averaged as well (they depend on the order of the neighbour slots).
  Measured on u550, they shift by at most 0.008.
- **The move mask** (closed edges, `movement_speed` 0) is the world's, the same for all eight terms.
- **What the averaged policy is.** The averaged policy is the policy: training, the long-run probe, the
  viewer, `inference.py` and every diagnostic must run it averaged. A checkpoint trained with it, run
  without it, is another policy.

## 3. Cost (measured, `fa_bench.py`)

Setup: 30x30, 32 candidates (n_deltas 16, worlds 1), 2 x 24 tanh, frozen u550 weights, GPU otherwise
idle. Milliseconds per tick (best of three runs of 256 ticks). The runs drifted by 5-30 % between
sessions, so ratios are better than absolute values.

| variant | ms/tick | x plain graph |
|---|---|---|
| plain, CUDA graph (today) | 40.6-41.3 | 1.00 |
| plain, eager | 43.5-48.2 | 1.07-1.17 |
| 8 separate forward passes, eager | 91-121 | 2.25-2.93 |
| 8 frames stacked on the cell axis, eager / graph | 112-129 / 124-132 | 2.77-3.20 |
| **first layer folded (see below), eager / graph** | **79.5 / 86.9** | **1.92 / 2.10** |

The folded variant is the one to build. The first layer is linear, so the permutation can move from the
observations into the weights: `W1 (P_g o) = (W1 P_g) o`. The eight permuted copies of `W1` are stacked
into one matrix `[F, 8 H]`. The observations are read and normalised once, there is one matmul, and only
the small hidden layers run on eight times the cells. This is exact only if the normalisation commutes
with the permutation, so the obs statistics must be **symmetric**: the four slots of a neighbour channel
share one mean and one variance (pooled sums; section 4.3). In the benchmark the weight fold ran every
tick; built, it runs once per weight change (per update), so a little below 2x is the expectation.

Training today runs ~85 s per update (1460 scored ticks plus a 240-tick warm-up). With frame averaging,
expect ~150-170 s.

**Option C4 (rotations only, four frames):** removes every constant direction preference, since the
sum of a fixed vector over the four rotations is zero. It does not remove a handedness, a preference for
the left of a gradient over the right, which the reflections remove. Expected ~1.5x; not measured.

## 4. Implementation

1. **`lib/gpu/orientation.py`:** `fold_first_layer(weights0, tables, frames)` gives the stacked
   `[cand, D, F, n_frames * H]`. `symmetric_stats(mean, var, model)` averages each channel's four slots.
2. **`PolicyBank`:** `forward_frames(obs, folded, weights, biases)` returns `[n_frames, cand, D, N, A]`.
   The folded first layer is rebuilt in `RolloutRunner.set_weights` (once per update; in place, fixed
   shapes, so CUDA-graph safe).
3. **`RolloutRunner`:** `frame_average` mode. In `_tick`:
   - the obs sums for ARS-V2 are pooled over each channel's four slots, so the statistics stay symmetric;
   - normalise with the symmetric stats;
   - run `forward_frames`, gather the move logits by `move_tables`, and take the masked softmax per frame;
   - pass the mean into `action_probabilities`. Add a `from_probs` entry so the log/softmax round trip
     of the sandbox disappears; it put 1e-7 noise on each tick.
   The small-cell argmax, the unit merge and the foraging shares then act on the averaged distribution,
   as in the sandbox.
4. **Trainer and CLI:** `train_gpu.py --frame-average none|c4|d4` (default none). `gpu_run.json` and
   the checkpoint dict get `frame_average`, and the stored obs stats are symmetric. With frame averaging
   on, `--orientations` is redundant: the policy is invariant, so a frame changes nothing but the hashed
   draws. Refuse the combination, or ignore it with a warning.
5. **Everything that runs a policy:** `lib/gpu/inference.build_runner`, `warmup.settle`, the long-run
   and viewer probes (`training_progress`), `inference.py` on both engines, `tools/viability.py` and
   probes on trained runs, and `orientation_probe.py` (where the spread should then be ~0). They read
   `frame_average` from the checkpoint. The CPU engine's decision path (`ecosystem_env/decisions.py`)
   needs the same mean of eight masked softmaxes, since `inference.py --engine cpu` and the CPU mirror
   of the viewer use it. The CPU trainer (`train.py`) is out of scope.
6. **Start point conversion:** `tools/fold_frames.py SRC DST` writes a run's policies with symmetric
   obs stats and the `frame_average` flag (weights unchanged), for `--init-from`. Symmetrising the stats
   changes the policy slightly: on u550 (30x30, ~80 days, `fa_bench.py`) the group totals differed by
   up to 4 % from unsymmetrised averaging. Whether that matters over years is to be checked with the
   60x60 probes after conversion.

## 5. Tests (`tests/test_frame_average.py`)

- `none` is bitwise unchanged (rollout, trainer, inference).
- Folded == eight separate passes, to float precision, with symmetric stats.
- Equivariance: for random observations and weights, the averaged distribution of `g . o` equals the
  `g`-permuted distribution of `o`, for all eight `g`.
- Rest and eat shares are invariant under every `g`.
- Masked moves stay exactly 0.
- The pooled obs sums stay symmetric.
- CPU == GPU averaged decisions.
- A checkpoint with `frame_average` is run averaged by `inference.py` and the probes; one without it
  is not.

## 6. Decisions for the user

**A. D4 or C4.** D4 (8 frames, ~2x) removes direction preference and handedness. C4 (4 frames, ~1.5x)
removes direction preference only. Recommendation: D4. The cost difference is moderate, and a learned
handedness would be a new compass in disguise.

**B. Start point.** Convert fix111 (stopped at u614; section 4.6) and continue, or start fresh. The
converted u550 already has workable eat shares and the frozen tests above. Recommendation: continue
from converted fix111, with `--orientations none`.

**C. Before or after the seal question (section 8.1).** Frame averaging does not create the seals'
problem, it exposes it. Training will show it within a few hundred updates. Running the
library check first (the seals' potential ration at a field-like benthivore spread, no rollout) costs
little and tells you what to expect.

## 7. Acceptance after training

1. Fished 60x60, 3 and 10 years: benthivore bed classes against the field (0.31 / 0.44 / 0.19 / 0.06),
   trawl exposure, totals; whiting; seals and porpoises.
2. Unfished 10 years: no corner clump (max cell, corner share, Lloyd against the field's 3.1), the
   ring share against the area, and `walls.py`.
3. The long-run probe and the viability verdict, as usual.
4. The orientation probe as an exactness check: spread ~0, up to the engine's own non-equivariant
   parts (hashed encounter draws, argmax ties).

## 8. Known consequences (from the frozen tests)

1. **Seals.** With averaged u550 policies they die when fished (0.01-0.04 at year 3) and settle at 0.22
   unfished. They survived only where the benthivores were packed (identity-frame clumps, the wall band
   of stage 0). Persistence on the seals alone did not help. Open library question: can harbour seals
   meet their ration at a field-like benthivore spread? Judge it from the seals' biology (encounter a
   against dispersed prey, field rations), never by fitting a to survival.
   **Answered 2026-11-28 (`mareld_resume.txt` 312.9): yes.** At the field spread the seals' potential
   ration is 12.5 % BM/d (11-15 % with field patchiness), 1.87x the eat cost, against a field 4-6 %.
   In the averaged frozen runs the food where the seals stood (1.6-2.0x the cost) matched the plain run
   where they live. The deaths come from the frozen policy's time budget (eat share 0.56-0.62 against
   0.78), not from the library or the prey spread.
2. **Benthivores without fishing.** Spread out and with no K, they grow to ~3.4x in 10 unfished years,
   graze the epifauna to 0.04 and take whiting down to 0.16-0.20. Training worlds are unfished but only
   one year long. In inference, fishing is on. A finding about the unfished open population, not about
   the averaging.
3. **Depth placement.** The averaged u550 benthivores stand deep (< 100 m 0.19, 150-250 m 0.45-0.48,
   trawl 1.15-1.25x). Training with the depth input and no compass should improve that. If it does not,
   or if shallow-seeking benthivores pack along the shallow edges, randomised depth maps are next
   (shallow beds lie along the S and E edges and in three corners; ring < 100 m share 0.54 against
   0.21 inside).

## 9. Risks

- Cost: ~2x per update.
- The seals may collapse in training until 8.1 is resolved.
- ARS variance: each candidate's reward now averages a symmetric policy, and nothing else changes.
- A layout-neutral change (no new inputs), but a new policy class: the converted fix111 is a new
  starting point, not a continuation of the same model.
