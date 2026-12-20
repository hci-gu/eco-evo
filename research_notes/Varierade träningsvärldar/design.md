# Training worlds with varied water temperature and outside densities (design, 2026-12-17)

User, 2026-12-17: training worlds should have different temperatures and outside densities. The ranges are a
scenario envelope, not field spans: they must cover hypothetical temperatures and densities too.

**Built 2026-12-17** with option A and the recommendations of section 9 (resume 403.4-403.5). No pad tool: fix132
trains from scratch. The envelope check (7.2) and the trainings (7.3-7.5) are not run. Section 7.3's control assumed --init-from; with fix132 from
scratch, a fix132-against-fix130 comparison mixes three things (the new input, the variation, a fresh start).
Attributing an effect to the variation would need a second from-scratch run with both shares at 0.

## 1. Today

- **Temperature.** Every training world has today's monthly layer temperatures.
  - The shift exists only at inference: `inference.py --temperature-shift` and the viewer slider, section 376,
    `interactions.set_temperature_shift`, limit +-5 C (`temperature.SHIFT_LIMIT`).
  - No observation channel carries temperature (section 143).
- **Outside densities.** Every training world has the library's targets.
  - `open_pool.set_outside_scale` (section 366) is inference only ("Training never sets it").
  - The start totals are drawn from the manifest ranges, but an exchange group returns to its outside level within days
    to a month. The e-folding times are about 9 d for porpoises, 10 d for planktivore adults and mackerel, 18 d for krill
    and 30 d for the water column (366).
  - In a training episode of 1460 ticks (one year, fix131) the policies therefore meet one level of these groups.
- **Consequence.** A scenario with a shift or a changed outside stock asks frozen policies to act in conditions they
  never trained in.
  - Where that matters most is known for the zooplankton. With it on the ideal-free rule instead of its policy, the +3 C
    answer was zooplankton x0.49 against x0.90 and phytoplankton x0.39 against x0.59 (386.2). The plankton chain's
    warm response hangs on a grazing restraint learned at today's temperature.
  - For the fish the effect inside +-3 C is small: they move only beyond about +-3 C in 3 years (376).
- **fix131 settings.** It trains with `--worlds 1`, `--worlds-refresh iteration`, `--crop 30x30`, a 60 d warm-up and
  1460 ticks. Each update therefore sees ONE world, shared by all 32 candidates.

## 2. What varies (step 1)

- **Temperature shift s.** One value per world, the same for every layer and every group. Envelope: -5 to +5 C, the
  engine's limit.
- **Outside scale k_g.** One value per world for each group with an outside density: planktivore adults, water column,
  mackerel, porpoises, krill.
  - It scales the target T (an open pool) or the migrating total (a staged group's adults).
  - Season, arrival fill and exchange rate are unchanged, exactly as `set_outside_scale` does.
  - Envelope: 0.25 to 4x.
- **Not in step 1:**
  - **k = 0 (a group absent).** A group whose biomass goes to zero has a constant or undefined log-energy reward. With
    one world per update its sigma_f is then 0. How the trainer handles that must be checked before absence is drawn.
    The viewer slider reaches 0, so 0 to 0.25 stays extrapolation until then.
  - **Recruit and adult imports of the open populations** (benthivores, whiting, planktivore J). They act over years,
    and the start ranges plus the warm-up re-anchoring already vary the demersal levels within an episode. Step 2, with
    the same mechanism, if wanted.

## 3. The draw

- **It belongs to the world**, like `world_light_start` (section 150): every +/- pair evaluated on a world sees the
  same s and k. Drawn per candidate it would make the pairs' reward levels differ by condition, as the per-pair
  season once did (98-99 % of the between-pair variance).
- **It is a pure function of (seed, world key)**, like `window_for` (354), so a resume draws the same worlds.
- **Share flags** follow the pattern of `--edge-starts` and `--depleted-beds` (default 0 = off, checkpoints stay
  valid):
  - `--climate-share P`: in that share of the worlds s is drawn uniformly over [-5, +5]; elsewhere s = 0.
  - `--outside-share P`: in that share of the worlds each exchange group draws its own k, log-uniform over
    [0.25, 4] and independent of the other groups (so herring low with mackerel high occurs); elsewhere k = 1.
  - Suggested: 0.5 each, drawn independently, so about a quarter of the worlds are exactly today.
  - A uniform draw everywhere would put almost no world at today's climate, the state every scenario is compared with.
  - Envelope bounds as flags too: `--climate-range -5 5` and `--outside-range 0.25 4`.
- **CLI flags, not library or manifest keys.** A running train_gpu probe reloads the library (memory note), and this is
  training-world design, not biology.
- **Start state:** an exchange group's start total is multiplied by its k (a staged group's adults only; J and each
  cell's fill kept), as the inference restart does (366.2), so the world opens without the exchange's transient. The
  60 d warm-up then runs under the drawn conditions. 60 d is only two e-foldings for the water column, so the start
  scaling is needed for it.
- **Records:**
  - `training.jsonl` gets `climate: {shift, outside: {fid: k}}` per update.
  - `trainer.pth` and `config.json` keep the flags; a resume with other flags is refused (as `--crop`).
- **Gradient noise.** With one world per update the condition changes between updates, not within one. The ARS step
  still sees a paired comparison, but the reward level and its spread change from update to update.
  - Measure before deciding on `--worlds`: per group sigma_f and reward_std over 50 updates with and without the
    variation (training.jsonl has both).
  - Raising `--worlds` costs linearly in time; keep 1 unless that measurement says otherwise.

## 4. Engine: one factor per world and group

- **Temperature.** At shift s every Q10 table of a group is exactly its base table x q10^(s/10). This holds for:
  - the metabolism table, in both the `annual_mean` and the fixed t_ref branch, because the normaliser is anchored at
    today's climate (376);
  - ingestion (181) and growth (183);
  - the grazing NDMs' table (`_grazer_temperature`).
  - Checked numerically on the formulas for q10 1.5-3.0, both t_ref forms and s -5 to +5: largest relative deviation
    6.7e-16.
- **So no table needs a world dimension.**
  - An [E, G] buffer per table kind, filled in `refresh_worlds`, multiplies the table row where it is indexed
    (`metabolism_temp[light_index]` and the other three).
  - A group without that q10 gets 1.
  - Factor 1 is bit-identical to today. Any other factor equals `set_temperature_shift` within float32 rounding.
- **Outside scale.** Also one scalar per (world, group), multiplying the open target and the migrating total where
  they are read (today `open_target`, refreshed in place by `refresh_open_targets`). The group list is
  `open_pool.outside_groups(env)`, not hard-coded names.
- **Crop training (354).** fix131 trains with `--crop 30x30`, and `window_swap.adopt` rewrites the static tensors each
  world epoch and refuses any non-tensor difference. The per-world factors live outside the adopted tensors and are
  applied after the adopt. A build test runs with crop on.
- **CPU engine.** It does not train with this, so it needs no world factors. It keeps `set_temperature_shift` and
  `set_outside_scale` and must give the same tick as a GPU world with the same s and k (a test).

## 5. Observation: the water temperature

Without a temperature input a policy can only learn one behaviour for the whole envelope. That compromise grows with
the envelope: one behaviour for -1 to +1 C is plausible, one for -5 to +5 C hardly. Fish and copepods sense
temperature, so an input is a sense the animals have, not an information leak.

**Options for what the slot shows:**
- **A (recommended): the group's own layer temperature this tick**, deg C / 10: the monthly layer table at the tick
  plus s.
  - It is what the animal senses, and the quantity its costs and intake depend on.
  - It is NOT shift-only information. Light is the same in March and September; the temperature is not (the sea
    lags the sun). So at s = 0 too the slot gives each observer a season-phase cue it lacks today. The planktivores
    have part of one through the set-point room (271).
  - It is a physical sense, not a season-keyed switch, but it is a new cue in unvaried worlds as well. Whether to add
    it is the user's call (decision 1).
- **B: the shift s itself.** Clean, but it is a scenario knob, not a sense. A fish cannot tell "+3 C" from a warm
  month.

**Design details:**
- **Observers:** the groups with a temperature layer: zooplankton, planktivores, benthivores, water column, whiting
  and mackerel.
  - Porpoises and seals have no layer (no metabolism_q10; endotherms), and nothing of their own depends on it. Giving
    them a layer only for the sense would invent a value.
  - They are left out in step 1; their prey's response is visible to them through the prey channels.
  - This departs from one convention for all groups, so it is the user's choice.
- **Manifest:** `simulation_settings.temperature_observation: {enabled, observers}`, as the depth observation's block
  (311). The loader refuses it without `temperature`. FG editor Project Info.
- **Layout:** one slot, uniform over the grid (no neighbour slots), appended LAST after the depth block, so the padding
  only appends.
  - Uniform means it is invariant under the D4 frames. It is pooled like the light slot (`pool_stats`), not as a
    four-slot channel.
- **Engines:**
  - CPU `observations.build_observation_batch` reads `env.temperature_shift`.
  - GPU: the observation bank reads a per-tick layer table (deg C, period x N_dm) plus the world's s.
- **Checkpoints:** the layout changes, so old checkpoints are refused.
  - A pad tool (generalising `tools/pad_depth_inputs.py`) appends one zero first-layer column and neutral obs stats.
    The padded policy acts exactly as before (a test), and `train_gpu.py --init-from` starts from it.
- **Inference must feed it:**
  - `--temperature-shift` and the viewer's slider (live as well) change the slot, so a scenario's shift reaches the
    policies.
  - Probes, the viewer and the warm-up build it as the trainer does.

## 6. What "temperature" means in this model (scope)

- **A shift changes only the Q10 rates:**
  - metabolism, ingestion and growth of the six groups with a layer;
  - microzooplankton grazing.
- **It does not change:**
  - phytoplankton growth;
  - the nutrient supply;
  - stratification and the mixed layer;
  - the krill and plankton seasons;
  - the mammals;
  - any species' distribution outside the box.
- **One shift for every layer and month** is an assumption: real warming is uneven by depth and season.
- **The Q10 forms have no thermal optimum and no upper limit.**
  - At +5 C the policies learn behaviour in a world whose physiology is extrapolated exponentially.
  - Training can cover the envelope; it cannot make the mechanics valid there.
  - Results near the edges are to be read with that reservation. Whether to add thermal limits is a separate
    question (not proposed here).
- **Outside densities move only the box's level of the exchange groups.** Season, arrival fill and exchange rate stay
  today's.

## 7. Checks and criterion (to be fixed in CRITERION.md before any result)

1. **Build tests:**
   - A GPU world at (s, k) equals a CPU world with `set_temperature_shift(s)` and `set_outside_scale(k)` (float noise).
   - Factor 1 is bit-identical to today.
   - Two candidates on one world see the same draw.
   - The draw reproduces on resume.
   - A padded checkpoint acts exactly as before.
   - The slot is frame-invariant.
   - Crop on: a swapped window keeps the drawn factors.
   - The full pytest suite and a 1-generation training run.
2. **Envelope check with frozen policies** (the base checkpoint, 1 year at 60x60, 3 seeds). `inference.py` has
   `--temperature-shift` but no headless outside-scale flag (only the viewer sliders), so the check uses a scratch
   runner that calls `set_outside_scale`, as `closed_run.py` does for effort:
   - Cases:
     - s = -5 and s = +5 alone;
     - each exchange group at k = 0.25 and k = 4 alone;
     - two joint corners: +5 with every k 0.25, and -5 with every k 4.
   - Reported per group: year-end ratio and starvation.
   - A group that collapses in a corner whatever it does teaches little there. The check says where the training
     signal will be weak; it does not narrow the envelope (user: the envelope covers hypotheticals). 376 already shows
     the bloom moving strongly with s (+1 C x0.24-0.6).
3. **Training:** `--init-from` the base with the padded layout, `--climate-share 0.5 --outside-share 0.5`, otherwise
   the base run's flags.
   - The fair control is the same number of updates from the same base with the SAME padded layout (the slot on, if
     chosen) and both shares at 0. Otherwise the today's-state comparison mixes the new cue with the variation. If GPU
     time does not allow it, the frozen base is the control, and this is said.
*(2026-12-19: points 4 and 5 are replaced by `control_test/CRITERION.md`, fixed before fix133 had any result.)*

4. **Today's state (s = 0, k = 1):**
   - The new policies against the control in the long-run probe (unchanged, today's conditions), year-3 totals
     ln(new / control) per group.
   - A group beyond +-0.10 is named. That is the cost of the variation.
5. **What the variation buys:**
   - At off-conditions (s = -3, +3, +5; k = 0.5 and 2 for planktivores and mackerel, one at a time), the policies' own
     objective: the mean ledger log-energy reward per group, new against control, 3 seeds.
   - A gain is a higher reward with one sign in all seeds.
   - Under co-evolution a group's reward can also rise because its predators or competitors got worse. So the reward
     is read only together with totals and starvation. Where a group's gain is to be attributed, a one-group swap
     decides: the new policy for that group inside the control set.
   - Beside it: totals, starvation, and the zooplankton's warm response against 386.2 (policy x0.90, rule x0.49).
   - The ideal-free rule (401-402) runs the same off-conditions as a yardstick for the fish groups. It needs no
     training, so it is not out of its training range there.
6. **Expected effect sizes:**
   - Fish inside +-3 C: small (376).
   - Zooplankton and the plankton chain: possibly large (386.2).
   - The exchange groups' predators under k: unknown. The prey level changes by up to 4x, so search and diet choice can
     change.
   - None of this is a field test. The model has no field data at +5 C or at 4x herring.

## 8. Cost

- **Build:**
  - the [E, G] factors in three places on the GPU model;
  - the draw and flags;
  - the observation slot on both engines;
  - the pad tool, records and tests.
  - About a day. The per-tick cost is a few multiplications.
- **Envelope check:** about 13 cases x 3 seeds x 1 year. About an hour on the GPU, longer on the CPU. The GPU is busy
  with fix131.
- **Training:** a full fix run, plus a control of equal length if wanted.

## 9. Decisions for the user

1. **The observation slot:**
   - A: own layer temperature, recommended. A sense, and it also gives a season-phase cue at s = 0 (section 5).
   - B: the shift.
   - None.
2. **The mammals** without the slot (recommended in step 1), or given a layer for it.
3. **Shares and envelopes:** 0.5 / 0.5, -5 to +5 C, 0.25-4x (suggested).
4. **Step 2 later:** k = 0 after the trainer check; the recruit and adult imports.
5. **Base checkpoint and control:** fix131 when it is stopped, or fix130 u778; an equal-length control or the frozen
   base.
