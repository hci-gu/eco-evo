# AGENTS.md - Mareld / Poseidon Nord

Distilled project context for AI agents. Keep it short; the full history lives in
`mareld_resume.txt` (see "Deep context" at the bottom).

## 1. What this project is

Agent-based marine ecosystem simulator for the Mareld / Poseidon Nord offshore case.
Functional groups (FGs) live on a 60x60 grid (1 km/cell) and the
decision-making FGs are driven by small policy networks trained with ARS
(Augmented Random Search), co-evolution on by default.

The tick length is the `--tick-length` CLI flag (1-6 h, default 6;
sections 97, 103 and 106). The tick pipeline itself is
tick-agnostic - every library parameter is *per tick* - so the value
drives the tick <-> real-time conversions and, when it is not 6, an
in-memory conversion of every tick-dependent library parameter as the
FGs are built. Nothing is ever written back: `fg_library.yaml` has one
calibration and the FG editor can no longer change it. `lib/world/tick_time.py` is the single definition point; read it via the run's
`--tick-length` (or `LIBRARY_TICK_HOURS` when reading the library's own
numbers) rather than hardcoding 4 ticks/day anywhere.

`Strategi.pdf` defines the mathematics ("The Tick") and `Method.pdf` the
observation/neighbourhood conventions. `Strategi.pdf` is a **draft of an
initial model to develop further, not a specification to conform to** -
the code matching it is not by itself evidence that a term is right. See
section 114, where the growth term is faithful to the document and still
fabricates mass.

## 2. Language policy (hard rule)

- All code, comments, variable names, config keys, UI strings, prints and docs in **English**.
- **Chat answers and status updates to the user: Swedish.**
- Swedish display names only as an optional UI overlay (`sv_mapping` in `fgconfig.py`).
- `mareld_resume.txt` is **ASCII-only**; that restriction applies to that file only.
  Verify: `python3 -c "print(sum(1 for b in open('mareld_resume.txt','rb').read() if b>127))"` -> must print 0.

## 3. Repository map (essentials)

| Path | Role |
|---|---|
| `train.py` | ARS training entry point. Requires `--project`. Co-evolution default-on. |
| `inference.py` | Runs trained policies from `results/<run-name>/policy_<fg>.pth`. |
| `run_mareld_mvp.py`, `compare_scenarios.py` | Old smoke scripts on the library-only world (random actions, not `mareld2.yaml`); `compare_scenarios.py` compares two seeds. |
| `mareld2.yaml` | Project manifest (`--project` value). An optional top-level `library:` key (relative to the manifest) replaces `fgconfig/fg_library.yaml` for every run built from it; an explicit library path (probes, `train_gpu.py --library`) still wins (section 232.5). Each group entry also holds the group's SITE values (section 375, below). |
| `fgconfig/fgconfig.py` | Tkinter GUI for FGs, impacts, matrices, spawn strategies. Edits every library and manifest key the engines read (275.8-275.9: encounter lists, member species, the reserve eaten with the prey, the grazing non decision makers' pairs, the nutrient block; 276: relocation speed; 308.10: the spawn mix's Random choice box and share); Apply refuses what the loader refuses. |
| `fgconfig/fg_library.yaml` | Central biological library (species/interaction/impact definitions). |
| `lib/environments/ecosystem.py` | Re-exports `EcosystemEnvironment` - "The Tick" pipeline, heavily optimised, in `lib/environments/ecosystem_env/environment.py`. |
| `lib/runners/trainer.py`, `parallel_worker.py` | ARS trainer (CRN, ARS-V2 obs-norm, top-b) + multiprocessing worker. |
| `lib/world/`, `lib/config/config_loader.py` | Grid, `FunctionalGroup`, project/library loading. |
| `lib/config/site_parameters.py` | Section 375: static biology in `fg_library.yaml`, a group's values IN THIS BOX on its manifest entry: `outside_density`, `outside_exchange_rate`, `outside_season`, `outside_fill`, `outside_entry`, `outside_entry_depth_table`, `outside_entry_residents`, `outside_depth_table`, `outside_depth_season`, `descend_only_bed_depths`, `spawning`, and in `juvenile_stage` `recruit_import`, `recruit_depth_table`, `adult_import`, `emigration`, `outside_exchange` (stage biology stays in the library; refused on the manifest). `merge_library` lays them over the library (project wins, a library value is the fallback); the loader (`load_project_config`), `config_loader.load_project_library`, the digest and the FG editor read the merged view; the library-only world (`setup_full_mareld_mvp`, the GPU spawner without a project) takes `mareld2.yaml`'s. A project entry's own `spawn` is laid over the merged spec too (`START_KEY`, not a site key); the water column's equilibrium start (it reads `outside_entry_depth_table`) is on its project entry, so a project without site values loads (its groups then closed; 375.7). FG editor: those fields are marked `[project]`, Apply writes them to the project entry (Save Project). The repository library carries none (tests/test_site_parameters.py). Still in the library and box-calibrated (step 2, not done): booked M2, the copy-P a's, the benthos K scalings, `field_diet.py`'s GOV shares, the fishing tables. |
| `lib/world/growth_budget.py` | Derives every FG's `growth_rate`: from a measured gross production `somatic_production` P where one exists (sections 250, 268, 306; M1 and M2 stay out), else from `r_max`, `natural_mortality` and the checked `predation_mortality` pairs (the booking, needed only because r_max is net; today the benthos), paid at the ideal-conditions reserve s* (section 160) or, with `growth_reference_fill`, at the field mean fill (section 340); shared by loader, FG editor and tests (section 129). |
| `lib/world/daylight.py` | Daylight calendar (section 137): sun elevation from latitude and date, per-tick light level, and the per-pair attack-rate multiplier (annual mean exactly 1), and the light-limited producer growth factor (section 138: P-I curve over the mixed layer, 1 on the reference day in April). Off unless `simulation_settings.daylight.enabled` in the manifest; turning it on adds one observation channel (checkpoints invalid). The live viewer shows the month and a day-length frame around each heatmap (section 142), and the inference plot a month / clock-time band under its x axis (section 155). An optional `inference_start_day_of_year` in the block fixes the start day of inference worlds and the long-run probe (mode `inference`) while training worlds keep `start_day_of_year` (section 232.6). |
| `lib/world/set_point.py` | Light-entrained reserve set point (section 271): a DM with `appetite: reserve_room` and a `reserve_set_point` block (member_share, depth, onset / low / top day lengths, observed) has its room end at s_T(t) B ME, s_T = 1 - share x depth x g, g an annual clock read from the day length and the sign of its change only (onset on falling days, low and top on rising days; linear in the photoperiod travelled). Per-tick table `env.set_point_table` on the daylight calendar (both engines), inert without daylight; `observed` adds one last observation slot, the own room max(s_T - s, 0) (checkpoints invalid); growth runs only while the target is not falling (form 2, user: `env.set_point_growth` on the material/income law's g ceiling, both engines; a set point needs such a law) and the budget pays P inside that window, g = P / (1460 mean(w (s_T - u))) (needs the site latitude: loader and FG editor pass it; reopens section 250's season refusal for the clock's window only). Planktivores: herring 0.554, depth 0.5, 13.64 / 14.11 / 17.44 h, window 15 Apr - 30 Aug, g 0.00136. research_notes/"Ljusstyrd aptit" design.md. |
| `lib/world/spawning.py` | Spawning in the box (section 279): a `reserve_room` DM's `spawning` list, one entry per member whose mature fish build gonads AND spawn in the box (share = member share x in-box x mature, gamete_energy MJ/t/yr, reserve_share, fast_cut, fast_loss MJ/t/d, spawning_days, spawn_start / spawn_end as {day_length_h, rising}: day length and its sign only, a second use of 271.4's clock exception). Energy only (SMS P is net of the spawning loss): the gametes leave the reserve while shed (`env.spawn_shed_table`, CPU `movement.apply_energy_costs`, GPU `shed_gametes`; book `env.gamete_energy_shed`, GPU `gamete_book`), and the spawners' accumulated deficit (fast + reserve-paid gametes) is subtracted from `env.set_point_table`, so the room cap and an observed room of both engines read it; each fish refills at once after its spawning (user). No new observation slot; the set point's growth window is unchanged; the growth budget pays P at the lowered fill (`set_point.budget_gate(..., cut=)`). Inert without daylight. Library: benthivores 0.40 of the group (cod, haddock, long rough dab, dab, plaice, witch; room cut up to 0.09 in March, 181 MJ/t/yr), whiting 0.34 (0.03, 275), water column 0.06 (spurdog, hake), planktivores 0.04 (pout, sprat), mackerel none. FG editor: a Spawning text, one '\|'-separated line per entry. research_notes/"Lek i rutan" summary.md, design.md. |
| `lib/world/temperature.py` | Water temperature on the daylight calendar (section 143): Q10 multiplier on each DM's `resting_metabolism` (`metabolism_q10`, `metabolism_t_ref` in the library; monthly layer temperatures and `group_layers` in `simulation_settings.temperature`). Needs daylight on; adds no observation channel (since section 403 `temperature_observation` adds one, see below). `ingestion_q10` (section 181) scales a DM's whole functional response (a and 1/h together, annual mean 1); set on zooplankton (2.8) and, since section 244, every fish group (planktivores 2.2, benthivores 1.6, whiting 2.25, water column 2.25, mackerel 2.2; research_notes/"Bioenergetik för alla fiskgrupper", o-umlaut). `growth_q10` (section 183) scales a DM's growth branch (reserve -> biomass, annual mean 1; starvation unscaled); set on zooplankton (3.0, Huntley & Lopez 1992). Zooplankton is calibrated against A17's resident stock in Dec-Mar (the totals are Calanus risen from the Norwegian Trench). Section 376: `env.temperature_shift` (inference only: `inference.py --temperature-shift`, the viewer's Water temperature slider on the Impacts tab, -5..5 C) raises every layer with the annual_mean normalisers ANCHORED at today's climate (`interactions.set_temperature_shift`, GPU `refresh_temperature`); the February-March bloom sits on a steep flank (+-0.25 C moved it 20-30 % with the 8 December policies; +1 C: x0.24 there, x0.6 with u778; 376 misdated it as May, 395.5), fish move only beyond ~+-3 C in 3 yr. |
| `lib/world/nutrients.py` | Nutrient pool of light-limited producers (section 172): growth `r L(t) B N/(N + k_N Y M)` paid out of a per-cell pool, supplied from below the mixed layer (Evans & Parslow) and by a share of the grazing. Off unless `simulation_settings.nutrients.enabled` (on in `mareld2.yaml` since section 174, with seasonal pycnocline exchange; 1.0 m/d Nov-Feb since section 203); the pool rides in the producer's unused `energy_reserve` slot on both engines. No observation channel. With `nutrients.subsurface_layer` (section 180, on in `mareld2.yaml`) the column has two layers, each with a producer (`water_layer: mixed|subsurface`) and pool, chained reservoir (50 m) -> subsurface -> mixed layer, entrainment/detrainment moving water and algae (`layer_tables`, `population_change.apply_layer_exchange`, GPU `layer_exchange`). |
| `lib/environments/ecosystem_env/open_pool.py` | Section 246: a DM with `outside_density` MIGRATES on its group total (keys `outside_exchange_rate`, `outside_season`, `outside_fill` 12 arrival fills, `outside_entry` edge segments; export pro rata with the reserve, import on the entry cells), and every reward form (log energy, legacy, population stability; not `--local_reward`) reads local indices without the exchange (`lib/runners/energy_ledger.py`, the rollout's `ledger_index`). Open pools (section 245): an NDM with `outside_density` (t/km2 box mean), `outside_exchange_rate` k per tick, `outside_season` (12 monthly factors) and `outside_depth_table` (shape by cell depth, equal-cell mean 1) does `B <- T + (B (1 + g) - T) exp(-k)` after M1, no logistic and no K; g derived with r_max 0, the exchange outside it; the loader refuses g >= exp(k) - 1; the exchange is booked per direction (245.1: `loss_exchange` export, a loss cause in `loss_accounting.LOSS_CAUSES`; `gain_exchange` import; GPU `record` and the rollout's `loss_book` / `import_book`). Also the pairs' `depth_access_table` (per-cell multiplier on a, `interactions.build_pair_depth_maps`). Both engines; tests/test_open_pool.py. `budget_gate` prints a total-ration row (booked flow vs field Q/B). The FG editor edits all four keys and the pairs' Depth Access matrix (245.2); the viewer's NDM line of an open pool is `pr/im/ex`. Section 295 (prey forcing, not a behaviour switch; needs daylight, inert without): an open NDM's `outside_depth_season` (rows {depth_m, season: 12 factors, row mean ~1}) multiplies the depth shape by month, each month's map renormalised to the box mean (only the layout moves), ticks mixing two months by the `daylight.monthly_value` weights (`env.open_target_months`, GPU `open_months`); and any NDM's `energy_season` (12 factors, mean ~1; `ecosystem_env/prey_energy.py`) scales its energy as prey on every predator's gain AND handling time per tonne (`predation.energy_gain_matrix`, GPU `prey_energy`). Krill: < 100 m beds x1.42 Sep-Apr, x0.16 May-Aug; energy x1.165 Oct-Mar, x0.835 Apr-Sep (research_notes/"Krillens sasong", a-umlaut). FG editor fields; tests/test_krill_season.py. Checkpoints before 295 are invalid. |
| `lib/environments/ecosystem_env/stages.py` | Juvenile compartments (section 223.32): a DM with `juvenile_stage` carries its juveniles J inside B (reserve pro rata), new tonnes to J in the share (kappa J + rho(t) A)/(kappa J + rho(t) A + A) (rho 0 with a `recruit_import`; section 250 adds the recruit import and per-stage `emigration`, `exchange`; section 270 the import's bed-depth shape `recruit_depth_table`), graduation exp(-gamma) per tick, losses with B, fishing at `fishing_selectivity`, pair `stage_access: [f_J, f_A]`, one observation channel per staged group observed. Both engines (GPU: a `juvenile` [E, G, C] state through `step`, rollout and trainer); tests/test_juvenile_stage.py. Section 321, the stage package: `juvenile_stage.stage_growth: true` (growth ceiling g_A (kappa J + A), phi 1 at the start_share mean, g unchanged) and `juvenile_stage.natural_mortality: [M1_J, M1_A]` /yr REPLACING the flat M1 as the loss (SMS M0 + partial M2 of predators without a model pair, grey seal out); stage growth needs the stage M1 and a material/income law, stage M1 needs `somatic_production`; set on benthivores [0.643, 0.303] and whiting [0.626, 0.227], benthivore import 0.183 -> 0.269 (one scale); planktivores flat. FG editor rows; tests/test_stage_package.py. Checkpoints keep their shapes; the payoffs changed, so retrain (`--init-from`). Section 409: `juvenile_stage.outside_exchange: true` (a site value; needs `outside_density`) gives a migrating staged DM's JUVENILES their own exchange with the outside (`stages.outside_exchange` after `stages.exchange`, GPU `_stage_outside_exchange`): per tick the J total moves at the group's `outside_exchange_rate` towards the adults' target of the tick (season and outside scale included) x s / (1 - s), s the `start_share` of the tick; an export leaves pro rata with each cell's J, an import joins the residents (pro rata with the biomass of the cells holding a unit, at each cell's own fill: no energy the residents lack; the entry cells at `outside_fill` only when no cell holds one); booked as the exchange, of which the FLOW_BOOKS rows `gain_juvenile_exchange` / `loss_juvenile_exchange`, and taken out of the reward; `train_gpu.py --outside-share` then scales such a group's start on both stages. Why: without it the juveniles are supplied by the recruit import alone and the box's predators eat them down (planktivores 0.71 of design, all of it juveniles, whatever the policy; research_notes/"Planktivorernas niva" (a-ring) summary.md). With it the group's level is a boundary condition. Set on the planktivores in `mareld2.yaml` since 2026-12-22 (409.7, user): checkpoints keep their shapes, the payoffs changed, so retrain (`--init-from` works). FG editor checkbox; tests/test_juvenile_outside_exchange.py. |
| `lib/world/impact_maps.py` | Impact fields: the training sampler (baseline maps, spawned observable impacts), the shared .npz reader (section 161). |
| `lib/world/habitat.py` | Depth habitat (section 207): the manifest's `simulation_settings.depth_map` (maps/depth.npz, tools/make_depth_map.py; also the spawn ref field `depth`), K per cell from a species' `capacity_depth_table`, and the `spawn: {mode: equilibrium}` start pattern B*(c) = K(c)(1 - (F(c) + M2)/r) from today's active baseline impact maps. Both engines (`FunctionalGroup.capacity_map` / `equilibrium_map`). |
| `lib/world/depth_observation.py` | Bed-depth observation (section 311): `simulation_settings.depth_observation: {enabled, observers}` (absent observers = every DM; needs `depth_map`; FG editor Project Info) gives each observing DM five inputs LAST (own bed depth, then N, E, S, W; units of 100 m; off the grid the edge cell's own depth since section 384 - 0 m read as a coast and held shallow-seeking porpoises on the wall; static, no encounter draw), both engines (`FunctionalGroup.depth_obs_map`, `env.dm_depth_obs`, GPU bank channel after the set-point block). Changes the layout: checkpoints without it are refused; `tools/pad_depth_inputs.py SRC DST` writes a run's policies with five zero first-layer columns (acts exactly as before) for `train_gpu.py --init-from DST`. `enabled: true` in `mareld2.yaml` since 2026-11-27 (311.5). Why: today's policies had no depth input and coded depth as compass direction (310.10). |
| `lib/world/temperature_observation.py` | Water-temperature observation and per-world climate (section 403): `simulation_settings.temperature_observation: {enabled, observers}` (absent observers = every DM with a layer in `temperature.group_layers`; the mammals have none; needs `temperature`; FG editor Project Info) gives each observing DM ONE input LAST (after the depth block): its layer's temperature this tick plus the shift, deg C / 10, grid-uniform (frame-invariant). Not shift-only: the sea lags the sun, so it also tells March from September. Both engines (`env.temperature_obs_table`, GPU bank block); inference's `--temperature-shift` and the viewer slider feed it live. `enabled: true` in `mareld2.yaml` since 2026-12-17: checkpoints without it are refused, retrain. `train_gpu.py --climate-share P [--climate-range -5 5]` / `--outside-share P [--outside-range 0.25 4]`: that share of the training worlds gets a shift (uniform) / a scale per group with an outside density (log-uniform, independent; start x scale on the adults), a pure function of the world key, shared by the candidates; at shift s every Q10 table is exactly table x q10^(s/10), so the GPU model takes one factor per (world, group) (`TensorEcosystem.climate_factors`, `step(climate=...)`, rollout `climate_shift` / `outside_scale`); 0 / 1 bit-identical. `training.jsonl` `climate`; a resume with other flags is refused. tests/test_world_climate.py. research_notes/"Varierade traningsvarldar" (a-umlaut x2) design.md. |
| `lib/gpu/orientation.py` | Frame-averaged policies (section 312, `train_gpu.py --frame-average none|8|4`, default none): each tick a DM's action distribution is the mean of its policy's masked softmax in the eight D4 frames (8) or the four rotations (4) - each channel's four neighbour inputs permuted, the four move logits back in the world frame - so the policy is exactly equivariant and no fixed compass preference can exist. Exact with symmetric obs statistics (each four-slot channel pooled: `pool_stats`, `pool_matrix`; the trainer pools its sums, every runner pools at reset, the CPU engine at normalisation); the first layer is folded (`fold_tables`, `PolicyBank.fold_first_layer` / `forward_frames`, `RolloutRunner.frame_probabilities`; CPU `policies.frame_logits`), measured ~1.9x the tick at 8, ~1.6x at 4. The flag is part of the policy: `frame_average` in every `policy_*.pth` and `trainer.pth`, on the networks (`PolicyNetwork.frame_average`, `policy_frames`), read by inference (both engines), the probes, the viewer and the warm-up; a resume with another value is refused (use `--init-from`, which pools the imported stats); train.py refuses averaged checkpoints; all DMs must agree. Section 311's random training-world orientations (`--orientations`) are removed: they took the payoff of a compass preference away but not the preference (fix111 u550 still S 0.22-0.39 against N 0.01-0.04; research_notes/Ramsnittning design.md). `tools/probes/orientation_probe.py results/<run>` runs a checkpoint in all eight frames (spread ~0 for an averaged one: an exactness check). tests/test_frame_average.py. |
| `lib/world/window.py`, `lib/gpu/window_swap.py` | Crop training (section 354, `train_gpu.py --crop 30x30` with `--grid 60x60` = the reference grid): each world epoch the training worlds are a block of the box at an offset drawn from (seed, epoch), same 1 km cells. Every map is built on the box and cut (equal-cell means stay the box's: `habitat.build(window=)`, `load_depth_map`, `project_baseline_maps`, the pairs' depth access; `fg.window_entry` keeps the box normalisation in `open_pool.build_tables` and the stage import), each group's start total is the block's share (`fg.total_scale`: the equilibrium pattern's share, else the area share), the water column's migration target `density x` its entry map's sum. The trainer builds the window's model on the host and copies its static tensors into the live model in place (`window_swap.adopt`; CUDA graphs keep their storage; any non-tensor difference is refused); the window is in `trainer.pth` and `training.jsonl` (`window`). The block's edge is a closed wall for the fish (their edge moves are masked), mammals and zooplankton re-enter on it with `--migration on`; planktivores and mackerel arrive on the block's own W / NW edges. Probes and the viewer stay on `--grid`. Why: the resampled 30x30 grid halved every distance and flattered the mammals (353.13-353.17). tests/test_window.py (quadrants tile the box; a swapped trainer equals a fresh one, also after graph capture). |
| `lib/world/tick_time.py` | Tick length: bounds (1-6 h), the `--tick-length` flag, tick<->real-time conversion, label rendering, and the per-parameter rescale rules the LOADER applies at runtime. `fg_library.yaml` is always calibrated at `LIBRARY_TICK_HOURS` (6) and is never rewritten for a run (sections 97, 103, 106). |
| `lib/spawn/`, `lib/viz/`, `tools/` | Spawn strategies, live pygame visualiser, offline plot/calibration tools. |
| `lib/runners/training_progress.py` | The viewer's "long run" tab (id `progress`, renamed in 223.21; section 223.12): a frozen copy of the current policies run three years (`PROBE_YEARS`, at the run's tick length, section 258) with the inference start and the active baseline maps (section 257), with the viewer's start overrides as the one-year viewer probe has them - start biomass sliders and spawn dropdowns, never the tick sliders (record keys `b0_overrides`, `spawn_overrides`; absent = the project's start; a respawned or rescaled group keeps its reserve fill - the reserve had stayed on the old cells and starved every respawned group, fix101's probes from evaluation 236), after the run's `--warmup-days` with the re-anchoring (section 274; config keys `warmup_ticks`, `warmup_reanchor`), in a separate process every `--eval-every` updates; the tab shows the latest probe (every group's biomass as % of start, daily); `<run>/progress/probe.jsonl` keeps survival ticks, year-end ratios and a viability block per probe, `probe_latest.json` the trajectory. Each probe also scores VIABILITY.md section 1 on whole probe years (`probe_viability`; one seed - tracks training, never a reward; section 223.18; since section 382 every level is over the mean of probe year 1, not the start-day total - `lib/diagnostics/probe_score.py`, older records re-scored on read); the `viability` tab and the `plots.html` tab of that name plot each group's margin and V per probe (223.20). Since section 248 each probe also stores every decision maker's realised diet and ration per whole probe year (`diets`: tonnes per prey from the env's `intake_by_pred_prey` book, ration t/t/yr); `tools/probes/probe_diets.py` compares them with the booked M2 x B shares and the field Q/B; since section 249 also every group's mean biomass per year (`year_biomass`), so probe_diets prints each prey's realised M2 against its booked M2 (prey side). The spawn dropdowns (not the start-biomass sliders) also reach the training worlds, warm-up and perturbation rollouts, on both trainers (`WorldSpawner.set_overrides`, `_EnvBuilder.spawn_configs`); in memory only, `training.jsonl` (train_gpu) records `spawn_overrides` while set. |
| `lib/environments/ecosystem_env/loss_accounting.py` | The rollout books (cumulative, zeroed at env build and after the warm-up): `LOSS_CAUSES` and, since section 370, `FLOW_BOOKS` - `gain_growth` (+ J part), the "of which" books `gain_recruit`, `gain_adult_import`, `gain_juvenile_exchange` (of `gain_exchange`), `loss_emigration`, `loss_juvenile_exchange` (of `loss_exchange`; the juvenile pair since section 409), `loss_swept` (of `loss_starvation`), and `gain_layer` / `loss_layer`; `closure(env, fid)` closes dB per tick on both engines (GPU `flow_book`, diagnostics only; tests/test_budget_books.py). The loss above K is `loss_natural` (measured ~0, 370.3). |
| `lib/diagnostics/rollout_digest.py` | Section 371: the rollout digest, `<checkpoints>/inference/digest.json` from inference.py (CPU and `--visual`; `--no-digest` off; headless GPU none): each group's budget per whole year and live-change period from the books, rates against the library's booked P / M1 / M2, the probe's `diets` / `year_biomass` (`probe_diets.py --digest`), and `drivers` (largest flows, largest rate changes year on year). Accounting, not causation. |
| `lib/viz/analysis_panel.py`, `lib/diagnostics/rollout_analysis.py`, `lib/viz/markdown_render.py` | Section 372: the inference viewer's `budget` tab (one group's bars per digest period, t/yr, hover realised vs booked) and `analysis` tab (an Analyse button runs `claude -p` with read-only tools in a thread, only on a click, cached beside the digest per language; since section 374 the text is Markdown, drawn by `lib/viz/markdown_render.py`: headings, bold / italic / code, nested lists, tables, quotes, code blocks; groups by display name, a finished text translated at a language switch, drag-select and copy through `lib/viz/clipboard.py`, 374.4-374.8). Section 377: a Scenarios column in the analysis tab keeps finished rollouts for the session (`+`; in memory only, not cleared by a new rollout; rename by clicking the marked name or F2), and Compare runs `rollout_analysis.CompareJob` on the two ticked ones (A upper, B lower; settings and per-period outcome diff computed in code, cached per order and language); both prompts ask for plain words and every ratio explained once (`PLAIN_WORDS`, 377.6). |
| `lib/environments/ecosystem_env/source_tracking.py` | `--local_reward`: per-cell source tracking, `reward(c)=B(c,t+1)/A(c,t)`. |
| `lib/diagnostics/viability.py`, `tools/viability.py` | Long-term viability rig - frozen behaviour, no ARS. A diagnostic for the mechanics, not the judge of the world: its verdict (normative corner `--spawn colocated --behaviour greedy`) is about that behaviour, and trained policies can be viable where it fails (`VIABILITY.md` section 6, resume 123). Two factors (behaviour x spawn geometry). The hand-coded arms allocate the eat mass by marginal energy return (water-filling), never evenly - section 92. Criterion in `VIABILITY.md` (sections 90, 91, 92). |
| `tests/` | pytest suite - keep green. |
| `results/<run-name>/` | Checkpoints `{'state_dict': ..., 'obs_stats': {...}}`. |

## 4. Functional groups

- Decision makers (have a policy net): `zooplankton`, `planktivorous_fish`,
  `benthivorous_fish`, `predatory_fish`, `whiting`, `mackerel`,
  `porpoises`, `seals` (harbour seals: "Harbour seals" / "Knubbsäl" /
  "Foche comuni" since 275.9, id kept), `seabirds`.
  `mareld2.yaml` mutes only `seabirds`. Since section 209 the fish are
  three feeding groups (were `pelagic_fish` + `gadoids`; every value a
  biomass-weighted species value, research_notes/"Fiskgrupper i rutan"):
  planktivores = herring 0.55, Norway pout 0.35, blue whiting, sprat
  (4.72 t/km2: herring at the HERAS acoustic level, pout 1.64 at the
  Walker et al. 2017 GOV q since section 243.3, was 0.25 at q 1 and the
  pool 3.33; every planktivore value re-weighted then, research_notes/
  "Kolmulens biomassa", a-umlaut); benthivores = haddock, cod,
  flatfish (1.53 t/km2); predators = saithe, whiting, mackerel,
  spurdog, hake (1.20 t/km2) - the demersal levels are the top of the
  long-run NS-IBTS span (2001-25, user's choice; the old 0.69 t/km2
  gadoid start had no source). Since section 223.26 the predators are
  two groups by diet (G1, research_notes/"Rovfiskens uppdelning"
  params_split_223.md): `whiting` = the bed feeder (0.446 t/km2, 1605 t;
  the only predator with an epifauna pair, `bottom` layer) and
  `predatory_fish` = the water column (saithe 0.65, mackerel, spurdog,
  horse mackerel, hake, ...; 0.754 t/km2, 2715 t; no bed pairs) - the
  id kept, its meaning changed; checkpoints before 223.26 are invalid.
  Since section 228 `mackerel` (mackerel 0.94, horse mackerel 0.06) is a
  group of its own at the FIELD density, 0.85 t/km2 (3060 t; IESSNS July
  surface trawl x a 0.45 presence profile, research_notes/"Makrillens
  tathet" (a-umlaut); GOV q for mackerel ~0.1), `mean_0_50m` layer, no K;
  since section 246 a MIGRATING group (open_pool.migrate: the box total
  relaxes at 0.10 /d towards 0.85 t/km2 x the presence season, x0.1 in
  winter to x2.2 in August; emigrants leave pro rata with their reserve,
  immigrants enter on the west and NW edges at the month's fat; gross
  production P 0.0707 /yr (lean growth in the box, section 306; was r_max
  0 and season 5.5), max reserve 6980, reference fill 0.672; the reward
  runs on a ledger without the migration, lib/runners/energy_ledger.py;
  research_notes/"Makrillens sasong", a-umlaut); `predatory_fish` is the rest (saithe 0.80, spurdog,
  hake, anglerfish, ling, velvet belly, pollack; 0.617 t/km2, 2220 t);
  research_notes/"Rovfiskens uppdelning" params_split_mack.md;
  checkpoints before 228 are invalid. Ceilings from measured Cmax per
  species (energy convention of section 148). Seals (harbour seals
  only, on since 166) spawn on the demersal groups (benthivores and both
  predator groups) and take ~64 % benthivores, 9 % predators (whiting
  0.75 of it), 27 % planktivores (Type III, a 2e-3 -
  a Type III `a` is per (t/cell)^2; judge diets with the engine's
  VISIBLE prey, section 199.9).
- Non decision makers: `phytoplankton` (nutrient-limited since 172),
  `subsurface_phytoplankton` (section 180: the A17 subsurface
  chlorophyll maximum, the same algae in the layer [M(t), 30 m],
  shade-adapted I_k 30, eaten by zooplankton and microzooplankton
  diluted over the layer thickness; zooplankton observes it),
  `benthic_infauna` (since section 221 the INFAUNA only - polychaetes,
  brittle stars, bivalves, small burrowing crustaceans; was
  `benthic_community` before section 221; r_max
  1.0, derived growth, K per cell from depth 132 -> 66 t/km2 at
  100 -> 300 m, E 2600 MJ/t, start = today's equilibrium ~94 t/km2;
  since section 223.12 a REFUGE with exchange: `exposed_share` 0.2 is
  the accessible part A (in its reserve slot), the rest out of reach,
  `refuge_exchange_rate` 2.5 /yr relaxes A towards 0.2 B, each part
  logistic on its own K; predation, the Holling term and the
  observations see A only - `lib/environments/ecosystem_env/refuge.py`,
  both engines, tests/test_refuge.py; both keys are fields in the FG
  editor's NDM panel, 0 / empty = no refuge),
  `mobile_epifauna` (section 221 split it out of the benthos so the prey
  the fish take can be depleted; since 223.15 (E1) the EXPOSED taxa only:
  crabs, hermit crabs and Munida 2.45, northern shrimp 0.56, small shrimps
  and mysids 0.545, cephalopods and small demersal fish 0.23 t/km2 on the
  mass-balance stocks; r_max 1.14 stock-weighted, six-row depth K 6.8 ->
  4.7, E 3750, start ~13 600 t; research_notes/"Havskrafta och exponerad
  epifauna", Swedish letters), `norway_lobster` (section 223.15: Nephrops,
  4.57 t/km2 from the UWTV strata on the mud share, r_max 0.34, depth K
  ending at 300 m, E 3600, start ~16 500 t; in burrows ~93 % of the time;
  eaten by the benthivores (cod) at M2 0.0225, 1.5 % of their
  consumption, research_notes/"Havskrafta i fiskdieter"; predators ->
  Nephrops unchecked), `microzooplankton` (section 177:
  grows only by grazing the phytoplankton in the population step;
  eaten by zooplankton, which observes it), `krill` (section 245: the
  deep krill layer, Meganyctiphanes dominant, which the A17 WP2 nets that
  calibrate the zooplankton exclude; an OPEN pool, density set outside
  the box: 5 t/km2 box mean, exchange k 20 /yr (~18 d residence),
  quarterly season 1.0 / 0.6 / 1.1 / 1.3, depth shape 0.025 under 50 m, 0.38 at
  50-99 m (annual presence, section 262; since 295 by month: x1.42 Sep-Apr,
  x0.16 May-Aug over < 100 m beds), 0.8 -> 1.4 from 100 m, E 5000 (since 295
  x1.165 Oct-Mar, x0.835 Apr-Sep as prey),
  g = its local production `somatic_production` P/B 2.1113 /yr (field
  P/B 2; section 268: an open pool's P sets g and the exchange pays the
  booked M2 above it, 2.54 /yr since the planktivore and mackerel pairs
  were re-booked on Q/B 6.2 and the presence-weighted 2.75);
  eaten by planktivores (M2 2.071), whiting 0.187, mackerel 0.125, water
  column 0.119 (262: saithe 0.40 on the box's side of the North Sea),
  benthivores 0.035, who observe it; research_notes/"Krill
  i Skagerrak").
- English snake_case IDs are canonical.

## 5. The Tick (per tick, random FG order)

`_calculate_decisions` -> `_apply_impact_mortality` -> `_apply_predation`
-> `_apply_movement` -> `_apply_growth`

- Decisions: batched `torch.bmm` over all DMs; per-DM compact observation layout
  driven by the Observability matrix; `Rest` doubles as a hide action. Since
  section 273 an observation pair may carry `neighbour_weight` w in [0, 1]
  (absent = 1): each neighbour input shows c + w (n - c), c the same channel
  in the own cell (both engines; widths unchanged; the FG editor no longer
  edits it since 275.8). w is
  reading B, the share of the observer's 6 h tracks that met the target in a
  neighbour (no fish or mammal sense reaches 0.5-1.5 km): 0.19-0.48 for
  diffuse targets and the own biomass, planktivores -> porpoises 0.10, fish
  -> seals and mackerel schools ~0, zooplankton 0; a soft blend is a
  learnability prior, not an information cut. research_notes/
  Observabilitetsparen design.md. Since section 275 (design.md 5) the
  library replaces it with the ENCOUNTER rule on every pair: the group sees
  what it MET in the tick. Per pair and region (own cell, neighbour) a list
  `encounter_own` / `encounter_neighbour` of [share, kappa] (kappa per tick
  per t/km2 visible, `.inf` diffuse; own shares sum 1 = the confined frame,
  neighbour shares sum P(enter) of the CRW; derived by
  scripts/encounter_components.py, two path bins). One hashed uniform per
  (tick, observer, target, region, cell): u < P(met) = sum s (1 -
  exp(-kappa n)) shows n, u < P(entered) shows 0, else (neighbours) the
  own-cell reading after its draw; J follows its group's draw
  (`encounter.py`, GPU `encounter_view`, bit-identical uniforms). The loader
  refuses a project where only some pairs carry it, and either key with
  `neighbour_weight`. FG editor (275.8): two Encounter matrices edit the lists
  ("share:kappa, ...", inf = diffuse); Apply refuses what the loader refuses
  (`config_loader.missing_encounter_pairs`) and restores the library.
  Planktivores -> porpoises stays informative (own 0.95):
  frozen fix102 porpoises unchanged. Cost +28 % train_gpu, +57-74 % CPU tick.
- Impacts: linear interpolation in `impact_table`, clipped to endpoints.
  `biomass_factor` is a loss per tick, `energy_factor` multiplies every
  action cost by `1 + sum`. Training: an impact with a `baseline_map`
  (Impact Editor; today's field, e.g. fishing effort per cell) gets that
  map in every world; otherwise an observable impact is spawned per world
  (so groups learn behaviour against it) and any other impact is absent.
  `inference.py` reads only `inference.impact_maps` (no map = no impact):
  add the baseline file there to keep today's fishing, or another file for
  a scenario - one field per impact, never stacked
  (`lib/world/impact_maps.py`). The training tool's probes (the viewer's
  and the long run, and the diagnostics built on `_ProbeEnvBuilder`) read
  the active baseline maps and never the inference maps (section 257). A
  run's `config.json` records those maps, a resume with others is refused, and
  a missing or invalid map warns whatever `verbose` says (section 259). Either map can be muted with its path kept
  (FG editor; `baseline_map_muted`, `inference.impact_maps_muted`; section
  255-257): each mute leaves the other map alone, and a muted baseline
  map is out of the training probes and the equilibrium start pattern too. The GPU engine mirrors all of it (impact
  mortality and cost, observable channels in train.py's slots; section
  161). Impacts are outside the growth budget. `mareld2.yaml` has
  today's fishing, but both baseline maps are muted (15e2ad4), so only
  `inference.py` fishes; training and its probes run unfished: `bottom_trawling` (benthivores F 0.17, water-column
  predators 0.260, whiting 0.075, mackerel 0.012 /yr) and
  `pelagic_trawling` (planktivores 0.089 (243.3), mackerel 0.002, whiting 0.005);
  mackerel carries its LOCAL 3.a F (catch / survey biomass 0.013, user
  228.1), not the stock F 0.2,
  the `maps/` effort maps
  as baseline and inference maps, linear library tables calibrated to
  the maps' mean effort. Impact mortality acts on every group with a
  table, non decision makers too (biomass factor only): bottom trawling
  kills infauna at d x SAR (d 0.06, SAR 0.75 per MW-h/km2), 0.136/yr,
  and removes the epifauna by catch plus the kill of the uncaught part:
  exposed taxa 0.186/yr (northern shrimp, crabs, small shrimps), Nephrops
  0.087/yr (sections 218, 221, 223.15).
  Porpoise gillnet bycatch (~0.017/yr, met outside the grid) rides on
  the bottom-trawl map too (section 165).
  An observable impact may carry `observed_by` (DM ids; absent = all):
  same layout for every DM, the others read its slots as zero (both
  engines, FG editor field). Its one use, section 300's water-column cost
  over beds < 150 m (`shallow_beds`, x1.5), was REMOVED in 300.1: fix109
  stood deeper (150-250 m 0.37-0.39, field 0.78) but whiting's decline,
  the water column's M2 on it and the benthivores' placement were not
  better, and the remaining shallow water column sat on the whiting clumps
  (overlap 1-3.4x random): the predation is pursuit, not bed depth. The
  shallow placement is again the known defect of 298.1; maps/shallow_beds.npz
  and tools/make_habitat_map.py are kept. Checkpoints of 300 are invalid.
- Holling ceiling is 1/h (`energy_balance.intake_ceiling`); `max_intake_rate`
  is the attack rate a. A pair may override it (`<pred>_preys_on_<prey>:
  max_intake_rate`) to set the half-saturation 1/(a h) (Type III:
  1/sqrt(a h)) without moving the ceiling. Every fish pair carries its
  own a from encounter theory since section 220 (research_notes/
  "Attackrater ur motesteori", Swedish letters; prey refuges and
  schooling left to the prey's hide action). Since section 223.26 every
  a is per tonne of the WHOLE predator group (the engine has no phi
  since 221; the 220 "per capable tonne" values over-credited by 1/phi):
  Since section 269 every visual fish pair (krill and fish prey) has ONE
  vision rule (rule A: R^2 = R_nv^2 (1 - g) + R_sat^2 g, g = E/(E + Ke), the
  gadoid-eye Ke 0.002 lx since section 299 (was 0.02 judged; the clupeid eye
  keeps its own),
  R_sat = min(image-area R0, 2 L_pred), |C0| krill 0.4 / fish 0.7, R_nv
  0.1 / 0.3 m, the measured light at depth) and the BAND overlap: one
  search-time profile f_m(z) per member shared by all its prey, the only
  convention consistent with the 242 concurrent search (in-layer 1/H
  credited a full search budget per prey layer); the benthivores' profiles
  are North Sea field occupancy (Hobson et al. 2007: cod 0.70 in the bottom
  2 m; flatfish bed-bound; large haddock off the bed by day) and their bed
  pairs carry the bed-contact share of search time (~0.71). Each such pair
  has its own class `depth_access_table`; the rule's night/day except where
  stomachs give it (planktivores -> krill 0.57, mackerel -> krill 0.42, ->
  planktivores 0.16, whiting -> krill none). research_notes/"Synregel i
  vattenpelaren", "En synregel for fiskparen", "Overlapp i fiskparen",
  "Bottenfiskens hojdprofil" (o-umlaut). Since section 270 every fish ->
  fish pair's capture p is the per-ENCOUNTER capture of a HUNGRY predator
  (repeated strikes and pre-strike escape q 0.8 included; satiation stays in
  Holling h and the reserve-room cap): 0.52-0.63 by the prey:predator length
  (bluefish line), was the per-strike 0.2 (benthivores 0.3); and the prey's
  schooling (dilution, confusion, one meal per school met) is a factor F on a
  in the periods the prey school, computed against rule A's own radius at the
  new p (herring and sprat 0.9 of the biomass schooled by day, Norway pout 0.4,
  none at night; mackerel always): research_notes/"Fangstsannolikhet for
  fiskbyten", "Stimskydd i motes-a", "Vitlinglojans stim", "Fangst och stim i
  fiskparen" (the combined derivation and gate). Since section 280 the rule's
  light below 65 m is the measured K_deep 0.09 (VOTO gliders; was 0.06 judged;
  research_notes/"Ljus under 65 m", "Djupljus i synparen"). Values (the 270 value in
  parentheses where 280 moved it, else the pre-270 value):
  planktivores -> zoo 0.0122 (243.3); benthivores -> infauna 0.0256 (269; was 0.036), -> epifauna
  0.110 (0.15), -> Nephrops 0.308 (0.44), -> planktivores 0.02431 (0.02905), -> whiting 0.03745 (0.04581);
  whiting -> epifauna 0.0116 (232: a_enc e x the vertical overlap
  H_bed/H_whiting; was 0.27), -> planktivores 0.05913 (0.06357), -> zoo 0.000138
  (copepods only since 245; was 0.0023), -> krill 0.041 (0.043), ->
  benthivores 0.2455 (0.2687; flagged open, OFF on the prey side, whiting's
  height above the bed unmeasured); water column -> planktivores 0.02348 (0.0279), -> zoo
  3.13e-05 (245; was 0.000241), -> krill 0.0107 (0.0117), -> benthivores 0.09443 (0.1162;
  stage_access [0.3711, 0.01256] ([0.3745, 0.01112]): hake out of this pair (its
  score counted whiting), f_A also carries the members' capture p per stage and
  the adults' bottom-2-m share, ling a mixed searcher with its own window;
  booked M2 0.058 (was 0.0833, the 223 broad pool); research_notes/"Vattenpelarens
  vuxna bottenfisk", "Langans indata", "Sej och ungfisk i samma hal"), -> whiting
  0.08608 (0.1045), -> mackerel 3.346e-05 (0.000137; OFF in every reading); mackerel -> planktivores
  0.04579 (0.0248; herring and sprat only), -> zoo 0.00084 (245: measured clearance,
  daytime biting on Calanus; was 0.0023), -> krill 0.00382 (0.0039); planktivores
  -> krill 0.0214 (0.023), benthivores -> krill 0.00641 (0.00679; before 269: section 253: the measured box
  light, 44 SMHI CTD PAR casts, ~x6 the old central profile at 80-150 m;
  research_notes/"Ljus under 50 m"; section 262: the day layer deeper over
  150-250 m beds and the < 100 m class weighted by krill presence, Sep-Apr 0.43,
  May-Aug 0.05 of beds >= 250 m; research_notes/"Krill over grunda bottnar",
  o-umlaut). Every krill pair is a
  section 220 encounter in the band convention with a
  `depth_access_table` (section 245: a per-cell multiplier on a by bed
  depth, equal-cell mean 1, never on visibility; bed feeders meet the
  krill layer only over beds < 150 m) (sections 220, 221, 223.15, 223.26, 228; no
  predator eats infauna or Nephrops, the water column no
  epifauna). The
  benthic pairs are a_enc x an exposure factor e derived per prey item
  type (buried bodies found only by a cue, cropped arm tips and siphons,
  crab size window, flatfish chemo-tactile width; infauna e 0.165,
  epifauna 0.43 / 0.39; research_notes/"Exponering av bottenbyten",
  Swedish letters). Since section 340 they carry the B1 factor (below):
  saturated at the chain a, they were the year-round satiation of 325. The benthivores' ceiling
  is 26.18 MJ/t/tick at the bottom temperature (223.15), per prey since
  223.28: ceiling_j = 26.18 (E_j/4.184)^0.25 / armour_j (gastric
  evacuation ~E^-0.75; armour epifauna 1.75, Nephrops 2.0), h = E /
  ceiling_j (planktivores 222, whiting 177, epifauna 258, Nephrops 286,
  infauna 112; research_notes/"Magtomning och energitak", Swedish
  letters); every other predator keeps h = E / its ceiling. The predator
  ceilings are Bjornsson-anchored (x1.30, 223.26): whiting 31.34 (bottom
  layer), water column 29.79, mackerel 66.22 (field-anchored Cmax, 228.2). Never set a from
  model output. Since section 296 every pair a of the planktivores is x0.36,
  of whiting and the water column x0.16 (the values listed above are before
  296): the measured-a level of the field anchors that measure a without the
  ration (herring field clearance, R ~ L; Rindorf & Gislason 2005 whiting
  slope, transferred to the water column [J]); one factor per predator keeps
  the diet shares (budget_gate unchanged). The step the chain takes as 1
  (search effort, encounter realisation) is unmeasured; ration / density
  anchors sit x5-30 lower (research_notes/"Motesfaktorn per grupp",
  "Krillsidan", o-umlaut / a-umlaut). Mackerel and the benthivores unchanged
  then; section 340 sets every fish group's level (below).
  Since section 299 the gadoid-eye Ke is 0.002 lx (Aksnes & Utne 1997 fit of
  Anthony 1981's cod thresholds at F 1; one corner of an unmeasured 2e-4 -
  0.07 lx bracket): 13 visual pairs re-derived through the 280 chain (a x1.04
  - 1.25, dark_ratio, class tables, the WC windows), and whiting's factor
  x0.154 (Rindorf's anchor held at the new chain a), which the water column's
  transferred factor follows (the values listed above are before 299). Why:
  at Ke 0.02 field saithe could not eat their field ration at their field
  bed depths (budget_gate's section 298 block: 1.10x, 5 short months; now
  1.41x, none); research_notes/"Morkersyn i synparen", "Djupgradientens
  barare" (o-umlaut / a-umlaut). Checkpoints before 299 are invalid.
  Section 340 (B1, user: activity-adjusted, every fish group; the values
  listed above are before it): each fish group's pairs x a factor so its
  potential (budget_gate 298: T = 1, field spread, start densities, annual
  mean) is its field ration per ACTIVE fish-day = field Q/B / active share
  (cod accelerometer 0.65, van der Knaap 2021; herring, sprat, mackerel,
  spurdog swim continuously 1.0; members without data take 0.65 [J]):
  benthivores 4.46/0.65 = 6.86 (was 8.43), whiting 4.2/0.65 = 6.46 (7.48),
  planktivores 6.2/0.851 = 7.29 (19.7), mackerel 4.99 (its energetic need
  per tonne present, user; presence-weighted) / 1.0 (16.0); water column
  2.83/0.684 = 4.14 against 4.00 today: unchanged (no a is raised). Class
  split from ICES single-fish stomachs only for the benthivores (resume 337:
  bed x0.0283, fish x0.260, krill x0.0819); whiting x0.45, planktivores
  x0.128, mackerel x0.127 on every pair (no split measured). The diet gate
  now flags benthivores -> planktivores and -> whiting (encounter share x4.7
  and x3.6 the booking; the stomach split is cod-heavy, Kattegat cod eating
  fish and gobies). Frozen fix116 realises ~0.65 of a potential (move time,
  placement, clumps on eaten beds; resume 338-339). Scripts and notes:
  research_notes/"Motestakt ur magar" (o-umlaut) calibrate_b1.py,
  apply_b1_library.py, b1_test.md, growth_analysis.md. Checkpoints before
  340 are invalid (payoffs changed): retrain.
  Sections 341-345 (history): seal B1 x0.614 and A 0.7 (341), porpoise B1
  x0.0203 without A (343), the seal target found to be 0.76 of the field
  ration (5.1 % BM/d = 4.1 kg/d over an 80 kg adult; the model cost was
  right, 344.14) and both reverted (345). The encounter-rule kappas
  (observation) still carry the chain a on every B1 pair.
  Section 346 (user: one consistent rule, supersedes 340-345's factors):
  every reserve-room DM (five fish groups, porpoises, seals) has
  a = min(chain a, B1 a) on every pair, chain a = the library before 340
  (git 81cb675^), the B1 a setting the T = 1 potential (budget_gate 298,
  annual mean, start densities; fish at the field spread, mammals at equal
  cells) to the field ration PER DAY (no activity / foraging divisor: the
  model has no required rest, so a divisor hands every group 1/active share
  of the field ration) in gross MJ at the prey static qualities. Fish: field
  Q/B x the booked diet's energy (M2 x B shares): benthivores 4.46 x 3348 =
  14 931 MJ/t/yr (potential 3.29 t: the encounter diet is fish-richer, 4540
  MJ/t; class split kept, s 1.7498: bed x0.002577, fish x0.023646, rest
  x0.0074459), whiting 4.2 x 4955 = 20 813 (x0.12109), planktivores 6.2 x
  4699 = 29 133 (x0.10348), water column 2.83 x 5770 = 16 329 (x0.51221),
  mackerel 4.99 per tonne present x 4807 = 23 988, presence-weighted
  (x0.12103); seals 0.30 MJ/kg/d ME / 0.87 / 0.8 at sea = 157 330
  (x0.31163, 30.3 t); porpoises 17 MJ/d per 40 kg = 155 125 (x0.0057053).
  No pair capped. budget_gate's 298 block reads SHORT in tonnes for the
  benthivores (0.74) and whiting by construction (the target is energy). The
  margin above the field ration can only come from realisation (placement,
  move time tau, clumps): frozen policies trained in a satiated world are
  no test; retrain. research_notes/"Motestakt ur magar" calibrate_rule346.py,
  seal_ration.md.
  Section 348 (user): the same rule with every group at its DESIGNED month
  density in the box (`field_diet.design_density`: planktivores 2.111 x
  season / (1 - J/B), annual mean 3.62 t/km2, not the July 4.72; water column
  and mackerel outside_density x season; others the start density), prey and
  own interference density, in budget_gate's 298 block. Factors: benthivores
  s 2.0161, whiting 0.12577, planktivores 0.099691, water column 0.59273,
  mackerel 0.12589, seals 0.38350, porpoises 0.0075230 (the 346 values in
  the line above). Why: at the designed densities the 346 a gave the mammals
  0.87 / 0.90 (porpoises / seals) of target, at fix119's realised year-1 prey
  0.77 / 0.79; with 348 at that prey 0.91 / 0.89 in year 1, 0.70-0.80 in
  years 2-3 (planktivores below their design, fish drift: open; static
  projection). calibrate_rule348.py, rule348/.
  Sections 349-350 (provisional, user, 2026-12-04; in fg_library.yaml, no
  library flag needed): (349) the water column's window arrivals by bed depth
  (`outside_entry_depth_table` rows {depth_m, weight}: saithe GOV bed shares /
  the 60x60 class cell share, equal-cell mean 1 at load; replaces the W / N
  `outside_entry`, refused together; open_pool), its start on that shape
  (`spawn: {mode: equilibrium}`, habitat._dm_bed_maps) and a one-way depth
  mask (`descend_only_bed_depths` [100, 150, 250]: a move into a shallower bed
  class is masked, habitat.descend_move_mask, both engines); FG editor fields
  for both. Copy P: the 348 rule with the factor PER PAIR (each booked pair's
  potential = the group's ration x its booked diet share; calibrate_perpair.py;
  WC -> mackerel and seals -> WC capped at the chain a). (350) the potential
  is the mean of the engine's PER-TICK responses
  (`field_diet.POTENTIAL_PER_TICK`: budget_gate's 298 block lays the month's
  ticks along the cell axis); the month-mean a credited the day/night swing
  (water column x1.10, planktivores x1.05, others <= x1.02). 348 scales at 350:
  benthivores 2.1040, whiting 0.12663, planktivores 0.10616, water column
  0.71624, mackerel 0.12824, mammals unchanged (rule350/design); the library
  holds the copy-P a's at 350 (rule350/perpair). Open: with design prey the
  water column over 150-250 m beds can assimilate 8 953 MJ/t/yr at T = 1
  against a foraging cost of 10 279 (the class gradient is the PREY's depth
  and light: saithe Hs 40 m moves it +3 %), and the level has no margin over
  T = 1 (the engine realises 0.72-0.81 of it). Retrain (--init-from works).
  research_notes/"Motestakt ur magar" rule349/ (results_fix123.md), rule350/.
  Section 351 (user, 2026-12-04): the benthivores' Q/B 4.46 (the 223.9 closure,
  kept in 267.3) re-closed on today's inputs: (FMR 8 891 + P 0.74 x E_t 4 716 +
  gametes 181) / 2 532 MJ assimilated per t of booked food = 4.9612
  (field_diet.FIELD_QB); all six benthivore pair M2 x 4.9612/4.46 (as 268 did:
  infauna 0.04405, epifauna 0.60068, Nephrops 0.025028, planktivores 0.1138,
  whiting 0.20023, krill 0.038933; the two SMS pairs too, user), so the booked
  diet and its energy are unchanged; copy P re-run: the six benthivore a's x1.27
  (near the ceiling), every other a kept. feeding_cost 1.02 and c 0.69 kept
  (user): re-derived at the new ration's SDA it would be 0.992 < the rest cost;
  cost_vs_ration reads 1.01. Derived r: infauna 1.044, epifauna 1.817, Nephrops
  0.365 /yr; the three benthos K tables x1.004 / 1.035 / 1.007 keep the
  equilibrium starts (223.26 convention). research_notes/"Bottenfiskens
  budget 351" (reclose/). The water column moved to the `bottom` layer (user;
  RM 3.036, copy P re-run: its a's -1 %); cost_vs_ration 1.14 -> 1.07.
  research_notes/"Vattenpelarens budget" (layer351/, smr/, rest_cost_by_group.md).
  Section 352 (user): the porpoises' spring deficit (Jan-May at design prey
  6 197 MJ/t, the planktivores' presence and lean spring herring) is the size of
  the field's yearly blubber swing (4 000-7 000 MJ/t) but was 2.4x the reserve:
  max_energy_reserve 2800 -> 7706 (mobilisable winter blubber lipid + protein
  250), u 0.032, starve_rate 1.455; porpoises present all year (Waggitt 2020
  maps near the box, acoustics). research_notes/"Tumlarnas vinter".
  Section 353 (user): whiting -> benthivores booked 0.1067 -> 0.0175 (SMS partial
  M2 scaled to the box, the middle of 0.011-0.024; the stomach booking was 3-10x
  SMS, the encounter and the pre-349 realised value). Since copy P (349) a booking
  sets its pair's a, so it was eaten; copy P re-run for whiting (benthivores a
  x0.18, its other four x1.08-1.11). Frozen fix123 probe, unfished: benthivores
  1.00 / 0.98 / 0.99 on 351+352 -> 1.08 / 1.09 / 1.13, peak 1.15 in year 4, 0.64 in
  year 10 as the seals (+20 %/yr, no K) reach 6.9x: the seals decide the longer trend.
  With r_max at the ideal fill (353, both mammals) the seals grow +11 %/yr and
  the benthivores peak at 1.26 in years 6-7 (1.18 in year 10).
  Porpoises -> whiting booked 0.1407 -> 0.030 (offshore diet share 3 %; the
  coastal booking was whiting's whole design deficit, -0.09 /yr unfished),
  copy P re-run for the porpoises (month check B 0.82 -> 0.88); whiting
  year 1 0.85 -> 0.96 while the porpoises live. research_notes/"Ombokning
  av bottenfiskens predation".
  Section 357 (user, 2026-12-05): whiting's design against the field (GOV box 2000-25 +0.03 /yr under
  fishing; the design gave -0.06): benthivores -> whiting 0.20023 -> 0.13 and water column -> whiting 0.157 ->
  0.13 (box stomach M2 of 250.6, the 353 convention); copy P re-run for both predators (whiting a x0.656 /
  x0.826, their other pairs x1.002-1.010). Whiting's design: +0.115 /yr unfished, +0.035 fished.
  research_notes/"Vitlingens design", "Vitlingens samforekomst" (o-umlaut).
  Section 359 (user, 2026-12-06): the zooplankton's start in `mareld2.yaml` 35 000 -> 24 350 t (training range
  12 175-48 700), A17's WP2 0-25 m annual mean 6.76 t/km2 (the 183.6 target); copy P had used the 35 000 t summer
  start as the design density every month, so the planktivores' a was set for 9.76 t/km2 while their engine sees
  ~6.8 (ration 0.83 of Q/B). The four zooplankton pairs' M2 x 35000/24350 (booked flows kept: planktivores 2.317,
  mackerel 0.12936, whiting 0.0056057, water column 0.0024435); copy P re-run: planktivores -> zooplankton a x1.428,
  mackerel x1.432, whiting and water column -> zooplankton capped at the chain a. Frozen fix127 u134: planktivores
  0.68 -> 0.72 of design. research_notes/"Planktivorernas niva" (a-ring) summary.md, rebook/.
  Section 363 (user, 2026-12-06, option B of 361): copy P's ration target is the engine's own need at T = 1 where
  that exceeds the field Q/B: feeding cost (RM x year-mean temperature x feeding_cost x 1460) + P x the tonne
  price at s_ref + the new tonnes' reserve P s_ref ME (a new tonne arrives with an empty reserve) + gametes,
  over the booked diet's net gain per tonne (closure_check.py). `field_diet.FIELD_QB`: planktivores 6.2 -> 6.4809,
  water column 2.83 -> 3.0179, benthivores 4.9612 -> 5.0351 (whiting 0.83 and mackerel 0.46 of their field value:
  unchanged); booked M2 untouched (the coverage lift carries it). Copy P: planktivore a x1.07, water column
  x1.13-1.16, benthivores x1.035. Frozen u134: planktivore growth 0.60 -> 0.67 of P, B / design 0.72 -> 0.74 in
  year 3, benthivores +4.5 %. research_notes/"Planktivorernas niva" (a-ring) summary.md, optionB/.
  Section 364 (user, 2026-12-06): the porpoises are an open window on the North Sea population (the box ~0.55 %
  of ~340 000 animals; a tagged animal leaves a 60 km square in ~4 d): open_pool.migrate on the group total
  towards SCANS-IV NS-L 0.023355 t/km2 (84.08 t) x the Waggitt Skagerrak season (0.97-1.05), k 40 /yr
  (0.027397 per tick: the steady deficit of a sustained in-box difference, 35-47; 78-93 for pulses; a random
  walk from Stalder et al. 2020 checked on the Skagen tracks), arrival fill 0.7. New DM key
  `outside_entry_residents` (open_pool.RESIDENT_KEY, both engines, FG editor field): the arrivals join the
  cells holding at least one unit, pro rata with their adults (the mirror of the export; the entry edges only
  when no cell holds one) - spread over edges the ~0.2 t/tick import would fall below the 5 kg sweep. Every a
  unchanged; since 364.1 (user) r_max 0, the open-pool convention of 245 (g pays M1 only, 7.08e-05; r_max 0.1
  had moved the level < 1 % at this k); porpoises out of warmup.reanchor; their edge is closed (266.16). Why: frozen fix129 u200 grew them +8 %/yr to 2.15x in 10 years against a flat field
  level. Retrain (--init-from). research_notes/"Tumlarnas utbyte" design.md, evidence.md.
  Benthivore RM = SMR 2.773 (was routine 1.2 x SMR; user: rest costs SMR for
  a group that can stop), feeding_cost 1.2249 and movement_cost 1.9214 keep
  the eat and move cost per tick.
- Daylight (opt-in, section 137): a pair with `dark_ratio` < 1 has
  `a(t) = a * m(t)`, m from the sun's elevation vs `light_threshold_deg`,
  normalised so the library `a` is the annual mean; every DM then also
  observes the light level (last input slot). Since section 269 the visual
  fish pairs take the vision rule's night/day, since 270 x F_night / F_day of
  the schooling factor, since 280 at K_deep 0.09 (water column -> planktivores 0.14, -> benthivores
  0.209, -> whiting 0.172, -> mackerel 0.916, -> krill 0.0257; whiting ->
  planktivores 0.375, -> benthivores 0.641; benthivores -> krill 0.0366, ->
  planktivores 0.28, -> whiting 0.21), stomach values where they exist; the
  list below is the pre-269 history. The lever knows day length, not light
  intensity: rule A swings ~10-15 % more over the year (0.80-0.92 of m(t) in
  Nov-Feb, 1.08-1.15 in Jul-Aug), a timing error of at most ~3 % of a pair's
  flow, left as is (270; research_notes/"Januaris ljusunderskott"). Since section 220 (derived
  night/day ratios): planktivores -> zoo 0.02 (0.03 since 243.3) at 0 deg; benthivores ->
  planktivores 0.06 and -> whiting 0.15 (251) at 0 deg (140 m is too dim
  for -5); at -5 deg (223.26): whiting -> planktivores 0.33 (0.48 since 243.3), -> zoo
  0.78, -> benthivores 0.64; water column (228) -> planktivores 0.30 (0.41 since 243.3),
  -> zoo 0.51, -> benthivores 0.48, -> whiting 0.48, -> mackerel 0.92;
  mackerel -> planktivores 0.16, -> zoo 0.24 (245: night filtering of
  Calanus; was 0.42 from the crustacean stomachs, krill included), ->
  krill 0.42 (a twilight pair) at -5 deg; krill pairs (245): planktivores
  0.57 and whiting none (stomachs: no diel difference), water column
  0.02 and benthivores 0.03 at 0 deg (encounter, measured light 253; flagged);
  benthic pairs none.
- Predation: vectorised, Holling type II with Beddington-DeAngelis crowding,
  hidden (rested) fraction protected, energy gain buffered. Hide floors
  (`visibility_floor`, species or pair; one floor sets both what a predator
  can eat of a resting prey and what every observer sees of it next tick,
  kept by the user, research_notes/"Gom och sinnen"): since section 270 every
  fish group's floor against fish is 1.0 - with schooling and vigilance in a
  no refuge state is left, so a fish's rest is a feeding pause (mackerel,
  whiting, benthivores, water column species floors; the four fish ->
  planktivore pair keys 1.0, explicit since the planktivores' species floor
  0.35 stays for seals). The mammals: seals 0.4 and porpoises 0.55 species
  floors (observation only; 0 had no sense behind it); pairs seals ->
  benthivores 0.9, -> whiting 0.85, -> water column 0.7, -> planktivores
  0.35 (species); porpoises -> planktivores 1.0, -> whiting 0.9, ->
  benthivores 0.75, -> water column 0.9. research_notes/"Makrillens
  antipredatorbeteende", "Planktivorernas golv", "Vitlingens golv",
  "Bottenfiskens och vattenpelarens golv", "Sal och tumlare golv".
  Section 270 changes payoffs and what the observations mean (shapes
  unchanged): checkpoints before 270 are invalid, retrain. Since section
  242 it is a multi-prey response with SHARED handling: the eat shares are
  a foraging time T = sum_j eat_j and attack probabilities p_j = eat_j /
  max_k eat_k, every prey searched for at once, demand_j = B_pred T p_j
  lambda_j / (1 + sum_k p_k h_k lambda_k + w B_pred), lambda = a B_vis
  (Type III a B_vis^2) (`interactions.attack_choice`, `multi_prey_rate`;
  both engines). A DM with `attack_choice: fixed` (section 265; default
  `learned`; FG editor field) has p = 1 on every pair of its menu
  (`interactions.fixed_attack`, GPU `fixed_attack_mask`): it attacks every
  prey it meets and its eat shares set only T; same action layout, new
  meaning, so retrain. Since section 347 a fixed DM has ONE eat action
  (T): its eat block keeps the layout's width, but only `dm_eat_slot`
  (the first menu prey's slot) is open, wherever any menu prey is present
  (`decisions.eat_action_mask`, GPU `action_mask`); the per-prey split had
  no effect, and the masked softmax gave eat more weight the more menu
  prey a cell held. Needs shared handling (refused otherwise); the
  viability rig reads `decisions.prey_available`. Checkpoints before 347
  are invalid for the fish. Set on the five fish groups (265.1); zooplankton
  and the mammals keep `learned`; checkpoints before 265.1 are invalid. A one-prey policy is the old per-pair response
  (`a B / (1 + a h B + w B_pred)`); `shared_handling=False` on the env
  reverts. With equal E/h (every predator but the benthivores) attacking
  every prey pays, so the diet becomes the encounter shares of the
  budget_gate diet gate (every pair passed at 243.3; since section 270 the
  OFF pairs are whiting -> benthivores (equal cells and prey side, flagged
  open), whiting -> epifauna at the field spread, water column -> mackerel
  and seals -> water column on the prey side; the water column's krill sits
  on its booking, 1.01 prey side, 1.06 at the field spread, and water column
  -> benthivores at 2.0 / 1.8 (equal / field) of its re-booked M2, the
  encounter on J at the bed ~2x the field flow, judged by the long-run probe
  after training; planktivores 0.90 of their booked M2); the per-pair form made one prey per cell the
  optimum (239.1). Checkpoints keep their shapes but the eat action means
  something new: retrain. `w` is the per-FG `interference` parameter
  (`interference: 0` = pure Holling; the old gadoid 1.0 of section 86
  removed 2-cell vertical bands; benthivores 0 since 223.28 (the 0.45
  had no fish data; research_notes/"Interferens hos bottenfisk"),
  predators 0.1 (no field evidence), planktivores 0.05 since section
  162 and mackerel 0.05 by the herring analogy (228.3) - 0.7 had no herring data behind it and cut winter intake by two
  thirds). Planktivores -> zooplankton is Type II
  (`functional_response: 2`) with `visibility_floor` 0.5 (section 162).
- Movement: slice-assign, per-action metabolic cost; energy follows biomass.
  Since section 276 a move takes the share tau of the tick
  (`lib/world/relocation.py`): library `relocation_speed` U m/s (or
  [share, U] members), tau = sum share x min(1, 1 km / (U x tick)),
  derived by the loader at `--tick-length`; the moving share forages
  1 - tau of the tick in the cell it leaves with the policy's eat
  preference read before the unit collapse (`decisions.forage_shares`,
  GPU `action_probabilities(..., forage=True)`), pays tau x movement_cost
  + (1 - tau) x feeding_cost and takes its share of the intake (net of
  new tissue) and of the new tonnes with it. tau 6 h: planktivores 0.20,
  benthivores 0.20, whiting 0.23, water column 0.073, mackerel 0.035,
  porpoises 0.071, seals 0.033; absent = 1 = the old rule (a move ate
  nothing all tick). Checkpoints before 276 are invalid. Why: fix103's
  porpoises could not afford to follow the moving planktivores (a
  follower on their own encounter readings held them only with tau).
  A DM with `ashore_share` h (section 324, `lib/world/haul_out.py`; the
  seals, h 0.2) stands for animals AT SEA (the colony kernel's x 0.8):
  every tonne also pays, on every action share, the rest cost of its
  animals' time ashore, rest x resting_cost x h/(1 - h) (+0.25 x rest),
  temperature-scaled but outside the impacts' energy factor; energy only,
  the tonne forages the whole tick; in the growth budget's ideal cost and
  budget_gate; refused with a fed-only growth law. Frozen fix114 10 yr:
  seals 2.36 / 2.62 (fished / unfished; 2.52 / 2.66 without), fill 0.97-
  0.98 - the margin to the box's prey is still ~2x (research_notes/
  "Daggdjurens saknade kostnader", a-umlaut).
  A DM with `movement_speed` 0 has its four move actions masked in both
  engines; zooplankton since section 232.4 (it drifts with the currents
  and chooses only eat or rest/hide - the material of diel migration).
  With `--migration on` a move over the grid edge re-enters evenly on the
  edge cells, except for a DM with its own outside exchange (an open pool
  or an open population's recruit import / emigration: the five fish
  groups), whose edge moves are masked as with migration off (section
  266.16; `env.dm_move_mask`, both engines; tests/test_edge_closure.py).
  The edge had carried the water column from the deep import cells to the
  shallow perimeter, and whiting with it (266.14-266.15). Mammals and the
  zooplankton keep it; checkpoints before 266.16 are invalid for the fish.
  `min_split_biomass` is one indivisible unit (porpoises: one animal):
  since section 313 the units are DRAWN with the policy's expectation
  (`lib/environments/ecosystem_env/unit_draws.py`, GPU `draw_units`):
  a cell below one unit takes one action drawn from its distribution,
  and a cell of n >= 1 units splits its floor(n) whole units over the
  four moves and stay by systematic sampling (one hashed uniform per
  tick, DM and cell, shared by both engines and the +/- candidates;
  shares k / floor(n), every nonzero fraction >= one unit, E = the
  policy's shares; from 256 units per cell, `unit_draws.MAX_UNITS`, the
  159 merge stays). Section 159's deterministic rule (argmax below a
  unit, sub-unit fractions handed to the others,
  `decisions.merge_subunit_fractions`) is `unit_draws=False` on the env;
  `unit_splits=False` keeps the continuous split. Why: the rounding
  erased every move worth less than one animal per direction, and under
  `--frame-average` an untrained move wish is spread over four
  directions - fix112's porpoises wished 0.39 and moved 0.001, the
  seals 0.45 and 0 (ARS saw no gradient). Checkpoints stay valid.
  A spawned cell holds at least `spawn_floor_units` (default 5) units
  (zero-or-floor allocator, both engines; section 272.3). No library
  group sets it: the porpoises' 30 dissolved within the first day,
  inside the unscored warm-up (272.4). The porpoise start is SCANS-IV
  84 t, spawn range 42-168 t (272.1).
  With `simulation_settings.temperature` (section 143) the cost of a DM
  with `metabolism_q10` is `resting_metabolism * q10**((T - t_ref)/10)`,
  T from its layer's monthly table on the daylight calendar; herring
  t_ref is 14 C (the library value is a summer cost), the demersal
  groups (mackerel `mean_0_50m` (228),
  benthivores the `bottom` layer
  since 223.15, whiting since 223.26 and the water column since 351
  (was at_50m; RM 3.29 -> 3.036 re-read at 7.40 C),
  SHARK A16/A17 at each cell's depth, annual 7.4 C) and zooplankton
  `annual_mean`, porpoises none
  (endotherm). On in
  `mareld2.yaml`. Intake is temperature-scaled only for a DM with
  `ingestion_q10` (section 181: zooplankton 2.8, the whole response,
  annual mean 1; it moved the trained zooplankton's spring from February
  to March-April as at A17; every fish group since 244, values in the
  repository map; each Cmax anchor is consistent with the annual-mean
  normalisation within 3 %); `growth_q10` (section 183, zooplankton 3.0)
  scales its growth branch the same way.
- Growth: NDM logistic; DM `s = R/(B*ME)`, `q = s - u` (`maintenance_level`; code default 0, every DM sets it).
  A DM with `income_growth_kappa` kappa (section 184) grows out of this
  tick's income instead, `G = min(kappa I - C, B g (s - u) ec)` in
  `movement.apply_energy_costs` (both engines), and never turns its
  reserve into biomass: no food, no growth, the fat is kept for the
  winter (the reserve-funded law kept growing on it after the food had
  gone). Its derived g is paid over `feeding_season_months` (x 12/n).
  No library group uses it since section 244 (the planktivores had
  kappa 0.87, a budget closure; resume 184.8).
  A DM with `material_growth_share` kappa_m (section 244; excludes
  kappa) builds its new tonnes only out of this tick's food and pays
  the energy from the pooled store: `G = min(B g (s - u) p, kappa_m I p
  / ec, max(I - C, 0), R - u ME B)` on the same path
  (`movement.income_growth`, GPU `income_growth`; reserve branch off in
  the population step). Fat holds no nitrogen, so lean tissue needs food
  eaten now; since 244.10 no net lean growth below maintenance (the
  material law alone grew on the fat in autumn while intake was below
  cost). Every fish group carries
  it (protein route, x A/(A - sda E) to the engine's SDA-net I):
  planktivores 0.43, benthivores 0.49, whiting 0.48, water column 0.48,
  mackerel 0.49; at section 244 with field feeding seasons 6.4 / 8.6 / 9.0 / 8.6 / 4.0
  months (research_notes/"Tillväxt ur dagens föda", a-umlaut,
  o-umlaut). The budget refuses a kappa_m below h(s_n) C's need, s_n
  the reserve at the season's production. The cap acts on the bare
  tick's I (a meal is absorbed over 1-4 days; a gut buffer is open).
  Mackerel migrates since section 246 (5.5-month intake season, r_max
  0), which replaced the x3 g of a resident pool; since section 306 it
  pays a measured lean P 0.0707 /yr with no season factor (g x 0.18).
  Open population (section 250; research_notes/"Oppen population",
  O-umlaut): planktivores, benthivores, whiting and the water column have
  NO r_max and NO feeding season. Their derived g pays the field somatic
  production `somatic_production` P (SMS weight-at-age growth at the box
  J/B: 0.66 / 0.74 / 0.61 / 0.42 /yr): g = P/((s* - u) 1460), r_max and
  the booked M2 out of it. The box is an open nursery / window (0.1-6 %
  of the stocks, recruitment flat in SSB), so its level is I/(L - P) with
  the REALISED losses L, and no K is needed. Recruits are imported
  (`juvenile_stage.recruit_import` t/km2/yr into J at the month's
  start_fill, shaped by the `recruitment` months,
  which then no longer allocate own growth to J: planktivores 0.527,
  benthivores 0.183, whiting 0.172; uniformly over the cells, or since
  section 270 by an optional `recruit_depth_table` (rows {depth_m, weight},
  the loader's `recruit_weight_map` at equal-cell mean 1, so the total stays
  I; both engines, FG editor field): benthivores 2.71 / 1.00 / 0.21 / 0.05
  for beds < 100 / 100-150 / 150-250 / >= 250 m, GOV haddock age 0 and cod
  age 1 - the recruits settle over shallow beds; it places arrivals only, J
  then moves with B; research_notes/"Rekryternas bottendjup"), emigration is a per-capita boundary
  loss (`juvenile_stage.emigration` [e_J, e_A]: 0.1/0, 1.1/0.17,
  0.2/0.3), and the windows migrate (open_pool.migrate, now on a staged
  DM's ADULTS: planktivore adults 2.111 t/km2 x the WP2 presence at k
  36.5 /yr, their juveniles at the same rate since section 409; water column 0.617 x presence at 12 /yr). Every flow is
  booked as the exchange and taken out of the reward (energy_ledger,
  GPU `ledger_rows`). Both engines (`stages.exchange`, GPU
  `_stage_exchange`); tests/test_open_population.py. Frozen fix90
  policies in the built form: planktivores 0.82, benthivores 0.98,
  water column 1.00 every year, whiting 1.25 / 1.55 / 1.84 (its
  predators realise ~0.24 of its booked M2: a level bias, the
  research_notes/"Bytessidans predation" residual; section 251 raised
  benthivores -> whiting to ~0.21 of its booked 0.18 at the start).
  A DM with `regional_carrying_capacity` K (t/km2, section 185) loses
  `r_max/1460 * B_region/K` of its biomass and reserve per tick after
  M1 (B_region = grid-mean density; both engines, with or without
  `--mortality`), kept OUT of the derived g, so it grows at
  `r_max (1 - B/K) - F` (the logistic its r_max prior comes from). The
  loader derives `capacity_loss_rate`. NO library group has a K since
  section 243.4 (the mechanism stays, tests/test_regional_capacity.py).
  Since section 223.37 the benthivores (was 3.39) and the water column
  (was 2.14) have NO K: it counted the box's density dependence twice
  (food competition and predation in the box already act), and the box
  is an open nursery whose recruits are spawned outside it
  (research_notes/"Bestandsreglering", Swedish letters: summary.md; a
  loss cannot stand for a window group's net import). Whiting (was
  0.533) and the planktivores (was 4.8 / 6.1) lost theirs in section
  243.4: they were masks over named defects - the planktivores' g paid
  booked M2 the per-pair engine never realised (with shared handling and
  every diet-gate pair passing, the encounter diets then carried ~0.93 of
  it; today budget_gate's implied M2 is 0.29 of it at equal cells, ~0.37 at
  the field spread),
  whiting's bed pair overshot the epifauna (a 0.27, fixed in 232). The
  open-population form (imported recruits into J, somatic growth
  budget, emigration, exchange for window groups) is the replacement.
  Without K the old gadoids grew at r_max - F, ate the pelagic pool down
  and crashed (184.13), and the pelagic pool grazed the zooplankton
  down year after year (185.17-19). Seals have no K since section
  232.3 (was 0.0075, sections 199, 206, against growth on the old
  gadoids): in a frozen fix87 run they declined by starvation with or
  without it. Without K on whiting and planktivores the same run grew
  planktivores to 1.9x start in 3 years and whiting halved the
  epifauna (corner policies on the old pairs; the retrained long-run
  probe is the check after 243.4). Mackerel has no K (228, user: the most mobile window group). Porpoises have no K; their
  attack rates are x1.5 since section 206 (they fell to ~0.3 of the
  start in 15-20 years at the old rates), except porpoises ->
  planktivores, a 1.12 from encounter theory since section 273 (was
  0.0225, a fit; research_notes/"Daggdjurens attackrater", a-umlaut; the
  bed pairs and seals -> planktivores are open there).
  With the daylight calendar a producer with `light_saturation` grows at
  `growth_rate * P(t)/P_ref` (section 138; 0 at night, needs the site's
  light climate in the manifest). The old `seasonal_amplitude` /
  `seasonal_period` sine is gone. With `simulation_settings.nutrients`
  (section 172) a producer with `nutrient_half_saturation` grows on a
  nutrient pool instead of logistically (K stays a ceiling); alone it
  gives the nitrate cycle but no spring bloom. An NDM's
  `natural_mortality` is its own loss M1 (respiration, sinking, lysis;
  section 173): removed before growth, follows `--mortality`, and
  counted in its derived growth `(r_max + M1 + sum M2)/1460`.
  Phytoplankton M1 0.005 (its sinking loss; r_max 67.882 keeps g 0.0670;
  since section 306 the gross is entered directly, P 244.53 /yr, and M1 is
  no longer in g)
  is on since section 174: pool + M1 give a March bloom; checkpoints
  from before 174 were trained in a flat-phytoplankton world. A
  nutrient-stress loss (`stress_loss_max`, section 175) exists but is
  OFF; since section 177 the summer minimum comes from grazing.
- Grazing NDMs (section 177): an NDM with a checked
  `<ndm>_preys_on_<prey>` pair carrying `max_intake_rate` grazes at the
  start of the population step (Holling II, optional `food_threshold`
  = ERSEM perception term, `grazing_q10` on its temperature layer,
  `growth_efficiency`, `excretion_regeneration` to the prey's pool) and
  counts as a predator in the prey's growth budget. Phytoplankton g is
  therefore GROSS (0.1675/tick): microzooplankton carries the 60 %
  micrograzing as M2 147/yr. A pair with `mixed_layer_reference_m` has
  a(t) = a M_ref/M(t) (grazers feed on concentration); the zooplankton
  pairs use it (half-saturation 50 ug C/l = 5 t/km2 at 10 m on the
  subsurface pair). Zooplankton -> microzooplankton is Type III (prey
  switching, section 178): with Type II the trained zooplankton grazed
  it extinct in March. Zooplankton -> (mixed-layer) phytoplankton is
  Type III too since section 202 (a 0.03, half-saturation 2.9 t/km2):
  Type II grazed the summer mixed layer to ~0.01 ug chl/l.
  A pair on a subsurface prey scales by M_ref/H(t), H = bottom - M(t)
  (section 180). A grazing pair may carry an edible share of a producer
  with a pool, `e = edibility_floor + (1 - floor) N/(N + K)` with K
  `edibility_half_saturation_umol_l` (section 182): set on
  microzooplankton -> subsurface phytoplankton (0.1, 2 umol/l; the
  late-summer Ceratium layer at the pycnocline), which stocks the
  autumn entrainment and raised October-November zooplankton.
- Regenerated N (section 202): `mortality_regeneration` (0-1) returns
  that share of a group's M1 to the nutrient pools in the same tick,
  split mixed / subsurface by where it fed this tick (thickness shares
  if it fed on neither); `egestion_regeneration` on a grazing NDM
  returns that share of its egesta (1 - gge)(1 - excretion) to the
  prey's pool. Zooplankton and microzooplankton 0.5, micro egesta 1.0.
  Both engines add the M1 return after every group's growth. It lifted
  PP 47 -> 57 g C/m2/yr and the May-July zooplankton to A17 levels; the
  production was capped by the new-N supply (~39 g C, f-ratio ~0.9).
  Not in the growth budget (nitrogen, not consumer mass).
- M1 can be exposure-weighted (section 139: `m1_visual_share`,
  `m1_tactile_share`, `depth_risk_ratio`): visual part follows the
  visible biomass and the light, tactile part is stronger on hidden
  biomass. Implemented on CPU and GPU but not set in the library - the
  viability gate in section 139.3 did not justify it.
- `prey_includes_reserve` (section 140): a prey DM's energy reserve is
  eaten with it; the static quality is taken at
  `reserve_reference_fill`. Set for `planktivorous_fish` (section
  140.6; 209): lean 4000 MJ/t + reserve up to 4990 (6250 before 243.3), starvation from 0.079 (247; was 0.2)
  of it, `predatory_fish` (water column, lean 4180 + 2000 at fill 0.45 =
  5080; 228), `mackerel` (lean 4670 + 6980 at fill 0.672 = 9361; 246; its rest cost
  is the obligate swimming floor 4.59, no swim bladder, 228.2),
  `whiting` (lean 3900 + 2000 at fill 0.45 = 4800; 223.26) and,
  since section 223.9, `benthivorous_fish` (lean 3600 + 1800 at fill
  0.5 = 4500; was whole-body 4500 with each new tonne charged its
  reserve on top). Benthivore pair M2 since 223.9: budget Q/B 4.46 (x 4.9612/4.46 since 351),
  the no-pool 17.7 % of the diet redistributed (infauna 0.0396,
  epifauna 0.276 (0.54 today), planktivores 0.245 (0.145 since 223.37: SMS partial
  M2 scaled to the box, as are water column -> planktivores 0.257 (since
  228 the rest 0.247 + mackerel 0.026 at its field biomass) and
  whiting -> planktivores 0.203, 0.07 since 232.1 at the box's prey;
  every M2 on the planktivores x 12000/17000 since 243.3, the booked flow
  kept on the larger pool: benthivores 0.1023, water column 0.174,
  mackerel 0.0186, whiting 0.0545 since 245),
  predators 0.128 - all of it on
  whiting since 223.26, cod's fish prey in the pool being whiting; M2
  0.18 since 223.28 = SMS cod -> whiting scaled to the model's
  cod:whiting ratio, was 0.345). Benthivore resting metabolism re-read at the
  bottom layer: 3.33 (223.26); since 351 SMR, 2.773 (a rest tick costs SMR for
  members that can stop; mackerel's is its obligate swimming floor).
- `functional_response: 2|3` on a predation pair forces the Holling type
  for that pair (section 141); without it a specialist gets III and a
  generalist II, as before. Since section 209 every fish -> fish pair
  is Type II (measured prey switching in North Sea gadoids is negative,
  Rindorf et al. 2006; the old Type III on gadoids -> herring was a
  stability fix, 141.4); seals -> planktivores stays Type III (166).
- Pair shares (section 208, both engines, each in (0, 1], inert at 1):
  `accessible_fraction` f scales the prey biomass in the pair's Holling
  term and harvest cap (infauna out of reach, Nephrops in burrows);
  observations are untouched. Benthivores -> epifauna 0.62 (223.15), whiting
  -> epifauna 0.29 (sections 221, 223.15, 223.26), water column -> whiting
  0.47 (gape; stage access since 230), porpoises -> water column 0.054
  and seals -> water column 0.029 (prey size, 232.1; written as
  `stage_access: [f, f]` since 244.9, as water column -> mackerel 0.14:
  on a prey without a juvenile compartment `stage_access` is one share of
  the whole group and f_J = f_A is required - mackerel's f_A alone
  (0.068) would have halved that pair; only the habitat shares stay
  `accessible_fraction`); the infauna pair's 0.2 became the
  infauna's own refuge in 223.12. On a prey with a juvenile compartment
  (planktivores, benthivores; 223.32; whiting since 230) a pair may carry `stage_access:
  [f_J, f_A]` instead (members' prey-size windows on the stage lengths):
  since 232.2 each window weighted by the predator lengths' share of a
  (a ~ L^-2 for fixed-R encounters; ~L^-0.36 for cod) and normalised
  over all prey-group tonnes (research_notes/"Fonsterviktning", o-umlaut):
  water column -> benthivores [0.42, 0.12] (243: re-weighted by the
  overlap a's member shares), -> planktivores [0.65,
  0.18] (243.3), -> whiting [0.41, 0.080]; mackerel -> planktivores [0.020,
  0.0029]; whiting -> planktivores [0.18, 0.0073], -> benthivores [0.038,
  0.0064]; benthivores -> planktivores [0.62, 0.18], -> whiting [0.68,
  0.24] (251: cod's window on whiting 0.44, the item p95); seals -> benthivores [1, 0.50], -> whiting [1, 0.84];
  porpoises -> benthivores [1, 0.63], -> whiting [1, 0.95];
  research_notes/"Arsungarnas andel" (A-ring)
  parameters_B.md. `predator_share` phi
  (`eat = min(eat, phi)`, a hard cap on a learned action) is REMOVED
  from the library since section 221; the mechanism stays in both
  engines, inert at 1 (tests/test_pair_shares.py). It stood in for
  saturated pairs and missing structure (cod piscivory in the
  benthivores; a never-depleting benthos), which density-dependent a
  (220) and the epifauna group (221) now carry. Do not reintroduce it;
  a mean field a phi, h / phi failed too (208.5).
- `growth_rate` is DERIVED (`lib/world/growth_budget.py`, section 129): DM
  `g = (r_max + M1 + sum checked predation_mortality) / ((s*-u)*1460)`
  (an open-population DM with `somatic_production` P: `P / ((s*-u)*1460)`,
  section 250),
  NDM `r = (r_max + sum M2) / 1460` (with P: `P / 1460`, sections 268, 306).
  Section 306: `somatic_production` ("Gross production" in the FG editor,
  up to 1000 /yr) is any FG's MEASURED gross production at ideal
  conditions; M1 and the booked M2 stay out of g, so unchecking a
  predator or `--mortality off` leaves g alone. Set on phytoplankton (both
  layers) 244.53, zooplankton 57.98 (today's gross kept to full
  precision: g unchanged with mortality on), mackerel 0.0707 (no
  feeding season); with these, the M2 booking reaches g only for the
  benthos (r_max is a net recovery rate there), and otherwise feeds the
  diet diagnostics. With `--mortality off` zooplankton's g is now x1.86
  and phytoplankton's x1.03 what it was (viability rig default); an income-funded or material-capped
  DM's g is x 12 / `feeding_season_months` (sections 184, 244); a `regional_carrying_capacity`
  loss is not in g (section 185). s* is the reserve a DM settles on
  under ideal conditions (checked prey at the Holling ceilings, the best
  pair at the whole eat share since phi is gone (221), eating every
  tick; closed form from the library, no policy - section 160); it
  replaced the full reserve 1 - u, which the hunger gate never lets a DM
  reach. Checking/unchecking a predator in the FG editor moves the prey's
  growth; muted FGs are absent. A pair a group-biomass reward cannot
  learn (cannibalism) does not belong in the budget: within-group
  cannibalism is unchecked (section 160); cross-group fish predation
  (predators on juvenile benthivores) is a learnable pair and is in it. With `--mortality off` the loader leaves M1 out of an r_max g (pass
  `apply_natural_mortality` to the loader wherever an env is built). Edit
  `r_max`, `natural_mortality` (M1, non-FG losses only) or the pair's
  `predation_mortality`, never `growth_rate` itself.
- Hunger gate `h = min(1, max(0, (1 - s)/(1 - u)))`: full
  appetite up to the maintenance level, zero at a full reserve (section 133);
  `satiation_scale` no longer exists (section 130). Since section 240 a DM
  may carry `appetite: reserve_room` instead: h = 1 and each tick's
  assimilated gain capped at the reserve room (1 - s) B ME
  (`predation._reserve_room_cap`, both engines; the reserve is clipped at
  B ME, so h = 1 alone would discard energy). Its ideal reserve s* is then
  min(1, (C - cost - P ec)/(P ME)), in practice 1, so g = gross/((1 - u)
  1460). Since section 340 every fish group takes s* from the field instead
  (`growth_reference_fill`, option A of 325.4; FG editor "Growth paid at
  fill s*", 0 = off): g pays P at the field mean fill - planktivores 0.69
  (start_fill over the set point's growth window; the window gate x (f -
  u)/(target - u)), benthivores 0.62, whiting 0.56, water column 0.71,
  mackerel 0.71 (outside_fill, presence-weighted); section 346 put the
  mammals at their start_fill mean 0.7 too, and section 353 (user) took them
  back to the ideal fill s* = 1: a rate is paid at the fill it was measured
  at - a field P at the field fill, r_max (growth far below K) at the ideal
  fill; at 0.7 the satiated seals grew 1.45x r_max (+20 %/yr against the
  field's 0 to -3 %/yr; now +11 %/yr, left as is, user). Porpoise break-even
  fill 0.37 -> 0.52. Set on every fish group since 244.10 (benthivores since 240:
  cod eat at Cmax at livers above the wild maximum, research_notes/
  "Tillvaxt mot ranson", a-umlaut; herring fatten fast; no fish data
  support the gate). Each frozen fix89 probe reached fill ~1; the web
  effects seen there are the named defects of 244.11, not the
  appetite. Zooplankton
  stays on the gate: with frozen fix86 policies its fill stayed ~0.6
  while s* = 1 cut its g by a third and the plankton chain collapsed
  (240). Since section 323 the mammals too (no lipostat in their data,
  247.1; seals eat least in the moult, when thinnest): frozen fix114 under
  the gate held porpoise fill 0.82 > s* 0.776, gross 0.233 against the 0.20
  g pays, so porpoises grew above r_max (3.2-3.8x in 10 yr); with the room
  fill was 0.97 / 0.98 (porpoises / seals) every year. They still grow at
  ~r_max wherever food never binds: no K (user: never a K unless the user
  says so). Since section 271 the
  planktivores' room ends at a light-entrained set point s_T(t) (herring
  share; `lib/world/set_point.py`), the user's provisional exception to
  the no-season rule for an endogenous clock entrained by photoperiod. Before moving a group, a frozen-policy probe must
  show its realised fill rising to ~1 (the s* = 1 g assumes ideal food). `sda_fraction` (section 240)
  is the specific dynamic action as a share of the INGESTED energy, netted
  from every pair's assimilation in `energy_gain_mat` (and in s*'s C);
  benthivores 0.10 (biomass-weighted), whose `feeding_cost` is now the
  foraging activity only (2.0 -> 1.18 -> 1.02 since section 267, x 3.33/2.773
  = 1.2249 since 351 with RM = SMR, same eat cost; = (group
  field metabolism 8 891 MJ/t/yr, 2.27 x SMR, otolith carbon for 0.90 of
  the biomass - SDA at the booked ration - the growth_cost synthesis of the
  field growth)/RM: a wild fish pays its growth's synthesis inside its
  field metabolism, so a cost from FMR - SDA plus a separate c counted it
  twice; research_notes/"Faltmetabolism kolja och plattfisk", a-umlaut,
  and "Bottenfiskens budget"). Since section 244 every fish group: the
  others carried "SDA 0.17 of half the ceiling" inside feeding_cost
  (0.17 is FB4's share of ASSIMILATED energy), now moved out:
  planktivores 0.11 (feeding_cost 2.0 -> 1.65), whiting 0.12 (2.19 ->
  1.50), water column 0.12 (2.27 -> 2.14, saithe field budget), mackerel
  0.12 (2.24 -> 1.02). `growth_cost` c (section 241) is the
  synthesis cost, J per J deposited: the mass-balanced growth buys a
  tonne for `ec + c (ec + s ME)` (`energy_balance.tonne_price`, both
  engines, income branch too; the reserve-funded branch ignores it
  with `--no-mass-balance`), nothing
  at maintenance; s* uses (1 + c) P. Benthivores 0.69 = biomass-weighted
  0.70/deposited - 1 on the engine's own losses (cod 0.49; slope
  decomposition in research_notes/"Tillvaxt mot ranson"), so the
  growth-ration slope (0.28-0.37 vs lab 0.30 g/kcal) is now an input,
  not a test. No other group has c: set it only from that group's own
  slope evidence.
- Starvation line and start reserve (section 247). For a `reserve_room`
  fish u is only the starvation onset and the growth floor (no hunger
  knee), so it is the field value: 2 % whole-body fat (planktivores 0.079,
  mackerel 0.057) or the gadoid liver danger level ~140 MJ/t (benthivores
  0.078, whiting and water column 0.070); the mammals (section 323) the
  mobilisable lipid used up, only ME's protein phase left (porpoises 250/7706
  = 0.032 since 352, ME 7706 from the winter blubber's mobilisable lipid, was
  250/2800 = 0.089; seals 525/5200 = 0.101; below the healthy seasonal lows ~0.25 /
  ~0.19); zooplankton keeps 0.5 (on the gate u is also the knee and the set
  point s*). `starve_rate`
  is a calibrated time to death (section 46: catabolism plus deaths, so
  2.7-6.7 RM at an empty reserve), re-calibrated with u to keep each fish's
  resting fast (planktivores 0.0675, benthivores 0.0791, whiting 0.0866,
  water column 0.0681, mackerel 0.0942); the mammals' from the field time
  to death instead (Chossat's ~50 % loss at the measured fasting rate, T95 at
  the active cost from fill 0.7: porpoises 30 d from the blubber burn rate
  (Rojano-Donate 2018, 20-40 d), 1.455 since 352 (was 3.3 %/d -> 15 d, 0.81;
  starve_rate rescales as a flux since 352: a coefficient on u - s); seals
  ~1.5 %/d -> 33 d, 0.31 with the time ashore of 324). A DM's `start_fill` (12 monthly
  field fills; a migrating DM falls back to `outside_fill`) is the centre
  of the start reserve: inference and the probe start at its value on the
  start day, training draws +- 0.3 around it (`FunctionalGroup.
  initialize_state`, GPU `WorldSpawner.reserves`); without it the old
  u +- 0.3 / 0.7. Set on the four resident fish and, flat 0.7, on the
  mammals (323); research_notes/"Svaltgrans och startreserv" (Swedish
  letters), mammals_u.md for 323.

## 6. Commands

```bash
# Train (mandatory --project). Non-interactive: the [Y/n] prompt blocks otherwise.
python3 train.py --project mareld2.yaml --run-name <name> < /dev/null
python3 train.py --project mareld2.yaml --species planktivorous_fish \
    --generations 1 --iter-per-gen 1 --workers 1     # smoke test

# Tests and syntax check
python3 -m pytest tests/ -q
python3 -m py_compile fgconfig/fgconfig.py lib/environments/ecosystem_env/environment.py \
    lib/runners/trainer.py lib/runners/parallel_worker.py train.py

# Mechanics diagnostic: frozen behaviour, no training. Exit 1 = the frozen
# greedy corner fails; judge viability with trained policies (VIABILITY.md 6).
python3 tools/viability.py                                  # ~4 min, see VIABILITY.md
python3 tools/viability.py --spawn configured               # geometry as drawn
python3 tools/viability.py --ticks 300 --seeds 1 --behaviour eat   # smoke test

# Can each DM close its energy budget over its RATION? Seconds, no rollout.
# "min share" = minimum share of the best prey in the diet; a pair that
# cannot pay on its own is low-quality food, not pure loss (section 92).
# Last block, the diet gate (section 232): each generalist's encounter-
# implied diet (a*B_visible shares at the start densities) vs its booked
# diet (M2*B shares); OFF = off by more than 3x - a pair inconsistent
# with the field diet it was booked from, found without any policy.
python3 tools/probes/budget_gate.py
# Section 248: the same gate with the water column and whiting spread over
# the bed-depth classes as in GOV hauls in the box (lib/diagnostics/field_diet.py),
# each prey at its manifest density x a field shape (open pool depth shape, GOV bed
# shares, else uniform; section 252 - never the spawned colony maps, which on the
# 16 x 16 probe grid put whiting over the deepest beds),
# and the realised diets of a run's latest long-run probe against the booked ones.
# Section 249: both also judge from the PREY's side (budget_gate: encounter-implied
# M2 per pair; probe_diets: realised M2) - a prey's derived g pays its booked M2,
# and a pair minor for the predator (benthivores -> whiting) passes the diet gate.
# Section 298: budget_gate's last block, each fish group's POTENTIAL ration at
# its field bed-depth spread (T = 1, every prey attacked, the month's light,
# q10 and krill season; field_diet.potential_ration) against its field Q/B:
# an upper bound, so SHORT (annual) or short months = library and field
# position contradict each other whatever the policy does.
python3 tools/probes/probe_diets.py results/<run-name> [--evaluation N]
# Section 278: each decision maker's crowding (Lloyd's mean crowding / mean,
# lib/diagnostics/crowding.py; 1 = even) per long-run probe against NS-IBTS
# GOV field values (benthivores 3.1, whiting 4.1, water column 5.0). Diagnostic only.
python3 tools/probes/probe_crowding.py results/<run-name> [--last N]
# Section 308.7: do frozen policies leave a grid corner? Each closed-edge group
# started in a corner band of the inference world, followed --days on the
# tensor engine (ring share vs area, near-corner share, max cell, Lloyd).
python3 tools/probes/wall_probe.py results/<run-name> \
    --impact-scale bottom_trawling=0 --impact-scale pelagic_trawling=0
# Section 311: a frozen checkpoint in all eight D4 frames (rotated / mirrored
# policies = rotated / mirrored world); the spread is what training left as
# compass direction (~0 for a --frame-average checkpoint, section 312; since
# section 313 the unit draws add draw noise for the mammals and sparse cells).
python3 tools/probes/orientation_probe.py results/<run-name> [--years 3]
# Plankton against SHARK A17 (section 205): column biomass at A17's
# measured C:chl, surface carbon, nitrate, zooplankton, PP and f-ratio.
python3 tools/probes/a17_score.py run results/<run-name>      # ~2 min
python3 tools/probes/a17_score.py score a.json b.json         # saved runs
# Monthly attack-rate multipliers and producer growth factors (137, 138).
python3 tools/probes/daylight_table.py
# Fishing-effort maps (MW-h/km2/year per cell) from EMODnet -> maps/*.npz;
# the library's trawling tables are calibrated to their mean (section 161).
python3 tools/make_fishing_maps.py
# Mean depth per cell from EMODnet -> maps/depth.npz (section 207).
python3 tools/make_depth_map.py

# GUI, inference, plots
python3 fgconfig/fgconfig.py
python3 inference.py --project mareld2.yaml --run-name <name>
python3 tools/biomass_html.py results/<run-name>      # -> plots.html
```

Useful flags: `--profile sanity|info|deep` (run-size presets; action hacks are off with or without one),
`--visual`, `--rollouts_per_delta`, `--mortality on|off` (default on since
section 231 on train.py, train_gpu.py and inference.py; tools/viability.py
keeps off),
`--tick-length HOURS` (1-6, default 6; section 106),
`--warmup-days D` (train.py with co-evolution and train_gpu.py: each world
first runs D days with the unperturbed policies, shared by the +/-
candidates, and the reward starts from that state - the plankton settle
from the season-blind start totals; default 0, section 200; start totals
are drawn log-uniformly from the manifest ranges; since section 274 the
groups in the manifest's `simulation_settings.warmup.reanchor` -
benthivores, whiting, porpoises, seals - are scaled back to the drawn
totals after it, settled layout, each cell's fill and the juvenile share
kept (`lib/runners/warmup.py`, GPU `reanchor_worlds`; the loader refuses an
id an outside exchange sets: planktivores, water column, mackerel, krill;
FG editor: a Re-anchor checkbox under the Initial Total Biomass Range edits
the list, refused with an Outside Density);
the viewer probe, the long-run probe and inference.py (`--warmup-days`,
default the run's) run the same warm-up and score from the settled state,
start day + warm-up as in training; fix101's porpoises then kept 0.95-0.99
at day 20 instead of 0.48-0.54; since section 277 inference.py warms up on
its `--engine`, the tensor engine with gpu (`warmup.settle(engine=...)`,
`lib/gpu/inference.warm_up`; 60 days at 60x60 ~4 s instead of ~24 s),
with a progress line; with `--visual` the recorded world's warm-up plays
in the heatmaps, the time counting up to tick 0 at the speed slider's pace,
and the status row shows its days, section 326),
`--depleted-patches SHARE` (train_gpu.py, default 0.5: that share of the
training worlds starts with depleted benthic patches, 5-30 % of the cells
at 1-32 % of their biomass - a refuge group loses accessible tonnes - so
the fish meet emptied beds and can learn to leave them; training-world
design, not biology; 0 = off; section 223.12),
`--edge-starts SHARE` (train_gpu.py, default 0 = off, 0.25 suggested:
in that share of the worlds each closed-edge group (the fish) starts, with
probability 0.5, in a patch at a corner or a drawn point along a side
(exp(-d / lambda), lambda log-uniform 0.7-2 cells, share moved 0.75-1:
top cells up to the corner clump's density), half of them on drawn-down benthic prey, so the
policies meet the wall; fix110's benthivores drifted into the south-west
corner over years 2-4 of an unfished run and never moved east off it;
checkpoints stay valid; sections 308.5-308.8; `--edge-dense P`, default
0.5: a moved group also starts dense, its total raised to at least a draw in
the upper half of its range, 1-2x the centre - the drift to the wall is
density-triggered, section 308.17),
`--depleted-beds SHARE` (train_gpu.py, default 0 = off, 0.25 suggested:
in that share of the worlds the benthic prey (infauna, epifauna, Nephrops)
start at one level per world, log-uniform 0.4-0.8, over the whole box,
multiplied with the patches and edge bands; frozen fix110 drifts to the
south-west wall from a dense group on eaten beds, a state the prey's
0.75-1.25x start range never reached; checkpoints stay valid; section 308.11),
`--crop HxW` (train_gpu.py, default off; section 354: training worlds are
blocks of the `--grid` box at a drawn offset per world epoch, see the
repository map; `--grid` must be the project's reference grid),
`--frame-average none|8|4` (train_gpu.py, default none; section 312,
`lib/gpu/orientation.py`: each decision is the mean of the policy over the
eight D4 frames or the four rotations, so no compass preference can exist;
part of the policy, stored in the checkpoints; ~1.9x the tick at 8; a resume
must keep it, `--init-from` converts; replaces section 311's `--orientations`,
which is gone),
`--climate-share SHARE` / `--outside-share SHARE` (train_gpu.py, default 0 = off,
0.5 suggested; ranges `--climate-range -5 5` deg C, `--outside-range 0.25 4`): training
worlds at a drawn water-temperature shift / outside-density scales, a scenario
envelope (section 403; see `lib/world/temperature_observation.py` above),
`--spawn-mix SHARE` (train_gpu.py; absent = the manifest's
`simulation_settings.spawn_mix.share`, 0.5 in `mareld2.yaml`; given, it
overrides it; 0 = off): in that share of
the worlds each group of the random set draws its start pattern uniformly
from its own spawn and the manifest's `spawn_templates` of the uniform,
perlin and colony modes (env_driven left out; today Uniform, Perlin12,
PerlinPatchy, 25Colonies, Colonies10Wide, Colonies25Wide: start Lloyd ~1 to
~17 on 30x30, the fish's own Perlin12 is ~1.1, the field 3.1-5.0); the set
is the manifest's `spawn_mix.groups` (the five fish in `mareld2.yaml`; FG
editor: a "Random choice" box above the Spawn Strategy's Mode, the share in
Project Info), `--spawn-mix-groups`, or the training viewer's "Random
choice" box above each panel's Mode dropdown (ticked from the manifest);
training.jsonl `spawn_choices` (per group, each world's template, null =
own); training-world design, checkpoints stay valid; section 308.9),
`--mortality_multiplier FACTOR` (scales every FG's `natural_mortality`;
`keep = 1 - FACTOR*rate`, needs `--mortality on`, section 88),
`--no-mass-balance` (revert to the pre-116 growth term, which adds biomass
without debiting the energy reserve; the mass-balanced term is ON by
default since section 120 and the library is calibrated for it -
`--mass-balance` is kept as a no-op, sections 114-116, 120),
`--migration on|off` (default on since section 231, same entry points),
`--engine cpu|gpu` (inference.py, default gpu when CUDA is there, else
cpu; section 238: gpu runs the rollout on
the tensor engine as CUDA graphs, ~7x at 60x60 headless, float-noise
equal to the CPU engine (since section 275 statistically equal over long
runs: an encounter draw flips where the float noise straddles it); with `--visual` the state and books are
mirrored into the CPU envs each tick, and `--rnd_baseline` worlds ride
in the same batch as zero-weight candidates; sections 234, 235),
`--policynetwork LAYERS NODES [ACTIVATION]` (default 2 24 tanh since section
231, was 2 30 sig; an omitted ACTIVATION is tanh), `--resume`,
`--local_reward` (per-cell source-tracked reward, sections 79 and 80;
available on `train_gpu.py` as well), `--rnd_baseline [all|solo]`
(random-action `_rnd` curves in the live plot; `all` = every DM random,
`solo` = leave-one-out per DM; on `train.py`, `train_gpu.py --visual` and
`inference.py --visual`, sections 62 and 96), `--norm rolling|fixed`
(heatmap normalisation the `--visual` viewer starts in, default
`rolling`; N toggles it; same three entry points, section 197). Prefer
`--local_reward_norm grid` with the default `log` metric: `sum` rewards
spreading thin and `mean` rewards killing the worst cells (sections 82, 84).

## 7. Working conventions

- **Biology drives, not action-hacks.** Fix parameters/mechanisms before adding
  shaping terms. `argmax_penalty`, `entropy_coef`, temperature annealing and
  `uniform_bias_init` default to off on `train.py` and `train_gpu.py`, with or
  without `--profile` (section 128); they are explicit opt-in flags only.
- Don't redo performance work (batching, vectorisation, slice-assign, CRN)
  without measuring first.
- Changing the Observability matrix, observable impacts, the FG set or the grid
  layout invalidates existing `.pth` checkpoints (retraining required).
- Commit **only** on explicit user request, with
  `--trailer "Co-authored-by: Junie <junie@jetbrains.com>"`.
- Untracked artifacts outside agent scope unless asked: `make_*.py`, `*.png`,
  `ab_test_*.py`, `resume.md`, `konvergensproblem.txt`, PDFs, `results/`.
- Always validate changes with the pytest suite plus a 1-generation training run.

## 8. Deep context - `mareld_resume.txt`

`mareld_resume.txt` (~24 000 lines) is the full project history: every design
decision, calibration, A/B test and open problem, organised in numbered sections
(0 language policy, 1 repo layout, 3 the tick, 5 CLI, 6 project format,
7 GUI, 9-10 ARS/co-evolution, 11 known discrepancies vs the PDFs, 14 git log,
26-28 spawn and multi-world, 35-36 ecological fixes, 41 observability/hide,
46-49 starvation and reward shaping, 63-71 diagnostic arcs,
79 local per-cell reward, 90-92 the viability rig; the latest work is last).

**Do not read it end-to-end** - it is large and will eat the context window.
Search it for the topic at hand and read only the matching section, e.g.:

```bash
grep -n "^[0-9]\+\(\.[0-9A-Z]\+\)\? " mareld_resume.txt   # section index
```

Keep it updated: when an arc of work finishes, append a new numbered section
there (ASCII only) rather than expanding this file.

`resume.md` is a separate, narrower resume for the `fgconfig/fgconfig.py` GUI.
