# Rollout digest, growth and recruit books, analysis panel: design (2026-12-08)

User: a summary and analysis of what happened to the ecosystem in an inference rollout, and why, shown in the
inference viewer; "Jag vill ha en bok for tillvaxt och rekryter". Design only: nothing in lib/, inference.py,
the viewer, the library, the manifest or tests changed.

## Why

The viewer shows the trajectory (biomass tab, score panel of 369) and the per-tick loss shares (`pr/st/im`
line, the predation / starvation / impacts / natural tabs), but not the budget behind a trajectory: how many
tonnes each group produced, imported and lost to whom, per year. A group's change is
dB = growth + import - sum(losses), and today only the right-hand losses and the import are booked. Growth is
missing, and the recruits are hidden inside the import. Without both, an explanation of "why" either comes from
a residual (which also holds every unbooked channel, below) or is a guess.

## What exists (checked 2026-12-08)

- Books, cumulative over a rollout (never zeroed per tick): `loss_starvation`, `loss_predation`, `loss_impact`,
  `loss_natural`, `loss_exchange` (loss_accounting.LOSS_CAUSES), `gain_exchange`, `intake_by_pred_prey`,
  `intake_juvenile_by_pred_prey`, `gamete_energy_shed`, `_extinction_events`.
- Zeroed at env construction (environment.py:121-135) and after the warm-up (`warmup._reset_books`, a
  hardcoded list, warmup.py:182). A restarting control (b0, ticks, spawn, ticked "Restart on change") builds a
  new env (inference.py:1781), so its books cover the new rollout only. A LIVE change (impact or outside density
  with "Restart on change" unticked, sections 225, 366) does not zero them: the totals then mix two regimes.
- GPU: `RolloutRunner.loss_book` [E, 5, G], `import_book`, `diet_book`, `gamete_book`, filled from the step's
  `record` (`_book_diagnostics`, rollout.py:402), zeroed in `reset()` when `diagnostics` is on (rollout.py:240),
  mirrored to the CPU envs each tick by `GpuStepper.mirror` (gpu/inference.py:357). Headless
  `run_gpu_inference` runs with `diagnostics=False`: no books at all.
- `gain_exchange` today holds, in one number: an open NDM pool's import (open_pool.grow), a migrating DM's
  immigrants (open_pool.migrate:601), and a staged group's recruit import AND adult import (stages.exchange:482).
  Consumers: train.py:1496 (`exchange_import`), tools/probes/frozen_years.py, the GPU mirror, tests
  (test_open_dm, test_open_population).
- The long-run probe already writes per-year `diets` ({predator: {ration, tonnes: {prey: t}}}) and
  `year_biomass` (training_progress.py:376), which tools/probes/probe_diets.py compares with the booked M2 and
  field Q/B. The digest below reuses those keys, so probe_diets can read it.

## 1. Growth book

`gain_growth[fid]`: tonnes of new biomass laid down in the box, booked as REALISED tonnes at each write site
(after the mass-balance charge, after any cap), never as a residual. Sub-book `gain_growth_juvenile[fid]`: the
part that went to J (staged groups).

CPU write sites:

| path | site | tonnes booked |
|---|---|---|
| DM, reserve-funded growth | population_change.py:391 (`_apply_decision_maker_population_change`) | positive part of `biomass_delta` after `_charge_growth_to_reserve`; J part = that x `stages.growth_share` |
| DM, income / material growth (every fish group, 184/244) | movement.apply_energy_costs, `stationary_biomass - before` around `income_growth` (movement.py:355) | the whole new tonnes BEFORE the tau split (276 only moves part of them to the moving share); J part from `_juvenile_growth` |
| NDM logistic, depth K | population_change.py:272 | positive realised change, see density loss below |
| NDM nutrient-limited producer | `_nutrient_limited_delta` (`delta`, already >= 0 and capped at the pool and K - B) | `delta` |
| NDM `seed_rate` | population_change.py:253 | booked as import, not growth (it is a seed from outside); no library group sets it today |
| refuge NDM (infauna) | refuge.grow (`fg.biomass` is the whole stock B = A + R; A rides in the reserve slot; the A/R exchange is internal) | per compartment: positive part of `a_new - a` and `r_new - r` (each logistic on its own K, then clipped); the negative parts are density loss (section 3) |
| open NDM pool (krill) | open_pool.grow: `grown - B` = B x rate | B x rate (the exchange is booked there already) |
| grazing NDM (microzooplankton) | apply_ndm_grazing, `gge x intake` (population_change.py:511) | `gge x intake` |

GPU: the same quantities as `record["growth"]` [E, G] and `record["growth_juvenile"]`, from the DM growth
branch, `TensorEcosystem.income_growth` (ecosystem.py:1672; the new tonnes before its tau split at ~1615), the NDM
branch (~2085-2125) and the grazing step; a `growth_book` row in `RolloutRunner`, zeroed in `reset()`, mirrored
in `GpuStepper.mirror`. To read before building: the DM growth and income-growth paths of the tensor engine
(only the NDM branch was read for this note).

## 2. Recruit book

Three things can be called recruits. Proposed definitions:

| book | meaning | where |
|---|---|---|
| `gain_recruit[fid]` | imported recruits: `recruit_import` tonnes into J (planktivores, benthivores, whiting) | stages.exchange (`per_cell`, stages.py:469) / GPU `_stage_exchange` |
| `gain_adult_import[fid]` | section 305's `adult_import` into A | stages.exchange (`adults_in`, stages.py:471): separable from the recruits, both summed into `arrivals` today |
| `loss_emigration[fid]` | the staged groups' emigration (J and A), an "of which" book of `loss_exchange` | stages.exchange (`export`, stages.py:465) |
| `gain_growth_juvenile[fid]` | own production allocated to J (rho share; groups without an import) | section 1 |

Optional internal flow (not in the closure): `stage_graduation[fid]`, tonnes J -> A per tick (exp(-gamma)).
It tells whether imported recruits reached the adults or were eaten as J.

**Open question 1 (user): sub-book or carve-out.** Recommended: SUB-BOOKS. `gain_exchange` keeps its meaning
(every import), and `gain_recruit` and `gain_adult_import` are "of which" books. The other consumers stay
unchanged. A carve-out (the recruits leaving `gain_exchange`) would silently change train.py's `in ... t`
line, frozen_years and three tests.

## 3. Closure and the unbooked channels

Acceptance test, per tick and per group, on both engines (tolerance relative to B, not to the flow: the state
is float32 and a tick's flows are ~1e-4 of B):

    B(t+1) - B(t) = growth + import - sum(losses) [+ transfers]   within float tolerance

The test must be per tick (a cumulative check hides offsetting errors), on a project with every mechanism on
(stages, open pools, refuge, nutrients and layers, migration, currents, unit draws). Channels that change B and
have no book today:

| channel | where | proposed book |
|---|---|---|
| NDM logistic delta < 0 where B > K, and the clip at K | population_change.py:249/272, GPU `min(..., capacity)` | new loss cause `density` (open question 2) |
| algae moved between mixed and subsurface phytoplankton (and lost below, if the map's columns do not sum to 1; the map's coefficients were not read for this note) | apply_layer_exchange (population_change.py:528), GPU layer_exchange | transfer books `gain_layer` / `loss_layer`, outside LOSS_CAUSES (a move between groups, not a death) |
| extinction sweep | apply_extinction_threshold (CPU `lost`), GPU `swept` | booked in `loss_starvation` today; `_extinction_events` counts cells, not tonnes. Proposed: an "of which swept" sub-book `loss_swept` of starvation, so the analysis does not call a sweep starvation (section 304: the sweep was a real share of whiting's import) |
| movement, currents, unit draws, edge re-entry with migration on | movement.py | expected to conserve mass (not verified line by line); the closure test is the check |

**Open question 2 (user): the density loss.** Recommended: measure first. The closure test prints each
channel's tonnes per year on a frozen run. If the K clip is < 0.1 % of the group's losses, book it into
`loss_natural` and say so in loss_accounting's docstring. Otherwise make it its own cause. That adds a row to
LOSS_CAUSES, a sixth row to the GPU `loss_book` and a segment to the viewer's loss line.

Scope: the books are diagnostics only, never read by the reward, the observations or the policies, so
checkpoints stay valid and training is unchanged. The CPU engine books unconditionally, so train.py's CPU
path pays the cost too: measure it there as well.

Plumbing checklist (a book missing from any of these leaks warm-up flows into the rollout or vanishes on the
GPU): `environment.__init__`, `warmup._reset_books`, GPU `record` -> `_book_diagnostics` -> buffer zeroed in
`reset()` -> `GpuStepper.mirror`, loss_accounting (helpers), tests. The cost is to be measured as 369.6 did
(fix130 --visual, ms/tick with and without), not assumed.

## 4. The digest

Written by inference.py at the end of every rollout (also headless; the GPU headless path then needs
`diagnostics=True`, a cost to measure) to `results/<run>/inference/digest.json`. The analysis text, when one is
made, is cached beside it under the digest's hash.

A rollout cut short (a restarting control, a dead world, Ctrl-C) writes a digest marked `partial` with its
last tick, never one that looks complete.

Periods: the rollout's whole years (`tick_time`, the run's `--tick-length`) and a final partial period, each
split at every live change. A snapshot of every book is taken at each boundary and the period values are
differences. Without the split, a live change of fishing would put the whole rollout's catch under one regime.

Contents:

- `run`: run name, checkpoint update, engine, seed, tick length, start day, warm-up days, b0 and spawn
  overrides, impact scales, outside scales, rnd baseline mode.
- `events`: [{tick, kind: impact|outside, values}] for the live changes.
- `periods`: [{start_tick, end_tick, label}].
- per period and group, `budget`: B start / end / mean (t); growth (of which J), import (of which recruits,
  adult import), each loss cause, transfers, and `residual` (expected ~0; a larger value is a bookkeeping
  error, reported as such).
- per period and group, `rates` (/yr on the period's mean B): realised P/B, M2 total and per predator, F, M1,
  starvation, emigration, import; beside them the library's booked values (somatic_production P, M2 per pair,
  the impact tables at the period's scales), read as tools/probes/probe_diets.py and budget_gate read them
  (which helper holds the booked-M2 lookup was not checked; lib/diagnostics/field_diet.py has the densities
  and potential ration, not obviously the booking).
- `diets` and `year_biomass` in the long-run probe's format (training_progress.py:376); juvenile split from
  `intake_juvenile_by_pred_prey`.
- per group: mean reserve fill, action shares (move / rest / eat), crowding (lib/diagnostics/crowding.py).
- `score`: the 369 ecosystem score points per year.
- optional: the same budget for the rnd baseline worlds (trained vs random behaviour, same start).

`drivers`: a deterministic ranking with no language model. For each group and period it lists the flows ranked
by size relative to mean B. From the second period on, it also lists the flows whose rate changed most since
the previous period: for a prey, which predator's M2; for a predator, which prey's ration. This is accounting,
not causation. It says which flow carried the change, not why the flow changed.

## 5. The panel in the inference viewer

- New plot tab `budget`: per group, one bar per period with stacked inflows (growth, recruits, other import)
  above zero and the loss causes below, and a net marker. The residual is shown only when it exceeds
  tolerance. Hover box: the period's numbers and the realised vs booked rates. Filled once per period
  boundary, so it grows during the rollout.
- New tab `analysis`: the `drivers` table as text and, below it, the analysis text when one exists. Active
  after the rollout ends (the `wait_for_close` loop). A button "Analyse" starts the text in a background thread
  so the pygame loop keeps answering, with a status line while it runs. Wrapped text, scroll wheel, no blink
  (calm transitions). UI strings in English with the sv overlay in lib/viz/i18n.py; the text itself in the
  viewer's language.
- A restart clears both tabs with the books.

## 6. The analysis text (optional layer)

Input: digest.json plus a short model context (the groups, the pairs, the known open defects). Backend is open
question 3:

| | `claude -p` subprocess | Anthropic API (`anthropic` SDK) |
|---|---|---|
| billing | the user's subscription | Claude Console, per token (~20k in / 3k out at claude-opus-5-5: about $0.15) |
| setup | `claude` is installed (~/.local/bin) | the `anthropic` package is not installed; Console account |
| latency | slower (starts Claude Code) | seconds to ~30 s |
| context | can read AGENTS.md and grep mareld_resume.txt itself (read-only tools; flags to verify) | a curated context file that must be maintained |

Prompt contract:
- Every causal claim cites a digest number.
- "Accounting" (straight from the digest) is kept apart from "interpretation" (marked as such).
- A residual above tolerance is reported as a data problem, not explained.
- No suggestion to tune a parameter to the outcome (parameters from biology, not fit). The text may name
  realised-vs-booked gaps worth checking.

Default: `none` (the digest and the budget tab only). The text is opt-in per click.

## Not read for this note

The tensor engine's DM growth and income-growth paths; the layer-exchange coefficients; movement's edge and
unit-draw code line by line; where probe_diets / budget_gate look up the booked M2. Each is named where it
matters above; read it before building that part.

## Decisions (user, 2026-12-08)

1. Recruits: SUB-BOOKS. `gain_exchange` keeps its meaning; `gain_recruit`, `gain_adult_import` are "of which"
   books of it, `loss_emigration` and `loss_swept` of `loss_exchange` and `loss_starvation`.
2. Density loss: MEASURE FIRST. Measured (frozen fix130, 60 x 60, 3 years, fished and unfished): 0.2 t/yr
   in the subsurface phytoplankton only (~1e-7 of its losses), 0 in every benthos group. Booked as
   `loss_natural`; no `loss_density` book and no new loss cause (resume 370.3).
3. Analysis text: `claude -p` (subscription), read-only tools, cwd the repository.
4. Headless GPU inference: books OFF (`diagnostics=False` stays); the digest comes from `--visual` and CPU
   runs, and a headless GPU run writes none.

## Open questions for the user (answered above)

1. Recruits: sub-books of `gain_exchange` (recommended) or a carve-out; also `loss_emigration` and
   `loss_swept` as sub-books (recommended).
2. Density loss (K clip, logistic above K): measure first, then into `loss_natural` or its own cause.
3. Analysis backend: `claude -p`, the API, or none for now.
4. Headless GPU inference: books on (cost to measure) or the digest only from `--visual` / CPU runs.

## Step 1 as built (2026-12-08, uncommitted)

- `loss_accounting.FLOW_BOOKS` names the eight books; `reset_flow_books` (env init, `warmup._reset_books`),
  `book`, `split_change`, `split_term` and `closure(env, fid)` -> (inflow, outflow). GPU: `flow_book`
  [E, 8, G] in `RolloutRunner` (diagnostics only, zeroed in `reset()`), rows from the step's `record`
  (`_book`), mirrored by `GpuStepper.mirror`. Training never passes a record: its graph is unchanged.
- Deviation from section 1: `seed_rate` is booked as growth (no library group sets it).
- Every NDM growth and density term is booked in its DIRECT form (clip(term, -B, K - B), B x rate, the
  layer map's (b_mm - 1) B + b_md B_d), never as a difference of two float32 fields; the income-growth
  tonnes are the difference stationary - before (small fields, error ~1e-7 of the flow).
- Closure (tests/test_budget_books.py, mareld2 6 x 7 with M1, migration, currents, mass balance; July and
  early January starts): both engines close every group's budget at <= 1.2e-7 of B per tick (residual
  <= 1e-4 of the tick's gross flow). The test tolerance is 5e-7 of B.
- The engines' float32 STATES differ by ~1e-6 of B per tick in a large slow stock (infauna 3930 t,
  0.34 t growth per tick: 0.0017 t after one tick, 0.3-0.4 % of the growth book). This predates the books
  (the mirror test's rtol 1e-4 on biomass hides it); the parity test compares the books relative to B.

## Step 2 as built (2026-12-08, uncommitted)

- `lib/diagnostics/rollout_digest.py`: `RolloutDigest(env, ticks_per_year, run, library, impact_ids)`,
  `add_tick(t)` after every tick, `finish(ticks, partial, score)` -> dict, `write(path, digest)`.
  inference.py's `run_inference` writes `<checkpoints>/inference/digest.json` when a rollout reaches its
  length (before the viewer waits, so it can be read while the window is open; `finish` leaves the recorder
  as it was, so a live continuation keeps its period), and again, marked `partial`, when the loop ends early (a restarting control, a dead world, Ctrl-C). `--no-digest` turns it
  off. CPU engine and `--engine gpu --visual` (the mirrored books); headless `--engine gpu` writes none and
  says so.
- Live changes are found by the digest itself: each tick it compares every impact map's mean and the
  outside scales with the period's start, so no call site reports them. A change closes the period at the
  tick before it; the event carries the impact scales (start scale x the map mean's ratio) and the outside
  scales.
- Periods: whole years from the rollout's tick 0 (`ticks_per_year` at the run's tick length), a partial
  last period, split at live changes; each period has `year`, `whole_year`, `regime` (the event count).
- Per group and period: `budget` (the books' differences, `other_import` = import - recruits - adult
  import, `residual`), `rates` /yr on the mean B plus `net` = ln(B_end/B_start)/years, `eaten_by` and
  `m2_by_predator`, DM `fill` (reserve / (B ME), tick mean) and `actions` (move / rest / eat shares; the
  action books are switched on for the digest). Not built: crowding, the rnd baseline budgets, the impact
  tables at the period's scales, the checkpoint's update number (the policy files carry none:
  `run.policies_saved` is their newest modification time). `run` holds the run name, never an absolute
  path.
- `booked` per group from the library: `P` (somatic_production), `M1` /yr (the library's per-tick value x
  ticks per year at 6 h), `M1_stage`, `M2` per checked pair.
- `diets` / `year_biomass`: the probe's format over the whole years only (juvenile tonnes in
  `tonnes_juvenile`). `tools/probes/probe_diets.py --digest PATH` compares them with the booked diets and
  M2 (both sides). Its "year n" is the n-th whole year in the list: a year split by a live change is not
  in it, so after a change the labels are not the rollout's year numbers (each period's `year` is).
- `drivers`: per period and group the three largest flows (t and /yr) and, for a whole year after a whole
  year, the three flows (and per-predator M2) whose rate changed most (`changed`), and for a predator the
  three prey whose ration (t/t/yr) changed most (`changed_ration`, ranked apart: a ration is not a flow of
  the group's own budget). A partial period is never compared:
  its rate carries its season (recruits in some months only). Flows below 1e-6 of mean B are left out.
- Measured: frozen fix130 on 12 x 12, 1600 ticks, no warm-up, seed 0, through run_inference: residual
  <= 4.6e-5 (CPU) and 4.7e-5 (GPU mirror) of mean B per period; year-1 budgets of the two engines agree to
  <= 4.5 % of mean B in microzooplankton (turnover ~230 /yr: 0.07 % of its flows), the known state drift;
  the rollout is unchanged by the digest (end biomass identical with and without). Cost: CPU 25.8 s vs
  27.2 s without (noise), GPU mirror 7.1 s vs 5.5 s.
- tests/test_rollout_digest.py (7): periods tile the books, the live-change split, run_inference on both
  engines, probe_diets on a digest, a cut rollout writes a partial digest, finish leaves the recorder alone.

## Steps 3-4 as built (2026-12-08, uncommitted)

- The inference viewer has two new tabs (`_PANEL_TABS` in lib/viz/pygame_viz.py, drawn by
  lib/viz/analysis_panel.py; `LiveVisualizer.set_digest(digest, path)`, a no-op on the stub viewer).
  run_inference clears them at a rollout's start, hands over the digest so far at each period close (no
  file yet), and the written digest with its path at the rollout's end or cut.
- `budget`: one group at a time, chosen in the list at the right (the legend's place), with the key of the
  flows that group has below the list. One bar per period in t/yr (so a partial period compares with a
  whole year): inflows stacked above zero, losses below, a white mark at the net change per year, a dashed
  line before a period after a live change, `*` on a partial period. Hover: the period's tonnes and
  rates, realised P, M1 and M2 per predator beside the booked values, the fill, and the residual when it
  exceeds 1e-3 of the mean biomass.
- `analysis`: the Analyse button, a status line and one scrolled text (wheel): the analysis when one was
  asked for, then "Accounting (from the digest, no model)", `rollout_analysis.drivers_text` (English).
  Nothing runs on its own (user, 2026-12-08: the text only on a click). The button is off until the
  digest is written (the rollout's end, or a cut rollout: its digest is marked partial and the prompt
  says so).
- lib/diagnostics/rollout_analysis.py: `AnalysisJob` runs `claude -p --output-format text --tools
  Read,Grep,Glob --allowedTools Read,Grep,Glob --strict-mcp-config --no-session-persistence` in a
  thread, cwd the repository, `--add-dir` the digest's folder when it lies outside, the prompt on stdin,
  15 min timeout (checked: the session's init lists Glob, Grep, Read and no MCP server). The model reads
  a compact snapshot `digest_<hash>.json` (one entry per line, five significant digits), never digest.json, which
  the next rollout may overwrite during the analysis. A running claude process is killed when the
  viewer's process exits.
  The prompt: the section 6 contract, the language of the viewer (en / sv / it), AGENTS.md 4-5 as
  context, mareld_resume.txt by search only, the digest's path and its accounting text. The text is
  cached as `analysis_<lang>_<digest hash>.md` beside the digest; a click on the same rollout and
  language reads it. A job on an older digest finishes and caches but is shown only for its own digest.
- Measured: `claude -p` reading one line of AGENTS.md: 3 s. One analysis of the 12 x 12 one-year
  digest, Swedish: 2 min 54 s; it kept accounting and interpretation apart, cited digest numbers, flagged
  a partial period as seasonal and listed field checks, not tuning. The run block now carries
  `start_day_of_year` (after the warm-up), which that test digest lacked. A 60 x 60 three-year digest of
  frozen fix130 (CPU 9 min, fished): 114 KB, snapshot 67 KB in 4619 lines of <= 39 characters; residual
  <= 6.2e-4 of mean B per year (below the 1e-3 flag); the Swedish analysis took 3 min 16 s and used the
  year-on-year changes (planktivores -29 %, benthivores' decline accelerating with seal M2, whiting's
  cascade from the planktivore juveniles, starvation rising in the open windows).
- A click inside the panel is the panel's: the series tabs' legend, scrollbar, Save and score hit boxes
  are cleared while a panel tab is drawn.
- The tab strip of the inference viewer is 133 px wider (686 px, the widest language), so the plot
  panel's default width grows from ~771 to ~904 px (the splitter narrows it as before).
- tests/test_rollout_analysis.py (7).

## Order of work (proposed)

1. Growth and recruit books with the per-tick closure test on both engines (sections 1-3). They are useful
   on their own: train.py's probe report and frozen_years can print them.
2. Digest and `drivers` (section 4), headless first.
3. The `budget` and `analysis` tabs (section 5).
4. The text layer (section 6), after question 3.

## Step 3b as built (section 374): the analysis as Markdown

The prompt's rule 7 asks `claude -p` for Markdown (headings, short paragraphs, `-` lists, **bold** for the
key numbers, *italic* for interpretation, `code` for model names, a `|` table where a comparison reads
better as one; no HTML, links, images or emoji). `lib/viz/markdown_render.py` draws it in the analysis tab:
`parse` (blocks), `layout` (rows for a width, built once per digest, language, width and job) and `draw`
(the visible rows, rendered text surfaces kept between frames). The accounting under it stays plain
monospaced text. The cached text's name carries `PROMPT_VERSION` (2), so a plain-text analysis written by
the 372 prompt is not shown again for the same digest: a click writes a new one. Measured: the 60 x 60
three-year digest, 111 s.
The deterministic accounting is not drawn under it (374.3, user): it is the prompt's input only.
Groups are named by their display names in the viewer's language, never by id (374.4): the prompt lists
`id = name` for every group of the digest (rule 8) and writes its accounting with the names.
A language switch keeps the text (374.6): the panel holds one job per digest and language, finds a saved
text in the new language, and otherwise keeps showing the last one with a prompt to write it anew.
Since 374.7 the switch translates the finished text with one `claude -p` run (~20 s, no file read), shown
in place of the source when done and saved as the new language's analysis.
The text can be selected (drag) and copied (Ctrl+C, Ctrl+A, a Copy button that copies the whole Markdown
without a selection); 374.8, lib/viz/clipboard.py through SDL's clipboard.
