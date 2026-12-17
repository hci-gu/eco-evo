import torch
# ARS är gradient-fritt: ingen .backward() någonstans. Global no-grad
# förhindrar att autograd-grafer ackumuleras (misstänkt OOM-källa när
# tracemalloc inte såg läckan i Python-heapen -> läckan ligger i
# PyTorchs egen allokator / autograd-grafer utanför CPython).
torch.set_grad_enabled(False)
import numpy as np
import os
import argparse
import json
import re
from lib.training_profiles import add_profile_argument, parse_training_args
from lib.runners.training_progress import (add_progress_arguments, validate_progress_arguments,
                                           make_visual_progress, probe_due)
from lib.runners.warmup import add_warmup_argument, warmup_ticks
from lib.runners.stop_request import raise_if_stopped
from lib.world.tick_time import (
    LIBRARY_TICK_HOURS, add_tick_length_argument, resolve_tick_hours,
)
from lib.config.config_loader import (
                                      setup_full_mareld_mvp, load_project_config,
                                      load_config, load_impact_spawn_specs)
from lib.world.impact_maps import (project_baseline_maps, sample_impact_maps,
                                   training_probe_impact_maps)
from lib.environments.ecosystem import EcosystemEnvironment
from lib.viz import add_heatmap_norm_argument
from lib.environments.ecosystem_env.loss_accounting import exchange_import, loss_shares
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
from lib.environments.ecosystem_env import source_tracking
from lib.environments.ecosystem_env.population_change import (
    DEFAULT_MASS_BALANCE, DEFAULT_MORTALITY_MULTIPLIER,
    add_mass_balance_argument, add_mortality_multiplier_argument)
from lib.environments.ecosystem_env.source_tracking import (add_local_reward_arguments,
                                                            local_reward_options)
from lib.runners.trainer import ARSTrainer
from lib.runners.population_stability import (add_population_arguments, population_options,
                                               StabilityScore)

# Global variable to store project path for env_builder
PROJECT_PATH = None
GRID_WIDTH = 60
GRID_HEIGHT = 60
# Toggle for the artificial (density-independent) natural mortality term.
# Default off; overridden by --mortality on the CLI.
APPLY_NATURAL_MORTALITY = False
# Global scale factor on every FG's ``natural_mortality``; overridden by
# --mortality_multiplier on the CLI. 1.0 = library values unchanged.
MORTALITY_MULTIPLIER = DEFAULT_MORTALITY_MULTIPLIER
# Whether the growth term pays for the biomass it adds; overridden by
# --mass-balance on the CLI. False = pre-change engine (section 116).
MASS_BALANCE = DEFAULT_MASS_BALANCE
# ``--tick-length``: how many hours one tick is. fg_library.yaml is
# calibrated at LIBRARY_TICK_HOURS and is never rewritten for a run;
# anything else is converted in memory as the FGs are built. Section 106.
TICK_HOURS = LIBRARY_TICK_HOURS
# Toggle for migration mode (immigration/emigration via grid edges).
# Default off; overridden by --migration on the CLI. När True släpps
# maskningen av förflyttningar utanför kantceller i ecosystem, och
# motsvarande massflöde tolkas som emigration + immigration över
# kantcellerna proportionellt mot accessibility.
APPLY_MIGRATION = False


# Moved to lib/world/impact_maps.py (section 161); the name is kept for
# the call sites and tools that import it from here.
_sample_impact_maps = sample_impact_maps


def parse_grid_arg(value):
    """Parses a --grid argument on the form n*m (or nxm). Both dims must be >= 3."""
    if value is None:
        return None
    m = re.match(r'^\s*(\d+)\s*[\*xX]\s*(\d+)\s*$', value)
    if not m:
        raise argparse.ArgumentTypeError(
            f"Invalid --grid format: '{value}'. Expected n*m (e.g. 30*30)."
        )
    n, k = int(m.group(1)), int(m.group(2))
    if n < 3 or k < 3:
        raise argparse.ArgumentTypeError(
            f"Invalid --grid '{value}': both dimensions must be >= 3."
        )
    return n, k

def _save_checkpoint(trainer, fg_id, path):
    """Save policy weights AND running obs-normalisation stats (if any).

    Format: {'state_dict': ..., 'obs_stats': {'mean': ..., 'var': ..., 'count': N}}.
    For backwards compatibility, code loading older .pth files (a bare
    state_dict) should still work — torch.save preserves dict structure here.
    """
    net = trainer.policies[fg_id]
    payload = {'state_dict': net.state_dict()}
    # The hidden activation cannot be recovered from the weights, so store it
    # explicitly (same 'architecture' payload as the GPU trainer writes).
    # Without it, inference.py has to assume the legacy sigmoid and a
    # tanh/relu-trained policy behaves nothing like during training.
    linear_dims = [tuple(p.shape) for k, p in net.state_dict().items()
                   if k.startswith('net.') and k.endswith('.weight')]
    payload['architecture'] = {
        'hidden_dim': int(linear_dims[0][0]) if len(linear_dims) > 1 else None,
        'hidden_layers': max(1, len(linear_dims) - 1),
        'activation': getattr(net, 'activation', 'sig'),
    }
    if getattr(trainer, 'obs_stats', None) and fg_id in trainer.obs_stats:
        st = trainer.obs_stats[fg_id]
        payload['obs_stats'] = {
            'mean': st['mean'].astype(np.float32),
            'var': st['var'].astype(np.float32),
            'count': int(st['count']),
        }
    torch.save(payload, path)


def _regenerate_biomass_html(run_dir, fallback_meta=None):
    """Regenerate ``<run_dir>/plots.html`` from the current
    ``biomass.jsonl``. Called right after each checkpoint save (incl.
    on KeyboardInterrupt) so the user always has a clickable, up-to-date
    interactive plot in the run folder. Fully best-effort: any failure
    is swallowed with a short warning so it can never block training or
    final checkpoint persistence.

    ``fallback_meta`` stands in for a missing ``__meta__`` header
    (train_gpu.py writes none; it passes its run options).
    """
    try:
        jsonl_path = os.path.join(run_dir, 'biomass.jsonl')
        if not os.path.isfile(jsonl_path):
            return
        # Import lazily so a missing/broken tools/ dir can't break train.py.
        import importlib.util
        tool_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'tools', 'biomass_html.py')
        spec = importlib.util.spec_from_file_location(
            '_biomass_html', tool_path)
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        out_path = os.path.join(run_dir, 'plots.html')
        # Läs meta-headern (reward-formel-flaggor skrivna vid fresh
        # start) så reward-flikens titel i den regenererade HTML:en
        # speglar den faktiska rewardformeln. Faller tillbaka till
        # ``_load_jsonl`` om den gamla varianten importeras (gammal
        # tools/biomass_html.py utan meta-stöd).
        if hasattr(mod, '_load_jsonl_with_meta'):
            records, meta = mod._load_jsonl_with_meta(jsonl_path)
        else:
            records = mod._load_jsonl(jsonl_path)
            meta = {}
        if not meta and fallback_meta:
            meta = dict(fallback_meta)
        if not records:
            return
        try:
            html = mod._build_html(run_dir, records, meta=meta)
        except TypeError:
            # Bakåtkompatibilitet: gammal signatur utan ``meta``.
            html = mod._build_html(run_dir, records)
        with open(out_path, 'w') as f:
            f.write(html)
    except Exception as _e:
        print(f"    [biomass_html] WARN: could not regenerate HTML: {_e}")


def _load_checkpoint(trainer, fg_id, path):
    """Load policy weights (and obs-normalisation stats if present) for ``fg_id``.

    Supports two on-disk formats:
      * New: ``{'state_dict': ..., 'obs_stats': {'mean','var','count'}}``
      * Legacy: a bare ``state_dict`` produced by an older training run.
    Returns True on success, False if the file is unreadable / incompatible.
    """
    try:
        # ``weights_only=False`` is required because our checkpoints embed
        # numpy arrays (obs_stats mean/var) which PyTorch 2.6+ refuses to
        # unpickle under the new default ``weights_only=True``. These files
        # are produced by this same training script, so trusting them is
        # equivalent to trusting our own code.
        payload = torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"    [resume] Failed to read {path}: {e}")
        return False

    if isinstance(payload, dict) and 'state_dict' in payload:
        state_dict = payload['state_dict']
        obs_stats = payload.get('obs_stats')
        if str(payload.get('frame_average') or 'none') not in ('none', '1'):
            # Section 312: the CPU trainer has no frame averaging; running an
            # averaged policy unaveraged would be another policy.
            print(f"    [resume] {path} is a frame-averaged policy (section 312); "
                  f"train.py cannot run it - use train_gpu.py")
            return False
    else:
        state_dict = payload
        obs_stats = None

    try:
        trainer.policies[fg_id].load_state_dict(state_dict)
    except Exception as e:
        print(f"    [resume] Could not load weights for {fg_id} from {path}: {e}")
        return False

    if obs_stats is not None and getattr(trainer, 'obs_stats', None) is not None:
        try:
            mean = np.asarray(obs_stats['mean'], dtype=np.float64)
            var = np.asarray(obs_stats['var'], dtype=np.float64)
            count = int(obs_stats['count'])
            trainer.obs_stats[fg_id] = {'mean': mean, 'var': var, 'count': count}
        except Exception as e:
            print(f"    [resume] Loaded weights but failed to restore obs_stats for {fg_id}: {e}")
    return True


def _auto_workers(n_deltas):
    """Pick a sensible default worker count.

    Rules:
    - Cap at the number of tasks per train_step (2 * n_deltas); more workers
      give no speedup since pool.map is synchronous per step.
    - Leave 1 core for the parent/OS to reduce context-switch overhead.
    - Prefer sched_getaffinity (respects cgroups/taskset) when available.
    - Return 1 (sequential) on tiny machines or when target < 2.
    """
    n_tasks = 2 * n_deltas
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    target = min(n_tasks, max(1, cores - 1))
    return target if target >= 2 else 1

class _EnvBuilder:
    """Picklable env_builder callable used by the training loop.

    When ``impact_maps_snapshot`` is provided, every env produced by this
    callable installs *those exact* impact fields (shared per generation).
    When ``None``, fresh maps are sampled per call from the project's
    impact ranges - used only for the initial temp_env probe before the
    training loop starts.

    The builder also carries the optional ``spawn_seed`` that defines one
    deterministic spatial biomass layout. ``with_world(impact_seed,
    spawn_seed)`` produces a fresh sibling builder bound to a different
    world, sharing the same impact_vars / ranges / grid / project.

    Implemented as a top-level class (not a closure) so that the
    multiprocessing 'spawn' start method can pickle it when it gets
    passed to worker processes via ``trainer.env_builder``.
    """

    def __init__(self, impact_maps_snapshot=None, grid_size=None,
                 project_path=None, spawn_seed=None,
                 impact_vars=None, impact_ranges=None, impact_seed=None,
                 apply_natural_mortality=None,
                 mortality_multiplier=None,
                 mass_balance=None,
                 migration=None,
                 impact_spawn_specs=None,
                 observable_impact_vars=None, currents=None,
                 tick_hours=None, spawn_configs=None):
        # The viewer's spawn dropdowns as spawn blocks ({fid: block},
        # inference.spawn_override_configs): the training worlds spawn
        # with them in place of the manifest's. Empty = the manifest.
        self.spawn_configs = dict(spawn_configs or {})
        # ``--tick-length``. Resolved HERE, in the parent process, so the
        # value is baked into the pickled builder: a spawn-worker
        # re-imports train.py and gets the module default back.
        self.tick_hours = (TICK_HOURS if tick_hours is None
                           else int(tick_hours))
        self.currents = currents
        self.impact_maps_snapshot = impact_maps_snapshot
        # List of impact_ids that are flagged ``observable: true`` in the
        # project. Non-observable impacts get a zero field at sampling
        # time (see _sample_impact_maps). ``None`` = legacy behaviour
        # (all impacts sampled).
        self.observable_impact_vars = (
            list(observable_impact_vars)
            if observable_impact_vars is not None else None)
        # Per-impact spawn strategies (see fgconfig Impact Editor "Spawn
        # Strategy" panel). When set, _sample_impact_maps shapes the
        # impact field via lib.spawn.make_weights (uniform/perlin/colony/
        # env_driven) instead of pure i.i.d. uniform per cell. Missing
        # entries fall back to legacy uniform sampling.
        self.impact_spawn_specs = (
            dict(impact_spawn_specs) if impact_spawn_specs is not None else None)
        # Keep the raw impact recipe so ``with_world`` can re-sample maps
        # for a different impact_seed without needing access to module
        # globals (which are reset in spawn-workers).
        self.impact_vars = list(impact_vars) if impact_vars is not None else None
        self.impact_ranges = dict(impact_ranges) if impact_ranges is not None else None
        self.impact_seed = impact_seed
        # Store these in the instance so spawned workers do not depend on
        # module globals that are reset when train.py is re-imported.
        self.apply_natural_mortality = (
            APPLY_NATURAL_MORTALITY if apply_natural_mortality is None
            else bool(apply_natural_mortality)
        )
        self.mortality_multiplier = (
            MORTALITY_MULTIPLIER if mortality_multiplier is None
            else float(mortality_multiplier)
        )
        self.mass_balance = (
            MASS_BALANCE if mass_balance is None else bool(mass_balance)
        )
        self.migration = (
            APPLY_MIGRATION if migration is None
            else bool(migration)
        )
        # Per-generation spawn seed: when set, every env built by this
        # callable produces *identical* biomass maps for all FGs (shared
        # across deltas/workers). ``None`` falls back to per-rollout
        # sampling.
        self.spawn_seed = spawn_seed
        # Bake grid dims into the instance so worker processes (which
        # reimport train.py via 'spawn' and would otherwise see the
        # module-level 60x60 defaults) build env with the correct shape.
        # Falls back to the module globals when not supplied.
        if grid_size is None:
            grid_size = (GRID_HEIGHT, GRID_WIDTH)
        self.grid_height = int(grid_size[0])
        self.grid_width = int(grid_size[1])
        # Bake project path into the instance as well. Spawn-workers reimport
        # train.py, which resets the module-level ``PROJECT_PATH`` global to
        # ``None``, causing the worker to fall back to ``setup_full_mareld_mvp``
        # and producing an obs-dim mismatch with the parent's policy_params.
        # Falls back to the module global when not supplied.
        self.project_path = project_path if project_path is not None else PROJECT_PATH
        # The Impact Editor's baseline maps (today's fishing effort per
        # cell): every training world gets them, observable or not
        # (section 161). Loaded once here so spawn-workers get the fields
        # with the pickled builder.
        self.baseline_maps = (
            project_baseline_maps(load_config(self.project_path), self.project_path,
                                  (self.grid_height, self.grid_width))
            if self.project_path else {})

    def with_world(self, impact_seed, spawn_seed):
        """Return a fresh sibling builder bound to a different world.

        Used by the multi-world averaging path: the trainer picks world
        ``m`` from the WorldList and obtains a builder whose
        impact_maps_snapshot is freshly sampled from ``impact_seed`` and
        whose spawn layout is locked by ``spawn_seed``. All other state
        (grid, project, impact recipe) is inherited.
        """
        if self.impact_vars is None or self.impact_ranges is None:
            raise RuntimeError(
                "_EnvBuilder.with_world requires impact_vars/impact_ranges "
                "to be baked in (use _make_env_builder with the project's "
                "impact recipe).")
        maps = _sample_impact_maps(
            self.impact_vars, self.impact_ranges,
            (self.grid_height, self.grid_width), seed=int(impact_seed),
            impact_spawn_specs=self.impact_spawn_specs,
            observable_impact_vars=self.observable_impact_vars,
            baseline_maps=self.baseline_maps)
        return _EnvBuilder(
            impact_maps_snapshot=maps,
            grid_size=(self.grid_height, self.grid_width),
            project_path=self.project_path,
            spawn_seed=int(spawn_seed),
            impact_vars=self.impact_vars,
            impact_ranges=self.impact_ranges,
            impact_seed=int(impact_seed),
            apply_natural_mortality=self.apply_natural_mortality,
            mortality_multiplier=self.mortality_multiplier,
            mass_balance=self.mass_balance,
            migration=self.migration,
            impact_spawn_specs=self.impact_spawn_specs,
            observable_impact_vars=self.observable_impact_vars,
            currents=self.currents,
            tick_hours=self.tick_hours,
            spawn_configs=self.spawn_configs,
        )

    def __call__(self, seed=None):
        H, W = self.grid_height, self.grid_width
        grid_size = (H, W)
        impact_ranges = {}
        if self.project_path:
            project_kwargs = {}
            if getattr(self, "spawn_configs", None):
                from inference import project_with_spawn
                project_kwargs["project_config"] = project_with_spawn(
                    load_config(self.project_path), self.spawn_configs)
            fgs, impact_vars, impact_ranges, observable_impact_vars = load_project_config(
                self.project_path, grid_size=grid_size, seed=seed,
                spawn_seed=self.spawn_seed, tick_hours=self.tick_hours,
                apply_natural_mortality=self.apply_natural_mortality,
                **project_kwargs)
        else:
            fgs = setup_full_mareld_mvp(grid_size=grid_size, seed=seed,
                                        spawn_seed=self.spawn_seed,
                                        tick_hours=self.tick_hours,
                                        apply_natural_mortality=self.apply_natural_mortality)
            impact_vars = ['windfarm_noise']
            observable_impact_vars = ['windfarm_noise']

        grid_config = {
            'width': W,
            'height': H,
            'cell_size': 1000.0,
            'tick_duration': 6.0,
        }
        env = EcosystemEnvironment(grid_config, fgs,
                                   observable_impact_vars=observable_impact_vars,
                                   apply_natural_mortality=self.apply_natural_mortality,
                                   mortality_multiplier=self.mortality_multiplier,
                                   mass_balance=self.mass_balance,
                                   migration=self.migration, currents=self.currents,
                                   current_world_seed=int(seed or 0) ^ int(self.spawn_seed or 0))

        if self.impact_maps_snapshot is not None:
            for iv in impact_vars:
                field = self.impact_maps_snapshot.get(iv)
                if field is None:
                    field = np.zeros((H, W), dtype=np.float32)
                # Defensive: if a snapshot field has the wrong shape
                # (e.g. parent sampled at a different grid before the
                # builder was rebuilt), fall back to zeros instead of
                # crashing inside env.grid.add_map.
                elif field.shape != (H, W):
                    field = np.zeros((H, W), dtype=np.float32)
                env.grid.add_map(iv, field)
        else:
            sampled = _sample_impact_maps(
                impact_vars, impact_ranges,
                (H, W), seed=seed,
                impact_spawn_specs=self.impact_spawn_specs,
                observable_impact_vars=(
                    self.observable_impact_vars
                    if self.observable_impact_vars is not None
                    else observable_impact_vars),
                baseline_maps=self.baseline_maps)
            for iv in impact_vars:
                env.grid.add_map(iv, sampled.get(
                    iv, np.zeros((H, W), dtype=np.float32)))
        return env


class _ProbeEnvBuilder:
    """Picklable env builder dedicated to the *probe rollout* — a fixed,
    deterministic world used to track per-FG biomass evolution as policies
    train. Distinguishes itself from ``_EnvBuilder`` in two ways:

      1. Uses ``mode='inference'`` when loading the project config, so
         initial biomass per FG is taken from ``inference_initial_biomass``
         (a fixed value) rather than sampled from
         ``initial_biomass_min/max``.
      2. Takes the impact fields from the active baseline maps
         (``training_probe_impact_maps``) instead of sampling fresh fields
         per call. The Inference tab's maps belong to the inference tool
         and are not read (section 257).

    The probe seed is fixed (``probe_seed``); every call returns an env
    whose spawn layout and impact field are identical, so the only
    variable across iterations is the policy. Otherwise mirrors
    ``inference.py``'s ``build_env`` semantics.
    """

    PROBE_SEED = 20260530

    def __init__(self, project_path, grid_size, apply_natural_mortality=None,
                 migration=None, currents=None, library_path=None,
                 mortality_multiplier=None, mass_balance=None,
                 tick_hours=None):
        # Section 274: ticks of the run's training warm-up, run by
        # ``_probe_biomass`` (with the re-anchoring) before the probe scores.
        self.warmup_ticks = 0
        self.tick_hours = (TICK_HOURS if tick_hours is None
                           else int(tick_hours))
        self.currents = currents
        self.project_path = project_path
        self.library_kwargs = {} if library_path is None else {"library_path": library_path}
        self.grid_height = int(grid_size[0])
        self.grid_width = int(grid_size[1])
        self.apply_natural_mortality = (
            APPLY_NATURAL_MORTALITY if apply_natural_mortality is None
            else bool(apply_natural_mortality)
        )
        self.mortality_multiplier = (
            MORTALITY_MULTIPLIER if mortality_multiplier is None
            else float(mortality_multiplier)
        )
        self.mass_balance = (
            MASS_BALANCE if mass_balance is None else bool(mass_balance)
        )
        self.migration = (
            APPLY_MIGRATION if migration is None
            else bool(migration)
        )
        from inference import (apply_b0_overrides as _apply_b0,
                                apply_spawn_overrides as _apply_spawn,
                                _load_spawn_templates as _load_spawn_tpls)
        self._apply_b0 = _apply_b0
        self._apply_spawn = _apply_spawn
        self._load_spawn_tpls = _load_spawn_tpls
        # Per-FG b0 overrides in tons, set by ``_probe_biomass`` from
        # ``viz.get_b0_overrides()`` before each probe call.
        self.b0_overrides: dict = {}
        # Per-FG spawn strategy overrides from the visualizer. The structure
        # matches ``inference.apply_spawn_overrides``:
        # ``{fid: {"mode": <m>, "template": <name>}}``.
        self.spawn_overrides: dict = {}

    def __call__(self, seed=None):
        H, W = self.grid_height, self.grid_width
        grid_size = (H, W)
        # Always use the fixed probe seed: the spawn layout and any
        # remaining stochastic choices inside load_project_config(mode=
        # 'inference') must be deterministic across iterations.
        s = self.PROBE_SEED
        if self.project_path:
            fgs, impact_vars, _impact_ranges, observable_impact_vars = load_project_config(
                self.project_path, grid_size=grid_size, seed=s,
                mode='inference', spawn_seed=s, tick_hours=self.tick_hours,
                apply_natural_mortality=self.apply_natural_mortality,
                **self.library_kwargs)
        else:
            fgs = setup_full_mareld_mvp(grid_size=grid_size, seed=s, spawn_seed=s,
                                      tick_hours=self.tick_hours,
                                      apply_natural_mortality=self.apply_natural_mortality,
                                      **self.library_kwargs)
            impact_vars = ['windfarm_noise']
            observable_impact_vars = ['windfarm_noise']

        grid_config = {
            'width': W,
            'height': H,
            'cell_size': 1000.0,
            'tick_duration': 6.0,
        }
        env = EcosystemEnvironment(grid_config, fgs,
                                   observable_impact_vars=observable_impact_vars,
                                   apply_natural_mortality=self.apply_natural_mortality,
                                   mortality_multiplier=self.mortality_multiplier,
                                   mass_balance=self.mass_balance,
                                   migration=self.migration, currents=self.currents,
                                   current_world_seed=s)
        # The active baseline maps, re-read per call so a changed file or
        # mute takes effect without rebuilding the trainer (section 257).
        maps = training_probe_impact_maps(self.project_path, impact_vars, grid_size)
        for iv in impact_vars:
            env.grid.add_map(iv, maps[iv])
        # Apply visualizer b0 overrides before the first environment
        # transition, preserving each FG's spatial biomass distribution.
        if self.b0_overrides:
            try:
                self._apply_b0(env, self.b0_overrides)
            except Exception:
                pass
        # Apply visualizer spawn-strategy overrides after b0 scaling so only
        # the spatial distribution changes.
        if self.spawn_overrides:
            try:
                tpls = (self._load_spawn_tpls(self.project_path)
                        if self.project_path else {})
                self._apply_spawn(env, self.spawn_overrides, tpls,
                                  seed=self.PROBE_SEED)
            except Exception as _e:
                print(f"    [probe] WARN: spawn override failed: {_e!r}")
        return env


def _hydrate_viz_history(viz, probe_jsonl_path, iter_per_gen, step_offset=0):
    """Push the plot history in ``biomass.jsonl`` into a resumed viewer.

    One point per (gen, iter) record at ``(gen - 1) * iter_per_gen +
    (iter - 1) + step_offset``. train.py's loop plots at
    ``gen * iter_per_gen + i`` (offset 0); train_gpu.py plots at
    ``trainer.iterations_completed``, one past it (offset 1).
    """
    _n_hydrated = 0
    try:
        import json as _json_hydrate
        _ipg = max(1, int(iter_per_gen))
        with open(probe_jsonl_path, 'r') as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _rec = _json_hydrate.loads(_line)
                except Exception:
                    continue
                # Hoppa över ``__meta__``-headern och rader utan gen/iter.
                _g = _rec.get('gen')
                _it = _rec.get('iter')
                if not (isinstance(_g, (int, float))
                        and isinstance(_it, (int, float))):
                    continue
                # JSONL lagrar 1-indexerat; tränings-loopen använder
                # 0-indexerat ``gen * iter_per_gen + i``. Konvertera.
                _gz = int(_g) - 1
                _iz = int(_it) - 1
                if _gz < 0 or _iz < 0:
                    continue
                _step = _gz * _ipg + _iz + int(step_offset)

                def _push(_tab, _mapping, _scale=1.0):
                    if not isinstance(_mapping, dict):
                        return
                    for _fid, _v in _mapping.items():
                        try:
                            viz.update_series(
                                _tab, str(_fid),
                                float(_v) * float(_scale),
                                step=int(_step))
                        except Exception:
                            pass

                # Reward per FG (om loggad).
                _rw = _rec.get('reward')
                if isinstance(_rw, dict):
                    for _fid, _v in _rw.items():
                        try:
                            viz.update_reward(
                                str(_fid), float(_v), step=int(_step))
                        except Exception:
                            pass
                # ``_probe_biomass`` pushar biomass/energy som
                # ``ratio * 100`` (bh/b0 i procent vid rollout-slut),
                # vilket matchar heatmap-headern och ar oberoende
                # av --n_eval_ticks.
                _push("biomass", _rec.get('ratio'), _scale=100.0)
                # Section 379: the probe's mean reserve fill (0..1); records
                # written before it have none.
                _push("fill", _rec.get('fill'))
                # Action-fraktioner (redan i procent, 0..100).
                _push("move", _rec.get('move_frac'))
                _push("rest", _rec.get('rest_frac'))
                _push("eat",  _rec.get('eat_frac'))
                # Loss-breakdown: samma 0..100%-skala som live-push.
                _lb = _rec.get('loss_breakdown')
                if isinstance(_lb, dict):
                    for _fid, _parts in _lb.items():
                        if not isinstance(_parts, dict):
                            continue
                        try:
                            viz.update_series(
                                "predation", str(_fid),
                                100.0 * float(_parts.get('predation', 0.0)),
                                step=int(_step))
                            viz.update_series(
                                "starvation", str(_fid),
                                100.0 * float(_parts.get('starvation', 0.0)),
                                step=int(_step))
                            viz.update_series(
                                "impacts", str(_fid),
                                100.0 * float(_parts.get('impact', 0.0)),
                                step=int(_step))
                            viz.update_series(
                                "natural", str(_fid),
                                100.0 * float(_parts.get('natural', 0.0)),
                                step=int(_step))
                        except Exception:
                            pass
                # Random-action baseline (om loggad) — samma serier
                # men med ``_rnd``-suffix, precis som live-push.
                _rnd = _rec.get('rnd')
                if isinstance(_rnd, dict):
                    def _push_rnd(_tab, _mapping, _scale=1.0):
                        if not isinstance(_mapping, dict):
                            return
                        for _fid, _v in _mapping.items():
                            try:
                                viz.update_series(
                                    _tab, str(_fid) + "_rnd",
                                    float(_v) * float(_scale),
                                    step=int(_step))
                            except Exception:
                                pass
                    _push_rnd("biomass", _rnd.get('ratio'), _scale=100.0)
                    _push_rnd("fill", _rnd.get('fill'))
                    _push_rnd("move", _rnd.get('move_frac'))
                    _push_rnd("rest", _rnd.get('rest_frac'))
                    _push_rnd("eat",  _rnd.get('eat_frac'))
                    _lbr = _rnd.get('loss_breakdown')
                    if isinstance(_lbr, dict):
                        for _fid, _parts in _lbr.items():
                            if not isinstance(_parts, dict):
                                continue
                            try:
                                viz.update_series(
                                    "predation", str(_fid) + "_rnd",
                                    100.0 * float(_parts.get('predation', 0.0)),
                                    step=int(_step))
                                viz.update_series(
                                    "starvation", str(_fid) + "_rnd",
                                    100.0 * float(_parts.get('starvation', 0.0)),
                                    step=int(_step))
                                viz.update_series(
                                    "impacts", str(_fid) + "_rnd",
                                    100.0 * float(_parts.get('impact', 0.0)),
                                    step=int(_step))
                                viz.update_series(
                                    "natural", str(_fid) + "_rnd",
                                    100.0 * float(_parts.get('natural', 0.0)),
                                    step=int(_step))
                            except Exception:
                                pass
                _n_hydrated += 1
        if _n_hydrated > 0:
            print(f"    [resume] hydrated viz plots with "
                  f"{_n_hydrated} probe records from "
                  f"{probe_jsonl_path}.")
            # Tvinga ett omedelbart repaint så användaren ser
            # historiken direkt (annars visas den först vid
            # första ``update_biomass`` i tränings-loopen).
            try:
                viz._last_frame_ts = 0.0
                viz.pump_events()
            except Exception:
                pass
    except Exception as _e:
        print(f"    [resume] WARN: could not hydrate viz plots "
              f"from {probe_jsonl_path}: {_e!r}")
    return _n_hydrated


def _probe_biomass(trainer, probe_builder, n_ticks, gen, it, jsonl_path,
                   compact=True, viz=None, viz_extra=None, viz_step=None,
                   rnd_builder=None,
                   rnd_mode="all",
                   reward_by_fid=None,
                   engine="cpu", device="auto"):
    """Run a probe rollout with the trainer's current policies and log
    per-FG biomass evolution.

    ``engine="gpu"`` (train_gpu.py's viewer, section 237) steps the probe
    world and its random baselines on the tensor engine on ``device``, as
    zero-weight candidates of one batch, and mirrors the state and books
    back into the CPU envs after each tick (``lib.gpu.inference.
    GpuStepper``), so everything below reads them unchanged. With
    ``--local_reward`` and baselines the CPU engine is kept: their reward
    needs its per-cell source tracking.

    The rollout uses ``probe_builder`` (deterministic inference world)
    so that any variation in ``log10(bh/b0)`` reflects *policy* change,
    not environmental noise. Frozen obs-norm stats are installed from
    ``trainer.obs_stats`` exactly as in ``_evaluate``.

    Writes one JSONL line per call to ``jsonl_path`` (results dir) and,
    when ``compact`` is True, prints a single-line summary to stdout.
    """
    import json
    # Pull current visualizer b0 overrides into the probe builders before
    # their first environment transition.
    if viz is not None:
        try:
            overrides = viz.get_b0_overrides()
            probe_builder.b0_overrides = overrides or {}
            if rnd_builder is not None and rnd_builder is not probe_builder:
                try:
                    rnd_builder.b0_overrides = overrides or {}
                except Exception:
                    pass
        except Exception:
            pass
        # Spawn-strategi-overrides per FG (templates valda i
        # heatmap-dropdownen). Konsumera ändringsflaggan så loopen inte
        # triggar en extra omkörning på samma val.
        try:
            sp_overrides = viz.get_spawn_overrides()
            probe_builder.spawn_overrides = sp_overrides or {}
            if rnd_builder is not None and rnd_builder is not probe_builder:
                try:
                    rnd_builder.spawn_overrides = sp_overrides or {}
                except Exception:
                    pass
            viz.consume_spawn_change()
        except Exception:
            pass
        # Rollout-längd-override: använd slidervärdet om det är satt,
        # annars behåll CLI-värdet (n_ticks). Slidern påverkar varje
        # probe från och med nästa anrop.
        try:
            t_ovr = viz.get_ticks_override()
            if t_ovr is not None:
                n_ticks = int(t_ovr)
        except Exception:
            pass
    env = probe_builder()
    env.policies = trainer.policies
    env.softmax_temperature = float(trainer.softmax_temperature)

    # Freeze obs-norm stats (same path as _evaluate / _evaluate_coevo).
    if trainer.obs_normalize and trainer.obs_stats:
        env.build_static_caches()
        dm_ids = list(env.dm_ids)
        # Build (N_dm, D) stacks aligned with env.dm_ids; fall back to
        # mean=0/var=1 for DMs without stats yet (first iteration).
        D = None
        for fid in dm_ids:
            if fid in trainer.obs_stats:
                D = int(trainer.obs_stats[fid]['mean'].shape[0])
                break
        if D is not None:
            mean = np.zeros((len(dm_ids), D), dtype=np.float32)
            var = np.ones((len(dm_ids), D), dtype=np.float32)
            for i, fid in enumerate(dm_ids):
                st = trainer.obs_stats.get(fid)
                if st is not None and int(st.get('count', 0)) > 0:
                    mean[i] = st['mean'].astype(np.float32, copy=False)
                    var[i] = st['var'].astype(np.float32, copy=False)
            env.obs_mean = mean
            env.obs_var = var

    # Section 274: the run's training warm-up, the listed groups re-anchored
    # to their start totals; the probe scores from the settled state.
    _warm = int(getattr(probe_builder, 'warmup_ticks', 0) or 0)
    from lib.runners.warmup import settle as _settle_world, viewer_pump, clear_viewer_pump

    def _settle(e, ticks, **kw):
        # The warm-up runs on the viewer's thread: pump its events so the
        # window keeps answering (it stopped for the whole warm-up). No
        # early stop: the probe's record is written either way. On the
        # probe's engine (train_gpu.py --visual: the tensor engine, ~6x
        # faster at 60 x 60, equal to float32 rounding; section 277).
        try:
            return _settle_world(e, ticks, pump=viewer_pump(viz), engine=engine,
                                 device=device, **kw)
        finally:
            if viz is not None:
                clear_viewer_pump(viz)

    if _warm > 0:
        _settle(env, _warm, seed=getattr(probe_builder, 'PROBE_SEED', None))

    fg_ids = list(env.fgs.keys())
    b0 = {fid: float(env.fgs[fid].biomass.sum()) for fid in fg_ids}
    e0 = {fid: (float(env.fgs[fid].energy_reserve.sum())
                if getattr(env.fgs[fid], 'energy_reserve', None) is not None
                else 0.0)
          for fid in fg_ids}

    # Parallel random-action baseline env(s) (same deterministic probe world).
    # Built fresh per probe so biomass/energy histories restart at 100 %
    # together with the main env's curves on every iteration.
    #
    # Two modes (controlled by ``rnd_mode``):
    #   'all'  — ONE probe env where ALL DM-FGs act uniformly at random.
    #            All FGs in the env contribute _rnd-series (incl. NDMs).
    #   'solo' — ONE probe env per DM-FG (leave-one-out): in env_k, only
    #            FG k acts randomly; the other DMs use the trained policy.
    #            Only DM-FGs contribute _rnd-series (from their own env_k).
    #
    # ``rnd_env_for_fid`` maps each reported _rnd-FG -> the env whose state
    # should be read for that FG's curves. ``unique_rnd_envs`` is the list
    # of distinct envs to transition each tick (1 for 'all', N for 'solo').
    rnd_env = None
    rnd_env_for_fid = {}
    unique_rnd_envs = []
    rnd_b0 = {}
    rnd_e0 = {}
    rnd_ec = {}
    rnd_e0_tot = {}
    if rnd_builder is not None:
        try:
            from inference import RandomPolicy

            def _make_rnd_env(random_fids):
                """Build one rnd probe env where ``random_fids`` (iterable
                of DM-FG ids) act uniformly at random; the remaining DMs
                use ``trainer.policies``. Frozen obs-norm from main env."""
                e = rnd_builder()
                e.build_static_caches()
                if _warm > 0:
                    # The same warm-up as the main env (same builder, seed
                    # and trained policies), so the baseline starts from the
                    # same settled state; then its random DMs take over.
                    _settle(e, _warm, seed=getattr(rnd_builder, 'PROBE_SEED', None),
                            policies=trainer.policies,
                            obs=(getattr(env, 'obs_mean', None), getattr(env, 'obs_var', None)))
                # ``--local_reward``: the baseline curve must be produced
                # by the same formula as the trained policy's reward.
                if getattr(trainer, 'local_reward', None) is not None:
                    source_tracking.attach(e, trainer.local_reward)
                out_dim = 5 + e.N_all
                in_dim = (env.obs_mean.shape[1]
                          if getattr(env, 'obs_mean', None) is not None
                          and env.obs_mean.ndim == 2 else 0)
                pols = {}
                rand_set = set(random_fids)
                for fid in e.dm_ids:
                    if fid in rand_set:
                        pols[fid] = RandomPolicy(in_dim, out_dim)
                    else:
                        # Trained policy for the non-randomised DMs. Fall
                        # back to RandomPolicy if trainer has no policy
                        # for that fid (shouldn't happen in coevo).
                        tp = (trainer.policies.get(fid)
                              if getattr(trainer, 'policies', None) else None)
                        pols[fid] = tp if tp is not None else RandomPolicy(in_dim, out_dim)
                e.policies = pols
                # Obs-norm: for random FGs use identity; for trained FGs
                # install trainer's frozen stats so their behaviour matches
                # the main probe env exactly.
                if getattr(env, 'obs_mean', None) is not None:
                    _m = np.zeros_like(env.obs_mean)
                    _v = np.ones_like(env.obs_var)
                    if trainer.obs_normalize and trainer.obs_stats:
                        for _i, _fid in enumerate(e.dm_ids):
                            if _fid in rand_set:
                                continue
                            _st = trainer.obs_stats.get(_fid)
                            if _st is not None and int(_st.get('count', 0)) > 0:
                                _m[_i] = _st['mean'].astype(np.float32, copy=False)
                                _v[_i] = _st['var'].astype(np.float32, copy=False)
                    e.obs_mean = _m
                    e.obs_var = _v
                else:
                    e.obs_mean = None
                    e.obs_var = None
                e._batched_ready = False
                e.softmax_temperature = float(trainer.softmax_temperature)
                return e

            _mode = str(rnd_mode or 'all').lower()
            if _mode == 'solo':
                # One env per DM-FG; report only that DM-FG's curves from it.
                for _k in list(env.dm_ids):
                    _ek = _make_rnd_env([_k])
                    rnd_env_for_fid[_k] = _ek
                    unique_rnd_envs.append(_ek)
                rnd_env = unique_rnd_envs[0] if unique_rnd_envs else None
            else:
                # 'all': single env, all DMs random, report every FG.
                _ea = _make_rnd_env(list(env.dm_ids))
                unique_rnd_envs.append(_ea)
                rnd_env = _ea
                for _fid in _ea.fgs:
                    rnd_env_for_fid[_fid] = _ea

            # Per-FG baselines (B0/R0/ec/E0_tot) read from each reporting env.
            for _fid, _e in rnd_env_for_fid.items():
                _fg = _e.fgs[_fid]
                _b0 = float(_fg.biomass.sum())
                _er = getattr(_fg, 'energy_reserve', None)
                _r0 = float(_er.sum()) if _er is not None else 0.0
                _ecf = float(_fg.params.get('energy_content', 0.0) or 0.0)
                rnd_b0[_fid] = _b0
                rnd_e0[_fid] = _r0
                rnd_ec[_fid] = _ecf
                rnd_e0_tot[_fid] = _b0 * _ecf + _r0
        except Exception as _e:
            print(f"    [probe] WARN: rnd baseline init failed: {_e}")
            rnd_env = None
            rnd_env_for_fid = {}
            unique_rnd_envs = []

    if viz is not None:
        # Starta inspelning av probe-rollouten innan första snapshotten;
        # ``update_biomass`` capturar då varje tick som en frame i
        # ``viz._pending_rollout``. Knapparna blir låsta tills
        # ``end_rollout_recording`` kallas efter sista tick.
        try:
            viz.begin_rollout_recording()
        except Exception:
            pass
        # Snapshot at t=0 so the user sees the starting state.
        # Vi pausar inspelningen runt detta anrop: t=0-snapshotten är
        # bara "startbilden" som live-visas innan första tickens steg,
        # och representerar ingen verklig probe-tick. Skulle den
        # capturas hamnar den som frame 0 i filmen och rolloutens
        # totala frame-count blir n_ticks + 1 (501 vid 500 ticks),
        # vilket är förvirrande för användaren.
        _was_recording0 = bool(getattr(viz, '_recording', False))
        if _was_recording0:
            viz._recording = False
        try:
            viz.update_biomass(env.fgs, tick=0, extra=viz_extra)
            viz.pump_events()
        except Exception:
            pass
        finally:
            if _was_recording0:
                viz._recording = True
    # Accumulate per-tick biomass / energy sums so that the biomass and
    # energy graphs can display avg(b)/b0 (and avg(e)/e0) over the whole
    # rollout instead of the final-tick ratio.
    b_sum = {fid: 0.0 for fid in fg_ids}
    e_sum = {fid: 0.0 for fid in fg_ids}
    rnd_b_sum = {fid: 0.0 for fid in rnd_env_for_fid}
    rnd_e_sum = {fid: 0.0 for fid in rnd_env_for_fid}
    # Section 379: each decision maker's reserve fill, summed over the ticks
    # it had biomass; the fill tab shows the probe's mean.
    from lib.diagnostics.reserve_fill import group_fill, starvation_lines
    fill_sum = {fid: [0.0, 0] for fid in fg_ids}
    rnd_fill_sum = {fid: [0.0, 0] for fid in rnd_env_for_fid}

    def _add_fill(acc, fid, fg):
        value = group_fill(fg)
        if value is not None:
            acc[fid][0] += value
            acc[fid][1] += 1
    # Per-tick ackumulerad log((E_total+eps)/(E0+eps)) för rnd-reward,
    # identiskt med trainer._evaluate (integral_reward-pathen).
    rnd_log_e_sum = {fid: 0.0 for fid in rnd_env_for_fid}
    # Per-FG tick-till-död för legacy-reward survival_bonus. Initieras
    # till n_ticks ("överlevde hela rollouten") och sätts till första
    # tick där B < survival_threshold*B0.
    rnd_t_survive = {fid: int(n_ticks) for fid in rnd_env_for_fid}
    rnd_b_thr = {fid: float(getattr(trainer, 'survival_threshold', 0.0)) * float(rnd_b0.get(fid, 0.0))
                 for fid in rnd_env_for_fid}
    n_ticks_done = 0
    rnd_n_ticks_done = 0
    stability_config = getattr(trainer, 'population_stability', None)
    rnd_stability = {id(e): StabilityScore(e, stability_config) for e in unique_rnd_envs} if stability_config else {}
    stepper = None
    if engine == "gpu" and not (unique_rnd_envs
                                and getattr(trainer, 'local_reward', None) is not None):
        from lib.gpu.inference import GpuStepper
        if not getattr(env, '_static_built', False):
            env.build_static_caches()
        # The DMs acting at random in each of ``unique_rnd_envs``.
        _random_dms = [{f for f, e in rnd_env_for_fid.items() if e is _re}
                       if str(rnd_mode or 'all').lower() == 'solo'
                       else set(env.dm_ids) for _re in unique_rnd_envs]
        stepper = GpuStepper([env] + unique_rnd_envs, env.policies,
                             getattr(env, 'obs_mean', None),
                             getattr(env, 'obs_var', None),
                             random_dms=_random_dms, device=device)
    for _t in range(int(n_ticks)):
        if stepper is not None:
            # Every world at once; the envs below are its mirrors (the
            # tensor rollout reads the stop check itself).
            stepper.step()
        else:
            # train_gpu's Ctrl+C (section 307): without CUDA this probe
            # runs on the CPU engine between updates; nothing is recorded.
            raise_if_stopped()
            observation = env.get_observation()
            actions = env.policy_controller.forward(observation)
            env.step(actions)
        n_ticks_done += 1
        for fid in fg_ids:
            b_sum[fid] += float(env.fgs[fid].biomass.sum())
            er = getattr(env.fgs[fid], 'energy_reserve', None)
            if er is not None:
                e_sum[fid] += float(er.sum())
            _add_fill(fill_sum, fid, env.fgs[fid])
        if unique_rnd_envs:
            try:
                # Step each distinct rnd env once per tick. In 'all' mode
                # this is a single env; in 'solo' mode it's N envs (one
                # per DM-FG). Ordering is stable across ticks.
                for _re in unique_rnd_envs:
                    if stepper is None:
                        observation = _re.get_observation()
                        actions = _re.policy_controller.forward(observation)
                        _re.step(actions)
                    if rnd_stability:
                        rnd_stability[id(_re)].step(_re)
                rnd_n_ticks_done += 1
                # Read per-FG state from its designated reporting env.
                for fid, _re in rnd_env_for_fid.items():
                    b_cur = float(_re.fgs[fid].biomass.sum())
                    rnd_b_sum[fid] += b_cur
                    _add_fill(rnd_fill_sum, fid, _re.fgs[fid])
                    er = getattr(_re.fgs[fid], 'energy_reserve', None)
                    r_cur = float(er.sum()) if er is not None else 0.0
                    if er is not None:
                        rnd_e_sum[fid] += r_cur
                    # Reward-ackumulering identisk med trainer._evaluate:
                    #   log_e_sum += log((B*ec + R + eps) / (E0 + eps))
                    # med eps = max(1e-6*E0, 1e-9).
                    _e0t = float(rnd_e0_tot.get(fid, 0.0))
                    _eps_e = max(1e-6 * _e0t, 1e-9)
                    _e_cur = b_cur * float(rnd_ec.get(fid, 0.0)) + r_cur
                    rnd_log_e_sum[fid] += float(np.log((_e_cur + _eps_e) / (_e0t + _eps_e)))
                    # Legacy survival-bonus: första tick där B<thr.
                    if rnd_t_survive.get(fid, 0) == int(n_ticks) and b_cur < rnd_b_thr.get(fid, 0.0):
                        rnd_t_survive[fid] = int(_t)
            except Exception as _e:
                print(f"    [probe] WARN: rnd baseline step failed: {_e}")
                rnd_env = None
                rnd_env_for_fid = {}
                unique_rnd_envs = []
        if viz is not None:
            try:
                # Push mv/rs/et per tick till heatmap-headern (via
                # ``update_action_fracs``) så raden ``mv/rs/et = …``
                # uppdateras lika ofta som biomassan. Vi pushar INTE till
                # plot-serierna ``move``/``rest``/``eat`` här — de matas
                # bara end-of-probe med ``viz_step`` så graferna får samma
                # monotona x-skala som biomass/energy-flikarna (annars
                # blandas tick-skala och ARS-skala i samma buffer och
                # linjerna zig-zag:ar).
                def _push_hdr_fracs(_env, _suffix=""):
                    mv_a = getattr(_env, '_action_move_frac', None)
                    rs_a = getattr(_env, '_action_rest_frac', None)
                    et_a = getattr(_env, '_action_eat_frac', None)
                    cnt = getattr(_env, '_action_active_ticks', None)
                    if (mv_a is None or rs_a is None or et_a is None
                            or cnt is None):
                        return
                    for _i, _fid in enumerate(_env.dm_ids):
                        _c = float(cnt[_i]) if cnt[_i] > 0 else 0.0
                        if _c <= 0.0:
                            continue
                        viz.update_action_fracs(
                            _fid + _suffix,
                            100.0 * float(mv_a[_i]) / _c,
                            100.0 * float(rs_a[_i]) / _c,
                            100.0 * float(et_a[_i]) / _c,
                        )
                try:
                    _push_hdr_fracs(env)
                    # In 'solo' mode each DM-FG has its own rnd env; we
                    # must only push mv/rs/et for the FG that IS random
                    # in each env (the others use trainer.policies and
                    # would duplicate the main env's fractions). Filter
                    # by fid so only the reporting FG per env is pushed.
                    _seen = set()
                    for _fid_rep, _re in rnd_env_for_fid.items():
                        if id(_re) in _seen:
                            continue
                        _seen.add(id(_re))
                        # Push only fids reported from THIS env.
                        _report_here = {f for f, e in rnd_env_for_fid.items() if e is _re}
                        mv_a = getattr(_re, '_action_move_frac', None)
                        rs_a = getattr(_re, '_action_rest_frac', None)
                        et_a = getattr(_re, '_action_eat_frac', None)
                        cnt = getattr(_re, '_action_active_ticks', None)
                        if (mv_a is None or rs_a is None or et_a is None
                                or cnt is None):
                            continue
                        for _i, _fid in enumerate(_re.dm_ids):
                            if _fid not in _report_here:
                                continue
                            _c = float(cnt[_i]) if cnt[_i] > 0 else 0.0
                            if _c <= 0.0:
                                continue
                            viz.update_action_fracs(
                                _fid + "_rnd",
                                100.0 * float(mv_a[_i]) / _c,
                                100.0 * float(rs_a[_i]) / _c,
                                100.0 * float(et_a[_i]) / _c,
                            )
                except Exception:
                    pass
                _lb_tick = {fid: loss_shares(env, fid) for fid in env.fgs}
                viz.update_loss_breakdown(_lb_tick)
                # Diet-uppdelning per DM-predator: läs env-ackumulatorn
                # ``intake_by_pred_prey`` (ton intagen prey-biomassa över
                # rollouten) och normalisera per predator. Heatmap-headern
                # ritar då en rad '<abbr>/… = X/…%' ovanför heatmapen.
                _diet_tick = {}
                _ipp = getattr(env, 'intake_by_pred_prey', None) or {}
                for pred_id, prey_map in _ipp.items():
                    tot = float(sum(prey_map.values()))
                    if tot <= 0.0:
                        continue
                    _diet_tick[pred_id] = {
                        pid: float(v) / tot for pid, v in prey_map.items()
                        if float(v) > 0.0
                    }
                if _diet_tick:
                    viz.update_diet_breakdown(_diet_tick)
                # The other way round: each prey's predation loss over the
                # rollout by predator (tonnes; the viewer takes the shares),
                # for the heatmap hover tooltip.
                _eaten_by = {}
                for pred_id, prey_map in _ipp.items():
                    for pid, v in prey_map.items():
                        if float(v) > 0.0:
                            _eaten_by.setdefault(pid, {})[pred_id] = float(v)
                if _eaten_by:
                    viz.update_predation_breakdown(_eaten_by)
                viz.update_biomass(env.fgs, tick=_t + 1, extra=viz_extra)
                if not viz.pump_events():
                    # User closed the window; don't fail training, just stop
                    # feeding the visualiser for the rest of this probe.
                    viz = None
            except Exception:
                viz = None
    if stepper is not None:
        stepper.close()
    # Clamp tiny tails (subnormal float32 residue, ~1e-44, can occur when a
    # FG has effectively collapsed but lingering near-zero biomass survives
    # the multiplicative shrink loop). Without this, JSONL logs values like
    # ``6.4e-44`` which are not biologically meaningful and confuse plotting
    # and downstream analysis. Threshold matches the ratio-clamp on line 582
    # (1e-12 ton ~ 1 microgram of total biomass).
    _ZERO_FLOOR = 1e-12
    def _floor(v: float) -> float:
        return 0.0 if (not np.isfinite(v) or v < _ZERO_FLOOR) else float(v)
    bh = {fid: _floor(float(env.fgs[fid].biomass.sum())) for fid in fg_ids}
    eh = {fid: (_floor(float(env.fgs[fid].energy_reserve.sum()))
                if getattr(env.fgs[fid], 'energy_reserve', None) is not None
                else 0.0)
          for fid in fg_ids}

    log_ratio = {}
    ratio = {}
    energy_ratio = {}
    # Average-over-rollout ratios used for the live viz biomass / energy
    # tabs (avg(b)/b0 and avg(e)/e0). The JSONL/stdout 'ratio' fields keep
    # the end-of-rollout semantics for backwards compatibility.
    avg_ratio = {}
    avg_energy_ratio = {}
    _nt = max(1, int(n_ticks_done))
    for fid in fg_ids:
        denom = max(b0[fid], 1e-9)
        r = max(bh[fid], 1e-12) / denom
        ratio[fid] = float(r)
        log_ratio[fid] = float(np.log10(r))
        edenom = e0[fid] if e0[fid] > 0.0 else 0.0
        energy_ratio[fid] = float(eh[fid] / edenom) if edenom > 0.0 else 0.0
        avg_b = b_sum[fid] / _nt
        avg_ratio[fid] = float(avg_b / denom)
        if edenom > 0.0:
            avg_energy_ratio[fid] = float((e_sum[fid] / _nt) / edenom)
        else:
            avg_energy_ratio[fid] = 0.0

    # Per-DM mean action fractions (move/rest/eat) over the probe rollout.
    # Mirrors what ``_push_action_fracs`` pushes to the live viz tabs:
    # value = 100 * sum(frac) / max(1, active_ticks).
    def _collect_action_fracs(_env):
        mv = getattr(_env, '_action_move_frac', None)
        rs = getattr(_env, '_action_rest_frac', None)
        et = getattr(_env, '_action_eat_frac', None)
        cnt = getattr(_env, '_action_active_ticks', None)
        out_move, out_rest, out_eat = {}, {}, {}
        if mv is None or rs is None or et is None or cnt is None:
            return out_move, out_rest, out_eat
        try:
            for i, fid in enumerate(_env.dm_ids):
                c = float(cnt[i]) if cnt[i] > 0 else 0.0
                if c <= 0.0:
                    continue
                out_move[fid] = 100.0 * float(mv[i]) / c
                out_rest[fid] = 100.0 * float(rs[i]) / c
                out_eat[fid] = 100.0 * float(et[i]) / c
        except Exception:
            pass
        return out_move, out_rest, out_eat

    move_frac, rest_frac, eat_frac = _collect_action_fracs(env)
    fill = {fid: acc[0] / acc[1] for fid, acc in fill_sum.items() if acc[1] > 0}
    rnd_fill = {fid: acc[0] / acc[1] for fid, acc in rnd_fill_sum.items() if acc[1] > 0}

    # Optional parallel random-action baseline (same keys with ``_rnd``
    # suffix in the live viz). Persist the same way for offline parity.
    rnd_ratio: dict = {}
    rnd_energy_ratio: dict = {}
    rnd_avg_ratio: dict = {}
    rnd_avg_energy_ratio: dict = {}
    rnd_move, rnd_rest, rnd_eat = {}, {}, {}
    rnd_loss_breakdown: dict = {}
    if rnd_env_for_fid:
        _rnt_r = max(1, int(rnd_n_ticks_done))
        for fid, _re in rnd_env_for_fid.items():
            b0r = rnd_b0.get(fid, 0.0)
            e0r = rnd_e0.get(fid, 0.0)
            bhr = _floor(float(_re.fgs[fid].biomass.sum()))
            ehr = (_floor(float(_re.fgs[fid].energy_reserve.sum()))
                   if getattr(_re.fgs[fid], 'energy_reserve', None) is not None
                   else 0.0)
            rnd_ratio[fid] = (bhr / b0r) if b0r > 0.0 else 0.0
            rnd_energy_ratio[fid] = (ehr / e0r) if e0r > 0.0 else 0.0
            _avg_br = rnd_b_sum.get(fid, 0.0) / _rnt_r
            _avg_er = rnd_e_sum.get(fid, 0.0) / _rnt_r
            rnd_avg_ratio[fid] = (_avg_br / b0r) if b0r > 0.0 else 0.0
            rnd_avg_energy_ratio[fid] = (_avg_er / e0r) if e0r > 0.0 else 0.0
        # Collect action fractions across unique envs; keep only the fid
        # that is actually random in each env (see header-frac push).
        for _re in unique_rnd_envs:
            _report_here = {f for f, e in rnd_env_for_fid.items() if e is _re}
            _mv, _rs, _et = _collect_action_fracs(_re)
            for _fid in _report_here:
                if _fid in _mv: rnd_move[_fid] = _mv[_fid]
                if _fid in _rs: rnd_rest[_fid] = _rs[_fid]
                if _fid in _et: rnd_eat[_fid] = _et[_fid]
        # Mirror the main env's loss_breakdown for the random-action
        # baseline so offline plots can show matching loss series.
        for fid, _re in rnd_env_for_fid.items():
            rnd_loss_breakdown[fid] = loss_shares(_re, fid)

    # Push end-of-probe biomass% / energy% into the visualiser's tabbed
    # plot. ``viz_step`` should be the global ARS step (gen*iter+iter)
    # so the points align with the reward tab pushed by the main loop.
    if viz is not None and viz_step is not None:
        try:
            for fid in fg_ids:
                # Live viz: bh/b0 och eh/e0 vid rollout-slutet (i procent).
                # Detta matchar heatmap-headerns värden byte-för-byte och
                # ar oberoende av --n_eval_ticks (till skillnad fran
                # avg-over-rollout, som skalar med rollout-langden).
                viz.update_series("biomass", fid, ratio[fid] * 100.0,
                                  step=int(viz_step))
                if fid in fill:
                    viz.update_series("fill", fid, fill[fid], step=int(viz_step))
            if hasattr(viz, 'set_starvation_lines'):
                viz.set_starvation_lines(starvation_lines(env.fgs))
            # Push end-of-probe-medel av move/rest/eat till plot-flikarna
            # med global ARS-step (``viz_step``), så att x-skalan matchar
            # biomass/energy-flikarna (en punkt per probe, monotont
            # ökande). Per-tick-loopen ovan pushar inte längre till dessa
            # serier — den uppdaterar bara headerns ``mv/rs/et``-rad via
            # ``update_action_fracs``, vilket inte rör plot-buffrarna.
            try:
                from inference import _push_action_fracs
                _push_action_fracs(viz, env, step=int(viz_step))
                # Push per-FG action fracs to plot tabs from each unique
                # rnd env, but only for the fids that are actually random
                # in that env (avoid duplicating the trained fids).
                for _re in unique_rnd_envs:
                    _report_here = {f for f, e in rnd_env_for_fid.items() if e is _re}
                    # ``_push_action_fracs`` pushes for ALL dm_ids of the
                    # env; we call it and rely on the fact that in 'all'
                    # mode _report_here == all dm_ids so nothing filters,
                    # while in 'solo' mode we need per-fid filtering. Do
                    # the pushing manually here so we can filter.
                    mv_a = getattr(_re, '_action_move_frac', None)
                    rs_a = getattr(_re, '_action_rest_frac', None)
                    et_a = getattr(_re, '_action_eat_frac', None)
                    cnt = getattr(_re, '_action_active_ticks', None)
                    if (mv_a is None or rs_a is None or et_a is None
                            or cnt is None):
                        continue
                    for _i, _fid in enumerate(_re.dm_ids):
                        if _fid not in _report_here:
                            continue
                        _c = float(cnt[_i]) if cnt[_i] > 0 else 0.0
                        if _c <= 0.0:
                            continue
                        viz.update_series("move", _fid + "_rnd",
                                          100.0 * float(mv_a[_i]) / _c,
                                          step=int(viz_step))
                        viz.update_series("rest", _fid + "_rnd",
                                          100.0 * float(rs_a[_i]) / _c,
                                          step=int(viz_step))
                        viz.update_series("eat", _fid + "_rnd",
                                          100.0 * float(et_a[_i]) / _c,
                                          step=int(viz_step))
            except Exception:
                pass
            if rnd_env_for_fid:
                _rnt = max(1, int(rnd_n_ticks_done))
                for fid, _re in rnd_env_for_fid.items():
                    b0r = rnd_b0.get(fid, 0.0)
                    e0r = rnd_e0.get(fid, 0.0)
                    avg_br = rnd_b_sum.get(fid, 0.0) / _rnt
                    avg_er = rnd_e_sum.get(fid, 0.0) / _rnt
                    # End-of-rollout bh/b0 och eh/e0 (procent) — samma
                    # semantik som huvud-policyns biomass/energy-tabbar,
                    # dvs. bh/b0 i procent (matchar heatmap-headern).
                    pb = 100.0 * float(rnd_ratio.get(fid, 0.0))
                    viz.update_series("biomass", fid + "_rnd", pb,
                                      step=int(viz_step))
                    if fid in rnd_fill:
                        viz.update_series("fill", fid + "_rnd", rnd_fill[fid],
                                          step=int(viz_step))
                    # Reward för random-action-baselinen på ``reward``-
                    # tabben, IDENTISK formel som huvudpolicyn i
                    # ``ARSTrainer._evaluate``. Formeln styrs av
                    # kommandotolks-flaggorna som trainer:n redan har
                    # parsat: ``--legacy_reward`` (alpha·Δlog b +
                    # beta·Δlog r + survival_bonus·t_surv/n) resp.
                    # ny reward mean_t(log(E/E0)); och
                    # ``--integral_reward`` / ``--no_integral_reward``
                    # som avgör om reward tas som medel över alla ticks
                    # eller bara ur slut-tickens tillstånd.
                    _legacy = bool(getattr(trainer, 'legacy_reward', False))
                    _integral = bool(getattr(trainer, 'integral_reward', True))
                    _b0r = float(b0r)
                    _r0r = float(e0r)
                    _ecf = float(rnd_ec.get(fid, 0.0))
                    _e0t = float(rnd_e0_tot.get(fid, 0.0))
                    _eps_e = max(1e-6 * _e0t, 1e-9)
                    if _integral:
                        _bh = float(avg_br)
                        _rh = float(avg_er)
                        _log_e_mean = float(rnd_log_e_sum.get(fid, 0.0) / _rnt)
                    else:
                        # Snapshot: sista tickens B/R (från fid:ens env).
                        _bh = float(_re.fgs[fid].biomass.sum())
                        _er = getattr(_re.fgs[fid], 'energy_reserve', None)
                        _rh = float(_er.sum()) if _er is not None else 0.0
                        _eh = _bh * _ecf + _rh
                        _log_e_mean = float(np.log((_eh + _eps_e) / (_e0t + _eps_e)))
                    if _legacy:
                        _eps_b = max(1e-6 * _b0r, 1e-9)
                        _eps_r = max(1e-6 * _r0r, 1e-9)
                        _db = float(np.log((_bh + _eps_b) / (_b0r + _eps_b)))
                        _dr = float(np.log((_rh + _eps_r) / (_r0r + _eps_r)))
                        _alpha = float(getattr(trainer, 'alpha', 1.0))
                        _beta = float(getattr(trainer, 'beta', 0.0))
                        _sb = float(getattr(trainer, 'survival_bonus', 0.0))
                        _rr = _alpha * _db + _beta * _dr
                        if _sb > 0.0 and int(n_ticks) > 0:
                            _rr = _rr + _sb * (float(rnd_t_survive.get(fid, int(n_ticks))) / float(n_ticks))
                    elif getattr(trainer, 'local_reward', None) is not None:
                        # Per-cell source-tracked reward, accumulated by
                        # the env itself over the probe rollout.
                        _rr = source_tracking.fitness(_re, fid)
                    else:
                        _rr = _log_e_mean
                    if rnd_stability:
                        _rr = rnd_stability[id(_re)].results(int(n_ticks))[fid]
                    viz.update_series("reward", fid + "_rnd", float(_rr),
                                      step=int(viz_step))
        except Exception:
            pass

    # Per-FG loss breakdown over the probe rollout. The environment
    # accumulates actual biomass removed by starvation, predation, impacts
    # and natural mortality (M1, section 132). Fractions sum to 1.0 when
    # there was any loss, otherwise all causes are 0.0.
    loss_breakdown = {fid: loss_shares(env, fid) for fid in fg_ids}

    # Push loss-breakdown to the live visualiser so the 'pr/st/im=X/Y/Z%'
    # line above each heatmap reflects the just-finished probe rollout.
    if viz is not None:
        try:
            viz.update_loss_breakdown(loss_breakdown)
        except Exception:
            pass

    # Push end-of-probe predation/starvation/impacts shares (0..100%) to
    # the dedicated plot tabs, one point per probe — same x-scale (global
    # ARS ``viz_step``) as biomass/energy. This mirrors the
    # ``pr/st/im=…`` header but over time. NDMs are included: they lose
    # biomass to predation and impacts too.
    if viz is not None and viz_step is not None:
        try:
            for fid in fg_ids:
                lb = loss_breakdown.get(fid) or {}
                viz.update_series("predation", fid,
                                  100.0 * float(lb.get('predation', 0.0)),
                                  step=int(viz_step))
                viz.update_series("starvation", fid,
                                  100.0 * float(lb.get('starvation', 0.0)),
                                  step=int(viz_step))
                viz.update_series("impacts", fid,
                                  100.0 * float(lb.get('impact', 0.0)),
                                  step=int(viz_step))
                viz.update_series("natural", fid,
                                  100.0 * float(lb.get('natural', 0.0)),
                                  step=int(viz_step))
            if rnd_env_for_fid:
                for fid, _re in rnd_env_for_fid.items():
                    _sh = loss_shares(_re, fid)
                    for _tab, _key in (("predation", "predation"),
                                       ("starvation", "starvation"),
                                       ("impacts", "impact"),
                                       ("natural", "natural")):
                        viz.update_series(_tab, fid + "_rnd",
                                          100.0 * _sh[_key], step=int(viz_step))
        except Exception:
            pass

    # Force an immediate re-render so the freshly pushed mv/rs/et and
    # pr/st/im values above each heatmap become visible as soon as this
    # probe finishes, rather than only at the start of the next probe's
    # rollout (when the next ``update_biomass`` triggers a render). The
    # frame-rate cap on ``_maybe_render`` is bypassed by resetting
    # ``_last_frame_ts`` so this end-of-probe paint always lands.
    if viz is not None:
        try:
            # Avsluta inspelningen FÖRE det avslutande repaint-anropet.
            # Om vi gör repaint först ritas slidern med den GAMLA filmens
            # frame-antal (handtag vid gamla n-1), och när
            # ``end_rollout_recording`` sedan swappar in nya filmen får
            # nästa render en förskjuten slider-position — det uppfattas
            # som ett hack vid rolloutens slut ("sista framen visas
            # först när slidern flyttas till slutet"). Genom att swappa
            # först ritas live-state och nya filmens slider-läge (n_new-1)
            # i samma frame → sömlös övergång.
            try:
                viz.end_rollout_recording()
            except Exception:
                pass
            viz._last_frame_ts = 0.0
            # Den sista ``update_biomass`` här är ett rent repaint för att
            # row mv/rs/et + pr/st above the heatmap should update before
            # uppdateras innan användaren ser slutbilden — den visar
            # samma state som redan capturades som sista frame i
            # tick-loopen (``_t = n_ticks - 1``). ``_recording`` är
            # redan False efter ``end_rollout_recording``, så inga extra
            # dubblettframes riskeras.
            viz.update_biomass(env.fgs, tick=int(n_ticks_done), extra=viz_extra)
            viz.pump_events()
        except Exception:
            pass

    if compact:
        # Human-readable percent in stdout (e.g. '120%'); JSONL keeps
        # both ratio and log10_ratio for downstream analysis.
        parts = [f"{fid}: {ratio[fid]*100:.0f}%" for fid in fg_ids]
        print(f"    [probe gen={gen+1}] " + " | ".join(parts))
        # Loss-breakdown rad per FG som faktiskt förlorat biomassa under
        # rollouten (ratio < 1). FG som vuxit eller står stilla utelämnas
        # för att hålla utskriften kompakt.
        loss_parts = []
        for fid in fg_ids:
            if ratio[fid] >= 1.0:
                continue
            lb = loss_breakdown[fid]
            if lb['total'] <= 0.0:
                continue
            part = (
                f"{fid}: starv {lb['starvation']*100:.0f}% / "
                f"pred {lb['predation']*100:.0f}% / "
                f"imp {lb.get('impact', 0.0)*100:.0f}% / "
                f"nat {lb.get('natural', 0.0)*100:.0f}%"
            )
            if fid in getattr(env, "open_ids", ()) or fid in getattr(env, "open_dm_ids", ()):
                # Section 245: the export share and the import (t).
                part += (f" / exch {lb.get('exchange', 0.0)*100:.0f}%"
                         f" (in {exchange_import(env, fid):.0f} t)")
            loss_parts.append(part)
        if loss_parts:
            print(f"    [probe gen={gen+1} loss] " + " | ".join(loss_parts))

    record = {
        'gen': int(gen + 1),
        'iter': int(it + 1),
        'n_ticks': int(n_ticks),
        'b0': b0,
        'bh': bh,
        'ratio': ratio,
        'log10_ratio': log_ratio,
        # Preserve rollout averages alongside the final ratios used by
        # live plots, resume hydration, and offline HTML.
        'avg_ratio': avg_ratio,
        'avg_energy_ratio': avg_energy_ratio,
        # New: persist the same series the live viz shows in its tabs,
        # so an offline HTML plot can reproduce them 1:1.
        'energy_ratio': energy_ratio,   # eh / e0 per FG
        'fill': fill,                   # mean reserve fill per DM (379)
        'move_frac': move_frac,         # mean move-action % per DM
        'rest_frac': rest_frac,         # mean rest-action % per DM
        'eat_frac':  eat_frac,          # mean eat-action  % per DM
        # Fraction of total biomass loss during the rollout per FG, split
        # by starvation, predation and impact. 'total' is the absolute loss
        # in tons.
        'loss_breakdown': loss_breakdown,
    }
    # Actual ARS reward per FG for this iter (as seen by the optimiser).
    # ``coevolution``: dict {fid: means[fid]}; single-species: {species:
    # avg_reward}. Skrivs bara om callern skickat in värden — annars
    # utelämnas fältet så gamla anrop fortsätter fungera oförändrat.
    if reward_by_fid:
        try:
            _rbf = {str(k): float(v) for k, v in reward_by_fid.items()
                    if isinstance(v, (int, float))}
            if _rbf:
                record['reward'] = _rbf
        except Exception:
            pass
    # Random-action baseline mirror (only when rnd_env was provided).
    if rnd_env is not None:
        record['rnd'] = {
            'ratio': rnd_ratio,
            'energy_ratio': rnd_energy_ratio,
            'fill': rnd_fill,
            'avg_ratio': rnd_avg_ratio,
            'avg_energy_ratio': rnd_avg_energy_ratio,
            'move_frac': rnd_move,
            'rest_frac': rnd_rest,
            'eat_frac':  rnd_eat,
            'loss_breakdown': rnd_loss_breakdown,
        }
    try:
        with open(jsonl_path, 'a') as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        print(f"    [probe] WARN: failed to append to {jsonl_path}: {e}")
    # HTML-regenerering sker enbart vid checkpoint-skrivning (per
    # generation) och en sista gång i KeyboardInterrupt-handlern —
    # inte per iter, då det är onödigt kostsamt och de tidigare
    # rapporterade missarna visade sig vara en stale fil-vy.
    return record


def _make_env_builder(impact_maps_snapshot=None, grid_size=None,
                      project_path=None, spawn_seed=None,
                      impact_vars=None, impact_ranges=None, impact_seed=None,
                      apply_natural_mortality=None,
                      mortality_multiplier=None,
                      mass_balance=None,
                      migration=None,
                      impact_spawn_specs=None,
                      observable_impact_vars=None, currents=None,
                      tick_hours=None, spawn_configs=None):
    """Factory kept for call-site compatibility; returns a picklable
    ``_EnvBuilder`` instance with an explicit ``grid_size`` and
    ``project_path`` baked in so 'spawn' workers don't fall back to the
    module-level defaults (which are reset to ``None``/60x60 inside the
    worker after reimport).

    ``spawn_seed`` (optional): when set, all envs built by the returned
    callable share the same biomass spawn layout (per FG). Used by
    ``_install_generation_worlds`` to lock the spawn pattern for one
    world.
    """
    return _EnvBuilder(impact_maps_snapshot, grid_size=grid_size,
                      project_path=project_path, spawn_seed=spawn_seed,
                      impact_vars=impact_vars, impact_ranges=impact_ranges,
                      impact_seed=impact_seed,
                      apply_natural_mortality=apply_natural_mortality,
                      mortality_multiplier=mortality_multiplier,
                      mass_balance=mass_balance,
                      migration=migration,
                      impact_spawn_specs=impact_spawn_specs,
                      observable_impact_vars=observable_impact_vars, currents=currents,
                      tick_hours=tick_hours, spawn_configs=spawn_configs)


def get_dynamic_policy_params(fgs, n_observable_impacts=0):
    """
    Calculates policy network dimensions dynamically based on the state of
    the environment AND the per-FG Observability matrix.

    Each decision maker has its OWN ``in_dim``, determined by how many other
    FGs it observes (set in ``fgs[fid].params['observes']``). Non-observed
    FGs are completely removed from the DM's input space (no slot). Per DM
    ``i`` with ``k_i`` observed others and ``n_obs_imp`` observable impact
    channels:

        center_dim_i = 2 + k_i + n_obs_imp      # B_own, E_own, B_obs, impacts
        nbr_dim_i    = 1 + k_i + n_obs_imp      # B_own, B_obs, impacts

    plus one juvenile channel (stages.py) per group with a
    ``juvenile_stage`` that the DM observes or is, counted in ``k_i``.
        in_dim_i     = center_dim_i + 4 * nbr_dim_i (+ 1 light channel
                       when the project enables the daylight calendar,
                       + 1 room channel for an observed reserve set point,
                       section 271, + 5 bed-depth slots, section 311)

    Legacy behaviour: when ``params['observes']`` is None (no observability
    matrix in the project YAML) the DM observes all other FGs, recovering
    the pre-observability ``in_dim = n_fgs + 1 + n_obs_imp + 4*(n_fgs + n_obs_imp)``
    formula exactly.

    Output is uniform across DMs: Move(4) + Rest(1) + Eat(N_fgs).
    Eat-slots are indexed by a globally sorted FG list; slots outside the
    predator's menu are permanently masked to 0 by the environment.

    ``n_observable_impacts`` is the number of impact_ids flagged as
    observable in the project (one observation channel per id).
    """
    params = {}
    n_fgs = len(fgs)
    n_obs_imp = int(n_observable_impacts)
    out_dim = 5 + n_fgs
    # Daylight calendar (section 137): one light channel, last in the
    # layout, for every DM. Mirrors state.build_static_caches.
    n_light = 1 if any(fg.params.get('daylight') for fg in fgs.values()) else 0
    for fg_id, fg in fgs.items():
        if not fg.is_decision_maker:
            continue
        observes = fg.params.get('observes')
        if observes is None:
            # Legacy: see every other FG.
            k_i = max(0, n_fgs - 1)
        else:
            # Count observed FGs other than self. Filter against the
            # currently-active FG set so observed FGs that have been muted
            # (and therefore removed from ``fgs``) don't inflate the input
            # dimension.
            k_i = sum(1 for oid in observes if oid != fg_id and oid in fgs)
        # Juvenile channels (stages.py): every staged group this DM observes
        # or is. Mirrors state.build_static_caches (obs_juvenile_idx).
        seen = set(fgs) - {fg_id} if observes is None else {
            oid for oid in observes if oid != fg_id and oid in fgs}
        seen.add(fg_id)
        k_i += sum(1 for oid in seen if fgs[oid].params.get('juvenile_stage'))
        center_dim_i = 2 + k_i + n_obs_imp
        nbr_dim_i = 1 + k_i + n_obs_imp
        in_dim_i = center_dim_i + 4 * nbr_dim_i + n_light
        # Section 271: an observed reserve set point adds the own room, the
        # last slot (only with the daylight calendar, the block's site).
        # Mirrors state._build_set_point.
        if n_light:
            from lib.world import set_point as _set_point
            cfg = _set_point.settings(fg.params)
            if cfg is not None and cfg["observed"]:
                in_dim_i += 1
        # Section 311: the bed-depth observation, five slots LAST.
        # Mirrors state.build_static_caches (dm_depth_obs).
        if getattr(fg, "depth_obs_map", None) is not None:
            from lib.world.depth_observation import SLOTS as _depth_slots
            in_dim_i += _depth_slots
        # Section 403: the water-temperature observation, one slot LAST.
        # Mirrors state.build_static_caches (dm_temp_obs).
        if fg.params.get('temperature_obs'):
            in_dim_i += 1
        params[fg_id] = (in_dim_i, out_dim)
    return params

def main(argv=None, *, on_step=None, confirm=True):
    # Keep the launcher's foreground process group. Detaching here makes
    # terminal reads under `uv run` suspend Python with SIGTTIN and prevents
    # normal delivery of Ctrl+C. ARSTrainer ignores SIGINT in spawned workers.
    parser = argparse.ArgumentParser(description="Mareld Ecosystem Simulator - Training Module")
    parser.add_argument("--species", nargs="+", default=["all"],
                        help="Which functional groups to train (e.g., planktivorous_fish benthivorous_fish). Use 'all' for all decision makers (default: all).")
    parser.add_argument("--iter-per-gen", "--iter_per_gen", dest="iter_per_gen", type=int, default=20,
                        help="ARS iterations per species per generation (default: 20).")
    parser.add_argument("--generations", type=str, default="inf",
                        help="Number of co-evolution generations (outer round-robin loop over species). "
                             "Use 'inf' (default) to run until interrupted with Ctrl+C.")
    parser.add_argument("--lr", type=float, default=0.03, help="Learning rate (default: 0.03).")
    parser.add_argument("--sigma", type=float, default=0.1, help="Exploration noise (default: 0.1).")
    parser.add_argument("--n_eval_ticks", type=int, default=15, help="Number of time steps (ticks) per evaluation rollout (default: 15).")
    add_warmup_argument(parser)
    parser.add_argument("--project", type=str, help="Path to project file (.yaml)")
    parser.add_argument("--grid", type=parse_grid_arg, default=None,
                        help="Grid dimensions as n*m (e.g. 30*30). Both dimensions must be >= 3. Default: 60*60.")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Weight for delta_b (biomass log-ratio) in fitness (default: 1.0).")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Weight for delta_r (energy log-ratio) in fitness (default: 1.0).")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel rollout workers. 0 = auto (default, based on CPU cores and n_deltas), "
                             "1 = sequential, N = use N workers.")
    parser.add_argument("--n_deltas", type=int, default=10,
                        help="Number of ARS perturbation directions per iteration (default: 10).")
    parser.add_argument("--top_deltas", type=int, default=None,
                        help="ARS-V2 top-b: keep only the best b delta pairs (sorted by "
                             "max(r_pos, r_neg)) when forming the gradient. Default: n_deltas // 2. "
                             "Set equal to --n_deltas to disable truncation.")
    parser.add_argument("--no_obs_normalize", action="store_true",
                        help="Disable ARS-V2 running observation normalisation (mean/std).")
    # Action-level shaping (entropy bonus, argmax penalty, temperature
    # annealing) acts on the action distribution instead of the biology.
    # The defaults switch all of it off, so a run without --profile
    # trains like the profiles do; the flags remain for explicit opt-in.
    parser.add_argument("--entropy_coef", type=float, default=0.0,
                        help="Entropy bonus weight in fitness: fitness += entropy_coef * H(pi)/H_max. "
                             "Counteracts softmax-policy collapse to a constant action. "
                             "Action-level shaping; 0.0 = off (default: 0.0).")
    parser.add_argument("--argmax_penalty", type=float, default=0.0,
                        help="Argmax-penalty weight: fitness -= argmax_penalty * max_argmax_frac, "
                             "where max_argmax_frac = max(move,rest,eat) fraction across active cells. "
                             "Directly penalises degenerate single-action policies. "
                             "Action-level shaping; 0.0 = off (default: 0.0).")
    parser.add_argument("--temp_start", type=float, default=1.0,
                        help="Softmax temperature at generation 1. High T -> flatter softmax -> "
                             "forced exploration. Linearly annealed to --temp_end. "
                             "Default: 1.0 (equal to --temp_end, i.e. no annealing).")
    parser.add_argument("--temp_end", type=float, default=1.0,
                        help="Softmax temperature at the last generation (default: 1.0).")
    parser.add_argument("--cappa", type=float, default=1.0,
                        help="Section 48 Variant B: survival-time bonus in fitness: "
                             "fitness += cappa * (t_survive / n_ticks), where t_survive "
                             "is the first tick at which biomass drops below survival_threshold*b0 "
                             "(or n_ticks if it never does). Default 1.0. Set to 0.0 for "
                             "byte-identical legacy parity (off). Recommended in [0.5, 2.0] "
                             "to break ARS gradient saturation in dead-zones where log(bh/b0) "
                             "is clipped across all deltas.")
    parser.add_argument("--survival_threshold", type=float, default=0.01,
                        help="Threshold fraction of b0 below which biomass is considered 'dead' "
                             "for the survival_bonus tracking (default 0.01 = 1%% of start).")
    parser.add_argument("--legacyreward", "--legacy_reward", dest="legacy_reward",
                        action="store_true", default=False,
                        help="Use the legacy linear-combination reward function "
                             "alpha*log(mean(B)/B0) + beta*log(mean(R)/R0) + "
                             "cappa*(t_survive/n_ticks). Without this flag the "
                             "default is the new total-energy reward "
                             "mean_t(log((B*energy_content + R + eps) / (E0 + eps))), "
                             "where E0 = B0*energy_content + R0. The new reward "
                             "is a single physical quantity (MJ) and makes "
                             "alpha/beta/cappa redundant.")
    parser.add_argument("--integral_reward", action="store_true", default=True,
                        help="Use mean biomass / mean energy over the whole rollout instead "
                             "of the final value in the fitness computation. Gives \"eat always\" a "
                             "negative gradient on its own via prey collapse during the rollout. Default: True.")
    parser.add_argument("--no_integral_reward", dest="integral_reward", action="store_false",
                        help="Disable integral reward, use classic final-value fitness.")
    # --- Local (per-cell, source-tracked) reward ---
    # Registered from the shared helper so the GPU entry point
    # (lib/gpu/cli.py) keeps identical flags. See
    # lib/environments/ecosystem_env/source_tracking.py.
    add_local_reward_arguments(parser)
    parser.add_argument("--temp_anneal_gens", type=int, default=10,
                        help="Number of generations over which the temperature is annealed linearly "
                             "from --temp_start to --temp_end. After that it stays at --temp_end. "
                             "Default: 10.")
    parser.add_argument("--coevolution", action="store_true", default=True,
                        help="Enable co-evolution (track C in konvergensproblem.txt): "
                             "train ALL target_species simultaneously in a shared rollout per "
                             "delta pair instead of round-robin. This creates negative feedback "
                             "between predator/prey policies (predator 'eat always' -> prey collapse "
                             "-> predator reward drops in the SAME rollout) that round-robin cannot see. "
                             "Per iteration n_deltas * 2 shared rollouts are evaluated, and each "
                             "species' weights are ARS-updated independently with its own reward vector. "
                             "Default: True. Use --no_coevolution to fall back to round-robin.")
    parser.add_argument("--no_coevolution", dest="coevolution", action="store_false",
                        help="Disable co-evolution and fall back to round-robin training (one species at a time).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previously saved checkpoints in results/policy_<fg>.pth "
                             "for ALL decision makers (not only the trained ones). Missing "
                             "checkpoints are silently skipped and start from random init.")
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default="default",
                        help="Name of the run. Checkpoints are saved to results/<run-name>/policy_<fg>.pth. "
                             "The same name can be used at inference via inference.py --run-name <name>. "
                             "Default: 'default'.")
    parser.add_argument("--mortality", choices=["on", "off"], default="on",
                        help="Toggle the artificial (density-independent) natural "
                             "mortality term applied to decision-maker FGs each tick. "
                             "Default: on.")
    add_mortality_multiplier_argument(parser)
    add_mass_balance_argument(parser)
    parser.add_argument("--migration", choices=["on", "off"], default="on",
                        help="Migration mode. When 'on', movement out through grid "
                             "edges is no longer masked away — instead it is "
                             "interpreted as emigration, and an equal mass "
                             "immigrates somewhere on the grid's edge cells, "
                             "distributed proportionally to those cells' "
                             "accessibility (uniform over edge cells if no "
                             "accessibility map is provided). A decision maker "
                             "with its own outside exchange (open pool, recruit "
                             "import or emigration: the fish groups) keeps the "
                             "edge closed either way (section 266.16). Default: on.")
    parser.add_argument("--uniform_bias_init", action="store_true", default=False,
                        help="Enable uniform-bias init on the output layer: bias=0 + "
                             "weights*0.01 so that softmax starts ~uniform at gen 1. "
                             "OFF by default in line with konvergensproblem.txt - use only "
                             "if a specific species (e.g. seals) is locked in a saturated "
                             "action attractor already at gen 1.")
    # --- Multi-world averaging per delta (variance reduction) ---
    # Implemented across STEPS 1-3 of the ARS-evolution plan in
    # mareld_resume.txt: CLI + seed bookkeeping (STEP 1), per-world
    # env builders via _EnvBuilder.with_world (STEP 2), and M-averaging
    # in ARSTrainer.train_step / train_step_coevolution (STEP 3). With
    # M=1 (default) the legacy single-world tuple-task path is used
    # byte-identically to pre-STEP-3 behaviour.
    parser.add_argument("--rollouts_per_delta", type=int, default=1, metavar="M",
                        help="Number of independent spawn worlds "
                             "averaged per delta evaluation. M=1 reproduces the "
                             "legacy single-world path exactly. Typical useful "
                             "range: 3-5. Cost scales linearly: 2*n_deltas*M "
                             "rollouts per iteration. Within an iteration, +delta "
                             "and -delta share the SAME M worlds (CRN coupling) "
                             "so Var(r_pos - r_neg) drops faster than 1/M. "
                             "Default: 1.")
    parser.add_argument("--worlds_refresh", choices=["generation", "iteration"],
                        default="iteration",
                        help="When to resample the M worlds. 'generation' = lock M worlds "
                             "for the whole generation. 'iteration' = resample at the "
                             "start of every ARS iteration (recommended; avoids "
                             "over-fitting the gradient to a fixed world set). "
                             "Default: iteration.")
    parser.add_argument("--rollouts_per_delta_schedule", type=str, default=None,
                        metavar="SPEC",
                        help="Optional schedule, e.g. '1@0,3@10,5@50' meaning M=1 for "
                             "gen 0-9, M=3 for gen 10-49, M=5 from gen 50 onwards. "
                             "Overrides --rollouts_per_delta when given.")
    parser.add_argument("--policynetwork", nargs="+", default=["2", "24", "tanh"],
                        metavar="LAYERS NODES [ACTIVATION]",
                        help="Policy network architecture: number of hidden layers, "
                             "number of nodes per hidden layer, and hidden-layer "
                             "activation function (one of 'sig', 'relu', 'tanh'). "
                             "Activation may be omitted and defaults to 'tanh'. "
                             "Default: 2 24 tanh (two hidden layers of "
                             "24 nodes each with tanh activations).")
    parser.add_argument("--rnd-baseline", "--rnd_baseline", dest="rnd_baseline",
                        nargs="?", const="all", default="none",
                        choices=["all", "solo", "none"],
                        help="Run a parallel probe rollout with random-action "
                             "baseline(s) and overlay biomass/energy/reward "
                             "(%% of start) in the live plot. Legend entries "
                             "are suffixed with '_rnd'. Modes: "
                             "'all' (default when the flag is given alone): "
                             "ALL decision-maker FGs act uniformly at random "
                             "simultaneously in a single probe env — shows "
                             "ecosystem collapse without any learned policy. "
                             "'solo': leave-one-out — for each DM-FG k, a "
                             "separate probe env is run where only k acts "
                             "randomly while the other DMs use the trained "
                             "policy. Shows how each FG stands against the "
                             "trained rest. Cost: N extra probe envs per "
                             "iteration (N = #DM-FGs). "
                             "'none' (default): no random baseline. "
                             "No heatmaps for the random agents. "
                             "Requires --visual to have any visible effect.")
    parser.add_argument("--visual", action="store_true",
                        help="Open a live pygame window with per-FG biomass heatmaps "
                             "(from the deterministic probe rollout) and a rolling "
                             "reward plot. Requires pygame; if unavailable the flag "
                             "is silently ignored. Main-process only.")
    add_heatmap_norm_argument(parser)
    add_profile_argument(parser)
    add_progress_arguments(parser)
    add_population_arguments(parser)
    add_current_arguments(parser)
    add_tick_length_argument(parser)
    args = parse_training_args(parser, argv)
    validate_progress_arguments(parser, args)
    try:
        population_stability = population_options(args)
        currents = current_options(args)
        local_reward = local_reward_options(args)
    except ValueError as error:
        parser.error(str(error))

    # Parse --generations: accept 'inf' or a positive integer.
    gen_raw = str(args.generations).strip().lower()
    if gen_raw in ("inf", "infinity", "infinite", "-1"):
        generations_is_inf = True
        generations_value = None
    else:
        try:
            generations_value = int(gen_raw)
            if generations_value < 1:
                raise ValueError
        except ValueError:
            print(f"Error: --generations must be a positive integer or 'inf' (got: {args.generations!r}).")
            return
        generations_is_inf = False

    if args.grid is not None:
        global GRID_WIDTH, GRID_HEIGHT
        GRID_WIDTH, GRID_HEIGHT = args.grid

    if not args.project:
        print("\nError: No project file specified.")
        print("You must specify a project file with the --project flag to start training.")
        print("Example: uv run train.py --project mareld2.yaml\n")
        return

    # Set project globally so env_builder can find it
    global PROJECT_PATH, APPLY_NATURAL_MORTALITY, APPLY_MIGRATION
    global MORTALITY_MULTIPLIER, MASS_BALANCE, TICK_HOURS
    PROJECT_PATH = args.project
    APPLY_NATURAL_MORTALITY = (args.mortality == "on")
    MORTALITY_MULTIPLIER = float(args.mortality_multiplier)
    MASS_BALANCE = bool(getattr(args, 'mass_balance', DEFAULT_MASS_BALANCE))
    TICK_HOURS = int(getattr(args, 'tick_length', LIBRARY_TICK_HOURS))
    APPLY_MIGRATION = (args.migration == "on")

    # Ensure run directory exists: results/<run-name>/
    run_dir = os.path.join('results', args.run_name)
    if not os.path.exists(run_dir):
        os.makedirs(run_dir)

    # Probe rollout setup: a deterministic inference-world env used to
    # log per-FG biomass evolution as policies train. Mirrors the
    # inference.py scenario (fixed initial biomass)
    # so that the trajectory log10(bh/b0) is directly comparable to
    # what the trained policy will face at inference time.
    probe_builder = _ProbeEnvBuilder(
        project_path=PROJECT_PATH,
        grid_size=(GRID_HEIGHT, GRID_WIDTH),
        apply_natural_mortality=APPLY_NATURAL_MORTALITY,
        mortality_multiplier=MORTALITY_MULTIPLIER,
        mass_balance=MASS_BALANCE,
        migration=APPLY_MIGRATION,
        currents=currents,
    )
    probe_jsonl_path = os.path.join(run_dir, 'biomass.jsonl')

    # Truncate the per-run biomass log on a fresh start (no --resume).
    # The probe-logger opens this file in append-mode, so re-running
    # train.py with the same --run-name without --resume would otherwise
    # concatenate the new run's records onto the previous run's log,
    # producing a confusing mixed-n_ticks/gen-restart file. ``--resume``
    # only governs checkpoint loading, not log truncation, so we handle
    # the log explicitly here. Safe best-effort: any IO failure is
    # swallowed so it can never block training startup.
    if not args.resume and os.path.isfile(probe_jsonl_path):
        try:
            os.remove(probe_jsonl_path)
            print(f"    [fresh start] removed previous {probe_jsonl_path}")
        except Exception as _e:
            print(f"    [fresh start] WARN: could not remove {probe_jsonl_path}: {_e!r}")

    # Skriv en engångs-``__meta__``-header överst i biomass.jsonl vid
    # fresh start (dvs. inte vid --resume). Metan används av
    # ``tools/biomass_html.py`` för att sätta en beskrivande titel på
    # reward-fliken i den genererade plots.html:en (t.ex. "total-energi
    # (integral)" vs. "legacy (α·Δlog b + β·survival − γ·loss)"). Vid
    # --resume behålls den befintliga headern (första raden) orörd.
    if not args.resume:
        try:
            # Bygg en engångs-env för att kunna extrahera DM-status per FG.
            # Detta gör att tools/biomass_html.py kan filtrera bort NDMs
            # (t.ex. phytoplankton) från energy-fliken på samma sätt som
            # live-vizens ``_active_plot_ids`` redan gör. Undvik att låta
            # ett fel här blockera meta-skrivningen — vid problem hoppas
            # ``dm_ids`` bara över och offline-plotten behåller sitt gamla
            # (osäkra) beteende.
            _dm_ids_meta = None
            _ndm_ids_meta = None
            try:
                _tmp_env = _make_env_builder(
                    None,
                    grid_size=(GRID_HEIGHT, GRID_WIDTH),
                    project_path=PROJECT_PATH,
                )()
                _dm_ids_meta = [
                    fid for fid, fg in _tmp_env.fgs.items()
                    if getattr(fg, 'is_decision_maker', False)
                ]
                _ndm_ids_meta = [
                    fid for fid, fg in _tmp_env.fgs.items()
                    if not getattr(fg, 'is_decision_maker', False)
                ]
            except Exception as _e:
                print(f"    [fresh start] WARN: could not derive DM/NDM "
                      f"ids for meta header: {_e!r}")
            meta = {
                "__meta__": {
                    "legacy_reward": bool(getattr(args, "legacy_reward", False)),
                    "integral_reward": bool(getattr(args, "integral_reward", True)),
                    "population_stability": population_stability.metadata() if population_stability else None,
                    "local_reward": local_reward.as_dict() if local_reward else None,
                    "currents": currents.metadata() if currents else None,
                    "alpha": getattr(args, "alpha", None),
                    "beta": getattr(args, "beta", None),
                    "cappa": getattr(args, "cappa", None),
                    "survival_bonus": getattr(args, "survival_bonus", None),
                    "n_eval_ticks": int(getattr(args, "n_eval_ticks", 0) or 0),
                    # Section 274: inference.py starts after the same warm-up.
                    "warmup_days": float(getattr(args, "warmup_days", 0.0) or 0.0),
                    "mortality": getattr(args, "mortality", None),
                    "mortality_multiplier": float(
                        getattr(args, "mortality_multiplier",
                                DEFAULT_MORTALITY_MULTIPLIER)),
                    "mass_balance": bool(
                        getattr(args, "mass_balance", DEFAULT_MASS_BALANCE)),
                    "dm_ids": _dm_ids_meta,
                    "ndm_ids": _ndm_ids_meta,
                }
            }
            with open(probe_jsonl_path, "a") as _f:
                _f.write(json.dumps(meta) + "\n")
        except Exception as _e:
            print(f"    [fresh start] WARN: could not write biomass.jsonl "
                  f"meta header: {_e!r}")

    # Initialize a temporary environment to fetch functional group metadata.
    # Build a fresh env_builder here (rather than reusing the module-level
    # one) so PROJECT_PATH set above is baked into the instance, ensuring
    # spawn-workers later receive the correct project path.
    env_builder_local = _make_env_builder(
        None, grid_size=(GRID_HEIGHT, GRID_WIDTH), project_path=PROJECT_PATH, currents=currents)
    temp_env = env_builder_local()
    policy_params = get_dynamic_policy_params(
        temp_env.fgs,
        n_observable_impacts=len(getattr(temp_env, 'observable_impact_vars', []) or []),
    )
    
    # Handle species selection
    requested_species = args.species
    if "all" in requested_species:
        target_species = list(policy_params.keys())
    else:
        target_species = [s for s in requested_species if s in policy_params]
        
    if not target_species:
        available = ", ".join(policy_params.keys())
        print(f"Error: No valid trainable species found. Available: {available}")
        return

    # Live visualiser (main process only). When --visual is not set, this
    # stays None and all viz call-sites become trivial no-ops.
    viz = None
    if getattr(args, 'visual', False):
        try:
            from lib.viz import LiveVisualizer
            _dm_ids = [fid for fid, fg in temp_env.fgs.items()
                       if getattr(fg, 'is_decision_maker', False)]
            _rnd_mode = str(getattr(args, 'rnd_baseline', 'none') or 'none').lower()
            if _rnd_mode == 'all':
                # Alla FG:er (inkl. NDMs som phyto som får en trofisk-
                # kaskad-baseline) får en _rnd-serie.
                _extra = [fid + "_rnd" for fid in temp_env.fgs.keys()]
            elif _rnd_mode == 'solo':
                # Leave-one-out: bara DM-FG:er får _rnd-serier (NDMs har
                # ingen policy att slumpa och skulle vara identiska med
                # huvudprobet i den envet där just DEN NDM inte var
                # slumpad — dvs meningslöst att visa).
                _extra = [fid + "_rnd" for fid in _dm_ids]
            else:
                _extra = None
            _ndm_ids = [fid for fid, fg in temp_env.fgs.items()
                        if not getattr(fg, 'is_decision_maker', False)]
            # Include NDMs in plot_fg_ids so they appear in the biomass tab.
            # _active_plot_ids in pygame_viz filters them out from the
            # other tabs (reward/energy/move/rest/eat) automatically.
            _plot_ids = (_dm_ids or []) + (_ndm_ids or [])
            viz = LiveVisualizer(
                fg_ids=list(temp_env.fgs.keys()),
                grid_shape=(GRID_HEIGHT, GRID_WIDTH),
                mode="train",
                plot_fg_ids=_plot_ids or None,
                extra_plot_ids=_extra,
                ndm_ids=_ndm_ids or None,
                # Status-bar simulated time; display only (section 97).
                tick_hours=int(getattr(args, 'tick_length', LIBRARY_TICK_HOURS)),
                heatmap_norm=getattr(args, "norm", "rolling"),
            )
            # Reward-flikens y-axel-/rubriktext ska spegla den aktiva
            # rewardformeln, precis som titeln i plots.html. Vi återanvänder
            # ``_reward_title_from_meta`` från tools/biomass_html.py för att
            # hålla live-vizen och den sparade HTML:en synkroniserade.
            try:
                import importlib.util as _ilu
                _tool_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          'tools', 'biomass_html.py')
                _spec = _ilu.spec_from_file_location('biomass_html', _tool_path)
                _mod = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)  # type: ignore[union-attr]
                _reward_meta = {
                    "legacy_reward": bool(getattr(args, "legacy_reward", False)),
                    "integral_reward": bool(getattr(args, "integral_reward", True)),
                    "population_stability": population_stability.metadata() if population_stability else None,
                    "local_reward": local_reward.as_dict() if local_reward else None,
                    "alpha": getattr(args, "alpha", None),
                    "beta": getattr(args, "beta", None),
                    "cappa": getattr(args, "cappa", None),
                    "survival_bonus": getattr(args, "survival_bonus", None),
                }
                viz.set_reward_label(_mod._reward_title_from_meta(_reward_meta))
            except Exception as _e:
                print(f"[viz] could not set reward-tab label: {_e!r}")
            # b0-slider defaults per FG: gridskaleberäknat
            # inference_initial_biomass läst från projektets YAML.
            # Slider-rangen blir [0, 4 * default], mittposition = default.
            try:
                from lib.config.config_loader import compute_inference_b0_defaults
                _b0_defaults = compute_inference_b0_defaults(
                    PROJECT_PATH, (GRID_HEIGHT, GRID_WIDTH))
                if _b0_defaults:
                    viz.set_b0_defaults(_b0_defaults)
            except Exception as _e:
                print(f"[viz] could not compute b0 defaults: {_e!r}")
            # Rollout-längd-slider: registrera CLI-värdet (n_eval_ticks)
            # som default. Slidervärdet konsumeras av varje probe via
            # _probe_biomass innan rollouten startar.
            try:
                viz.set_ticks_default(int(args.n_eval_ticks))
            except Exception:
                pass
            # Separat slider för n_eval_ticks (ARS rollout-längd).
            # Konsumeras säkert mellan ARS-iterationer i huvudloopen.
            try:
                viz.set_neval_ticks_default(int(args.n_eval_ticks))
            except Exception:
                pass
            # Spawn-strategi-templates till per-heatmap-dropdownen.
            try:
                from inference import _load_spawn_templates as _lst
                viz.set_spawn_templates(_lst(PROJECT_PATH))
            except Exception as _e:
                print(f"[viz] could not load spawn templates: {_e!r}")
            # Per-FG default-spawn-mode från projektfilen — Mode-dropdownen
            # förinställs till den strategi som är sparad för respektive
            # FG istället för det generiska "(default)".
            try:
                from inference import _load_spawn_defaults as _lsd
                viz.set_spawn_defaults(_lsd(PROJECT_PATH))
            except Exception as _e:
                print(f"[viz] could not load spawn defaults: {_e!r}")
        except Exception as _e:
            print(f"[viz] failed to start visualiser: {_e!r}")
            viz = None

    # Build a map of parser defaults so we can flag which values are user-specified.
    _parser_defaults = {a.dest: a.default for a in parser._actions if a.dest != "help"}
    def _mark(name, value):
        default_val = _parser_defaults.get(name, None)
        is_default = (value == default_val)
        return f"{value} {'(default)' if is_default else '(user)'}"

    # Varna explicit om användaren har angett alpha/beta/cappa/survival_bonus
    # på kommandoraden utan att samtidigt ha aktiverat --legacy_reward.
    # I nya total-energi-rewarden (default) ignoreras dessa parametrar helt,
    # och en tyst no-op är förvirrande för användaren.
    if not args.legacy_reward:
        _ignored = []
        for _name in ('alpha', 'beta', 'cappa', 'survival_bonus'):
            _def = _parser_defaults.get(_name, None)
            _val = getattr(args, _name, _def)
            if _val != _def:
                _ignored.append(f"--{_name}={_val}")
        if _ignored:
            print(f"[WARNING] Ignoring {' '.join(_ignored)}: the new total-energy "
                  f"reward (default) does not use alpha/beta/cappa/survival_bonus. "
                  f"Add --legacyreward to enable the linear-combination reward.")

    # Resolve worker count (0 = auto) — done here so we can include it in the summary.
    n_deltas = args.n_deltas
    if args.workers > 0:
        n_workers = args.workers
    else:
        n_workers = _auto_workers(n_deltas)

    grid_str = f"{GRID_WIDTH}x{GRID_HEIGHT}"
    grid_is_default = (args.grid is None)
    gen_display = "inf (Ctrl+C to stop)" if generations_is_inf else str(generations_value)
    gen_is_default = (str(args.generations).strip().lower() == str(_parser_defaults.get("generations", "")).strip().lower())
    species_is_default = (args.species == _parser_defaults.get("species"))

    print(f"==========================================")
    print(f"      MARELD TRAINING SESSION             ")
    print(f"==========================================")
    print(f"Project:        {args.project} (user)")
    print(f"Grid:           {grid_str} {'(default)' if grid_is_default else '(user)'}")
    print(f"Target Species: {', '.join(target_species)} {'(default: all)' if species_is_default else '(user)'}")
    print(f"Method:         ARS (Augmented Random Search)")
    if currents:
        print(f"Currents:       on; max drift={currents.strength:g}/tick, "
              f"scroll={1 / currents.period:g} cells/tick per axis, "
              f"scale={currents.scale:g} cells, seed={currents.seed}")
    print(f"Generations:    {gen_display} {'(default)' if gen_is_default else '(user)'}")
    print(f"Iter/Gen:       {_mark('iter_per_gen', args.iter_per_gen)} per species per generation")
    print(f"N Eval Ticks:   {_mark('n_eval_ticks', args.n_eval_ticks)} ticks per rollout")
    print(f"Learning Rate:  {_mark('lr', args.lr)}")
    print(f"Sigma:          {_mark('sigma', args.sigma)}")
    if population_stability is not None:
        print(f"Reward:         population stability; biomass bounds "
              f"[{population_stability.lower:g}, {population_stability.upper:g}) × start")
        print("                mean(clipped log-energy − warning); failure tail = −5/tick")
    elif local_reward is not None:
        _expr = ("log(B/A)" if local_reward.metric == "log" else "B/A")
        print(f"Reward:         local per-cell {_expr}, A=cell energy at tick "
              f"start (user)")
        print(f"                B=end-of-tick energy of that cell's own "
              f"population ({{c,N,E,S,W}})")
        print(f"                {local_reward.norm} over cells, "
              f"theta={local_reward.theta:g}, clip="
              f"[{local_reward.clip_lo:g}, {local_reward.clip_hi:g}], "
              f"mean over ticks")
    elif args.legacy_reward:
        print(f"Reward:         legacy linear (alpha*delta_b + beta*delta_r + cappa*survive) (user)")
        print(f"Alpha (delta_b):{_mark('alpha', args.alpha)}")
        print(f"Beta  (delta_r):{_mark('beta', args.beta)}")
        print(f"Cappa (survive):{_mark('cappa', args.cappa)} (threshold={args.survival_threshold})")
    else:
        print(f"Reward:         mean(log(E_total/E0)), E_total=B*energy_content+R (default)")
        print(f"                (alpha/beta/cappa ignored; use --legacyreward to enable)")
    print(f"N Deltas:       {_mark('n_deltas', args.n_deltas)}")
    # Resolve top_deltas (None -> n_deltas // 2)
    if args.top_deltas is None:
        top_deltas_resolved = max(1, n_deltas // 2)
        top_origin = f"default: n_deltas // 2 = {top_deltas_resolved}"
    else:
        top_deltas_resolved = max(1, min(args.top_deltas, n_deltas))
        top_origin = "user"
    print(f"Top Deltas:     {top_deltas_resolved} ({top_origin})")
    if args.rollouts_per_delta_schedule:
        print(f"Rollouts/Delta: schedule={args.rollouts_per_delta_schedule} "
              f"(refresh={args.worlds_refresh}) (user)")
    else:
        print(f"Rollouts/Delta: {_mark('rollouts_per_delta', args.rollouts_per_delta)} "
              f"(refresh={args.worlds_refresh})")
    obs_norm_enabled = not args.no_obs_normalize
    print(f"Obs Normalize:  {obs_norm_enabled} {'(default)' if not args.no_obs_normalize else '(user, disabled)'}")
    print(f"Co-evolution:   {args.coevolution} {'(default: on)' if args.coevolution else '(user, disabled -> round-robin)'}")
    print(f"Mortality:      {args.mortality} {'(default)' if args.mortality == 'on' else '(user)'}"
          f" x{args.mortality_multiplier:g}"
          f" {'(default)' if args.mortality_multiplier == DEFAULT_MORTALITY_MULTIPLIER else '(user)'}")
    print(f"Mass balance: {'on - growth pays for biomass (default)' if args.mass_balance else 'OFF - legacy growth term, library NOT calibrated for it'}")
    try:
        from lib.world import daylight as _daylight
        from lib.config.config_loader import load_config as _load_config
        _day = _daylight.parse_settings(_load_config(args.project))
    except Exception as exc:  # reported, then the loader raises properly
        _day = None
        print(f"Daylight:       ERROR {exc}")
    else:
        if _day is None:
            print("Daylight:       off (project)")
        else:
            _start = _day['start_day_of_year'] or 'random per world'
            print(f"Daylight:       on - lat {_day['latitude_deg']:g}, "
                  f"start day {_start}, +1 input channel (section 137)")
    try:
        from lib.world import temperature as _temperature
        _temp = _temperature.parse_settings(_load_config(args.project))
    except Exception as exc:  # reported, then the loader raises properly
        _temp = None
        print(f"Temperature:    ERROR {exc}")
    else:
        if _temp is None:
            print("Temperature:    off (project)")
        else:
            _groups = ", ".join(f"{f}={l}" for f, l in _temp['group_layers'].items())
            print(f"Temperature:    on - Q10 metabolism, layers {_groups}, "
                  f"no input channel (section 143)")
    if args.workers > 0:
        print(f"Workers:        {n_workers} (user, explicit)")
    else:
        print(f"Workers:        {n_workers} (default: auto, resolved from {os.cpu_count()} CPUs and n_deltas={n_deltas})")
    print(f"------------------------------------------")

    # Direct CLI runs retain the prompt; programmatic callers can opt out.
    if confirm:
        try:
            while True:
                resp = input("Continue with these parameters? [Y/n]: ").strip().lower()
                if resp in ("", "y", "yes"):
                    break
                if resp in ("n", "no"):
                    print("Aborted by user.")
                    return
                print("Please answer 'y' or 'n' (or press Enter for default 'y').")
        except EOFError:
            # No interactive stdin available — proceed with defaults.
            pass

    # Parse --policynetwork: [LAYERS, NODES] or [LAYERS, NODES, ACTIVATION].
    # ACTIVATION defaults to 'tanh' when omitted (section 231; was 'sig');
    # accepted values are 'sig', 'relu', 'tanh'.
    _pn = list(args.policynetwork)
    if len(_pn) < 2 or len(_pn) > 3:
        print(f"Error: --policynetwork takes 2 or 3 args (LAYERS NODES [ACTIVATION]); "
              f"got {len(_pn)}: {_pn!r}")
        return
    try:
        _pn_layers = int(_pn[0])
        _pn_nodes = int(_pn[1])
    except ValueError:
        print(f"Error: --policynetwork LAYERS and NODES must be integers; "
              f"got {_pn[0]!r}, {_pn[1]!r}")
        return
    _pn_activation = (str(_pn[2]).lower() if len(_pn) == 3 else "tanh")
    if _pn_activation not in ("sig", "relu", "tanh"):
        print(f"Error: --policynetwork ACTIVATION must be one of "
              f"'sig', 'relu', 'tanh'; got {_pn[2]!r}")
        return

    # Create the trainer with all relevant policy dimensions
    # Section 200: world warm-up before each scored rollout.
    _warmup_ticks = warmup_ticks(args.warmup_days, TICK_HOURS)
    # Section 274: the viewer's probe starts after the same warm-up.
    probe_builder.warmup_ticks = _warmup_ticks
    if _warmup_ticks and not args.coevolution:
        raise SystemExit("--warmup-days needs co-evolution (drop --no_coevolution)")
    if _warmup_ticks:
        print(f"World warm-up: {args.warmup_days:g} days = {_warmup_ticks} ticks with the "
              "unperturbed policies before each scored rollout (section 200)")
    trainer = ARSTrainer(env_builder_local, policy_params, sigma=args.sigma, lr=args.lr, n_deltas=n_deltas,
                         n_workers=n_workers, alpha=args.alpha, beta=args.beta,
                         obs_normalize=obs_norm_enabled, top_deltas=top_deltas_resolved,
                         entropy_coef=args.entropy_coef, argmax_penalty=args.argmax_penalty,
                         integral_reward=args.integral_reward,
                         uniform_bias_init=args.uniform_bias_init,
                         hidden_layers=_pn_layers,
                         hidden_dim=_pn_nodes,
                         activation=_pn_activation,
                         survival_bonus=args.cappa,
                         survival_threshold=args.survival_threshold,
                         legacy_reward=args.legacy_reward,
                         population_stability=population_stability,
                         local_reward=local_reward,
                         warmup_ticks=_warmup_ticks)

    # Wire the visualiser into the trainer so the pygame event queue gets
    # pumped from the main thread every ~50 ms while we wait on the
    # worker pool inside train_step. Without this the OS marks the
    # window as "not responding" since the main thread blocks for many
    # seconds per ARS iteration. Calling pump_events here is safe
    # because we are still on the main thread (which created the SDL
    # display); SDL on Linux/X11 requires that.
    if viz is not None:
        def _viz_pump():
            try:
                if not viz.pump_events():
                    # User closed the window — disable further pumping.
                    trainer.pump_callback = None
            except Exception:
                trainer.pump_callback = None
        trainer.pump_callback = _viz_pump

    # Optionally resume from previously saved checkpoints. We always load for
    # ALL decision makers (not just the target species) so that single-species
    # runs co-evolve against previously trained policies rather than random ones.
    if args.resume:
        print(f"Resume:         enabled (loading checkpoints for all DMs)")
        loaded, missing = [], []
        for fg_id in policy_params:
            ckpt = os.path.join(run_dir, f"policy_{fg_id}.pth")
            if os.path.exists(ckpt):
                if _load_checkpoint(trainer, fg_id, ckpt):
                    loaded.append(fg_id)
                else:
                    missing.append(fg_id)
            else:
                missing.append(fg_id)
        if loaded:
            print(f"    Loaded checkpoints: {', '.join(loaded)}")
        if missing:
            print(f"    No checkpoint (random init): {', '.join(missing)}")
        print(f"------------------------------------------")
    
    # Discover the project's active impact variables + their value ranges
    # once. These drive the per-generation impact map sampling below.
    if PROJECT_PATH:
        (_, _impact_vars_global, _impact_ranges_global,
         _observable_impact_vars_global) = load_project_config(
            PROJECT_PATH, grid_size=(GRID_HEIGHT, GRID_WIDTH), seed=0)
        # Per-impact spawn-strategy specs (Impact Editor "Spawn Strategy").
        # Empty dict when no impact has a spawn block; _sample_impact_maps
        # then falls back to legacy i.i.d. uniform sampling per cell.
        try:
            _impact_spawn_specs_global = load_impact_spawn_specs(PROJECT_PATH)
        except Exception as _e:
            print(f"    [warn] could not load impact spawn specs: {_e!r}")
            _impact_spawn_specs_global = {}
    else:
        _impact_vars_global = ['windfarm_noise']
        _impact_ranges_global = {}
        _impact_spawn_specs_global = {}
        _observable_impact_vars_global = ['windfarm_noise']

    # -----------------------------------------------------------------
    # STEP 1: Multi-world averaging scaffold (CLI + seed bookkeeping)
    # -----------------------------------------------------------------
    # ``world_rng`` is the single source of randomness for the WorldList
    # (impact_seed, spawn_seed) pairs introduced by --rollouts_per_delta.
    # It is seeded independently from numpy's global RNG so future M>1
    # work can reproduce world sequences without disturbing the rest of
    # training.
    _world_rng = np.random.default_rng()

    def _parse_M_schedule(spec):
        """Parse '1@0,3@10,5@50' -> sorted [(gen, M), ...].
        Returns None when spec is None/empty."""
        if not spec:
            return None
        out = []
        for chunk in str(spec).split(','):
            chunk = chunk.strip()
            if not chunk:
                continue
            if '@' not in chunk:
                raise ValueError(
                    f"--rollouts_per_delta_schedule: invalid entry {chunk!r}, "
                    f"expected 'M@gen' (e.g. '3@10').")
            m_str, gen_str = chunk.split('@', 1)
            out.append((int(gen_str), int(m_str)))
        out.sort(key=lambda x: x[0])
        if not out or out[0][0] != 0:
            raise ValueError(
                "--rollouts_per_delta_schedule must include an entry at gen 0 "
                "(e.g. '1@0,3@10').")
        return out

    _M_schedule = _parse_M_schedule(args.rollouts_per_delta_schedule)

    def _resolve_M(gen_idx):
        """Return the active M for this generation, honouring the schedule
        when given, otherwise the static --rollouts_per_delta value."""
        if _M_schedule is None:
            return max(1, int(args.rollouts_per_delta))
        M = _M_schedule[0][1]
        for g_thresh, m_val in _M_schedule:
            if gen_idx >= g_thresh:
                M = m_val
        return max(1, int(M))

    def _sample_world_list(M):
        """Draw M independent (impact_seed, spawn_seed) pairs from the
        dedicated world_rng. Each seed is a positive int32."""
        return [
            (int(_world_rng.integers(1, 2**31 - 1)),
             int(_world_rng.integers(1, 2**31 - 1)))
            for _ in range(M)
        ]

    # Cache of the current iteration's WorldList. Updated by
    # ``_refresh_world_list_if_needed`` according to --worlds_refresh.
    # STEP 1: read-only consumer is ``_install_generation_worlds`` which
    # picks world[0] for the legacy single-world snapshot, preserving
    # exact byte-for-byte behaviour when M=1.
    _current_world_list = []  # list[tuple[int, int]]
    _last_world_gen = [-1]    # mutable holder so closure can write to it

    # The viewer's spawn dropdowns on the training worlds: ``configs`` the
    # spawn blocks every training builder carries, ``templates`` the
    # manifest's spawn templates (read once).
    _training_spawn = {"configs": {}, "templates": None}

    def _follow_viewer_spawn(gen_idx):
        """Re-install the training worlds when the viewer's spawn dropdowns
        changed (between iterations, like the rollout-length slider). Only
        the spawn pattern; the start-biomass sliders stay probe-only."""
        if viz is None or not PROJECT_PATH:
            return
        try:
            from inference import _load_spawn_templates, spawn_override_configs
            if _training_spawn["templates"] is None:
                _training_spawn["templates"] = _load_spawn_templates(PROJECT_PATH)
            configs = spawn_override_configs(viz.get_spawn_overrides() or {},
                                             _training_spawn["templates"])
        except Exception:
            return
        if configs == _training_spawn["configs"]:
            return
        _training_spawn["configs"] = configs
        label = ", ".join(sorted(configs)) or "none (the manifest's spawn)"
        print(f"    [viz] Training worlds follow the viewer's spawn for: {label}")
        _install_generation_worlds(gen_idx)

    def _refresh_world_list_if_needed(gen_idx):
        """Refresh ``_current_world_list`` according to the configured
        policy. iteration -> always refresh; generation -> once per
        generation. Returns True iff the list was
        (re)sampled in this call (Step 2 uses this to decide whether to
        re-install the env builder / rebuild the worker pool)."""
        nonlocal _current_world_list
        M = _resolve_M(gen_idx)
        need_refresh = (
            not _current_world_list
            or args.worlds_refresh == "iteration"
            or _last_world_gen[0] != gen_idx
        )
        if need_refresh:
            _current_world_list = _sample_world_list(M)
            _last_world_gen[0] = gen_idx
            # STEP 3: publish the WorldList to the trainer so train_step /
            # train_step_coevolution can average per delta over M worlds.
            # Empty / len==1 -> trainer keeps the legacy single-world path
            # (uses self.env_builder verbatim, no with_world() call).
            try:
                trainer.world_list = list(_current_world_list)
            except NameError:
                # trainer not yet constructed (first refresh happens before
                # the training loop builds it). The very first refresh in
                # main() is invoked AFTER trainer is set up, so this branch
                # is defensive-only.
                pass
            if M > 1 or args.rollouts_per_delta_schedule is not None:
                pairs = ", ".join(
                    f"(imp={imp},sp={sp})" for imp, sp in _current_world_list)
                print(f"    Worlds (M={M}, refresh={args.worlds_refresh}): {pairs}")
        return need_refresh

    def _install_generation_worlds(gen_idx):
        """Install ``trainer.env_builder`` from world index 0 of the
        current WorldList. Rebuilds the worker pool (if any) so all
        workers see the new builder.

        STEP 2: impact/spawn seeds now come from ``_current_world_list[0]``
        (sampled by ``_refresh_world_list_if_needed`` from the dedicated
        ``_world_rng``), instead of numpy's global RNG. The legacy
        single-rollout path still consumes only world[0]; the M>1
        averaging loop in train_step will be wired in Step 3.
        """
        assert _current_world_list, (
            "_install_generation_worlds called before "
            "_refresh_world_list_if_needed populated the WorldList.")
        impact_seed, spawn_seed = _current_world_list[0]
        maps = _sample_impact_maps(_impact_vars_global, _impact_ranges_global,
                                   (GRID_HEIGHT, GRID_WIDTH), seed=impact_seed,
                                   impact_spawn_specs=_impact_spawn_specs_global,
                                   observable_impact_vars=_observable_impact_vars_global,
                                   baseline_maps=(
                                       project_baseline_maps(
                                           load_config(PROJECT_PATH), PROJECT_PATH,
                                           (GRID_HEIGHT, GRID_WIDTH))
                                       if PROJECT_PATH else {}))
        new_builder = _make_env_builder(
            maps,
            grid_size=(GRID_HEIGHT, GRID_WIDTH),
            project_path=PROJECT_PATH,
            spawn_seed=spawn_seed,
            impact_vars=_impact_vars_global,
            impact_ranges=_impact_ranges_global,
            impact_seed=impact_seed,
            impact_spawn_specs=_impact_spawn_specs_global,
            observable_impact_vars=_observable_impact_vars_global,
            currents=currents,
            spawn_configs=_training_spawn["configs"],
        )
        trainer.env_builder = new_builder
        # PRESTANDA: tidigare rev vi hela ``ctx.Pool`` här och byggde om
        # den med _worker_init varje gång WorldList:en uppdaterades. Med
        # ``--worlds_refresh iteration`` (default) skedde det en gång per
        # ARS-iteration -> N workers × (spawn + ``import torch`` + policy
        # rebuild) ≈ 1-3 s ren overhead per iter (≈ 240 s/gen vid
        # iter_per_gen=20, workers=8). Workers behöver dock bara veta om
        # den nya ``env_builder``-referensen — policy-instanser, BLAS-
        # threading och seed:ar är oförändrade. Vi broadcast:ar därför
        # bara den nya buildern via en lightweight task (en per worker)
        # och låter poolen leva vidare över hela träningen.
        if trainer._pool is not None:
            from lib.runners.parallel_worker import _set_env_builder_task
            n = trainer.n_workers
            # En task per worker; eftersom poolen distribuerar map() i
            # ordning (chunksize=1) ser varje worker minst en av dessa.
            # Vi använder N×oversample för att vara säkra på täckning
            # även när någon worker fortfarande är upptagen med en
            # tidigare uppgift (osannolikt här eftersom vi just
            # synkroniserat på föregående train_step).
            try:
                trainer._pool.map(_set_env_builder_task,
                                  [new_builder] * (n * 4),
                                  chunksize=1)
            except Exception as _e:
                print(f"    [pool] WARN: env_builder broadcast failed: {_e!r}; "
                      f"falling back to pool rebuild.")
                try:
                    trainer._pool.terminate(); trainer._pool.join()
                except Exception:
                    pass
                import multiprocessing as _mp
                import signal as _signal
                from lib.runners.parallel_worker import _worker_init
                ctx = _mp.get_context('spawn')
                _prev_sigint = _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
                try:
                    trainer._pool = ctx.Pool(
                        processes=trainer.n_workers,
                        initializer=_worker_init,
                        initargs=(new_builder, trainer.policy_params,
                                  trainer.uniform_bias_init,
                                  trainer.hidden_layers, trainer.hidden_dim,
                                  trainer.activation),
                    )
                finally:
                    _signal.signal(_signal.SIGINT, _prev_sigint)
        if maps:
            summary = ", ".join(
                f"{k}=U[{_impact_ranges_global.get(k,(0,0))[0]:g},"
                f"{_impact_ranges_global.get(k,(0,0))[1]:g}]"
                for k in maps)
            print(f"    Impact maps (shared this gen, seed={impact_seed}): {summary}")

    # Track time spent installing the current world builder. This used to
    # rebuild the worker pool every iteration; it should now stay cheap
    # because workers only receive a new builder reference.
    import time as _time_install
    _install_stats = {'count': 0, 'total': 0.0, 'last_print_count': 0}
    _install_orig = _install_generation_worlds

    def _install_generation_worlds(gen_idx):
        t0 = _time_install.monotonic()
        _install_orig(gen_idx)
        dt = _time_install.monotonic() - t0
        _install_stats['count'] += 1
        _install_stats['total'] += dt

    # Backwards-compatible alias: older code/log searches expect this name.
    _install_generation_maps = _install_generation_worlds

    import itertools
    import time as _time

    # --resume: continue gen-numbering seamlessly where the previous
    # invocation left off. We inspect the run's ``biomass.jsonl`` (the
    # per-probe log, written with ``'gen': gen+1``) and pick up at the
    # next gen-index. ``--generations N`` always means "N more gens
    # from here", so the total range covered by the log after resume
    # spans ``[last_logged_gen + 1, last_logged_gen + N]`` (1-indexed).
    # On a fresh run (no log, or unreadable), start_gen stays 0 and the
    # legacy behaviour is preserved exactly.
    start_gen = 0
    _last_logged_n_ticks = None
    if args.resume and os.path.isfile(probe_jsonl_path):
        try:
            import json as _json_resume
            _max_gen_logged = 0
            with open(probe_jsonl_path, 'r') as _f:
                for _line in _f:
                    _line = _line.strip()
                    if not _line:
                        continue
                    try:
                        _rec = _json_resume.loads(_line)
                    except Exception:
                        continue
                    _g = _rec.get('gen')
                    if isinstance(_g, (int, float)) and int(_g) > _max_gen_logged:
                        _max_gen_logged = int(_g)
                    _nt_rec = _rec.get('n_ticks')
                    if isinstance(_nt_rec, (int, float)):
                        _last_logged_n_ticks = int(_nt_rec)
            if _max_gen_logged > 0:
                # ``gen`` is 0-indexed internally; JSONL stores ``gen+1``.
                # Resume on the next gen after the last logged one.
                start_gen = _max_gen_logged
                print(f"    [resume] biomass.jsonl reached gen "
                      f"{_max_gen_logged}; continuing at gen "
                      f"{start_gen + 1}.")
            # A changed rollout length affects saved rollout averages
            # and the integral reward used during optimization.
            if (_last_logged_n_ticks is not None
                    and _last_logged_n_ticks != int(args.n_eval_ticks)):
                print(f"    [resume] WARN: --n_eval_ticks="
                      f"{int(args.n_eval_ticks)} skiljer sig fran senaste "
                      f"loggade n_ticks={_last_logged_n_ticks}. Detta "
                      f"andrar sparade avg-over-rollout varden "
                      f"och integral-reward-signalen; forvanta dig en "
                      f"brytpunkt i graferna och ett effektivt byte av "
                      f"optimeringens objective.")
        except Exception as _e:
            print(f"    [resume] WARN: could not read {probe_jsonl_path} "
                  f"for gen offset: {_e!r}")

    # --resume: ladda in tidigare graf-historik i viz-fönstret så att
    # plot-flikarna (reward/biomass/energy/move/rest/eat/predation/
    # starvation) inte startar tomma. Vi läser samma
    # ``biomass.jsonl`` som redan används för gen-numreringen och
    # pushar en punkt per (gen, iter) via ``viz.update_series`` /
    # ``viz.update_reward`` med samma x-koordinat (``viz_step =
    # gen * iter_per_gen + iter``, 0-indexerat) som tränings-loopen
    # använder — så nya punkter fortsätter sömlöst där de gamla slutar.
    # Notera: vi använder den *nuvarande* ``iter_per_gen`` från args
    # för x-mappningen. Om värdet har ändrats mellan körningar blir
    # x-avståndet mellan gamla punkter en approximation, men det är
    # bättre än ingen historik alls.
    if (args.resume and viz is not None
            and os.path.isfile(probe_jsonl_path)):
        _hydrate_viz_history(viz, probe_jsonl_path, args.iter_per_gen)

    if generations_is_inf:
        gen_iter = itertools.count(start_gen)
    else:
        gen_iter = range(start_gen, start_gen + generations_value)
    gen_label_total = ("inf" if generations_is_inf
                       else str(start_gen + generations_value))
    _training_start_ts = _time.monotonic()

    def _fmt_elapsed(seconds: float) -> str:
        total = int(seconds)
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    completed_steps = start_gen * args.iter_per_gen * (1 if args.coevolution else len(target_species))
    # The viewer's "Evaluation probe interval" slider paces the biomass
    # probe as well; the first update of the session always probes.
    probed = False
    visual_progress = make_visual_progress("cpu", args, viz)

    def report_step():
        if visual_progress is not None:
            visual_progress(trainer, completed_steps, run_dir, args)
        if on_step is not None:
            on_step(trainer, completed_steps, run_dir, args)

    try:
        report_step()
        for gen in gen_iter:
            # Linear softmax-temperature annealing from temp_start -> temp_end
            # over the first temp_anneal_gens generations.
            anneal_n = max(1, int(args.temp_anneal_gens))
            frac = min(1.0, gen / max(1, anneal_n - 1)) if anneal_n > 1 else 1.0
            T = float(args.temp_start + (args.temp_end - args.temp_start) * frac)
            trainer.softmax_temperature = T
            # The viewer and the generation header show T only when a
            # temperature schedule is set; at the default (1.0 throughout)
            # it is noise.
            viz_T = ({"T": T} if (args.temp_start != 1.0 or args.temp_end != 1.0)
                     else {})
            _elapsed = _fmt_elapsed(_time.monotonic() - _training_start_ts)
            _T_label = f" (T={T:.3f})" if viz_T else ""
            print(f"\n========== Generation {gen+1}/{gen_label_total}{_T_label} ({_elapsed}) ==========")
            # Step 2: WorldList must be populated before world[0] can be
            # installed. ``_refresh_world_list_if_needed(gen)`` returns
            # True on the first iter of each generation (both policies),
            # so we always install at least once per generation here. The
            # per-iter loops below may refresh again (iteration policy)
            # and re-install via ``_maybe_reinstall_worlds``.
            _refresh_world_list_if_needed(gen)
            _install_generation_worlds(gen)
            if args.coevolution:
                # Co-evolution: all species are trained simultaneously per iteration
                # in a SHARED rollout. No inner round-robin loop.
                print(f"\n>>> Co-evolving: {', '.join(s.upper() for s in target_species)} "
                      f"(gen {gen+1}/{gen_label_total})")
                for species in target_species:
                    print(f"    {species}: in={policy_params[species][0]} "
                          f"out={policy_params[species][1]}")
                for i in range(args.iter_per_gen):
                    if i > 0 and _refresh_world_list_if_needed(gen):
                        _install_generation_worlds(gen)
                    _follow_viewer_spawn(gen)
                    # Läs n_eval_ticks-slidern (om sliz finns). Värdet
                    # tillämpas mellan iterationer för att hålla
                    # rollout-budgeten konsistent inom samma iteration.
                    _neval = int(args.n_eval_ticks)
                    if viz is not None:
                        try:
                            _ovr = viz.get_neval_ticks_override()
                            if _ovr is not None:
                                _neval = int(_ovr)
                        except Exception:
                            pass
                    means = trainer.train_step_coevolution(
                        target_species, n_eval_ticks=_neval)
                    completed_steps += 1
                    report_step()
                    summary = " | ".join(
                        f"{fid}={means[fid]:+.4f}" for fid in target_species)
                    print(f"    Iter {i+1:2d}/{args.iter_per_gen} | {summary}")
                    if viz is not None:
                        _step = gen * args.iter_per_gen + i
                        for fid in target_species:
                            viz.update_reward(fid, float(means[fid]), step=_step)
                    # Probe: deterministic inference-world rollout with the
                    # updated theta. log10(bh/b0) per FG; JSONL row + compact
                    # stdout line. Fixed seed -> only policy varies across iters.
                    if viz is not None:
                        viz.update_status(gen=gen + 1, iter=i + 1, **viz_T)
                    if probe_due(viz, completed_steps, first=not probed):
                        probed = True
                        try:
                            _probe_biomass(trainer, probe_builder,
                                           n_ticks=args.n_eval_ticks,
                                           gen=gen, it=i,
                                           jsonl_path=probe_jsonl_path,
                                           viz=viz,
                                           viz_extra={"gen": gen + 1,
                                                      "iter": i + 1,
                                                      "T": T},
                                           viz_step=gen * args.iter_per_gen + i,
                                           rnd_builder=(probe_builder
                                                        if str(getattr(args, 'rnd_baseline', 'none') or 'none').lower() != 'none'
                                                        else None),
                                           rnd_mode=str(getattr(args, 'rnd_baseline', 'none') or 'none').lower(),
                                           reward_by_fid={fid: float(means[fid]) for fid in target_species})
                        except Exception as _e:
                            print(f"    [probe] WARN: probe rollout failed: {_e}")
                    if viz is not None and not viz.pump_events():
                        print("    [viz] window closed; visualiser disabled.")
                        try:
                            viz.close()
                        except Exception:
                            pass
                        viz = None
                # Save checkpoints for all co-trained species.
                for species in target_species:
                    save_path = os.path.join(run_dir, f"policy_{species}.pth")
                    _save_checkpoint(trainer, species, save_path)
                    print(f"    Checkpoint saved to: {save_path}")
                _regenerate_biomass_html(run_dir)
            else:
                for species in target_species:
                    print(f"\n>>> Training: {species.upper()} (gen {gen+1}/{gen_label_total})")
                    print(f"    Input dim:  {policy_params[species][0]}")
                    print(f"    Output dim: {policy_params[species][1]}")

                    for i in range(args.iter_per_gen):
                        if i > 0 and _refresh_world_list_if_needed(gen):
                            _install_generation_worlds(gen)
                        _follow_viewer_spawn(gen)
                        # Läs n_eval_ticks-slidern (säkert mellan iter).
                        _neval = int(args.n_eval_ticks)
                        if viz is not None:
                            try:
                                _ovr = viz.get_neval_ticks_override()
                                if _ovr is not None:
                                    _neval = int(_ovr)
                            except Exception:
                                pass
                        # n_eval_ticks: how many time steps (ticks) each test run lasts
                        avg_reward = trainer.train_step(species, n_eval_ticks=_neval)
                        completed_steps += 1
                        report_step()
                        print(f"    Iter {i+1:2d}/{args.iter_per_gen} | Avg Reward: {avg_reward:10.6f}")
                        if viz is not None:
                            viz.update_reward(species, float(avg_reward),
                                              step=gen * args.iter_per_gen + i)
                        # Probe: deterministic inference-world rollout with the
                        # updated theta. log10(bh/b0) per FG; JSONL row + compact
                        # stdout line. Fixed seed -> only policy varies across iters.
                        if viz is not None:
                            viz.update_status(gen=gen + 1, iter=i + 1, **viz_T)
                        if probe_due(viz, completed_steps, first=not probed):
                            probed = True
                            try:
                                _probe_biomass(trainer, probe_builder,
                                               n_ticks=args.n_eval_ticks,
                                               gen=gen, it=i,
                                               jsonl_path=probe_jsonl_path,
                                               viz=viz,
                                               viz_extra={"gen": gen + 1,
                                                          "iter": i + 1,
                                                          "T": T},
                                               viz_step=gen * args.iter_per_gen + i,
                                               rnd_builder=(probe_builder
                                                            if str(getattr(args, 'rnd_baseline', 'none') or 'none').lower() != 'none'
                                                            else None),
                                               rnd_mode=str(getattr(args, 'rnd_baseline', 'none') or 'none').lower(),
                                               reward_by_fid={species: float(avg_reward)})
                            except Exception as _e:
                                print(f"    [probe] WARN: probe rollout failed: {_e}")
                        if viz is not None and not viz.pump_events():
                            print("    [viz] window closed; visualiser disabled.")
                            try:
                                viz.close()
                            except Exception:
                                pass
                            viz = None

                    # Save checkpoint after each generation so progress is preserved.
                    save_path = os.path.join(run_dir, f"policy_{species}.pth")
                    _save_checkpoint(trainer, species, save_path)
                    print(f"    Checkpoint saved to: {save_path}")
                    _regenerate_biomass_html(run_dir)
    except KeyboardInterrupt:
        print(f"\n\n[Interrupted by user] Stopping training after current step.")
        if visual_progress is not None and hasattr(visual_progress, "wait"):
            # Stop a running three-year probe; its worker ignores SIGINT.
            visual_progress.wait(cancel=True)
        # Terminate workers immediately so they don't keep computing while we
        # save checkpoints; otherwise pool.map can still hold references.
        # Wrappa varje steg i sin egen ``try`` så att en andra Ctrl+C (eller
        # ett krasch i ett tidigt steg, t.ex. trainer.close() som hänger på
        # en pool-worker) inte hindrar de senare stegen — särskilt
        # ``_regenerate_biomass_html`` som annars hoppas över helt om
        # ``trainer.close()`` eller checkpoint-skrivningen avbryts.
        try:
            try:
                trainer.close()
            except BaseException as _e:
                print(f"    [interrupt] trainer.close() failed: {_e!r}")
            for species in target_species:
                save_path = os.path.join(run_dir, f"policy_{species}.pth")
                try:
                    _save_checkpoint(trainer, species, save_path)
                    print(f"    Final checkpoint saved to: {save_path}")
                except BaseException as e:
                    print(f"    Could not save checkpoint for {species}: {e}")
            # Also refresh the interactive HTML one last time so the user
            # has up-to-date plots even after Ctrl+C. Körs alltid, även om
            # ovanstående steg failade, så länge ``biomass.jsonl`` finns.
            try:
                _regenerate_biomass_html(run_dir)
                print(f"    Interactive HTML regenerated: "
                      f"{os.path.join(run_dir, 'plots.html')}")
            except BaseException as _e:
                print(f"    [interrupt] HTML regen failed: {_e!r}")
        except KeyboardInterrupt:
            # En andra Ctrl+C under cleanup — försök ändå regenerera HTML
            # som sista åtgärd innan vi släpper igenom.
            print(f"\n[Interrupted again] attempting HTML regen before exit…")
            try:
                _regenerate_biomass_html(run_dir)
            except BaseException:
                pass
        print(f"\n==========================================")
        print(f"Training interrupted; partial progress saved.")
        print(f"==========================================")
        return

    print(f"\n==========================================")
    print(f"Training completed for all selected groups.")
    print(f"==========================================")
    trainer.close()
    if visual_progress is not None and hasattr(visual_progress, "wait"):
        # A three-year probe still running in its own process (223.12).
        visual_progress.wait()
    if viz is not None:
        # Keep the final frame on screen until the user closes the
        # window (Q/ESC or window close). Ctrl+C aborts the wait.
        try:
            viz.wait_for_close(banner="training finished — close window to exit (Q/ESC)")
        except KeyboardInterrupt:
            print("\n[Interrupted by user] closing window.")
        try:
            viz.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
