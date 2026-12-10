"""Inference runner for trained Mareld policies.

Usage:
    uv run inference.py [flags]

This is a draft / scaffold meant to be extended. It implements the inference
pipeline sketched out previously and takes the known pitfalls into account:

  1. Loads policy checkpoints saved by ``train.py`` (`results/policy_<fg>.pth`),
     which carry both ``state_dict`` and (optionally) ``obs_stats`` per FG.
  2. Installs the frozen running mean/var on ``env.obs_mean`` / ``env.obs_var``
     so observations at inference time are normalised identically to training.
  3. Handles dm_ids ordering mismatch between checkpoint and current env via
     an explicit per-DM lookup (rather than positional indexing).
  4. Falls back to ``mean=0, var=1`` for DMs whose checkpoint has ``count==0``
     or is missing — and warns loudly so the user can tell something is off.
  5. Tolerates both the new checkpoint format ({'state_dict': ..., 'obs_stats': ...})
     and the legacy bare ``state_dict`` format.
  6. Does NOT update obs_stats during inference (stats are frozen).
  7. ``sigma_f`` reward normalisation is irrelevant at inference and is not
     touched — no ARS updates are performed.

Future flags can be added under the argparse block; this draft already
provides hooks for project file, grid size, number of ticks, checkpoint
directory, output path, and seed.
"""
import argparse
import os
import re
import sys
from fractions import Fraction

import numpy as np
import torch
from lib.gpu.device import gpu_available, resolve_device
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
from lib.environments.ecosystem_env.loss_accounting import LOSS_CAUSES

from lib.world.tick_time import (
    DAYS_PER_YEAR, HOURS_PER_DAY, LIBRARY_TICK_HOURS,
    add_tick_length_argument,
)
from lib.world.impact_maps import load_impact_map_npz
from lib.config.config_loader import (load_config, load_project_config,
                                      setup_full_mareld_mvp,
                                       compute_inference_b0_defaults,
                                       _build_spawn_spec,
                                       _spawn_biomass_distribution)
from lib.environments.ecosystem import EcosystemEnvironment
from lib.environments.ecosystem_env.population_change import (
    add_mass_balance_argument, add_mortality_multiplier_argument)
from lib.runners.policy import PolicyNetwork
from lib.runners.rnd_baseline import add_rnd_baseline_argument, rnd_baseline_plot_ids
from lib.viz import add_heatmap_norm_argument


class RandomPolicy:
    """Drop-in replacement for :class:`PolicyNetwork` that returns uniform
    pre-softmax logits (zeros) for every cell. After the env applies its
    action mask + softmax this yields a uniform distribution over the
    currently-legal actions — i.e. random actions sampled fresh every tick.

    Only the methods used by :meth:`EcosystemEnvironment.step` are
    implemented (no ``parameters()``, no ``state_dict()``); the batched
    forward path is intentionally bypassed by setting
    ``env._batched_ready = False`` on the rnd env, forcing the per-DM
    Python loop that calls ``get_action_logits_torch``.
    """

    def __init__(self, in_dim, out_dim):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

    def get_action_logits_torch(self, flat_state):
        n = flat_state.shape[0]
        return torch.zeros((n, self.out_dim), dtype=torch.float32)

    def eval(self):
        return self


DIAGNOSTICS_UNITS = ("tick", "day", "month", "year")
DEFAULT_DIAGNOSTICS_UNIT = "tick"
# Multiplier used when --diagnostics-interval names a unit but no number.
DEFAULT_DIAGNOSTICS_MULTIPLIER = {"tick": 1000, "day": 1, "month": 1,
                                  "year": 1}


def _unit_hours(unit, tick_hours):
    """Hours in one ``unit`` (tick|day|month|year), as a Fraction.

    A month is a twelfth of a 365-day year.
    """
    year_hours = DAYS_PER_YEAR * HOURS_PER_DAY
    return {"tick": Fraction(tick_hours),
            "day": Fraction(HOURS_PER_DAY),
            "month": Fraction(year_hours, 12),
            "year": Fraction(year_hours)}[unit]


def rollout_ticks(args):
    """Rollout length in ticks from --ticks / --days / --months / --years.

    The real-time flags are rounded to the nearest whole tick at
    ``--tick-length``. Raises ``ValueError`` if the length is not
    positive or rounds to zero ticks.
    """
    tick_hours = int(args.tick_length)
    for unit in ("day", "month", "year"):
        value = getattr(args, unit + "s")
        if value is None:
            continue
        if not 0 < value < float("inf"):
            raise ValueError(f"--{unit}s must be a positive number, "
                             f"got {value:g}")
        ticks = round(Fraction(value) * _unit_hours(unit, tick_hours)
                      / tick_hours)
        if ticks < 1:
            raise ValueError(f"--{unit}s {value:g} is shorter than one tick "
                             f"({tick_hours} h)")
        return int(ticks)
    if args.ticks < 1:
        raise ValueError(f"--ticks must be >= 1, got {args.ticks}")
    return int(args.ticks)


def diagnostics_interval_ticks(values, tick_hours):
    """``--diagnostics-interval [UNIT [MULTIPLIER]]`` as a tick count.

    No values means :data:`DEFAULT_DIAGNOSTICS_UNIT`; a unit without a
    multiplier takes :data:`DEFAULT_DIAGNOSTICS_MULTIPLIER`.

    Returned as an exact :class:`~fractions.Fraction`: a month is a
    twelfth of a 365-day year, which is not a whole number of ticks, so
    the progress print fires on the tick where each multiple of the
    interval is crossed. Raises ``ValueError`` on bad input.
    """
    values = list(values or [DEFAULT_DIAGNOSTICS_UNIT])
    if len(values) > 2:
        raise ValueError("--diagnostics-interval takes [UNIT [MULTIPLIER]]")
    unit = values[0].lower()
    if unit not in DIAGNOSTICS_UNITS:
        raise ValueError(f"--diagnostics-interval unit must be one of "
                         f"{'|'.join(DIAGNOSTICS_UNITS)}, got {values[0]!r}")
    try:
        multiplier = Fraction(values[1] if len(values) == 2
                              else DEFAULT_DIAGNOSTICS_MULTIPLIER[unit])
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"--diagnostics-interval multiplier must be a "
                         f"number, got {values[1]!r}")
    if multiplier <= 0:
        raise ValueError("--diagnostics-interval multiplier must be > 0")
    interval = _unit_hours(unit, tick_hours) * multiplier / tick_hours
    if interval < 1:
        raise ValueError(f"--diagnostics-interval {' '.join(values)} is "
                         f"shorter than one tick ({tick_hours} h)")
    return interval


def progress_due(t, n_ticks, diagnostics_interval):
    """Whether the progress line is printed after 0-based tick ``t``.

    ``diagnostics_interval`` from :func:`diagnostics_interval_ticks`, or
    None for ten prints per rollout. The last tick always prints. Shared
    by the CPU loop and ``--engine gpu`` (section 234).
    """
    if diagnostics_interval is None:
        due = t % max(1, n_ticks // 10) == 0
    else:
        due = (t + 1) // diagnostics_interval > t // diagnostics_interval
    return due or t == n_ticks - 1


def parse_grid_arg(value):
    m = re.fullmatch(r"\s*(\d+)\s*\*\s*(\d+)\s*", value)
    if not m:
        raise argparse.ArgumentTypeError(
            f"Invalid --grid format: '{value}'. Expected n*m (e.g. 60*60)."
        )
    n, k = int(m.group(1)), int(m.group(2))
    if n < 3 or k < 3:
        raise argparse.ArgumentTypeError(
            f"Invalid --grid '{value}': both dimensions must be >= 3."
        )
    return n, k


def _load_inference_map_paths(project_path):
    """Return ``{impact_id: absolute_path}`` from the project's ``inference.impact_maps``.

    Returns an empty dict when the project has no such section. Relative paths
    are resolved against the project YAML file's directory. An impact listed
    in ``inference.impact_maps_muted`` has no map: its path stays in the
    project, unread.
    """
    if not project_path:
        return {}
    try:
        import yaml as _yaml
        with open(project_path, 'r') as f:
            data = _yaml.safe_load(f) or {}
    except Exception:
        return {}
    inference_section = data.get('inference') or {}
    section = inference_section.get('impact_maps') or {}
    if not isinstance(section, dict):
        return {}
    muted = inference_section.get('impact_maps_muted') or []
    muted = set(muted) if isinstance(muted, (list, tuple)) else set()
    base = os.path.dirname(os.path.abspath(project_path))
    resolved = {}
    for iid, p in section.items():
        if not isinstance(p, str) or not p or iid in muted:
            continue
        resolved[iid] = p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
    return resolved


# Moved to lib/world/impact_maps.py (section 161): the trainers load the
# Impact Editor's baseline maps with the same reader.
_load_impact_map_npz = load_impact_map_npz


def load_inference_impact_maps(project_path, impact_vars, H, W, seed=None,
                               verbose=True):
    """Impact fields of an inference world, ``{impact_id: (H, W) field}``.

    Each impact reads its ``inference.impact_maps`` file; an impact
    without a file - or with a file that fails validation - is an
    all-zero field. The Impact Editor's ``baseline_map`` is a TRAINING
    map and is not read here: add the same file under the Inference tab
    to keep today's fishing in an inference world (section 161). ``seed``
    is accepted for the callers' convenience and unused.
    """
    map_paths = _load_inference_map_paths(project_path)
    maps = {}
    for iv in impact_vars:
        field = None
        if iv in map_paths:
            field = _load_impact_map_npz(map_paths[iv], iv, H, W, verbose=verbose)
        maps[iv] = field if field is not None else np.zeros((H, W), dtype=np.float32)
    return maps


def inference_impact_units(project_path):
    """``{impact_id: unit}`` from the ``unit`` entry of each
    ``inference.impact_maps`` file (e.g. MW-h/km2/year); "" without one."""
    units = {}
    for iid, path in _load_inference_map_paths(project_path).items():
        try:
            with np.load(path) as data:
                units[iid] = str(data['unit']) if 'unit' in data.files else ""
        except Exception:
            units[iid] = ""
    return units


def _temperature_layers(env):
    """Section 376: the water temperature slider's panel data, {layer:
    {"monthly_c": 12 means, "groups": [fid, ...]}} for every layer some
    group of ``env`` reads ({} without temperature)."""
    layers = {}
    for fid in env.global_fg_order:
        cfg = env.fgs[fid].params.get("temperature")
        if not cfg:
            continue
        entry = layers.setdefault(cfg["layer"], {
            "monthly_c": [float(v) for v in cfg["monthly_c"]], "groups": []})
        entry["groups"].append(fid)
    return layers


def apply_impact_scales(env, base_maps, scales):
    """Set each impact map of ``env`` to ``scale x`` its loaded field
    (``base_maps``, never the env's own map, so a scale is never applied
    twice). The visualiser's intensity sliders (section 224). The
    library tables are linear up to their endpoint and clipped beyond it."""
    for iid, scale in (scales or {}).items():
        base = base_maps.get(iid)
        if base is None or env.grid.get_map(iid) is None:
            continue
        env.grid.add_map(iid, np.asarray(base, dtype=np.float64) * float(scale))


def apply_live_impact_change(viz, envs, base_impact_maps, verbose=True):
    """Give the running worlds ``envs`` the impact intensities when a
    slider whose "Restart on change" box is unticked was released (section 225):
    each map k x its loaded field, from the next tick on. Returns True
    when there was such a change."""
    if not viz.consume_impact_live_change():
        return False
    scales = viz.get_impact_scales()
    for e in envs:
        apply_impact_scales(e, base_impact_maps or {}, scales)
    if verbose:
        print("    [live] impact intensity: "
              + ", ".join(f"{k}={v:.2f}x" for k, v in scales.items()))
    return True


def apply_outside_scales(env, scales):
    """Section 366: the viewer's outside density sliders. Each open group's
    target becomes k x the library's (``open_pool.set_outside_scale``); the
    biomass is never touched - the start is the b0 slider's alone (366.6),
    and the exchange draws the box towards the new target. Returns the
    scales applied (k != 1 only)."""
    from lib.environments.ecosystem_env import open_pool
    open_pool.set_outside_scale(env, scales)
    return {f: k for f, k in env.outside_scale.items() if abs(k - 1.0) > 1e-9}


def apply_live_outside_change(viz, envs, verbose=True):
    """Give the running worlds ``envs`` the outside density targets when a
    slider whose "Restart on change" box is unticked was released (section
    366), from the next tick on; the biomass is left as it is. Returns True
    when there was such a change."""
    if not viz.consume_outside_live_change():
        return False
    scales = viz.get_outside_scales()
    for e in envs:
        apply_outside_scales(e, scales)
    if verbose:
        print("    [live] outside density: "
              + ", ".join(f"{k}={v:.2f}x" for k, v in scales.items()))
    return True


def _load_spawn_templates(project_path):
    """Read the global ``spawn_templates`` block from the project YAML.

    Returns ``{<mode>: {<name>: {<params>}}}`` or ``{}`` when the project
    has no templates (or no project file at all). Used to populate the
    per-FG dropdowns under each heatmap in the live visualiser.
    """
    if not project_path:
        return {}
    try:
        data = load_config(project_path) or {}
    except Exception:
        return {}
    tpls = data.get('spawn_templates')
    if not isinstance(tpls, dict):
        return {}
    out = {}
    for mode, by_name in tpls.items():
        if not isinstance(by_name, dict):
            continue
        cleaned = {}
        for name, params in by_name.items():
            if isinstance(params, dict):
                cleaned[str(name)] = dict(params)
        if cleaned:
            out[str(mode)] = cleaned
    return out


def _load_spawn_defaults(project_path):
    """Read each FG's default spawn mode from the project YAML.

    Returns ``{fid: <mode_str>}`` mapping FG-id to the ``mode`` stored in
    its ``spawn:`` block. Used by the live visualiser to pre-fill the
    per-heatmap Mode dropdown so the user sees the strategy that is
    actually configured for each FG instead of a generic "(default)"
    placeholder.
    """
    if not project_path:
        return {}
    try:
        data = load_config(project_path) or {}
    except Exception:
        return {}

    # Load the FG library (fg_library.yaml) for fallback. load_project_config
    # merges project per-FG spawn overrides with the library spawn block;
    # mirror that resolution so the Mode dropdown shows the strategy that
    # is actually used.
    lib_specs = {}
    try:
        import os as _os
        from lib.config.config_loader import resolve_library_path
        candidates = [resolve_library_path(data, project_path)]
        proj_dir = _os.path.dirname(_os.path.abspath(project_path))
        candidates.append(_os.path.join(proj_dir, 'fgconfig', 'fg_library.yaml'))
        candidates.append(_os.path.join(proj_dir, 'fg_library.yaml'))
        candidates.append('fgconfig/fg_library.yaml')
        for lib_path in candidates:
            if _os.path.isfile(lib_path):
                lib_data = load_config(lib_path) or {}
                lib_specs = lib_data.get('species_definitions', {}) or {}
                break
    except Exception:
        lib_specs = {}

    out = {}
    def _extract(entries, id_key, use_library):
        if not isinstance(entries, list):
            return
        for e in entries:
            if not isinstance(e, dict):
                continue
            fid = e.get(id_key)
            if not fid:
                continue
            sp = e.get('spawn')
            mode = None
            if isinstance(sp, dict):
                mode = sp.get('mode')
            # Fallback 1: look up the library spawn block.
            if not mode and use_library:
                lib_sp = (lib_specs.get(str(fid), {}) or {}).get('spawn')
                if isinstance(lib_sp, dict):
                    mode = lib_sp.get('mode')
            # Fallback 2: ``_build_spawn_spec`` i config_loader använder
            # ``'uniform'`` när inget block finns alls. Spegla det.
            if not mode:
                mode = 'uniform'
            out[str(fid)] = str(mode)
    _extract(data.get('decision_makers'), 'group_id', True)
    _extract(data.get('non_decision_makers'), 'group_id', True)
    return out


def spawn_override_configs(spawn_overrides, spawn_templates):
    """The viewer's spawn dropdowns as spawn blocks: ``{fid: {"mode": m,
    **template parameters}}`` for every entry naming a known template.

    ``spawn_overrides`` is ``{fid: {"mode": <m>, "template": <name>}}``;
    an entry without a template, or with an unknown one, is the project's
    own spawn and is left out. The same blocks serve the probe worlds
    (:func:`apply_spawn_overrides`) and the training worlds (the GPU
    ``WorldSpawner`` and :func:`project_with_spawn` on the CPU trainer).
    """
    out = {}
    for fid, ov in (spawn_overrides or {}).items():
        if not isinstance(ov, dict):
            continue
        name, mode = ov.get("template"), ov.get("mode")
        if not name or not mode:
            continue
        params = (spawn_templates.get(mode, {}) or {}).get(name)
        if not isinstance(params, dict):
            continue
        cfg = {"mode": mode}
        cfg.update(params)
        out[str(fid)] = cfg
    return out


def project_with_spawn(project, spawn_configs):
    """A copy of the project manifest with each group's ``spawn`` block
    replaced by ``spawn_configs[fid]`` (training worlds, train.py)."""
    import copy as _copy
    project = _copy.deepcopy(project or {})
    if not spawn_configs:
        return project
    seen = set()
    for section in ("decision_makers", "non_decision_makers", "functional_groups"):
        for entry in project.get(section, []) or []:
            if isinstance(entry, dict) and entry.get("group_id") in spawn_configs:
                entry["spawn"] = _copy.deepcopy(spawn_configs[entry["group_id"]])
                seen.add(entry["group_id"])
    missing = sorted(set(spawn_configs) - seen)
    if missing:
        raise ValueError("Spawn override for groups not in the project: " + ", ".join(missing))
    return project


def _carries_tissue_reserve(fg):
    """See :func:`lib.runners.warmup.carries_tissue_reserve`."""
    from lib.runners.warmup import carries_tissue_reserve
    return carries_tissue_reserve(fg)


def _start_reserve(fg, biomass, fill):
    """The reserve for ``biomass`` at ``fill`` (share of ME), or the
    refuge's equilibrium accessible part."""
    share = getattr(fg, "exposed_share", None)
    if share is not None and not getattr(fg, "is_decision_maker", False):
        return biomass * float(share)
    return biomass * (float(fill) * float(fg.max_energy_reserve))


def _mean_fill(fg):
    """The group's tonne-weighted reserve fill, or its start fill (0.7
    without a table) for an empty field."""
    b = float(np.asarray(fg.biomass, dtype=np.float64).sum())
    me = float(getattr(fg, "max_energy_reserve", 0.0) or 0.0)
    if b > 0.0 and me > 0.0 and getattr(fg, "energy_reserve", None) is not None:
        return float(np.asarray(fg.energy_reserve, dtype=np.float64).sum()) / (b * me)
    centre = fg.start_fill_centre() if hasattr(fg, "start_fill_centre") else None
    return 0.7 if centre is None else float(centre)


def apply_spawn_overrides(env, spawn_overrides, spawn_templates, seed=None):
    """Respawn each FG's biomass field according to user-chosen templates.

    ``spawn_overrides`` is ``{fid: {"mode": <m>, "template": <name>}}``
    from the visualiser. For every FG in this dict we rebuild a
    :class:`StrategySpec` from the corresponding template parameters,
    recompute a weight field via the same code path used by
    :func:`load_project_config`, and overwrite ``fg.biomass`` while
    preserving the FG's current total biomass (so per-FG b0 sliders and
    project defaults still govern the magnitude).

    Called after :func:`build_env` (and any :func:`apply_b0_overrides`)
    so the spatial layout is the only thing that changes. FGs without
    an override entry — or with ``template == None`` — keep the spawn
    configuration loaded from the project file.
    """
    if not spawn_overrides:
        return
    for fid, spawn_cfg in spawn_override_configs(spawn_overrides, spawn_templates).items():
        name = spawn_overrides[fid].get("template")
        mode = spawn_cfg["mode"]
        fg = env.fgs.get(fid)
        if fg is None:
            continue
        arr = np.asarray(fg.biomass, dtype=np.float64)
        total_b = float(arr.sum())
        if total_b <= 0.0:
            continue
        spec = _build_spawn_spec(spawn_cfg, default_seed=seed)
        if spec is None:
            continue
        # Reuse the existing env_fields of all currently-spawned FGs as
        # the env_driven context, so refs (if any) can resolve.
        env_fields = {sid: np.asarray(f.biomass, dtype=np.float64)
                      for sid, f in env.fgs.items()}
        rng = np.random.default_rng(seed) if seed is not None else None
        min_per_cell = (float(getattr(fg, 'spawn_floor_units', 5.0))
                        * float(getattr(fg, 'min_split_biomass', 0.0)))
        try:
            new_arr = _spawn_biomass_distribution(
                arr.shape, total_b, min_per_cell,
                allowed_mask=None, rng=rng,
                spawn_spec=spec, project_seed=seed,
                env_context={'env_fields': env_fields})
        except Exception as e:
            print(f"  [spawn override] {fid}: failed to apply "
                  f"template '{name}' ({mode}): {e!r}")
            continue
        # The reserve moves with the tonnes (it is MJ per cell): left on
        # the old layout, every respawned cell started near-empty and the
        # group starved in its first days (fix101's mammals, 2026-11-15).
        # Each new cell gets the group's mean fill; the probe's inference
        # start is uniform per tonne, so the mean is the start fill.
        fill = _mean_fill(fg) if _carries_tissue_reserve(fg) else None
        fg.biomass[...] = np.asarray(new_arr, dtype=np.float32)
        if fill is not None:
            fg.energy_reserve[...] = _start_reserve(fg, np.asarray(fg.biomass, dtype=np.float64), fill)
    _restart_juveniles(env)


def _restart_juveniles(env):
    """A rewritten biomass field leaves the juvenile compartments
    (stages.py) stale: restart them at their start share."""
    if getattr(env, "_has_stages", False):
        from lib.environments.ecosystem_env import stages
        stages.initialise(env)


def apply_b0_overrides(env, b0_overrides):
    """Scale spawned biomass fields to user-provided b0 totals in tons.

    Spatial distribution is preserved. FGs missing from ``b0_overrides`` or
    set to ``None`` are left unchanged. Empty fields receive a uniform
    distribution. Call this before the first environment transition so the
    ``b0`` baseline uses the overridden value.
    """
    if not b0_overrides:
        return
    for fid, target in b0_overrides.items():
        if target is None:
            continue
        fg = env.fgs.get(fid)
        if fg is None:
            continue
        try:
            target_t = float(target)
        except (TypeError, ValueError):
            continue
        if target_t < 0.0:
            target_t = 0.0
        arr = np.asarray(fg.biomass, dtype=np.float64)
        cur = float(arr.sum())
        if target_t == 0.0:
            new_arr = np.zeros_like(arr, dtype=np.float32)
        elif cur > 0.0:
            new_arr = (arr * (target_t / cur)).astype(np.float32, copy=False)
        else:
            # Tom karta: sprid jämnt över hela griden.
            H, W = arr.shape
            new_arr = np.full((H, W), target_t / float(H * W), dtype=np.float32)
        # Write back in place so other references in the env (caches)
        # follow. The reserve is scaled with the tonnes, so each cell keeps
        # its fill (an unscaled reserve starved a raised group and overfilled
        # a lowered one); an empty field starts at the group's start fill.
        fill = _mean_fill(fg) if _carries_tissue_reserve(fg) else None
        fg.biomass[...] = new_arr
        if fill is not None:
            if cur > 0.0 and target_t > 0.0:
                fg.energy_reserve[...] = np.asarray(fg.energy_reserve, dtype=np.float64) * (target_t / cur)
            else:
                fg.energy_reserve[...] = _start_reserve(fg, np.asarray(new_arr, dtype=np.float64), fill)
    _restart_juveniles(env)


def build_env(project_path, grid_size, seed=None, verbose=True,
              apply_natural_mortality=False, allowed_mask=None,
              migration=False, currents=None, mortality_multiplier=1.0,
              mass_balance=False, tick_hours=LIBRARY_TICK_HOURS,
              library_path=None):
    """Construct a fresh EcosystemEnvironment for inference.

    A given ``seed`` also seeds NumPy's global RNG. The tick draws from it
    (the NDM ``seed_rate`` recruitment noise, the per-tick FG shuffle),
    so without this the same ``--seed`` gave rollouts
    that drift apart by a few per cent over thousands of ticks (section
    124.4). ``seed=None`` leaves the global RNG alone.

    ``library_path`` overrides fgconfig/fg_library.yaml; the probes use it
    to try a library variant without touching the real file.
    """
    if seed is not None:
        np.random.seed(int(seed) & 0xFFFFFFFF)
    H, W = grid_size
    accessibility = None
    if allowed_mask is not None:
        accessibility = np.asarray(allowed_mask).reshape(H, W).astype(np.float32)
    if project_path:
        library_kwargs = ({'library_path': library_path}
                          if library_path else {})
        fgs, impact_vars, _impact_ranges, observable_impact_vars = load_project_config(
            project_path, grid_size=grid_size, seed=seed, mode='inference',
            allowed_mask=accessibility, tick_hours=tick_hours,
            apply_natural_mortality=apply_natural_mortality, **library_kwargs)
    else:
        fgs = setup_full_mareld_mvp(grid_size=grid_size, seed=seed,
                                    allowed_mask=accessibility,
                                    tick_hours=tick_hours,
                                    apply_natural_mortality=apply_natural_mortality)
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
                               apply_natural_mortality=apply_natural_mortality,
                               mortality_multiplier=mortality_multiplier,
                               mass_balance=mass_balance,
                               migration=migration, currents=currents, current_world_seed=seed)
    if accessibility is not None:
        env.grid.add_map('accessibility', accessibility)
    # Impact maps are read from .npz files configured in the project's
    # ``inference.impact_maps`` section (set via the fgconfig Inference tab).
    # Missing entries — or files that fail validation — are treated as
    # all-zero fields. Biomass / energy maps are still randomly spawned
    # from the configured initial biomass values.
    maps = load_inference_impact_maps(project_path, impact_vars, H, W,
                                      seed=seed, verbose=verbose)
    for iv in impact_vars:
        env.grid.add_map(iv, maps[iv])
    return env


class PolicyCheckpointMismatchError(Exception):
    """Raised when the checkpoints on disk do not match the project's DM set
    or have an incompatible architecture / input dimension."""


def _infer_arch_from_state_dict(sd):
    """Inspect a PolicyNetwork state_dict and return (in_dim, out_dim,
    hidden_dim, hidden_layers). The PolicyNetwork stores its layers inside
    an ``nn.Sequential`` named ``net`` with alternating Linear+Sigmoid and
    a final Linear; weight keys look like ``net.0.weight``, ``net.2.weight``,
    ..., ``net.<2k>.weight``. Returns None on unrecognised layouts.
    """
    try:
        linear_keys = sorted(
            (int(k.split('.')[1]), k) for k in sd.keys()
            if k.startswith('net.') and k.endswith('.weight')
        )
        if not linear_keys:
            return None
        shapes = [tuple(sd[k].shape) for _, k in linear_keys]
        in_dim = shapes[0][1]
        out_dim = shapes[-1][0]
        hidden_dim = shapes[0][0] if len(shapes) > 1 else None
        hidden_layers = len(shapes) - 1
        return in_dim, out_dim, hidden_dim, hidden_layers
    except Exception:
        return None


def _frame_count(value):
    from lib.gpu.orientation import frame_count
    return frame_count(value)


def load_policies_and_stats(env, checkpoint_dir, verbose=True):
    """Load all DM policy checkpoints from ``checkpoint_dir``.

    Returns (policies_dict, obs_mean, obs_var) where obs_mean/obs_var are
    aligned with env.dm_ids ordering. Falls back to (mean=0, var=1) for
    DMs without usable stats.

    Raises :class:`PolicyCheckpointMismatchError` if the set of
    ``policy_<fg>.pth`` files in ``checkpoint_dir`` does not match the
    project's decision makers, or if any checkpoint has an incompatible
    architecture (e.g. trained on a different grid / FG set / hidden size).
    """
    env.build_static_caches()
    dm_ids = list(env.dm_ids)
    N_all = env.N_all
    N_dm = env.N_dm
    # With the Observability matrix each DM has its own compact ``in_dim``
    # (see Section 4 / Section 41 in mareld_resume.txt). ``env.max_in_dim``
    # is the padded width used for the batched bmm tensor and is what
    # ``obs_stats`` arrays must match. Per-DM checkpoints are saved with
    # their own compact ``per_dm_in_dim[i]``, which we cross-check below.
    D = int(env.max_in_dim)
    per_dm_in_dim = list(env.per_dm_in_dim)
    out_dim = 5 + N_all

    # ---- Cross-check checkpoint files against project's DM set ----------
    # Find every ``policy_<id>.pth`` file currently in the checkpoint dir.
    found_ids = set()
    try:
        for name in os.listdir(checkpoint_dir):
            m = re.fullmatch(r"policy_(.+)\.pth", name)
            if m:
                found_ids.add(m.group(1))
    except OSError as e:
        raise PolicyCheckpointMismatchError(
            f"Could not list checkpoint directory '{checkpoint_dir}': {e}"
        )
    expected_ids = set(dm_ids)
    missing = sorted(expected_ids - found_ids)
    extra = sorted(found_ids - expected_ids)
    # ``extra`` = checkpoint files for FGs that are NOT active DMs in the
    # current project (either removed entirely, marked ``muted: true`` in
    # the YAML, or demoted from DM to NDM). These are silently ignored
    # rather than treated as an error so that a single run-name directory
    # can be reused across project variants (e.g. mareld2.yaml muting
    # most FGs while a sibling project trains them all). Only ``missing``
    # — an active DM without a checkpoint — is still a hard failure.
    if extra and verbose:
        print(f"  [inference] Ignoring {len(extra)} checkpoint(s) for "
              f"FGs not active in this project: {extra}")
    if missing:
        lines = [
            f"Policy checkpoints in '{checkpoint_dir}' do not match the "
            f"project's decision makers."
        ]
        lines.append(f"  Expected ({len(expected_ids)}): "
                     f"{sorted(expected_ids)}")
        lines.append(f"  Found    ({len(found_ids)}): "
                     f"{sorted(found_ids)}")
        lines.append(f"  Missing checkpoint(s): {missing}")
        if extra:
            lines.append(f"  Ignored (not active DMs): {extra}")
        lines.append("  Hint: make sure --run-name / --checkpoints points at "
                     "a run trained with the same project file, or retrain.")
        raise PolicyCheckpointMismatchError("\n".join(lines))

    mean = np.zeros((N_dm, D), dtype=np.float32)
    var = np.ones((N_dm, D), dtype=np.float32)

    policies = {}
    for i, fid in enumerate(dm_ids):
        ckpt_path = os.path.join(checkpoint_dir, f"policy_{fid}.pth")
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        # Support both formats: bare state_dict (legacy) and new dict payload.
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            sd = ckpt['state_dict']
            os_stats = ckpt.get('obs_stats')
            ck_arch = ckpt.get('architecture') or {}
        else:
            sd = ckpt
            os_stats = None
            ck_arch = {}
        # The hidden activation is NOT recoverable from the weights, so it
        # must come from the checkpoint's ``architecture`` payload (saved by
        # both trainers). Falling back to the legacy 'sig' for older
        # checkpoints; running a tanh/relu-trained policy through sigmoid
        # units reuses the weights but computes a completely different
        # function, which makes inference behave unlike the training
        # rollouts.
        ck_activation = str(ck_arch.get('activation') or 'sig').lower()

        # Cross-check architecture against the env that we're about to run
        # inference on. Mismatch usually means the checkpoint was trained
        # with a different project (different FG count -> different in_dim
        # / out_dim) or with a different --policynetwork.
        arch = _infer_arch_from_state_dict(sd)
        if arch is None:
            raise PolicyCheckpointMismatchError(
                f"Checkpoint '{ckpt_path}' has an unrecognised layout "
                f"(state_dict keys: {list(sd.keys())[:6]}...)."
            )
        ck_in, ck_out, ck_hidden, ck_layers = arch
        # Per-DM expected in_dim: the Observability matrix gives each DM
        # its own compact input layout (Section 4 / Section 41). The
        # checkpoint was saved with that compact dim, not with the
        # padded ``max_in_dim``.
        expected_in = int(per_dm_in_dim[i])
        if ck_in != expected_in or ck_out != out_dim:
            obs_list = env.fgs[fid].params.get('observes')
            if obs_list is None:
                obs_desc = ("legacy 'see all other FGs' (no _observes_ "
                            "entries for this DM)")
            else:
                others = [o for o in obs_list if o != fid and o in env.fgs]
                obs_desc = (f"{len(others)} other FG(s): {sorted(others)}")
            raise PolicyCheckpointMismatchError(
                f"Checkpoint '{ckpt_path}' has incompatible input/output "
                f"dimensions: file has (in={ck_in}, out={ck_out}) but the "
                f"current project expects (in={expected_in}, out={out_dim}).\n"
                f"  Current Observability config for '{fid}': observes "
                f"{obs_desc}.\n"
                f"  Hint: this checkpoint was trained against a different "
                f"Observability matrix or FG set. "
                f"Adjust the Observability matrix in fgconfig so '{fid}' "
                f"yields in_dim={ck_in}, or retrain."
                + (f"\n  Juvenile compartments (juvenile_stage) add one input "
                   f"channel per staged group '{fid}' observes or is "
                   f"(currently {len(getattr(env, 'obs_juvenile_idx', [[]] * (i + 1))[i])}); "
                   f"checkpoints from before them do not load.")
                + (f"\n  The daylight calendar adds one input channel "
                   f"(currently {'on' if getattr(env, '_has_daylight', False) else 'off'}"
                   f"); a checkpoint trained with it "
                   f"{'off' if getattr(env, '_has_daylight', False) else 'on'} "
                   f"differs by exactly 1 (section 137)."
                   if abs(ck_in - expected_in) == 1 else "")
            )

        try:
            net = PolicyNetwork(expected_in, out_dim,
                                hidden_dim=ck_hidden if ck_hidden else 30,
                                hidden_layers=max(1, ck_layers),
                                activation=ck_activation)
        except ValueError as e:
            raise PolicyCheckpointMismatchError(
                f"Checkpoint '{ckpt_path}' requests an unsupported "
                f"activation {ck_activation!r}: {e}"
            )
        try:
            net.load_state_dict(sd)
        except Exception as e:
            raise PolicyCheckpointMismatchError(
                f"Could not load weights from '{ckpt_path}' into a "
                f"PolicyNetwork(in={expected_in}, out={out_dim}, "
                f"hidden_dim={ck_hidden}, hidden_layers={ck_layers}): {e}"
            )
        net.eval()
        # Section 312: the frame average is part of the policy; every
        # engine that runs ``net`` reads it from here.
        try:
            net.frame_average = _frame_count(ckpt.get('frame_average') if isinstance(ckpt, dict) else None)
        except ValueError as e:
            raise PolicyCheckpointMismatchError(f"Checkpoint '{ckpt_path}': {e}")
        policies[fid] = net
        if verbose:
            if ck_arch.get('activation'):
                print(f"  [arch]  '{fid}': {max(1, ck_layers)}x"
                      f"{ck_hidden if ck_hidden else 30} {ck_activation}")
            else:
                print(f"  [warn] '{fid}' checkpoint has no 'architecture' "
                      f"entry; assuming activation 'sig'. If it was trained "
                      f"with --policynetwork ... tanh|relu, behaviour will "
                      f"not match the training rollouts.")

        if os_stats is not None and int(os_stats.get('count', 0)) > 0:
            m = np.asarray(os_stats['mean'], dtype=np.float32)
            v = np.asarray(os_stats['var'], dtype=np.float32)
            if m.shape == (D,) and v.shape == (D,):
                mean[i] = m
                var[i] = v
                if verbose:
                    print(f"  [ok]   Loaded '{fid}' (obs_stats count={int(os_stats['count'])}).")
            else:
                if verbose:
                    print(f"  [warn] '{fid}' obs_stats shape {m.shape} != ({D},); "
                          f"using mean=0/var=1.")
        else:
            if verbose:
                print(f"  [warn] '{fid}' has no usable obs_stats; using mean=0/var=1. "
                      f"Observations will be clipped to [-10, 10] without scaling.")

    frames = {getattr(p, 'frame_average', 1) for p in policies.values()}
    if len(frames) > 1:
        raise PolicyCheckpointMismatchError(
            f"The checkpoints in '{checkpoint_dir}' disagree on frame_average "
            f"({sorted(frames)}); every decision maker of a run shares it (section 312).")
    if verbose and frames and max(frames) > 1:
        print(f"  [frame average] the policies run averaged over {max(frames)} frames (section 312).")
    return policies, mean, var


def _push_action_fracs(viz, env, step, suffix="", prev=None, only=None):
    """Push per-DM PER-TICK (instantaneous) action fractions into viz.

    ``only`` (optional set of FG ids) restricts which DMs are pushed; the
    ``solo`` baseline uses it so each leave-one-out world reports only the
    DM that is random in it.

    ``env._action_move_frac`` / ``_rest_frac`` / ``_eat_frac`` är
    kumulativa summor per DM över aktiva ticks. För att få ögonblicks-
    värdet för just denna tick tar vi delta mot föregående ticks värden
    (``prev`` = snapshot-dict från förra anropet), delat med delta i
    ``_action_active_ticks`` (typiskt 1 om DM var aktiv denna tick).

    ``prev`` uppdateras in-place (samma dict returneras/muteras) så att
    anroparen bara skickar in samma objekt varje tick.
    """
    if viz is None:
        return
    mv = getattr(env, '_action_move_frac', None)
    rs = getattr(env, '_action_rest_frac', None)
    et = getattr(env, '_action_eat_frac', None)
    cnt = getattr(env, '_action_active_ticks', None)
    if mv is None or rs is None or et is None or cnt is None:
        return
    if prev is None:
        prev = {}
    try:
        for i, fid in enumerate(env.dm_ids):
            c_now = float(cnt[i])
            c_prev = float(prev.get((i, 'c'), 0.0))
            dc = c_now - c_prev
            # Uppdatera snapshot innan ev. continue så prev alltid
            # speglar env:s aktuella tillstånd.
            prev[(i, 'c')] = c_now
            mv_prev = float(prev.get((i, 'mv'), 0.0))
            rs_prev = float(prev.get((i, 'rs'), 0.0))
            et_prev = float(prev.get((i, 'et'), 0.0))
            prev[(i, 'mv')] = float(mv[i])
            prev[(i, 'rs')] = float(rs[i])
            prev[(i, 'et')] = float(et[i])
            if dc <= 0.0 or (only is not None and fid not in only):
                continue
            key = fid + suffix
            _mv_pct = 100.0 * (float(mv[i]) - mv_prev) / dc
            _rs_pct = 100.0 * (float(rs[i]) - rs_prev) / dc
            _et_pct = 100.0 * (float(et[i]) - et_prev) / dc
            viz.update_series("move", key, _mv_pct, step=step)
            viz.update_series("rest", key, _rs_pct, step=step)
            viz.update_series("eat",  key, _et_pct, step=step)
            # Pusha även till heatmap-headerns dedikerade state så raden
            # ``mv/rs/et = …`` läser från ``_action_fracs`` (frikopplat
            # från plot-serierna, vilket är nödvändigt för att headern och
            # plot-flikarna ska kunna ha olika x-skalor under träning).
            try:
                viz.update_action_fracs(key, _mv_pct, _rs_pct, _et_pct)
            except Exception:
                pass
    except Exception:
        pass


def _install_rnd_policies(env, rnd_env, policies, random_fids):
    """Make ``random_fids`` act uniformly at random in ``rnd_env``.

    The remaining DMs keep their trained policy and the main env's frozen
    obs-norm rows, so they behave exactly as in the main env up to the
    changed world the random DMs create (the ``solo`` ablation). With
    ``random_fids == rnd_env.dm_ids`` this is the ``all`` baseline.
    """
    rnd_env.build_static_caches()
    random_fids = set(random_fids)
    out_dim = 5 + rnd_env.N_all
    obs_mean = getattr(env, 'obs_mean', None)
    obs_var = getattr(env, 'obs_var', None)
    in_dim = obs_mean.shape[1] if obs_mean is not None and obs_mean.ndim == 2 else 0
    rnd_env.policies = {
        fid: (RandomPolicy(in_dim, out_dim) if fid in random_fids
              else policies.get(fid))
        for fid in rnd_env.dm_ids
    }
    if obs_mean is not None and obs_var is not None:
        # Rows are aligned with dm_ids, identical in both envs (same
        # project, same builder). Random DMs get mean=0 / var=1: their
        # logits are constant zero, so this is pure bookkeeping.
        mean = np.array(obs_mean, copy=True)
        var = np.array(obs_var, copy=True)
        for i, fid in enumerate(rnd_env.dm_ids):
            if fid in random_fids:
                mean[i] = 0.0
                var[i] = 1.0
        rnd_env.obs_mean = mean
        rnd_env.obs_var = var
    temperature = getattr(env, 'softmax_temperature', None)
    if temperature is not None:
        rnd_env.softmax_temperature = temperature
    # Force the per-DM Python path so RandomPolicy.get_action_logits_torch
    # is actually called (the batched path needs stacked Linear weights).
    # Trained DMs go through the same per-DM path, which is numerically the
    # batched one without the zero padding.
    rnd_env._batched_ready = False


def apply_temperature_shift(env, shift):
    """Section 376: the viewer's water temperature slider (and
    --temperature-shift): every temperature layer of ``env`` raised by
    ``shift`` deg C, the Q10 normalisers anchored at today's climate
    (``interactions.set_temperature_shift``). Returns the shift applied."""
    from lib.environments.ecosystem_env import interactions as _interactions
    shift = float(shift or 0.0)
    if shift or getattr(env, "temperature_shift", 0.0):
        _interactions.set_temperature_shift(env, shift)
    return shift


def apply_live_temperature_change(viz, envs, verbose=True):
    """Give the running worlds ``envs`` the water temperature shift when its
    slider was released with "Restart on change" unticked (section 376),
    from the next tick on. Returns True when there was such a change."""
    if not viz.consume_temperature_live_change():
        return False
    shift = viz.get_temperature_shift()
    for e in envs:
        apply_temperature_shift(e, shift)
    if verbose:
        print(f"    [live] water temperature: {shift:+.2f} C")
    return True


def _restart_requested(viz):
    """A released control that starts a new rollout: a b0 or length
    slider, a spawn dropdown, or an impact slider with "Restart on change" ticked."""
    return any(getattr(viz, flag, False) for flag in
               ('_b0_dirty', '_ticks_dirty', '_spawn_dirty', '_impact_dirty',
                '_outside_dirty', '_temperature_dirty'))


def _wait_to_continue(viz, envs, base_impact_maps, t, verbose,
                      on_impact_change=None):
    """At the end of a rollout: wait in the window. Returns the ticks to
    go on for when an impact slider with its "Restart on change" box unticked was
    released (the running worlds take the new intensity) or an outside
    density slider likewise (section 366), None to return to the caller
    (window closed, or a change that restarts). Section 225."""
    if viz is None or not hasattr(viz, 'wait_for_close'):
        return None
    viz.end_rollout_recording()
    try:
        viz.wait_for_close(
            banner=f"inference at tick {t} — drag a slider to re-run, "
                   "an impact, outside density or water temperature slider "
                   "with 'Restart on change' "
                   "unticked to go on, "
                   "or close window to exit (Q/ESC)")
    except KeyboardInterrupt:
        return None
    if (getattr(viz, '_quit', False) or not getattr(viz, 'enabled', False)
            or _restart_requested(viz)):
        return None
    impact = apply_live_impact_change(viz, envs, base_impact_maps, verbose=verbose)
    outside = apply_live_outside_change(viz, envs, verbose=verbose)
    temp = apply_live_temperature_change(viz, envs, verbose=verbose)
    if impact or outside or temp:
        if on_impact_change is not None:
            on_impact_change()
        viz.resume_rollout_recording()
        return max(1, int(viz.get_ticks()))
    # Anything else: the caller waits and decides, as before section 225.
    return None


def run_warmup_days(checkpoint_dir):
    """The training warm-up of the run in ``checkpoint_dir`` (days):
    ``gpu_run.json``'s ``warmup_days`` (train_gpu.py), else the
    ``biomass.jsonl`` meta header's (train.py), else 0 (section 274)."""
    import json as _json
    try:
        with open(os.path.join(checkpoint_dir, "gpu_run.json")) as f:
            return float(_json.load(f).get("warmup_days", 0.0) or 0.0)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(os.path.join(checkpoint_dir, "biomass.jsonl")) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                meta = (_json.loads(line) or {}).get("__meta__")
                if isinstance(meta, dict):
                    return float(meta.get("warmup_days", 0.0) or 0.0)
                break
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0


def run_inference(env, policies, obs_mean, obs_var, n_ticks, verbose=True,
                  viz=None, rnd_env=None, rnd_solo_envs=None,
                  diagnostics_interval=None, base_impact_maps=None,
                  engine="cpu", device="auto", digest_path=None, digest_run=None,
                  tick_hours=None, library=None):
    """Install policies + frozen stats and step the environment ``n_ticks`` times.

    If ``viz`` is a :class:`lib.viz.LiveVisualizer`, biomass heatmaps and a
    rolling per-FG total-biomass plot are updated every tick. The visualiser
    is allowed to abort the run early by returning False from ``pump_events``;
    in that case the partial history collected so far is returned.

    Random-action baselines (``--rnd_baseline``, section 62):

    * ``rnd_env`` - the ``all`` baseline: every DM random, every FG reported.
    * ``rnd_solo_envs`` - ``{dm_id: env}`` for the ``solo`` baseline: in each
      env only that DM is random and only that DM is reported.

    Each baseline env must be built from the same world (seed, overrides)
    as ``env``.

    ``diagnostics_interval`` (ticks, may be fractional; see
    :func:`diagnostics_interval_ticks`) sets how often the verbose
    progress line and the B/B0 ratios are printed. ``None`` (callers
    other than the CLI) keeps ten prints per rollout.

    With ``viz`` the run waits in the window when it reaches ``n_ticks``.
    A released slider then either returns (the "Restart on change" box ticked, or a
    spawn change: the caller starts a new rollout) or, with the box
    unticked, is applied to the running worlds, which go on for another
    rollout length from the tick reached; mid-run the same choice is made
    without stopping (section 225). ``base_impact_maps`` are the loaded
    impact fields the intensity sliders scale.

    ``engine="gpu"`` steps every world on the tensor engine on ``device``
    (the baselines as zero-weight candidates of the same batch) and copies
    the state and books back into ``env`` and the baseline envs after each
    tick, so everything below reads them unchanged (section 235).

    ``digest_path`` (section 371): at the end the rollout's digest - each
    group's budget per year (lib.diagnostics.rollout_digest) - is written
    there, marked ``partial`` when the rollout was cut short (a restart, a
    dead world, Ctrl-C). ``digest_run`` is its run metadata, ``library`` the
    library dict for the booked values, ``tick_hours`` the tick length.
    """
    env.policies = dict(policies)
    env.obs_mean = obs_mean
    env.obs_var = obs_var
    # Rebuild batched weight tensors used by the fast inference path.
    env.rebuild_batched_weights()

    # ``rnd_env_for_fid`` maps each reported _rnd FG to the env it is read
    # from; ``unique_rnd_envs`` are the distinct envs stepped each tick
    # (one for 'all', N for 'solo'), mirroring train._probe_biomass.
    rnd_env_for_fid = {}
    unique_rnd_envs = []
    if rnd_env is not None:
        _install_rnd_policies(env, rnd_env, policies, rnd_env.dm_ids)
        unique_rnd_envs.append(rnd_env)
        for fid in rnd_env.fgs:
            rnd_env_for_fid[fid] = rnd_env
    # The decision makers acting at random in each of ``unique_rnd_envs``.
    random_dms = []
    if rnd_env is not None:
        random_dms.append(set(rnd_env.dm_ids))
    for fid, solo_env in (rnd_solo_envs or {}).items():
        _install_rnd_policies(env, solo_env, policies, [fid])
        unique_rnd_envs.append(solo_env)
        rnd_env_for_fid[fid] = solo_env
        random_dms.append({fid})
    stepper = None
    if engine == "gpu":
        from lib.gpu.inference import GpuStepper
        stepper = GpuStepper([env] + unique_rnd_envs, policies, obs_mean,
                             obs_var, random_dms=random_dms, device=device)
    # Frozen policies and frozen obs stats: the running observation sums
    # are never read here. The action diagnostics feed the viewer's
    # move/rest/eat curves (and through them the saved inference plot
    # HTML) and the digest's action shares (section 371), so they are kept
    # with a viewer or a digest and skipped otherwise.
    for _e in [env] + unique_rnd_envs:
        _e.collect_observation_stats = False
        _e.collect_action_diagnostics = viz is not None
    digest = None
    if digest_path:
        from lib.diagnostics.rollout_digest import RolloutDigest
        from lib.world.tick_time import ticks_per_year as _digest_tpy
        # The digest's move / rest / eat shares read the action books.
        env.collect_action_diagnostics = True
        digest = RolloutDigest(env, _digest_tpy(tick_hours), run=digest_run,
                               library=library, impact_ids=list(base_impact_maps or {}))
    if viz is not None:
        # A new rollout: the budget and analysis tabs start empty (372).
        viz.set_digest(None)
    completed = False
    digest_written = [-1]      # ticks run at the last write

    def _flush_digest(complete):
        """Write the digest (the viewer reads it while the run waits)."""
        if digest is None:
            return
        from lib.diagnostics.rollout_digest import write as _write_digest
        ran = len(next(iter(history.values()), []))
        if ran == digest_written[0]:
            return
        try:
            final = digest.finish(ran, partial=not complete,
                                  score=scorer.points() if scorer is not None else None)
            path = _write_digest(digest_path, final)
            digest_written[0] = ran
            if viz is not None:
                viz.set_digest(final, path)
            if verbose:
                print(f"    [digest] {'' if complete else 'partial '}"
                      f"rollout digest ({ran} ticks) written to {path}")
        except Exception as e:      # never lose the rollout over its digest
            print(f"[digest] could not write the rollout digest: {e!r}",
                  file=sys.stderr)
    # FGs each env reports, for the action-fraction push.
    rnd_report = {id(e): {f for f, e2 in rnd_env_for_fid.items() if e2 is e}
                  for e in unique_rnd_envs}

    history = {fid: [] for fid in env.fgs}
    energy_history = {fid: [] for fid in env.fgs}
    # Ecosystem score per simulated year for the viewer's score panel
    # (section 369): every group's year mean against year 1 of this
    # rollout, every group.
    scorer = None
    if viz is not None and getattr(viz, '_score_on', False):
        from lib.diagnostics.ecosystem_score import YearlyScore
        from lib.world.tick_time import ticks_per_year as _ticks_per_year
        scorer = YearlyScore(_ticks_per_year(getattr(viz, 'tick_hours', None)),
                             list(env.fgs))
    rnd_history = {fid: [] for fid in rnd_env_for_fid}
    rnd_energy_history = {fid: [] for fid in rnd_env_for_fid}
    # Snapshots för att omvandla env:s kumulativa ackumulatorer till
    # per-tick ögonblicksvärden i viz (headertexter + grafer). Nycklarna
    # matchar de env-attribut vi läser nedan.
    _prev_loss = {fid: {} for fid in env.fgs}
    _prev_diet = {}  # pred_id -> {prey_id: cumulative intake}
    _prev_eaten = {}  # pred_id -> {prey_id: cumulative intake}, predation side
    _prev_act = {}
    # One snapshot dict per rnd env: ``_push_action_fracs`` keys it by DM
    # index, which is only unique within one env.
    _prev_act_rnd = {id(e): {} for e in unique_rnd_envs}
    # Spela in hela inference-rollouten som en uppspelningsbar "film" i
    # viz. Frames capturas vid varje ``update_biomass``; vid loop-slut
    # kallas ``end_rollout_recording`` så användaren kan spela upp/stega.
    if viz is not None:
        try:
            viz.begin_rollout_recording()
            # Capture the actual initial field before the first simulation
            # step; heatmap colours use this reference for the whole rollout.
            viz.update_biomass(env.fgs, tick=0)
        except Exception:
            pass
    # Biomass before the first step: the reference for the B/B0 ratios
    # printed with the tick progress lines.
    start_biomass = {fid: float(fg.biomass.sum()) for fid, fg in env.fgs.items()}
    # The worlds a live impact change is applied to (section 225).
    live_envs = [env] + unique_rnd_envs
    t = -1
    while True:
        t += 1
        if t >= n_ticks:
            completed = True
            _flush_digest(True)
            more = _wait_to_continue(
                viz, live_envs, base_impact_maps, t, verbose,
                on_impact_change=((lambda: (stepper.refresh_impacts(),
                                            stepper.refresh_open_targets(),
                                            stepper.refresh_temperature()))
                                  if stepper is not None else None))
            if not more:
                break
            completed = False
            n_ticks = t + more
            if verbose:
                print(f"    [live] continuing from tick {t} to {n_ticks}")
        try:
            if stepper is not None:
                stepper.step()
            else:
                observation = env.get_observation()
                actions = env.policy_controller.forward(observation)
                env.step(actions)
                for _re in unique_rnd_envs:
                    rnd_observation = _re.get_observation()
                    rnd_actions = _re.policy_controller.forward(rnd_observation)
                    _re.step(rnd_actions)
        except KeyboardInterrupt:
            if verbose:
                print(f"\n    interrupted at tick {t+1}/{n_ticks}; "
                      f"returning partial history.")
            break
        for fid, fg in env.fgs.items():
            history[fid].append(float(fg.biomass.sum()))
            er = getattr(fg, 'energy_reserve', None)
            energy_history[fid].append(float(er.sum()) if er is not None else 0.0)
        if scorer is not None:
            scorer.add(t, {fid: h[-1] for fid, h in history.items()})
        if digest is not None:
            closed = len(digest.periods)
            digest.add_tick(t)
            if viz is not None and len(digest.periods) != closed:
                # A period closed (a year end or a live change): the budget
                # tab grows during the rollout; no file yet, so no Analyse.
                viz.set_digest(digest.finish(t + 1, partial=True))
        for fid, _re in rnd_env_for_fid.items():
            fg = _re.fgs[fid]
            rnd_history[fid].append(float(fg.biomass.sum()))
            er = getattr(fg, 'energy_reserve', None)
            rnd_energy_history[fid].append(
                float(er.sum()) if er is not None else 0.0)
        # Stop visualization once all tracked biomass has collapsed. Use an
        # absolute epsilon instead of exact zero because repeated float32
        # decay can leave subnormal values with no biological meaning.
        # When min-split biomass exists, half of the smallest min-split value
        # is the cutoff; otherwise only float32 residue is ignored.
        _msb_values = [
            float(getattr(fg, 'min_split_biomass', 0.0))
            for fg in env.fgs.values()
        ]
        for _re in unique_rnd_envs:
            _msb_values.extend(
                float(getattr(fg, 'min_split_biomass', 0.0))
                for fg in _re.fgs.values()
            )
        _msb_pos = [v for v in _msb_values if v > 0.0]
        DEAD_EPS = 0.5 * min(_msb_pos) if _msb_pos else 1e-9
        total_b = sum(float(fg.biomass.sum()) for fg in env.fgs.values())
        # Stop only when the main world AND every baseline world are dead.
        ecosystem_dead = (total_b <= DEAD_EPS) and all(
            sum(float(fg.biomass.sum()) for fg in _re.fgs.values()) <= DEAD_EPS
            for _re in unique_rnd_envs
        )
        # Per-FG average-biomass / average-energy ratio over the rollout
        # so far, expressed as a percentage of the initial value. ``b0``
        # is the post-tick-0 baseline (history[fid][0]); the value plotted
        # is ``100 * mean(history[fid]) / b0`` (and analogously for energy).
        # Ögonblicksvärden per tick: senaste biomass/energy relativt b0/e0,
        # inte medelvärdet över hela rolloutens historik. Så matchar
        # graferna heatmap-headerns momentana ``b = …`` istället för att
        # visa löpande medelvärden.
        pct_bio = {}
        pct_eng = {}
        for fid in history.keys():
            b0 = history[fid][0] if history[fid] else 0.0
            if b0 > 0.0 and history[fid]:
                pct_bio[fid] = 100.0 * history[fid][-1] / b0
            else:
                pct_bio[fid] = 0.0
            e0 = energy_history[fid][0] if energy_history[fid] else 0.0
            if e0 > 0.0 and energy_history[fid]:
                pct_eng[fid] = 100.0 * energy_history[fid][-1] / e0
            else:
                pct_eng[fid] = 0.0
        # The last tick is always printed, also when the rollout stops
        # early because every world has collapsed.
        print_now = (progress_due(t, n_ticks, diagnostics_interval)
                     or ecosystem_dead)
        if verbose and print_now:
            print(f"    tick {t+1}/{n_ticks}")
            ratios = []
            for fid in history.keys():
                b0 = start_biomass.get(fid, 0.0)
                cur = history[fid][-1] if history[fid] else 0.0
                ratios.append(f"{fid} {cur / b0:.3f}" if b0 > 0.0
                              else f"{fid} -")
            print(f"      B/B0: {'  '.join(ratios)}")
        if viz is not None:
            try:
                viz.update_biomass(env.fgs, tick=t + 1)
                for fid in history.keys():
                    viz.update_series("biomass", fid, pct_bio[fid], step=t)
                    viz.update_series("energy", fid, pct_eng[fid], step=t)
                if scorer is not None:
                    viz.update_score(scorer.points())
                _push_action_fracs(viz, env, step=t, prev=_prev_act)
                # Per-FG biomass-loss breakdown for the current tick.
                # We diff the cumulative starvation/predation/impact
                # accumulators against the previous tick, then normalize
                # within this tick.
                # Natural mortality (M1) is a cause of its own since
                # section 132.
                _lb = {}
                for fid in env.fgs:
                    cur = {name: float((getattr(env, attr, None) or {}).get(fid, 0.0))
                           for name, attr in LOSS_CAUSES}
                    prev = _prev_loss.get(fid) or {name: 0.0 for name in cur}
                    delta = {name: cur[name] - prev.get(name, 0.0) for name in cur}
                    _prev_loss[fid] = cur
                    _tot = sum(delta.values())
                    _lb[fid] = {name: (v / _tot if _tot > 0.0 else 0.0)
                                for name, v in delta.items()}
                viz.update_loss_breakdown(_lb)
                # Push the same fractions (×100%) to the dedicated plot
                # tabs ``predation``/``starvation``/``impacts`` per tick,
                # mirroring how biomass/energy is fed in inference. The
                # curves then show how the shares evolve over the
                # rollout, i.e. the ``pr/st/im=…`` header over time.
                for fid, _br in _lb.items():
                    viz.update_series("predation", fid,
                                      100.0 * float(_br.get('predation', 0.0)),
                                      step=t)
                    viz.update_series("starvation", fid,
                                      100.0 * float(_br.get('starvation', 0.0)),
                                      step=t)
                    viz.update_series("impacts", fid,
                                      100.0 * float(_br.get('impact', 0.0)),
                                      step=t)
                    viz.update_series("natural", fid,
                                      100.0 * float(_br.get('natural', 0.0)),
                                      step=t)
                # Per-DM diet breakdown: läs env-ackumulatorn
                # ``intake_by_pred_prey`` (ton intagen prey-biomassa över
                # rollouten) och normalisera per predator. Heatmap-headern
                # ritar då en rad '<abbr>/… = X/…%' ovanför heatmapen.
                # Diet per tick (ögonblick): delta i ``intake_by_pred_prey``
                # sedan förra tick, normaliserat per predator. Utan delta
                # visar raden hela rolloutens diet-mix.
                _diet = {}
                _ipp = getattr(env, 'intake_by_pred_prey', None) or {}
                for pred_id, prey_map in _ipp.items():
                    prev_map = _prev_diet.get(pred_id, {})
                    deltas = {}
                    for pid, v in prey_map.items():
                        dv = float(v) - float(prev_map.get(pid, 0.0))
                        if dv > 0.0:
                            deltas[pid] = dv
                    # Uppdatera snapshot till senaste kumulativa värden.
                    _prev_diet[pred_id] = {pid: float(v) for pid, v in prey_map.items()}
                    _tot_d = float(sum(deltas.values()))
                    if _tot_d <= 0.0:
                        continue
                    _diet[pred_id] = {pid: dv / _tot_d for pid, dv in deltas.items()}
                if _diet:
                    viz.update_diet_breakdown(_diet)
                # Each prey's predation loss this tick by predator (the same
                # deltas, the other way round, in tonnes; the viewer takes
                # the shares), for the heatmap tooltip.
                _eaten_by = {}
                for pred_id, prey_map in _ipp.items():
                    prev_map = _prev_eaten.get(pred_id, {})
                    for pid, v in prey_map.items():
                        dv = float(v) - float(prev_map.get(pid, 0.0))
                        if dv > 0.0:
                            _eaten_by.setdefault(pid, {})[pred_id] = dv
                    _prev_eaten[pred_id] = {pid: float(v) for pid, v in prey_map.items()}
                if _eaten_by:
                    viz.update_predation_breakdown(_eaten_by)
                for _re in unique_rnd_envs:
                    _push_action_fracs(viz, _re, step=t, suffix="_rnd",
                                       prev=_prev_act_rnd[id(_re)],
                                       only=rnd_report[id(_re)])
                if rnd_env_for_fid:
                    for fid in rnd_history.keys():
                        b0 = rnd_history[fid][0] if rnd_history[fid] else 0.0
                        e0 = rnd_energy_history[fid][0] if rnd_energy_history[fid] else 0.0
                        # Ögonblick: senaste tickens biomass/energy
                        # relativt initialvärdet, inte löpande medel.
                        if b0 > 0.0 and rnd_history[fid]:
                            pb = 100.0 * rnd_history[fid][-1] / b0
                        else:
                            pb = 0.0
                        if e0 > 0.0 and rnd_energy_history[fid]:
                            pe = 100.0 * rnd_energy_history[fid][-1] / e0
                        else:
                            pe = 0.0
                        viz.update_series("biomass", fid + "_rnd", pb, step=t)
                        viz.update_series("energy", fid + "_rnd", pe, step=t)
                if not viz.pump_events():
                    if verbose:
                        print("    [viz] window closed; stopping early.")
                    break
                # The speed slider (section 236): wait until the next tick
                # is due; held at 0 until it moves or a control restarts.
                # Only an explicit False (window closed) stops the run; a
                # viewer stand-in without the slider runs unthrottled.
                pace = getattr(viz, "pace_rollout", None)
                if pace is not None and pace() is False:
                    if verbose:
                        print("    [viz] window closed; stopping early.")
                    break
                # Live re-trigger: om användaren ändrat b0, rollout-ticks
                # eller spawn-template medan inspelningen pågår, avbryt
                # nuvarande probe direkt så main-loopens rerun startar en
                # ny inspelning. Flaggorna inspekteras utan att konsumeras
                # — main-loopen kallar ``consume_*_change`` precis efter
                # ``run_inference`` returnerat och får då rätt orsak. Endast
                # i inference.py (train.py har egen probe-pipeline).
                if not _restart_requested(viz):
                    # An impact slider with "Restart on change" unticked: the world
                    # takes the new intensity and goes on (section 225).
                    if getattr(viz, '_impact_live_dirty', False):
                        if (apply_live_impact_change(viz, live_envs,
                                                     base_impact_maps,
                                                     verbose=verbose)
                                and stepper is not None):
                            stepper.refresh_impacts()
                    # An outside density slider likewise (section 366).
                    if getattr(viz, '_outside_live_dirty', False):
                        if (apply_live_outside_change(viz, live_envs,
                                                      verbose=verbose)
                                and stepper is not None):
                            stepper.refresh_open_targets()
                    # The water temperature slider likewise (section 376).
                    if getattr(viz, '_temperature_live_dirty', False):
                        if (apply_live_temperature_change(viz, live_envs,
                                                          verbose=verbose)
                                and stepper is not None):
                            stepper.refresh_temperature()
                else:
                    if verbose:
                        reasons = []
                        if getattr(viz, '_b0_dirty', False):
                            reasons.append("b0")
                        if getattr(viz, '_ticks_dirty', False):
                            reasons.append("ticks")
                        if getattr(viz, '_spawn_dirty', False):
                            reasons.append("spawn")
                        if getattr(viz, '_impact_dirty', False):
                            reasons.append("impact intensity")
                        if getattr(viz, '_outside_dirty', False):
                            reasons.append("outside density")
                        if getattr(viz, '_temperature_dirty', False):
                            reasons.append("water temperature")
                        print(f"    [change] {'/'.join(reasons)} changed "
                              f"mid-rollout at tick {t+1}/{n_ticks} — "
                              f"aborting probe to restart.")
                    break
                if ecosystem_dead:
                    if verbose:
                        print(f"    [inference] all biomass has collapsed to 0 "
                              f"at tick {t+1}/{n_ticks}; stopping early.")
                    break
            except KeyboardInterrupt:
                if verbose:
                    print(f"\n    interrupted at tick {t+1}/{n_ticks} "
                          f"(during viz update); returning partial history.")
                break
    # Avsluta rollout-inspelningen så uppspelningsknapparna blir aktiva
    # i ``wait_for_close``-loopen. Säker att kalla även vid early-break
    # (KI eller ecosystem_dead) — vi får då en partiell film.
    if viz is not None:
        try:
            viz.end_rollout_recording()
        except Exception:
            pass
    if stepper is not None:
        stepper.close()
    _flush_digest(completed)
    return history


def main():
    parser = argparse.ArgumentParser(
        description="Mareld Ecosystem Simulator - Inference Runner (draft)."
    )
    parser.add_argument("--project", type=str, default=None,
                        help="Path to project YAML file. If omitted, uses setup_full_mareld_mvp.")
    parser.add_argument("--checkpoints", type=str, default=None,
                        help="Directory containing policy_<fg>.pth checkpoints. "
                             "If omitted, results/<run-name>/ is used (see --run-name).")
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default="default",
                        help="Name of the run whose checkpoints to load (results/<run-name>/). "
                             "Default: 'default'. Ignored if --checkpoints is given explicitly.")
    parser.add_argument("--grid", type=parse_grid_arg, default=(60, 60),
                        help="Grid dimensions as n*m (default: 60*60).")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--ticks", type=int, default=1460,
                        help="Number of simulation ticks to run (default: "
                             "1460). Excludes --days, --months and --years.")
    length.add_argument("--days", type=float, default=None,
                        help="Rollout length in days, rounded to whole ticks "
                             "at --tick-length.")
    length.add_argument("--months", type=float, default=None,
                        help="Rollout length in months (1/12 of a 365-day "
                             "year), rounded to whole ticks at --tick-length.")
    length.add_argument("--years", type=float, default=None,
                        help="Rollout length in 365-day years, rounded to "
                             "whole ticks at --tick-length.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for deterministic initial biomass distribution.")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to save per-FG biomass history as .npz.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-step output.")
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
    add_rnd_baseline_argument(
        parser, extra_help=" Only shown with --visual (biomass%%, energy%% "
                           "and move/rest/eat; no heatmaps for the baseline "
                           "worlds). Without --seed a seed is drawn so the "
                           "baseline worlds share the main world's spawn.")
    parser.add_argument("--visual", action="store_true",
                        help="Open a live pygame window with per-FG biomass heatmaps "
                             "and a rolling total-biomass plot. Requires pygame; if "
                             "unavailable the flag is silently ignored.")

    add_heatmap_norm_argument(parser)
    parser.add_argument("--no-capture", "--no_capture", dest="no_capture",
                        action="store_true",
                        help="With --visual: do not record the rollout. The "
                             "playback controls under the heatmaps stay "
                             "inactive. Ignored without --visual.")
    parser.add_argument("--diagnostics-interval", "--diagnostics_interval",
                        dest="diagnostics_interval", nargs="*",
                        metavar="UNIT [MULTIPLIER]", default=[],
                        help="How often the progress line (tick x/y and every "
                             "FG's B/B0 ratio) is printed: UNIT is "
                             "tick|day|month|year (default tick), MULTIPLIER "
                             "an optional positive number (default 1000 for "
                             "tick, 1 otherwise), e.g. 'day 2' or "
                             "'month 0.5'. A month is 1/12 of a 365-day year. "
                             "Default: every 1000 ticks.")

    parser.add_argument("--warmup-days", "--warmup_days", dest="warmup_days", type=float,
                        default=None,
                        help=("Days the world runs with the trained policies before the "
                              "recorded rollout starts, the groups in the manifest's "
                              "simulation_settings.warmup.reanchor scaled back to their "
                              "start totals (section 274). Default: the run's training "
                              "--warmup-days (gpu_run.json or the biomass.jsonl header), "
                              "else 0. The recorded start is the start day plus the "
                              "warm-up, as in training."))
    parser.add_argument("--engine", choices=["cpu", "gpu"], default=None,
                        help="Simulation engine. 'gpu' (default when torch "
                             "sees a CUDA or Apple MPS device, else 'cpu') "
                             "steps the world on the tensor engine (lib/gpu), "
                             "as CUDA graphs on CUDA and eager on MPS, "
                             "with --visual and --rnd_baseline too (the "
                             "baselines in the same batch); 'cpu' is the "
                             "reference EcosystemEnvironment. The two match "
                             "per tick to float32 rounding, not bit for bit "
                             "(sections 234, 235, 238).")
    parser.add_argument("--device", "--cuda-device", "--cuda_device", dest="cuda_device",
                        default="auto",
                        help="Device for --engine gpu: cuda, cuda:1 or mps "
                             "(default auto: cuda, else mps).")
    parser.add_argument("--no-digest", "--no_digest", dest="digest", action="store_false",
                        help="Do not write <checkpoints>/inference/digest.json, the "
                             "rollout's budget per group and year (section 371). "
                             "Headless --engine gpu never writes one (its books "
                             "are off).")
    parser.add_argument("--temperature-shift", "--temperature_shift",
                        dest="temperature_shift", type=float, default=0.0,
                        metavar="DEG",
                        help="Raise every water temperature layer by DEG C "
                             "(-5..5; section 376). The Q10 terms stay "
                             "normalised to today's climate, so a warmer sea "
                             "costs more and feeds faster. With --visual the "
                             "Impacts tab's water temperature slider starts "
                             "here.")
    add_current_arguments(parser)
    add_tick_length_argument(parser)
    args = parser.parse_args()
    from lib.world.temperature import SHIFT_LIMIT as _SHIFT_LIMIT
    if not abs(float(args.temperature_shift)) <= _SHIFT_LIMIT:
        parser.error(f"--temperature-shift must be within +-{_SHIFT_LIMIT:g} C")
    if args.engine is None:
        # Default gpu, on a machine that has one (section 238).
        args.engine = "gpu" if gpu_available() else "cpu"
        if args.engine == "cpu":
            print("[info] torch sees no CUDA or MPS device; running --engine cpu.",
                  file=sys.stderr)
    elif args.engine == "gpu" and not gpu_available():
        parser.error("--engine gpu needs CUDA or MPS, and torch sees "
                     "neither device")
    if args.engine == "gpu":
        try:
            args.cuda_device = str(resolve_device(args.cuda_device))
        except (RuntimeError, ValueError) as error:
            parser.error(str(error))
    try:
        currents = current_options(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        args.ticks = rollout_ticks(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        diagnostics_interval = diagnostics_interval_ticks(
            args.diagnostics_interval, int(args.tick_length))
    except ValueError as error:
        parser.error(str(error))
    verbose = not args.quiet
    if args.checkpoints is None:
        args.checkpoints = os.path.join("results", args.run_name)
    if args.rnd_baseline != "none" and not args.visual:
        # The baseline only feeds the live plot; headless it would cost one
        # (all) or N (solo) extra rollouts for nothing.
        print(f"[warn] --rnd_baseline {args.rnd_baseline} needs --visual; "
              f"ignored.", file=sys.stderr)
        args.rnd_baseline = "none"
    if args.no_capture and not args.visual:
        print("[warn] --no-capture needs --visual; ignored.", file=sys.stderr)
    if args.rnd_baseline != "none" and args.seed is None:
        # Every world is built separately, and an unseeded spawn would give
        # the baseline worlds a different layout from the main world, so the
        # comparison would mix policy with geometry. Drawing the seed keeps
        # the main world exactly as random as an unseeded run.
        args.seed = int(np.random.SeedSequence().generate_state(1)[0] & 0x7FFFFFFF)

    if verbose:
        print("==========================================")
        print("      MARELD INFERENCE SESSION            ")
        print("==========================================")
        print(f"Project:      {args.project or '(built-in MVP)'}")
        print(f"Run name:     {args.run_name}")
        print(f"Checkpoints:  {args.checkpoints}")
        print(f"Grid:         {args.grid[0]}x{args.grid[1]}")
        print(f"Ticks:        {args.ticks}")
        print(f"Seed:         {args.seed}")
        print(f"Mortality:    {args.mortality} (x{args.mortality_multiplier:g})")
        print(f"Mass balance: {'on' if args.mass_balance else 'off'}")
        print(f"Migration:    {args.migration}")
        print(f"Rnd baseline: {args.rnd_baseline}")
        print(f"Engine:       {args.engine}"
              + (f" ({args.cuda_device})" if args.engine == "gpu" else ""))
        print("------------------------------------------")

    if not os.path.isdir(args.checkpoints):
        print(f"Error: checkpoint directory does not exist: {args.checkpoints}", file=sys.stderr)
        return 1

    if args.warmup_days is None:
        args.warmup_days = run_warmup_days(args.checkpoints)
    from lib.runners.warmup import settle as _settle, warmup_ticks as _warmup_ticks
    warm_ticks = _warmup_ticks(args.warmup_days, int(args.tick_length))

    def _warm_progress(done, total):
        print(f"\r    warm-up {done}/{total} ticks ({100 * done // total} %)",
              end="\n" if done >= total else "", flush=True)

    def settle(e, ticks, seed=None, policies=None, obs=None, quiet=False, viz=None,
               show=False, baseline=None):
        """Section 277: the warm-up on the run's --engine (the tensor
        engine is ~10x faster at 60 x 60), with a progress line. With the
        viewer its events are pumped meanwhile (the window had stopped
        answering for the whole warm-up), and the warm-up stops early once
        the window is closed or a control that restarts the rollout was
        released: the rollout then stops at its first tick and the loop
        below starts over. Returns False when it stopped early.

        ``show`` (the recorded world) plays the warm-up in the heatmaps,
        from the start field, the time counting up to the rollout's tick 0
        and at the speed slider's pace; the status row shows its days.
        ``baseline`` = (k, n) names a random-baseline world in the status
        row instead (its warm-up is not shown)."""
        from lib.runners.warmup import clear_viewer_pump, viewer_pump

        def stale():
            return getattr(viz, "_quit", False) or _restart_requested(viz)

        if viz is not None and ticks and stale():
            # Already stale (a baseline world after the main one stopped):
            # the rollout stops at its first tick anyway.
            return False
        live = bool(show and viz is not None and getattr(viz, "enabled", False) and ticks)
        pump = viewer_pump(viz, stop=stale, env=e if live else None, baseline=baseline)
        try:
            if live and pump(0, ticks) is False:
                # Stale at the start field: finish as a warm-up of 0 ticks.
                return False
            return _settle(e, ticks, seed=seed, policies=policies, obs=obs,
                           engine=args.engine, device=args.cuda_device,
                           progress=None if (quiet or not verbose) else _warm_progress,
                           pump=pump, live=live)
        finally:
            if viz is not None:
                clear_viewer_pump(viz)
    if verbose and warm_ticks:
        print(f"Warm-up:      {args.warmup_days:g} days = {warm_ticks} ticks before the "
              f"recorded rollout (re-anchored: simulation_settings.warmup.reanchor)")

    # The library's own numbers for the digest's booked values (section 371).
    digest_library = None
    if args.digest and args.project:
        try:
            from lib.config.config_loader import load_project_library
            digest_library = load_project_library(args.project)
        except Exception as e:
            print(f"[digest] could not read the library: {e!r}", file=sys.stderr)
    env = build_env(args.project, args.grid, seed=args.seed,
                    tick_hours=args.tick_length, verbose=verbose,
                    apply_natural_mortality=(args.mortality == "on"),
                    mortality_multiplier=args.mortality_multiplier,
                    mass_balance=args.mass_balance,
                    migration=(args.migration == "on"), currents=currents)
    if verbose:
        print(f"Loading policies for DMs: {[fid for fid in env.fgs if env.fgs[fid].is_decision_maker]}")
    # The policy files carry no update number, so their newest modification
    # time identifies them in the digest (section 371). Read once, at the
    # load: every rollout of this process runs these policies even when a
    # training run rewrites the files meanwhile (section 377).
    import glob as _glob
    import datetime as _dt
    _mtimes = [os.path.getmtime(f) for f in
               _glob.glob(os.path.join(args.checkpoints, "policy_*.pth"))]
    policies_saved = (_dt.datetime.fromtimestamp(max(_mtimes)).isoformat(timespec="seconds")
                      if _mtimes else None)
    try:
        policies, mean, var = load_policies_and_stats(env, args.checkpoints, verbose=verbose)
    except PolicyCheckpointMismatchError as e:
        print("Error: policy checkpoint mismatch.", file=sys.stderr)
        print(str(e), file=sys.stderr)
        return 1

    viz = None
    # The impact fields as loaded (scale 1): the intensity sliders scale
    # these, never a world's own map.
    base_impact_maps = {iid: np.array(env.grid.get_map(iid), copy=True)
                        for iid in _load_inference_map_paths(args.project)
                        if env.grid.get_map(iid) is not None}
    if args.visual:
        try:
            from lib.viz import LiveVisualizer
            extra = rnd_baseline_plot_ids(args.rnd_baseline, list(env.fgs),
                                          list(env.dm_ids))
            ndm_ids = [fid for fid, fg in env.fgs.items()
                       if not getattr(fg, 'is_decision_maker', False)]
            viz = LiveVisualizer(fg_ids=list(env.fgs.keys()),
                                 grid_shape=args.grid,
                                 mode="inference",
                                 extra_plot_ids=extra,
                                 ndm_ids=ndm_ids or None,
                                 tick_hours=int(args.tick_length),
                                 capture=not args.no_capture,
                                 heatmap_norm=args.norm)
            # b0-slider defaults: gridskaleberäknat inference_initial_biomass
            # per FG, läst direkt från projekt-YAML. Slider-rangen blir
            # ``[0, 4 * default]`` per FG, mittposition = default.
            try:
                b0_defaults = compute_inference_b0_defaults(
                    args.project, args.grid)
                if b0_defaults:
                    viz.set_b0_defaults(b0_defaults)
            except Exception as _e:
                print(f"[viz] could not compute b0 defaults: {_e!r}",
                      file=sys.stderr)
            # Rollout-längd-slider: registrera CLI-värdet som default.
            try:
                viz.set_ticks_default(int(args.ticks))
            except Exception:
                pass
            # Default-katalog för "Save plot HTML"-dialogen: peka på den
            # mapp användaren angav med --run-name (``args.checkpoints``
            # sätts till ``results/<run-name>/`` ovan om --checkpoints
            # inte gavs). Om användaren angav en egen ``--checkpoints``
            # används den istället, vilket är rimligt: dialogen öppnas
            # då i samma katalog som körningen läser från.
            try:
                viz.set_save_dir(args.checkpoints)
            except Exception as _e:
                print(f"[viz] could not set save dir: {_e!r}",
                      file=sys.stderr)
            # Spawn-strategi-templates till per-heatmap-dropdownen.
            try:
                viz.set_spawn_templates(_load_spawn_templates(args.project))
            except Exception as _e:
                print(f"[viz] could not load spawn templates: {_e!r}",
                      file=sys.stderr)
            # Per-FG default-spawn-mode från projektfilen — Mode-dropdownen
            # förinställs till den strategi som är sparad för respektive FG
            # istället för det generiska "(default)".
            try:
                viz.set_spawn_defaults(_load_spawn_defaults(args.project))
            except Exception as _e:
                print(f"[viz] could not load spawn defaults: {_e!r}",
                      file=sys.stderr)
            # Outside density sliders under the b0 sliders of the groups
            # with an outside density (section 366).
            try:
                from lib.environments.ecosystem_env import open_pool as _open_pool
                viz.set_outside_defaults(_open_pool.outside_info(env))
            except Exception as _e:
                print(f"[viz] could not set outside density sliders: {_e!r}",
                      file=sys.stderr)
            # The ecosystem score panel under the plot (section 369).
            viz.set_score_panel(True)
            # Impact maps on the Impacts heatmap tab, with an intensity
            # slider each (section 224).
            try:
                viz.set_impact_maps(base_impact_maps,
                                    inference_impact_units(args.project))
            except Exception as _e:
                print(f"[viz] could not show impact maps: {_e!r}",
                      file=sys.stderr)
            # The water temperature slider on the same tab (section 376).
            try:
                viz.set_temperature_layers(_temperature_layers(env),
                                           shift=args.temperature_shift)
            except Exception as _e:
                print(f"[viz] could not show the water temperature slider: {_e!r}",
                      file=sys.stderr)
        except Exception as e:
            print(f"[viz] failed to start visualiser: {e!r}", file=sys.stderr)
            viz = None

    if verbose:
        print(f"Running {args.ticks} ticks...")
    history = None
    # Rerun loop: if the user changes a b0 slider after the rollout,
    # record a new rollout with the updated value. Later iterations rebuild
    # from scratch so biomass fields reset.
    first_iteration = True
    # A slider change starts a new rollout; it is only a recording when
    # frames are captured.
    rerun_verb, rerun_ing = (("re-run", "re-running") if args.no_capture
                             else ("re-record", "re-recording"))
    try:
        while True:
            if not first_iteration:
                env = build_env(args.project, args.grid, seed=args.seed,
                    tick_hours=args.tick_length,
                                verbose=False,
                                apply_natural_mortality=(args.mortality == "on"),
                                mortality_multiplier=args.mortality_multiplier,
                                mass_balance=args.mass_balance,
                                migration=(args.migration == "on"), currents=currents)
                # Rebuild the static cache fields needed before refreshing
                # batched policy weights.
                env.build_static_caches()
            # Clear the change flags before the controls are read: this
            # rollout runs with what they show now. A control released
            # after this point - during the warm-up too, which pumps the
            # viewer - leaves its flag set, so the rollout stops at its
            # first tick and the loop starts over with the new value
            # (cleared after the warm-up, such a change was lost).
            if viz is not None:
                viz.consume_b0_change()
                viz.consume_ticks_change()
                viz.consume_spawn_change()
                viz.consume_impact_change()
                viz.consume_impact_live_change()
                viz.consume_outside_change()
                viz.consume_outside_live_change()
                viz.consume_temperature_change()
                viz.consume_temperature_live_change()
            # Apply visualizer b0 overrides before the first environment
            # transition, preserving each FG's spatial biomass distribution.
            b0_overrides = (viz.get_b0_overrides() if viz is not None else {})
            if b0_overrides:
                apply_b0_overrides(env, b0_overrides)
                if verbose:
                    print(f"    [b0 override] Applied: "
                          + ", ".join(f"{k}={v:.1f}" for k, v in
                                       b0_overrides.items()))
            # Spawn-strategi-overrides från drop-downsen under varje
            # heatmap. Applicera EFTER b0-skalningen så totalvärdet är
            # det användaren förväntar sig och bara den spatiala
            # fördelningen byts ut.
            spawn_overrides = (viz.get_spawn_overrides()
                               if viz is not None else {})
            spawn_tpls_now = (_load_spawn_templates(args.project)
                              if spawn_overrides else {})
            if spawn_overrides:
                apply_spawn_overrides(env, spawn_overrides, spawn_tpls_now,
                                      seed=args.seed)
                if verbose:
                    print(f"    [spawn override] Applied: "
                          + ", ".join(
                              f"{k}={v.get('template')}({v.get('mode')})"
                              for k, v in spawn_overrides.items()))

            # Section 366: outside density sliders (the targets only, 366.6).
            outside_scales = (viz.get_outside_scales()
                              if viz is not None else {})
            applied = apply_outside_scales(env, outside_scales)
            if applied and verbose:
                print(f"    [outside density] Applied: "
                      + ", ".join(f"{k}={v:.2f}x" for k, v in applied.items()))

            impact_scales = (viz.get_impact_scales()
                             if viz is not None else {})
            if any(abs(v - 1.0) > 1e-9 for v in impact_scales.values()):
                apply_impact_scales(env, base_impact_maps, impact_scales)
                if verbose:
                    print(f"    [impact intensity] Applied: "
                          + ", ".join(f"{k}={v:.2f}x" for k, v in
                                       impact_scales.items()))

            # Section 376: the water temperature shift (slider, else the CLI).
            temperature_shift = (viz.get_temperature_shift() if viz is not None
                                 else float(args.temperature_shift))
            apply_temperature_shift(env, temperature_shift)
            if temperature_shift and verbose:
                print(f"    [water temperature] Applied: {temperature_shift:+.2f} C")

            def _baseline_env(k=1, n=1):
                """A fresh world with ``env``'s spawn, b0 and spawn overrides
                (the k-th of n baseline worlds, for the status row)."""
                e = build_env(args.project, args.grid, seed=args.seed,
                    tick_hours=args.tick_length,
                              verbose=False,
                              apply_natural_mortality=(args.mortality == "on"),
                              mortality_multiplier=args.mortality_multiplier,
                              mass_balance=args.mass_balance,
                              migration=(args.migration == "on"), currents=currents)
                if b0_overrides:
                    apply_b0_overrides(e, b0_overrides)
                if spawn_overrides:
                    apply_spawn_overrides(e, spawn_overrides,
                                          spawn_tpls_now, seed=args.seed)
                apply_outside_scales(e, outside_scales)
                apply_impact_scales(e, base_impact_maps, impact_scales)
                apply_temperature_shift(e, temperature_shift)
                # The same warm-up as the trained world (same seed, the
                # trained policies), then its random DMs take over.
                settle(e, warm_ticks, seed=args.seed, policies=policies, obs=(mean, var),
                       quiet=True, viz=viz, baseline=(k, n))
                return e

            # Section 274: settle the world (overrides and impact scales
            # already applied, so the re-anchoring honours the b0 sliders);
            # the recorded rollout starts from the settled state.
            settle(env, warm_ticks, seed=args.seed, policies=policies, obs=(mean, var), viz=viz,
                   show=True)

            rnd_env = None
            rnd_solo_envs = None
            if args.rnd_baseline == "all":
                rnd_env = _baseline_env()
            elif args.rnd_baseline == "solo":
                rnd_solo_envs = {fid: _baseline_env(k + 1, len(env.dm_ids))
                                 for k, fid in enumerate(env.dm_ids)}

            # Rollout-längd: använd slider-värdet om det är satt, annars
            # CLI-default. Slidern kan ändras efter rolloutens slut, vilket
            # triggar en ny inspelning via rerun-loopen.
            ticks_this_run = (viz.get_ticks() if viz is not None
                              else int(args.ticks))
            if verbose and ticks_this_run != int(args.ticks):
                print(f"    [ticks override] rollout length = {ticks_this_run}")
            if args.engine == "gpu" and viz is None:
                # Headless: the world built above, stepped on the tensor
                # engine in CUDA-graph blocks (section 234). No books, so
                # no digest (section 371).
                if args.digest and verbose:
                    print("    [digest] none: headless --engine gpu keeps its books off "
                          "(use --engine cpu or --visual for a digest)")
                from lib.gpu.inference import run_gpu_inference
                history = run_gpu_inference(
                    env, policies, mean, var, ticks_this_run,
                    verbose=verbose, device=args.cuda_device,
                    progress_ticks=[t for t in range(ticks_this_run)
                                    if progress_due(t, ticks_this_run,
                                                    diagnostics_interval)])
                break
            digest_path = digest_run = None
            if args.digest:
                digest_path = os.path.join(args.checkpoints, "inference", "digest.json")
                # The run's name only (no absolute path: the digest may be
                # handed to a text model).
                digest_run = {
                    "run": os.path.basename(os.path.normpath(args.checkpoints)),
                    "policies_saved": policies_saved,
                    "project": args.project, "engine": args.engine, "seed": args.seed,
                    "tick_hours": int(args.tick_length), "grid": list(args.grid),
                    "warmup_days": float(args.warmup_days or 0.0),
                    "start_tick_of_year": int(getattr(env, "light_start", 0) or 0),
                    # Day of the year (1 = 1 January) the scored rollout
                    # starts on, after the warm-up (rebase_calendar).
                    "start_day_of_year": round(1.0 + int(getattr(env, "light_start", 0) or 0)
                                               * int(args.tick_length) / 24.0, 2),
                    "mortality": args.mortality, "migration": args.migration,
                    "currents": currents is not None,
                    "b0_overrides": dict(b0_overrides or {}),
                    "spawn_overrides": dict(spawn_overrides or {}),
                    "impact_scales": dict(impact_scales or {}),
                    "outside_scales": dict(outside_scales or {}),
                    "temperature_shift": float(temperature_shift),
                    "rnd_baseline": args.rnd_baseline,
                }
            history = run_inference(env, policies, mean, var, ticks_this_run,
                                    verbose=verbose, viz=viz,
                                    digest_path=digest_path, digest_run=digest_run,
                                    tick_hours=int(args.tick_length),
                                    library=digest_library,
                                    rnd_env=rnd_env,
                                    rnd_solo_envs=rnd_solo_envs,
                                    diagnostics_interval=diagnostics_interval,
                                    base_impact_maps=base_impact_maps,
                                    engine=args.engine,
                                    device=args.cuda_device)
            first_iteration = False

            if viz is None:
                break
            # Om rollouten avbröts mid-flight pga en parameter-ändring
            # (b0/ticks/spawn) är respektive dirty-flagga redan satt.
            # Hoppa då direkt till rerun utan att blocka på
            # ``wait_for_close`` — användaren har redan signalerat att
            # en ny inspelning ska starta.
            _mid_flight_change = (
                getattr(viz, '_b0_dirty', False)
                or getattr(viz, '_ticks_dirty', False)
                or getattr(viz, '_spawn_dirty', False)
                or getattr(viz, '_impact_dirty', False)
                or getattr(viz, '_outside_dirty', False)
                or getattr(viz, '_temperature_dirty', False))
            if not _mid_flight_change:
                # wait_for_close returnerar tidigt om användaren dragit i en
                # slider (musen släpps -> dirty=True). Vid stängning av
                # fönstret (Q/ESC eller window-close) blir ``self._quit=True``
                # och loopen avslutas.
                try:
                    viz.wait_for_close(
                        banner="inference finished — drag a slider (b0, "
                               "rollout ticks, impact intensity, outside "
                               "density or water temperature) to "
                               f"{rerun_verb}, or close "
                               "window to exit (Q/ESC)")
                except KeyboardInterrupt:
                    if verbose:
                        print("\nInterrupted by user (Ctrl+C); closing window.")
                    break
            b0_changed = viz.consume_b0_change()
            ticks_changed = viz.consume_ticks_change()
            spawn_changed = viz.consume_spawn_change()
            impact_changed = viz.consume_impact_change()
            # Unticked but no running world left (a dead world, or the end
            # of a run that returned here): the change starts a new rollout.
            outside_changed = (viz.consume_outside_change()
                               | viz.consume_outside_live_change())
            temperature_changed = (viz.consume_temperature_change()
                                   | viz.consume_temperature_live_change())
            if not (b0_changed or ticks_changed or spawn_changed
                    or impact_changed or outside_changed or temperature_changed):
                # Inget ändrades — användaren stängde fönstret.
                break
            if verbose:
                reasons = []
                if b0_changed:
                    reasons.append("b0")
                if ticks_changed:
                    reasons.append("ticks")
                if spawn_changed:
                    reasons.append("spawn")
                if impact_changed:
                    reasons.append("impact intensity")
                if outside_changed:
                    reasons.append("outside density")
                if temperature_changed:
                    reasons.append("water temperature")
                print(f"\n[change] {'/'.join(reasons)} changed — "
                      f"{rerun_ing} rollout…")
    except KeyboardInterrupt:
        if verbose:
            print("\nInterrupted by user (Ctrl+C).")
        if history is None:
            history = {fid: [0.0] for fid in env.fgs}
    finally:
        if viz is not None:
            viz.close()

    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        np.savez(args.output, **{fid: np.asarray(h, dtype=np.float64) for fid, h in history.items()})
        if verbose:
            print(f"Saved biomass history to {args.output}")

    if verbose:
        print("\nFinal totals (tonnes):")
        for fid, h in history.items():
            print(f"  {fid:30s}  start={h[0]:12.3f}   end={h[-1]:12.3f}")
        print("==========================================")
        print("Inference complete.")
        print("==========================================")

    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
