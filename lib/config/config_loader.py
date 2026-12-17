import os
import yaml
import math
import numpy as np
from lib.world.functional_group import FunctionalGroup
from lib.world.tick_time import LIBRARY_TICK_HOURS, rescale_species
from lib.world.growth_budget import (SOMATIC_KEY, capacity_loss_rate, derived_growth_rate, growth_budget,
                                     growth_law)
from lib.world import daylight, nutrients, relocation, temperature
from lib.spawn import StrategySpec, distribute_with_floor, make_weights
from lib.world import habitat
from lib.world import depth_observation
from lib.world import temperature_observation
from lib.environments.ecosystem_env import encounter, open_pool
from lib.config import site_parameters

def load_config(path):
    # The editor writes UTF-8 with a BOM. Using the host encoding on Windows
    # turns that BOM into "ï»¿" in the first key (e.g. species_definitions).
    # utf-8-sig accepts both editor output and ordinary UTF-8 YAML.
    with open(path, 'r', encoding='utf-8-sig') as f:
        return yaml.safe_load(f)


DEFAULT_LIBRARY_PATH = 'fgconfig/fg_library.yaml'
# Section 375: the manifest whose site values the library-only world reads.
MARELD_SITE_PROJECT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'mareld2.yaml'))
_REPO_LIBRARY = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fgconfig', 'fg_library.yaml'))


def resolve_library_path(project, project_path=None, library_path=None):
    """The library a project run reads.

    An explicit ``library_path`` other than the repository default wins
    (a probe or ``--library`` trying a variant); otherwise the manifest's
    top-level ``library`` key (relative to the manifest's directory);
    otherwise ``fgconfig/fg_library.yaml``.
    """
    if library_path and os.path.normpath(os.path.abspath(library_path)) != _REPO_LIBRARY:
        return library_path
    stored = (project or {}).get('library') if isinstance(project, dict) else None
    if isinstance(stored, str) and stored:
        if os.path.isabs(stored):
            return stored
        base = os.path.dirname(os.path.abspath(project_path)) if project_path else os.getcwd()
        return os.path.normpath(os.path.join(base, stored))
    return library_path or DEFAULT_LIBRARY_PATH


def load_project_library(project, project_path=None, library_path=None):
    """The library a project's run reads, with the project's site values
    laid over it (section 375, ``lib.config.site_parameters``): what the
    loader builds the groups from. ``project`` is the manifest dict or its
    path."""
    if isinstance(project, str):
        project_path = project_path or project
        project = load_config(project)
    library = load_config(resolve_library_path(project, project_path, library_path))
    return site_parameters.merge_library(library, project)


def _resolve_initial_biomass_range(*sources):
    """Resolve an (min, max) initial-biomass range from one or more dict sources.

    Sources are checked in the given order; the first source that provides any
    biomass information wins. Schema: ``initial_biomass_min`` and
    ``initial_biomass_max`` (both non-negative ints; max >= min).
    Returns ``(min, max)`` as floats, or ``(None, None)`` if no source provides
    a value.
    """
    def _as_num(v):
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    for src in sources:
        if not isinstance(src, dict):
            continue
        mn = _as_num(src.get("initial_biomass_min"))
        mx = _as_num(src.get("initial_biomass_max"))
        if mn is not None or mx is not None:
            if mn is None:
                mn = mx
            if mx is None:
                mx = mn
            if mx < mn:
                mn, mx = mx, mn
            return mn, mx
    return None, None


def _sample_total_biomass(min_b, max_b, rng):
    """Sample an initial total biomass from [min_b, max_b], log-uniformly.

    Section 200: log-uniform, so a range [x/2, 2x] is symmetric about x
    (median x; the linear draw had mean 1.25x and put two thirds of the
    worlds above x). The draw is rounded to whole tonnes, as before. A
    range with a non-positive lower bound falls back to the uniform
    integer draw. If both bounds are None, returns 1000.0 (legacy
    fallback).
    """
    if min_b is None and max_b is None:
        return 1000.0
    if min_b is None:
        min_b = max_b
    if max_b is None:
        max_b = min_b
    lo = int(round(min_b))
    hi = int(round(max_b))
    if lo == hi:
        return float(lo)
    if lo <= 0:
        if rng is not None and hasattr(rng, "integers"):
            return float(rng.integers(lo, hi + 1))
        return float(np.random.randint(lo, hi + 1))
    u = (float(rng.random()) if rng is not None and hasattr(rng, "random")
         else float(np.random.random()))
    value = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    return float(min(hi, max(lo, int(round(value)))))

def _refuse_unpaid_open_population(sid, spec_defs, inter_defs, active, include_m1,
                                   latitude_deg=None):
    """Sections 250, 306: an FG with ``somatic_production`` (an open
    population, an open pool or any measured gross production) has no
    hand-set fallback - a budget error is an error, not the stored g."""
    spec = (spec_defs or {}).get(sid) or {}
    if spec.get(SOMATIC_KEY) in (None, ""):
        return
    budget = growth_budget(sid, spec_defs, inter_defs, active_predators=active,
                           include_m1=include_m1, latitude_deg=latitude_deg)
    raise ValueError(f"'{sid}': {budget.error if budget is not None else 'no growth budget'}")


def _derive_fg_spawn_seed(base_seed, fg_id):
    """Derive a deterministic, FG-specific spawn seed from a base seed.

    Used so that a generation-wide ``spawn_seed`` produces *different* but
    reproducible per-FG patterns (otherwise every FG would share the same
    Perlin/colony layout). Returns None if ``base_seed`` is None so legacy
    callers keep their previous behaviour.
    """
    if base_seed is None:
        return None
    # Mix base seed and FG id into a 32-bit positive integer. zlib.adler32
    # is cheap and deterministic across Python versions/platforms.
    import zlib
    key = f"{int(base_seed)}::{fg_id}".encode("utf-8")
    return int(zlib.adler32(key)) & 0x7FFFFFFF


def _build_spawn_spec(spawn_cfg, default_seed=None):
    """Bygg en `StrategySpec` från ett YAML `spawn:`-block (eller None).

    Returnerar None om ``spawn_cfg`` saknas / är felaktigt (då används
    legacy-vägen). Mode-fältet defaultar till 'uniform' om enbart `params`
    anges men inget mode — det ger samma utseende som legacy-vägen.
    """
    if not isinstance(spawn_cfg, dict):
        return None
    mode = str(spawn_cfg.get('mode', 'uniform')).strip().lower()
    if not mode:
        return None
    params = {k: v for k, v in spawn_cfg.items() if k not in ('mode', 'seed')}
    seed = spawn_cfg.get('seed', default_seed)
    try:
        return StrategySpec(mode=mode, params=params, seed=seed)
    except Exception:
        return None


def _spawn_biomass_distribution(grid_size, total_b, min_per_cell,
                                allowed_mask=None, rng=None,
                                spawn_spec=None, env_context=None,
                                project_seed=None):
    """Distribute ``total_b`` over the grid.

    Two code paths:

    1. **New strategy-driven path** (when ``spawn_spec`` is not None):
       compute per-cell weights via ``lib.spawn.make_weights`` and allocate
       biomass via ``lib.spawn.distribute_with_floor`` (greedy fill +
       per-cell floor). Keeps the same sum/floor contract as the legacy
       path but supports arbitrary weight strategies (uniform, perlin,
       colony, env_driven).

    2. **Legacy cluster-spawn path** (default, ``spawn_spec is None``):
       random pick of cells, biomass drawn uniformly in
       ``[min_per_cell, remaining]`` until the remainder drops below the
       floor. Preserved bit-for-bit so existing projects without a
       ``spawn:`` block produce identical output.

    Rules (legacy path):
      * Eligible cells are those where ``allowed_mask`` is truthy. If
        ``allowed_mask`` is None, every cell is eligible.
      * Each picked cell receives a biomass drawn uniformly from
        ``[min_per_cell, total_b]`` (or ``min_per_cell .. remaining`` if less
        biomass than ``total_b`` is left). The pick continues until the
        running remainder drops below ``min_per_cell``.
      * Any leftover (< ``min_per_cell``) is merged into one of the already
        seeded cells so total biomass is preserved exactly.
      * If the number of eligible cells is too small to fit
        ``ceil(total_b / total_b)``-many cells while honouring the floor,
        cells are allowed to receive more than ``total_b`` (i.e. the
        remainder is absorbed and the loop exits naturally).
      * When ``min_per_cell`` is 0 or non-positive the function falls back
        to the legacy uniform-Dirichlet spread over all eligible cells.
    """
    # ---- New strategy-driven path -----------------------------------------
    if spawn_spec is not None:
        H, W = grid_size
        if total_b <= 0:
            return np.zeros((H, W), dtype=np.float64)
        ctx = dict(env_context) if env_context else {}
        if allowed_mask is not None and 'allowed_mask' not in ctx:
            ctx['allowed_mask'] = np.asarray(allowed_mask).reshape(H, W).astype(bool)
        weights = make_weights(spawn_spec, (H, W), context=ctx,
                               project_seed=project_seed)
        return distribute_with_floor(weights, float(total_b),
                                     float(min_per_cell),
                                     allowed_mask=ctx.get('allowed_mask'))

    # ---- Legacy cluster-spawn path (unchanged) ----------------------------
    H, W = grid_size
    if rng is None:
        rng = np.random
    initial_b = np.zeros(grid_size, dtype=np.float64)
    if total_b <= 0:
        return initial_b

    # Determine the eligible cell pool.
    if allowed_mask is None:
        flat_idx = np.arange(H * W)
    else:
        mask = np.asarray(allowed_mask).reshape(H, W)
        flat_idx = np.flatnonzero(mask > 0)
        if flat_idx.size == 0:
            # No accessible cell — fall back to the full grid so that biomass
            # never silently vanishes when accessibility is not configured.
            flat_idx = np.arange(H * W)

    # Legacy path: no clustering threshold, spread biomass across the full
    # eligible pool with a uniform Dirichlet-like draw. Preserves prior
    # behaviour for FGs whose min_split_biomass == 0.
    if min_per_cell is None or min_per_cell <= 0:
        if hasattr(rng, "random"):
            draws = rng.random(flat_idx.size)
        else:
            draws = np.random.rand(flat_idx.size)
        draws = (draws / (draws.sum() + 1e-9)) * total_b
        flat = initial_b.reshape(-1)
        flat[flat_idx] = draws
        return initial_b

    # Cluster-spawn path: pick cells one at a time, assign biomass uniformly
    # in [min_per_cell, total_b] (capped at remainder), repeat until the
    # remainder is below the floor; merge the leftover into a seeded cell.
    flat = initial_b.reshape(-1)
    seeded = []
    remaining = float(total_b)
    available = list(flat_idx)
    # `available` is the pool of eligible cells that have not yet received
    # biomass. Picking without replacement keeps the seed cells distinct.
    while remaining >= min_per_cell and available:
        # Random pick from the available pool.
        if hasattr(rng, "integers"):
            i = int(rng.integers(0, len(available)))
        else:
            i = int(np.random.randint(0, len(available)))
        cell = available.pop(i)
        # Draw biomass uniformly in [min_per_cell, min(total_b, remaining)].
        hi = min(float(total_b), remaining)
        # `hi` can equal `min_per_cell` near the end; np.random.uniform is OK
        # with hi == lo, but guard against a tiny numerical underflow.
        if hi <= min_per_cell:
            amount = remaining  # absorb the remainder, exit next iteration
        else:
            if hasattr(rng, "uniform"):
                amount = float(rng.uniform(min_per_cell, hi))
            else:
                amount = float(np.random.uniform(min_per_cell, hi))
        amount = min(amount, remaining)
        flat[cell] = amount
        seeded.append(cell)
        remaining -= amount

    # Edge case: no seed could be placed (e.g. total_b < min_per_cell). Put
    # all biomass into a single random eligible cell so it isn't lost. This
    # also allows the cell to exceed ``total_b`` if needed — see spec point 3.
    if not seeded:
        if hasattr(rng, "integers"):
            i = int(rng.integers(0, flat_idx.size))
        else:
            i = int(np.random.randint(0, flat_idx.size))
        flat[flat_idx[i]] = float(total_b)
        return initial_b

    # Merge leftover (< min_per_cell) into a randomly chosen seeded cell.
    if remaining > 0:
        if hasattr(rng, "integers"):
            j = int(rng.integers(0, len(seeded)))
        else:
            j = int(np.random.randint(0, len(seeded)))
        flat[seeded[j]] += remaining

    return initial_b


def _with_relocation_tau(sid, params, tick_hours):
    """Section 276: ``relocation_tau``, the share of this run's tick a
    one-cell move takes, from the library's tick-independent
    ``relocation_speed`` (``lib/world/relocation.py``). A copy of
    ``params`` when the key is set; unchanged (tau 1) otherwise."""
    if params.get(relocation.SPEED_KEY) in (None, ""):
        return params
    out = dict(params)
    out[relocation.TAU_KEY] = relocation.tau(
        params[relocation.SPEED_KEY], tick_hours, f"'{sid}' {relocation.SPEED_KEY}")
    return out


def setup_full_mareld_mvp(library_path='fgconfig/fg_library.yaml', grid_size=(60, 60), seed=None, spawn_seed=None,
                          allowed_mask=None, library_config=None,
                          tick_hours=LIBRARY_TICK_HOURS,
                          apply_natural_mortality=True, site_project=MARELD_SITE_PROJECT):
    """Every library group, without a project's start biomasses or impacts.

    Section 375: the library holds biology only, so the groups take their
    site values (outside exchange, recruit import, spawning in the box, ...)
    from ``site_project``, by default the repository's Mareld manifest - the
    box this world has always been; ``None`` builds them without any (closed
    groups, no spawning in a box)."""
    lib = library_config if library_config is not None else load_config(library_path)
    if site_project and os.path.isfile(site_project):
        lib = site_parameters.merge_library(lib, load_config(site_project))
    spec_defs = lib['species_definitions']
    inter_defs = lib['interaction_definitions']

    rng = np.random.default_rng(seed) if seed is not None else np.random
    spawn_rng_base = spawn_seed if spawn_seed is not None else seed
    spawn_allowed_mask = None
    if allowed_mask is not None:
        spawn_allowed_mask = np.asarray(allowed_mask).reshape(grid_size).astype(bool)

    # Topo-sort FG ids by env_driven refs so dependencies spawn first.
    _all_ids = list(spec_defs.keys())
    _id_set = set(_all_ids)
    _deps = {sid: [] for sid in _all_ids}
    for sid in _all_ids:
        cfg = spec_defs[sid].get('spawn') if isinstance(spec_defs[sid], dict) else None
        if not isinstance(cfg, dict):
            continue
        if str(cfg.get('mode', '')).strip().lower() != 'env_driven':
            continue
        for ref in (cfg.get('refs') or []):
            if isinstance(ref, dict):
                name = ref.get('name')
                if name and name in _id_set and name != sid:
                    _deps[sid].append(name)
    _remaining = list(_all_ids)
    _ordered = []
    _done = set()
    _safety = 0
    while _remaining and _safety < len(_all_ids) + 5:
        _safety += 1
        progressed = False
        nxt = []
        for sid in _remaining:
            if all(d in _done for d in _deps[sid]):
                _ordered.append(sid); _done.add(sid); progressed = True
            else:
                nxt.append(sid)
        _remaining = nxt
        if not progressed:
            _ordered.extend(_remaining); break

    env_fields = {}
    # Section 207: no project on this path, so no depth map and no
    # baseline maps - an equilibrium spawn is the scalar-K pattern.
    _, habitat_maps = habitat.build(None, None, lib, grid_size, _ordered)
    fgs = {}
    for sid in _ordered:
        specs = spec_defs[sid]
        # Merge specs with interaction data
        params = specs.copy()
        params['interaction'] = {}
        params['menu'] = []
        
        # Find interactions for this species
        for iid, idef in inter_defs.items():
            if iid.startswith(f"{sid}_preys_on_"):
                prey_id = iid.replace(f"{sid}_preys_on_", "")
                if idef.get('preys_on', False):
                    params['menu'].append(prey_id)
                    params['interaction'][iid] = idef
            elif iid.startswith(f"{sid}_impacted_by_"):
                if 'impact' not in params: params['impact'] = {}
                impact_id = iid.replace(f"{sid}_impacted_by_", "")
                params['impact'][impact_id] = idef

        # growth_rate is derived from r_max, natural_mortality and the
        # checked predation pairs (lib/world/growth_budget.py). Every
        # library FG counts as present on this library-only path. With
        # natural mortality off (``--mortality off``) M1 is not applied by
        # the tick, so it is not paid for in the growth term either.
        _g = derived_growth_rate(sid, spec_defs, inter_defs,
                                 active_predators=_ordered,
                                 include_m1=apply_natural_mortality)
        if _g is not None:
            params['growth_rate'] = _g
        else:
            _refuse_unpaid_open_population(sid, spec_defs, inter_defs, _ordered,
                                           apply_natural_mortality)
        if open_pool.is_open(params) and not params.get('is_decision_maker', False):
            # Section 245: the exchange must hold the open pool (an NDM;
            # a migrating DM's growth is food-limited, section 246).
            _err = open_pool.stability_error(
                params.get('growth_rate'), params.get(open_pool.RATE_KEY), sid)
            if _err:
                raise ValueError(_err)
        # Section 185: the regional logistic loss, derived like growth_rate
        # and kept out of it.
        _c = capacity_loss_rate(params)
        if _c is not None:
            params['capacity_loss_rate'] = _c

        # fg_library.yaml is calibrated at LIBRARY_TICK_HOURS and is never
        # rewritten for a run: a different --tick-length is converted here,
        # in memory, every time. A 6 h run short-circuits and is
        # bit-identical to not calling this at all. Section 106.
        params, _tick_changes = rescale_species(params, tick_hours)
        params = _with_relocation_tau(sid, params, tick_hours)
        fg = FunctionalGroup(sid, params)

        # Initial total biomass: prefer library range (min/max or legacy scalar),
        # fallback to 1000. Sampled fresh on each call so spatial layouts vary.
        min_b, max_b = _resolve_initial_biomass_range(specs)
        sample_rng = rng if seed is not None else None
        total_b = _sample_total_biomass(min_b, max_b, sample_rng)

        # Cluster-aware spawn: enforce a per-cell floor of
        # 5 * min_split_biomass (kg -> tonnes already applied inside
        # FG.__init__) so newly spawned cells start safely above the
        # sub-threshold mask. For FGs with min_split == 0 this collapses
        # to the legacy uniform spread.
        min_per_cell = (float(getattr(fg, 'spawn_floor_units', 5.0))
                        * float(getattr(fg, 'min_split_biomass', 0.0)))
        # Opt-in: if the species defines a ``spawn:`` block (mode + params),
        # use the new strategy-driven path; otherwise fall back to the
        # legacy cluster-spawn so existing projects are bit-for-bit
        # preserved.
        fg_spawn_seed = _derive_fg_spawn_seed(spawn_rng_base, sid)
        spawn_spec = _build_spawn_spec(params.get('spawn'), default_seed=fg_spawn_seed)
        spawn_rng = (np.random.default_rng(fg_spawn_seed)
                     if (spawn_seed is not None and fg_spawn_seed is not None)
                     else rng)
        initial_b = _spawn_biomass_distribution(
            grid_size, total_b, min_per_cell,
            allowed_mask=spawn_allowed_mask, rng=spawn_rng,
            spawn_spec=spawn_spec, project_seed=fg_spawn_seed,
            # No ``biomass_scale`` here on purpose: this library-only path
            # has no project reference grid, so ``total_b`` is NOT scaled
            # by area either. Colony counts must track whatever the biomass
            # does, and here both stay at their library values.
            env_context={'env_fields': env_fields, 'allowed_mask': spawn_allowed_mask,
                         'equilibrium': habitat_maps.get(sid, {}).get('equilibrium')})
        env_fields[sid] = np.asarray(initial_b, dtype=np.float64)
        fg.equilibrium_map = habitat_maps.get(sid, {}).get('equilibrium')
        fg.outside_weight_map = habitat_maps.get(sid, {}).get('outside_weight')
        fg.outside_weight_months = habitat_maps.get(sid, {}).get('outside_weight_months')
        fg.recruit_weight_map = habitat_maps.get(sid, {}).get('recruit_weight')
        fg.outside_entry_weight_map = habitat_maps.get(sid, {}).get('outside_entry_weight')
        fg.descend_move_mask = habitat_maps.get(sid, {}).get('descend_mask')
        fg.initialize_state(grid_size, initial_biomass=initial_b)
        fgs[sid] = fg
        
    return fgs

def _resolve_inference_initial_biomass(*sources):
    """Read fixed inference initial biomass (ton) from the first source that has it.

    Schema: ``inference_initial_biomass`` (non-negative number). Returns float or None.
    """
    for src in sources:
        if not isinstance(src, dict):
            continue
        v = src.get("inference_initial_biomass")
        if v is None or v == "":
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f < 0:
            continue
        return f
    return None


def compute_inference_b0_defaults(project_path, grid_size):
    """Return ``{fg_id: b0_default_in_tonnes}`` for every active FG in the
    project, beräknat på exakt samma sätt som :func:`load_project_config`
    gör i ``mode='inference'``:

        b0_default = max(inference_initial_biomass * biomass_scale, 1.0)

    där ``biomass_scale = (H*W) / (ref_H * ref_W)`` med referens-griden
    läst från ``project_metadata.reference_grid_{width,height}``.

    Muted FGs och FGs utan ``inference_initial_biomass`` (eller 0) utelämnas.
    Används av visualiseraren (``--visual``) för att initiera b0-slidrarna
    så slider-rangen ``[0, 4 * b0_default]`` matchar exakt det b0-värde
    en probe/inference-rollout faktiskt startar på vid mittposition.
    """
    if not project_path:
        return {}
    project = load_config(project_path)
    pmeta = project.get('project_metadata', {}) or {}
    _MIN_REF = 3
    def _as_pos_int(v, default):
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return default
        return _MIN_REF if iv < _MIN_REF else iv
    ref_w = _as_pos_int(pmeta.get('reference_grid_width'), 60)
    ref_h = _as_pos_int(pmeta.get('reference_grid_height'), 60)
    H_act, W_act = int(grid_size[0]), int(grid_size[1])
    ref_cells = ref_w * ref_h
    act_cells = H_act * W_act
    biomass_scale = (act_cells / ref_cells) if ref_cells > 0 else 1.0
    out = {}
    for key in ('decision_makers', 'non_decision_makers', 'functional_groups'):
        for fg in project.get(key, []) or []:
            if not isinstance(fg, dict) or fg.get('muted'):
                continue
            gid = fg.get('group_id')
            if not gid:
                continue
            fixed = _resolve_inference_initial_biomass(fg)
            if fixed is None or fixed <= 0.0:
                continue
            out[gid] = max(float(fixed) * biomass_scale, 1.0)
    return out


def load_impact_spawn_specs(project_path):
    """Return ``{impact_id: StrategySpec}`` for impacts that declare a
    ``spawn:`` block in the project file.

    Impacts without a ``spawn:`` block — or with an empty / uniform block
    without explicit parameters — are omitted. The caller (``train.py``
    ``_sample_impact_maps``) treats those as legacy i.i.d. uniform sampling
    in ``[value_min, value_max]``. Muted impacts are skipped.
    """
    project = load_config(project_path)
    out = {}
    for iv in project.get('impact_variables', []) or []:
        if not isinstance(iv, dict) or iv.get('muted'):
            continue
        iid = iv.get('impact_id')
        if not iid:
            continue
        spawn_cfg = iv.get('spawn')
        if not isinstance(spawn_cfg, dict):
            continue
        spec = _build_spawn_spec(spawn_cfg, default_seed=None)
        if spec is not None:
            out[iid] = spec
    return out


def _as_nonnegative_float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f >= 0 else None


def project_impact_ranges(project):
    """Return ``{impact_id: (vmin, vmax)}`` for the active impacts.

    Read from the project's impact_variables entries: schema
    ``value_min`` / ``value_max``. Missing/invalid values fall back to
    (0.0, 0.0) so the resulting map is a zero field (preserving previous
    behaviour for unconfigured impacts). Muted impacts are skipped.
    """
    impact_ranges = {}
    for iv in (project or {}).get('impact_variables', []) or []:
        if not isinstance(iv, dict) or iv.get('muted'):
            continue
        iid = iv.get('impact_id')
        if not iid:
            continue
        vmin = _as_nonnegative_float(iv.get('value_min'))
        vmax = _as_nonnegative_float(iv.get('value_max'))
        if vmin is None and vmax is None:
            vmin, vmax = 0.0, 0.0
        elif vmin is None:
            vmin = vmax
        elif vmax is None:
            vmax = vmin
        if vmax < vmin:
            vmin, vmax = vmax, vmin
        impact_ranges[iid] = (vmin, vmax)
    return impact_ranges


def impact_observed_by(project):
    """``{impact_id: set of DM ids, or None}`` of the active observable impacts.

    Section 300: ``observed_by`` on an ``impact_variables`` entry lists the
    decision makers that observe the impact; None (no list) is every DM.
    Refuses an id that is not an active decision maker of the project, an
    empty list, and the key on an impact that is not observable.
    """
    dms = {fg.get('group_id') for fg in (project.get('decision_makers') or [])
           if isinstance(fg, dict) and not fg.get('muted')}
    out = {}
    for iv in project.get('impact_variables', []) or []:
        if not isinstance(iv, dict) or iv.get('muted'):
            continue
        listed = iv.get('observed_by')
        if listed is None:
            if iv.get('observable'):
                out[iv['impact_id']] = None
            continue
        if not iv.get('observable'):
            raise ValueError(f"{iv['impact_id']}: observed_by needs observable: true (section 300)")
        if isinstance(listed, str):
            listed = [listed]
        listed = [str(x) for x in listed]
        if not listed:
            raise ValueError(f"{iv['impact_id']}: observed_by is empty (section 300)")
        unknown = [x for x in listed if x not in dms]
        if unknown:
            raise ValueError(f"{iv['impact_id']}: observed_by names {unknown}, not active "
                             "decision makers of the project (section 300)")
        out[iv['impact_id']] = set(listed)
    return out


def resolve_window(window, grid_size, box):
    """Section 354: None, or the Window of ``grid_size`` in ``box`` that
    ``window`` (a Window or a ``(row, col)`` offset) names."""
    if window is None:
        return None
    from lib.world import window as window_module
    if isinstance(window, window_module.Window):
        resolved = window
    else:
        row, col = window
        resolved = window_module.make(row, col, grid_size, box)
    if resolved.shape != tuple(int(v) for v in grid_size) or resolved.box != tuple(box):
        raise ValueError(f"window {resolved.shape} in {resolved.box} does not match the grid "
                         f"{tuple(grid_size)} in the reference grid {tuple(box)}")
    return resolved


def load_project_config(project_path, library_path='fgconfig/fg_library.yaml', grid_size=(60, 60), seed=None, mode='train',
                        spawn_seed=None, allowed_mask=None, project_config=None, library_config=None,
                        tick_hours=LIBRARY_TICK_HOURS, apply_natural_mortality=True,
                        window=None):
    """Load a project config and build its FunctionalGroups.

    ``window`` (section 354; a ``lib.world.window.Window`` or a ``(row,
    col)`` offset into the reference grid): the world is the block of the
    box at that offset, ``grid_size`` cells, every map built on the box
    and cut, each group's start total the window's share of the box
    total (its fixed start pattern's share, else the area share).

    ``spawn_seed`` (optional) controls the per-cell biomass distribution
    independently of ``seed`` (which drives total-biomass / energy sampling).
    When set, every FG's spawn map is fully determined by ``(spawn_seed,
    fg_id)`` — used by ``train.py`` to share *identical* biomass maps across
    all deltas/workers within one generation. When ``None``, falls back to
    ``seed`` so each rollout gets its own spawn layout.

    ``apply_natural_mortality`` must match the environment's flag: with
    ``False`` (``--mortality off``) the derived growth_rate leaves M1 out,
    since the tick will not apply it (lib/world/growth_budget.py).
    """
    project = project_config if project_config is not None else load_config(project_path)
    rng = np.random.default_rng(seed) if seed is not None else None
    # Spawn RNG base: spawn_seed overrides seed for the spatial layout, so
    # that a whole generation can share one map even though individual
    # rollouts still vary in total biomass / starting energy via ``seed``.
    spawn_rng_base = spawn_seed if spawn_seed is not None else seed
    spawn_allowed_mask = None
    if allowed_mask is not None:
        spawn_allowed_mask = np.asarray(allowed_mask).reshape(grid_size).astype(bool)
    if library_config is None:
        library_path = resolve_library_path(project, project_path, library_path)
    lib = library_config if library_config is not None else load_config(library_path)
    # Section 375: the project's site values (outside exchange, recruit
    # import, spawning in the box, ...) laid over the library's biology.
    lib = site_parameters.merge_library(lib, project)
    spec_defs = lib['species_definitions']
    inter_defs = lib['interaction_definitions']

    # Daylight calendar (section 137): None unless the manifest enables
    # it, in which case every FG carries the same ``params['daylight']``
    # and the env builds its light tables from it. The random start day
    # is drawn like the spawn map - from ``spawn_seed`` when given - so
    # every delta of an ARS generation sees the same season (CRN).
    daylight_cfg = None
    daylight_settings = daylight.parse_settings(project, mode=mode)
    if daylight_settings is not None:
        if spawn_rng_base is not None:
            daylight_rng = np.random.default_rng(
                _derive_fg_spawn_seed(spawn_rng_base, '__daylight__'))
        else:
            daylight_rng = rng
        daylight_cfg = daylight.runtime_config(
            daylight_settings, tick_hours, rng=daylight_rng)
    # Water temperature (section 143): rides on the daylight calendar,
    # so parse_settings refuses an enabled block without it.
    temperature_settings = temperature.parse_settings(project)
    # Section 403: the decision makers' water-temperature observation.
    temp_obs_settings = temperature_observation.parse_settings(project)
    # Nutrient pool of light-limited producers (section 172): reads the
    # daylight light climate's mixed-layer depths, so parse_settings
    # refuses an enabled block without it.
    nutrient_cfg = nutrients.runtime_config(
        nutrients.parse_settings(project), tick_hours)

    # Support both the new split (decision_makers / non_decision_makers) and the
    # legacy unified functional_groups list for backward compatibility.
    # Also retain per-FG project overrides (e.g. initial_biomass).
    project_fg_ids = []
    project_fg_overrides = {}
    for key in ('decision_makers', 'non_decision_makers', 'functional_groups'):
        for fg in project.get(key, []) or []:
            if not isinstance(fg, dict):
                continue
            # Skip muted FGs: they're soft-deleted and must be invisible to
            # the simulation, while their YAML configuration is preserved so
            # the user can quickly unmute them later.
            if fg.get('muted'):
                continue
            gid = fg.get('group_id')
            if gid and gid not in project_fg_ids:
                project_fg_ids.append(gid)
                project_fg_overrides[gid] = fg
    # Likewise, muted impact variables are dropped from the active set.
    impact_vars = [iv['impact_id'] for iv in project.get('impact_variables', [])
                   if isinstance(iv, dict) and not iv.get('muted')]
    # Subset of impact_vars that the policy network observes as input layers
    # (one channel per observable impact). Order matches ``impact_vars`` to
    # keep the observation channel layout deterministic across runs.
    observable_impact_vars = [
        iv['impact_id'] for iv in project.get('impact_variables', [])
        if isinstance(iv, dict) and not iv.get('muted') and iv.get('observable')
    ]
    # Section 300: an observable impact may name the decision makers that
    # observe it (``observed_by``; absent = every DM). The channel layout
    # stays the same for every DM; the others read it as zero.
    impact_observers = impact_observed_by(project)

    # Reference-grid scaling: biomass values entered in the FG editor and the
    # Inference tab are defined relative to a reference grid (Rx x Ry cells)
    # stored under project_metadata.reference_grid_{width,height}. When the
    # actual runtime grid (grid_size = (H, W)) differs in cell count, all
    # initial biomass values (training range min/max and inference fixed
    # value) are scaled linearly by (H*W) / (Ry*Rx). A hard floor of 1 ton
    # applies to the scaled lower bound and to the scaled inference value so
    # tiny grids never produce zero-biomass spawns. The reference defaults
    # to 60 x 60 (the historical mareld2 grid) when unspecified.
    pmeta = project.get('project_metadata', {}) or {}
    # Runtime floor: reference grid must be at least 3x3 (matches the
    # live-validation rule in fgconfig). Sub-floor values from legacy /
    # hand-edited project files are rounded up so downstream scaling math
    # is always well-defined.
    _MIN_REF = 3
    def _as_pos_int(v, default):
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return default
        if iv < _MIN_REF:
            return _MIN_REF
        return iv
    ref_w = _as_pos_int(pmeta.get('reference_grid_width'), 60)
    ref_h = _as_pos_int(pmeta.get('reference_grid_height'), 60)
    H_act, W_act = int(grid_size[0]), int(grid_size[1])
    ref_cells = ref_w * ref_h
    act_cells = H_act * W_act
    biomass_scale = (act_cells / ref_cells) if ref_cells > 0 else 1.0
    window = resolve_window(window, grid_size, (ref_h, ref_w))

    impact_ranges = project_impact_ranges(project)

    # ------------------------------------------------------------------
    # Topological ordering of spawn for env_driven refs
    # ------------------------------------------------------------------
    # Some FGs may declare spawn mode=env_driven and reference other FGs
    # via ``refs: [{name: <other_fg_id>, ...}]`` (e.g. zooplankton following
    # phytoplankton). Those references are resolved at runtime by exposing
    # the dependency's *already spawned* biomass map under
    # ``context['env_fields'][<name>]``. To make this work we must spawn
    # the dependency before the dependant. Below we build the dependency
    # graph (only on currently active FGs) and topologically sort it.
    # Cycles and missing references fall back to the project's declared
    # order with the missing refs silently ignored by ``weights_env_driven``.
    def _spawn_cfg_for(sid):
        ovr = project_fg_overrides.get(sid, {}) if isinstance(
            project_fg_overrides.get(sid, {}), dict) else {}
        cfg = ovr.get('spawn') if isinstance(ovr, dict) else None
        if cfg is None:
            cfg = spec_defs.get(sid, {}).get('spawn')
        return cfg if isinstance(cfg, dict) else None

    _active_set = set(project_fg_ids)
    _deps = {sid: [] for sid in project_fg_ids}
    for sid in project_fg_ids:
        cfg = _spawn_cfg_for(sid)
        if not cfg:
            continue
        if str(cfg.get('mode', '')).strip().lower() != 'env_driven':
            continue
        for ref in (cfg.get('refs') or []):
            if not isinstance(ref, dict):
                continue
            name = ref.get('name')
            if name and name in _active_set and name != sid:
                _deps[sid].append(name)

    # Kahn's algorithm: stable topo-sort preserving the original FG order
    # for ties so non-env_driven FGs keep their legacy spawn order.
    _remaining = list(project_fg_ids)
    _spawn_order = []
    _spawned_set = set()
    _safety = 0
    while _remaining and _safety < len(project_fg_ids) + 5:
        _safety += 1
        progressed = False
        new_remaining = []
        for sid in _remaining:
            if all(d in _spawned_set for d in _deps.get(sid, [])):
                _spawn_order.append(sid)
                _spawned_set.add(sid)
                progressed = True
            else:
                new_remaining.append(sid)
        _remaining = new_remaining
        if not progressed:
            # Cycle detected: append the rest in declared order so the
            # simulation still runs; env_driven refs that aren't satisfied
            # yet will simply be ignored by weights_env_driven.
            _spawn_order.extend(_remaining)
            break

    # Accumulator: env_fields[<fg_id>] -> (H, W) initial biomass array.
    # Passed into _spawn_biomass_distribution via env_context so that
    # env_driven strategies can use it via context['env_fields'][name].
    env_fields = {}
    # Section 207: the manifest's depth map (also the spawn reference
    # field ``depth``) and the depth habitat of the groups with a
    # capacity table or the equilibrium spawn.
    depth_field, habitat_maps = habitat.build(
        project, project_path, lib, grid_size, project_fg_ids,
        overrides=project_fg_overrides, window=window)
    # Section 354: the pairs' depth access is normalised on the box.
    pair_depth_field = (depth_field if window is None else
                        habitat.load_depth_map(project, project_path, window.box))
    if depth_field is not None:
        env_fields['depth'] = depth_field
    # Section 311: the decision makers' bed-depth observation.
    depth_obs_settings = depth_observation.parse_settings(project)
    depth_observation.check(depth_obs_settings, depth_field, spec_defs, None)
    temperature_observation.check(temp_obs_settings, temperature_settings, spec_defs)
    depth_obs_field = (depth_observation.observation_field(depth_field)
                       if depth_obs_settings is not None else None)

    fgs = {}
    for sid in _spawn_order:
        if sid not in spec_defs:
            continue
            
        specs = spec_defs[sid]
        params = specs.copy()
        params['interaction'] = {}
        params['menu'] = []
        
        active_fg_set = set(project_fg_ids)
        active_impact_set = set(impact_vars)
        # Observability: list of FG ids that this DM can see in its input
        # space. Built from interaction_definitions entries of the form
        # ``{sid}_observes_{other_id}`` with ``observes: True``. Observed FGs
        # that are muted are intentionally KEPT in the list (the policy still
        # gets an input slot for them, fed with 0 at runtime — see
        # EcosystemEnvironment.build_static_caches). If no observability
        # entries exist for this sid (legacy projects), we fall back to "see
        # everything" for backward compatibility.
        observes_list = []
        observes_seen_any = False
        for iid, idef in inter_defs.items():
            if iid.startswith(f"{sid}_preys_on_"):
                prey_id = iid.replace(f"{sid}_preys_on_", "")
                # Skip predation relations whose prey is muted (or absent).
                if prey_id not in active_fg_set:
                    continue
                if idef.get('preys_on', False):
                    params['menu'].append(prey_id)
                    # Section 245: a pair's depth table becomes its per-cell
                    # multiplier on a (equal-cell mean 1) on this depth map.
                    depth_mult = habitat.pair_depth_map(idef, pair_depth_field, iid)
                    if depth_mult is not None and window is not None:
                        depth_mult = window.crop(depth_mult)
                    if depth_mult is not None:
                        idef = dict(idef, _depth_access_map=depth_mult)
                    params['interaction'][iid] = idef
            elif iid.startswith(f"{sid}_observes_"):
                obs_id = iid.replace(f"{sid}_observes_", "")
                # Track that at least one observability entry exists for sid,
                # so we know to use the explicit list instead of the
                # see-everything fallback.
                if 'observes' in idef:
                    observes_seen_any = True
                if idef.get('observes', False):
                    observes_list.append(obs_id)
                    # Section 273: the pair's weight on the neighbour cells
                    # (reading B; absent = 1, today's full view).
                    nw = idef.get('neighbour_weight')
                    if nw is not None:
                        nw = float(nw)
                        if not 0.0 <= nw <= 1.0:
                            raise ValueError(
                                f"{iid}: neighbour_weight must be in [0, 1], got {nw}")
                        params.setdefault('neighbour_weight', {})[obs_id] = nw
                    # Section 275: encounter components per region (reading B
                    # in the own cell and the neighbours, design.md 5).
                    enc = _encounter_entry(iid, idef, tick_hours)
                    if enc is not None:
                        if nw is not None:
                            raise ValueError(
                                f"{iid}: neighbour_weight (section 273) and the "
                                "encounter components (section 275) exclude each other")
                        params.setdefault('encounter', {})[obs_id] = enc
            elif iid.startswith(f"{sid}_impacted_by_"):
                impact_id = iid.replace(f"{sid}_impacted_by_", "")
                # Skip impacts that are muted or not in the project.
                if impact_id not in active_impact_set:
                    continue
                if 'impact' not in params: params['impact'] = {}
                params['impact'][impact_id] = idef
        params['observes'] = observes_list if observes_seen_any else None
        params['unobserved_impacts'] = [
            impact_id for impact_id in observable_impact_vars
            if impact_observers.get(impact_id) is not None
            and sid not in impact_observers[impact_id]]

        # growth_rate is derived from r_max, natural_mortality and the
        # checked predation pairs whose predator is active in THIS project
        # (muted FGs are absent, so their predation share is not paid for).
        # See lib/world/growth_budget.py.
        # Section 271: a reserve set point runs on the site's daylight
        # calendar, so the budget's s* needs the latitude (inert without).
        _lat = (daylight_settings["latitude_deg"]
                if daylight_settings is not None else None)
        _g = derived_growth_rate(sid, spec_defs, inter_defs,
                                 active_predators=project_fg_ids,
                                 include_m1=apply_natural_mortality,
                                 latitude_deg=_lat)
        if _g is not None:
            params['growth_rate'] = _g
        else:
            _refuse_unpaid_open_population(sid, spec_defs, inter_defs, project_fg_ids,
                                           apply_natural_mortality, _lat)
        if open_pool.is_open(params) and not params.get('is_decision_maker', False):
            # Section 245: the exchange must hold the open pool (an NDM;
            # a migrating DM's growth is food-limited, section 246).
            _err = open_pool.stability_error(
                params.get('growth_rate'), params.get(open_pool.RATE_KEY), sid)
            if _err:
                raise ValueError(_err)
        # Section 185: the regional logistic loss, derived like growth_rate
        # and kept out of it.
        _c = capacity_loss_rate(params)
        if _c is not None:
            params['capacity_loss_rate'] = _c

        # fg_library.yaml is calibrated at LIBRARY_TICK_HOURS and is never
        # rewritten for a run: a different --tick-length is converted here,
        # in memory, every time. A 6 h run short-circuits and is
        # bit-identical to not calling this at all. Section 106.
        params, _tick_changes = rescale_species(params, tick_hours)
        params = _with_relocation_tau(sid, params, tick_hours)
        if daylight_cfg is not None:
            params['daylight'] = dict(daylight_cfg)
        if nutrient_cfg is not None:
            params['nutrients'] = dict(nutrient_cfg)
        if temperature_settings is not None:
            temperature_cfg = temperature.runtime_config(
                temperature_settings, sid)
            if (not params.get('is_decision_maker', False)
                    and params.get('grazing_q10') not in (None, "", 0, 0.0)):
                # A grazing non decision maker (section 177) reads its
                # layer's temperatures for its Q10.
                if temperature_cfg is None:
                    raise ValueError(
                        f"'{sid}' has grazing_q10 but no layer in "
                        "simulation_settings.temperature.group_layers "
                        "(section 177)")
                params['temperature'] = temperature_cfg
            if temperature.species_settings(params) is not None:
                if not params.get('is_decision_maker', False):
                    raise ValueError(
                        f"'{sid}' has metabolism_q10 but is not a decision "
                        "maker: only decision makers pay a metabolism "
                        "(section 143)")
                if temperature_cfg is None:
                    raise ValueError(
                        f"'{sid}' has metabolism_q10 but no layer in "
                        "simulation_settings.temperature.group_layers "
                        "(section 143)")
                params['temperature'] = temperature_cfg
            if temperature.ingestion_q10(params) is not None:
                # Section 181: Q10 on a decision maker's whole intake.
                if not params.get('is_decision_maker', False):
                    raise ValueError(
                        f"'{sid}' has ingestion_q10 but is not a decision "
                        "maker; a grazing non decision maker uses "
                        "grazing_q10 (section 181)")
                if temperature_cfg is None:
                    raise ValueError(
                        f"'{sid}' has ingestion_q10 but no layer in "
                        "simulation_settings.temperature.group_layers "
                        "(section 181)")
                params['temperature'] = temperature_cfg
            if temperature.growth_q10(params) is not None:
                # Section 183: Q10 on a decision maker's growth rate.
                if not params.get('is_decision_maker', False):
                    raise ValueError(
                        f"'{sid}' has growth_q10 but is not a decision "
                        "maker (section 183)")
                if temperature_cfg is None:
                    raise ValueError(
                        f"'{sid}' has growth_q10 but no layer in "
                        "simulation_settings.temperature.group_layers "
                        "(section 183)")
                params['temperature'] = temperature_cfg
        if temp_obs_settings is not None and params.get('is_decision_maker', False):
            # Section 403: one slot, the own layer's temperature.
            observed = temperature_observation.observer_config(
                temp_obs_settings, sid,
                temperature.runtime_config(temperature_settings, sid))
            if observed is not None:
                params['temperature_obs'] = observed
        if (capacity_loss_rate(params) is not None
                and not params.get('is_decision_maker', False)):
            raise ValueError(
                f"'{sid}' has regional_carrying_capacity but is not a "
                "decision maker (section 185)")
        law = growth_law(params)
        if law is not None:
            # Sections 184, 244: growth only while fed (income or material).
            key = ("income_growth_kappa" if law[0] == "income"
                   else "material_growth_share")
            if not params.get('is_decision_maker', False):
                raise ValueError(
                    f"'{sid}' has {key} but is not a "
                    "decision maker (sections 184, 244)")
            if temperature.growth_q10(params) is not None:
                raise ValueError(
                    f"'{sid}' has both {key} and growth_q10; "
                    "a fed-only growth law does not carry a growth Q10 "
                    "(sections 184, 244)")
            if (law[2] != 12.0
                    and not float(params.get('r_max', 0.0) or 0.0) > 0.0
                    and not open_pool.is_open(params)):     # 246: derived with r_max 0
                raise ValueError(
                    f"'{sid}' has feeding_season_months but no r_max; the "
                    "season sizes a DERIVED growth rate (section 184)")
            if not float(params.get('starve_rate', 0.0) or 0.0) > 0.0:
                raise ValueError(
                    f"'{sid}' has {key} but no starve_rate; "
                    "the fallback would starve at the season-sized growth "
                    "rate (sections 184, 244)")
        fg = FunctionalGroup(sid, params)

        # Initial total biomass: per-project override range > library range >
        # 1000 fallback. The actual scalar `total_b` is sampled uniformly from
        # [min, max] on every call so each spatial layout varies even when the
        # configured range is unchanged.
        override = project_fg_overrides.get(sid, {})
        # Section 354: in a window the total is the window's share of the
        # box total - the share of the group's fixed start pattern where it
        # has one (the equilibrium spawns), else the area share.
        total_scale = biomass_scale
        if window is not None:
            share = habitat_maps.get(sid, {}).get('window_share')
            if share is not None:
                total_scale = (window.box[0] * window.box[1] / ref_cells) * share
        fg.total_scale = total_scale
        # Section 354: the env keeps the box normalisation of the window's
        # maps (open_pool.build_tables, stages) instead of renormalising.
        fg.window_entry = window is not None
        if mode == 'inference':
            # Inference uses the per-FG fixed value entered in the FG config
            # tool's "Inference" tab. No random sampling: the exact value is
            # spread spatially. Missing values fall back to 0.0. The value
            # is scaled by the reference-grid factor with a 1-ton floor.
            fixed = _resolve_inference_initial_biomass(override)
            if fixed is None:
                total_b = 0.0
            else:
                scaled = float(fixed) * total_scale
                total_b = max(scaled, 1.0) if float(fixed) > 0 else 0.0
        else:
            min_b, max_b = _resolve_initial_biomass_range(override, specs)
            # When a generation-wide ``spawn_seed`` is supplied, also draw
            # ``total_b`` from a deterministic per-FG RNG so the *whole*
            # biomass map (sum + shape) is identical across rollouts in
            # the generation. Otherwise use ``rng`` (legacy: varies per
            # rollout).
            _tb_rng = (np.random.default_rng(_derive_fg_spawn_seed(spawn_rng_base, sid))
                       if spawn_seed is not None else rng)
            # Scale the training range by the reference-grid factor. The
            # scaled lower bound is clamped to >= 1 ton so degenerate small
            # grids cannot produce zero-biomass spawns.
            if min_b is not None and max_b is not None:
                min_b_s = max(min_b * total_scale, 1.0)
                max_b_s = max(max_b * total_scale, min_b_s)
                total_b = _sample_total_biomass(min_b_s, max_b_s, _tb_rng)
            else:
                total_b = _sample_total_biomass(min_b, max_b, _tb_rng)

        # Cluster-aware spawn (see _spawn_biomass_distribution): per-cell
        # floor = 5 * min_split_biomass pushes spawned cells safely above
        # the sub-threshold mask (which lock-in previously affected
        # seals/porpoises). When an inference/API caller supplies an
        # allowed_mask, spawning is restricted to those cells.
        min_per_cell = (float(getattr(fg, 'spawn_floor_units', 5.0))
                        * float(getattr(fg, 'min_split_biomass', 0.0)))
        # Opt-in strategy-driven spawn: project override > library spec.
        # Missing block on both sides -> legacy cluster-spawn (unchanged).
        spawn_cfg = override.get('spawn') if isinstance(override, dict) else None
        if spawn_cfg is None:
            spawn_cfg = specs.get('spawn')
        # Per-FG sub-seed derived deterministically from (spawn_rng_base,
        # sid). This guarantees that two FGs do not share the exact same
        # Perlin/colony pattern even when they all inherit the same
        # generation-wide ``spawn_seed``.
        fg_spawn_seed = _derive_fg_spawn_seed(spawn_rng_base, sid)
        spawn_spec = _build_spawn_spec(spawn_cfg, default_seed=fg_spawn_seed)
        # When ``spawn_seed`` was supplied we also drive the legacy
        # cluster-spawn RNG from the derived per-FG seed so its random
        # cell picks are identical across rollouts in the generation.
        # Otherwise we keep the shared ``rng`` (legacy behaviour).
        spawn_rng = (np.random.default_rng(fg_spawn_seed)
                     if (spawn_seed is not None and fg_spawn_seed is not None)
                     else rng)
        initial_b = _spawn_biomass_distribution(
            grid_size, total_b, min_per_cell,
            allowed_mask=spawn_allowed_mask, rng=spawn_rng,
            spawn_spec=spawn_spec, project_seed=fg_spawn_seed,
            env_context={'env_fields': env_fields,
                         'allowed_mask': spawn_allowed_mask,
                         # Reference-grid invariance (Section 70). The spawn
                         # strategies scale ``n_colonies`` with this factor,
                         # i.e. with the AREA ratio, exactly as ``total_b``
                         # is scaled above. Without it a smaller grid keeps
                         # the full colony count while sharing a fraction of
                         # the biomass, which collapses peak density per
                         # cell. The key was missing since the mechanism was
                         # written, so ``_apply_grid_scaling`` was dead code.
                         'biomass_scale': biomass_scale,
                         'equilibrium': habitat_maps.get(sid, {}).get('equilibrium')})
        # Expose this FG's freshly spawned biomass map to subsequent FGs
        # (env_driven refs use the already-spawned dependencies).
        env_fields[sid] = np.asarray(initial_b, dtype=np.float64)
        capacity = habitat_maps.get(sid, {}).get('capacity')
        if capacity is not None:
            fg.capacity_map = capacity.astype(np.float32)
        fg.equilibrium_map = habitat_maps.get(sid, {}).get('equilibrium')
        fg.outside_weight_map = habitat_maps.get(sid, {}).get('outside_weight')
        fg.outside_weight_months = habitat_maps.get(sid, {}).get('outside_weight_months')
        fg.recruit_weight_map = habitat_maps.get(sid, {}).get('recruit_weight')
        fg.outside_entry_weight_map = habitat_maps.get(sid, {}).get('outside_entry_weight')
        fg.descend_move_mask = habitat_maps.get(sid, {}).get('descend_mask')
        if (depth_obs_field is not None and fg.is_decision_maker
                and depth_observation.observes(depth_obs_settings, sid)):
            fg.depth_obs_map = depth_obs_field
        # Training draws the start fill per cell around a centre (section 43:
        # u +- 0.3; section 247: the group's field ``start_fill`` on the
        # start day, +- 0.3); inference starts at the centre (0.7 without a
        # table) for reproducible scenario comparisons.
        randomize_energy = (mode == 'train')
        start_day = (daylight_cfg["start_tick"] * daylight_cfg["tick_hours"] / 24.0
                     if daylight_cfg is not None else None)
        fg.initialize_state(grid_size, initial_biomass=initial_b,
                            randomize_energy=randomize_energy, rng=rng,
                            start_day=start_day)
        fgs[sid] = fg

    mark_warmup_reanchor(project, fgs, spec_defs)
    check_spawn_mix(project, spec_defs)
    check_encounter_complete(fgs)
    return fgs, impact_vars, impact_ranges, observable_impact_vars


ENCOUNTER_KEYS = ("encounter_own", "encounter_neighbour")


def _encounter_entry(iid, idef, tick_hours):
    """Section 275: an observation pair's encounter components, validated and
    converted to the run's tick length, or None without them. Both regions
    are required together."""
    present = [k for k in ENCOUNTER_KEYS if idef.get(k) is not None]
    if not present:
        return None
    if len(present) != 2:
        raise ValueError(f"{iid}: encounter_own and encounter_neighbour go together "
                         f"(section 275), only {present[0]} is set")
    entry = {}
    for key, region in (("encounter_own", "own"), ("encounter_neighbour", "neighbour")):
        shares, kappas = encounter.parse_components(idef[key], f"{iid}.{key}")
        if region == "own" and abs(sum(shares) - 1.0) > 1e-6:
            raise ValueError(f"{iid}.encounter_own: the own cell is always entered, "
                             f"the shares must sum to 1 (got {sum(shares):.6f})")
        entry[region] = (shares, encounter.rescale_kappas(kappas, tick_hours,
                                                          LIBRARY_TICK_HOURS))
    return entry


def check_encounter_complete(fgs):
    """Section 275: the encounter rule is one method for every group. Once any
    active observation pair carries it, every observation pair between active
    groups must (self pairs included: they carry the own biomass in the
    neighbours), or the project is refused."""
    if not any(fg.params.get('encounter') for fg in fgs.values()):
        return
    missing = []
    for sid, fg in fgs.items():
        if not fg.params.get('is_decision_maker', False):
            continue
        observed = fg.params.get('observes')
        if observed is None:
            missing.append(f"{sid} (no observation pairs: sees everything)")
            continue
        enc = fg.params.get('encounter') or {}
        for target in [sid] + [t for t in observed if t != sid]:
            if target in fgs and target not in enc:
                missing.append(f"{sid}_observes_{target}")
    if missing:
        raise ValueError(
            "The encounter observation (section 275) applies to every observation "
            "pair once one carries it; missing encounter_own / encounter_neighbour on: "
            + ", ".join(sorted(missing)))


def missing_encounter_pairs(inter_defs, dm_ids, active_ids):
    """Library-level twin of check_encounter_complete for the FG editor: the
    observation pairs that lack the encounter components while another
    observed pair of an active decision maker carries them ([] when none
    does). ``dm_ids`` are the active decision makers, ``active_ids`` every
    active group; the pairs are read as the loader reads them."""
    def carries(idef):
        return isinstance(idef, dict) and any(
            idef.get(k) is not None for k in ENCOUNTER_KEYS)

    active = set(active_ids)
    carried, missing = False, []
    for sid in dm_ids:
        prefix = f"{sid}_observes_"
        pairs = {iid[len(prefix):]: idef for iid, idef in (inter_defs or {}).items()
                 if iid.startswith(prefix) and isinstance(idef, dict)}
        observed = [t for t, idef in pairs.items() if idef.get('observes', False)]
        carried = carried or any(carries(pairs[t]) for t in observed)
        if not any('observes' in idef for idef in pairs.values()):
            missing.append(f"{sid} (no observation pairs: sees everything)")
            continue
        for target in [sid] + [t for t in observed if t != sid]:
            if target in active and not carries(pairs.get(target)):
                missing.append(f"{sid}_observes_{target}")
    return sorted(missing) if carried else []


def warmup_reanchor_ids(project):
    """``simulation_settings.warmup.reanchor`` as a list of group ids."""
    settings = (project or {}).get("simulation_settings") or {}
    block = settings.get("warmup") if isinstance(settings, dict) else None
    if block is None:
        return []
    if not isinstance(block, dict):
        raise ValueError("simulation_settings.warmup must be a mapping")
    ids = block.get("reanchor") or []
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids):
        raise ValueError("simulation_settings.warmup.reanchor must be a list of group ids")
    return list(ids)


def spawn_mix_settings(project):
    """Section 308.9: ``simulation_settings.spawn_mix`` as (share, group
    ids). ``share`` (0-1) is the share of the GPU training worlds in which
    each listed group draws its start pattern from the spawn templates
    (``train_gpu.py --spawn-mix`` overrides it); absent = (0.0, [])."""
    settings = (project or {}).get("simulation_settings") or {}
    block = settings.get("spawn_mix") if isinstance(settings, dict) else None
    if block is None:
        return 0.0, []
    if not isinstance(block, dict):
        raise ValueError("simulation_settings.spawn_mix must be a mapping")
    try:
        share = float(block.get("share", 0.0) or 0.0)
    except (TypeError, ValueError):
        raise ValueError("simulation_settings.spawn_mix.share must be a number in [0, 1]")
    if not 0.0 <= share <= 1.0:
        raise ValueError("simulation_settings.spawn_mix.share must be in [0, 1]")
    ids = block.get("groups") or []
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids):
        raise ValueError("simulation_settings.spawn_mix.groups must be a list of group ids")
    return share, list(ids)


def check_spawn_mix(project, spec_defs):
    """Refuse a malformed ``spawn_mix`` block or an unknown group id."""
    _share, ids = spawn_mix_settings(project)
    unknown = sorted(set(ids) - set(spec_defs))
    if unknown:
        raise ValueError(f"simulation_settings.spawn_mix.groups: unknown groups {unknown}")


def mark_warmup_reanchor(project, fgs, spec_defs):
    """Section 274: mark the groups re-anchored to their start totals after
    a warm-up. An unknown id is an error, a muted group is skipped, and a
    group whose level an outside exchange sets (``outside_density``: an
    open pool or a migrating window) is refused - re-anchoring it would
    restart its relaxation at every scored start."""
    for gid in warmup_reanchor_ids(project):
        if gid not in spec_defs:
            raise ValueError(f"simulation_settings.warmup.reanchor: unknown group {gid!r}")
        fg = fgs.get(gid)
        if fg is None:
            continue
        if getattr(fg, "open_pool", None) is not None:
            raise ValueError(
                f"simulation_settings.warmup.reanchor: {gid} has an outside exchange "
                "(outside_density) that sets its level; it cannot be re-anchored")
        fg.warmup_reanchor = True
