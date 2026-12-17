from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from lib.world import haul_out, nutrients, set_point, spawning, temperature
from lib.world.depth_observation import SLOTS as DEPTH_SLOTS
from lib.world.growth_budget import growth_law, income_growth
from lib.environments.ecosystem_env import (
    grid_masks, impacts, interactions, natural_mortality, open_pool, prey_energy,
    refuge, regeneration, stages)


@dataclass
class EcosystemCache:
    H: int
    W: int
    dtype: np.dtype
    dm_ids: List[str]
    global_fg_order: List[str]
    dm_index_in_all: np.ndarray
    move_mask: np.ndarray
    edge_immigration_weights: np.ndarray
    eat_static_mask: np.ndarray
    max_intake: np.ndarray
    energy_gain: np.ndarray
    handling_time: np.ndarray
    has_holling2: bool
    type3_pred_mask: np.ndarray
    has_holling3: bool
    dm_interference: np.ndarray
    has_interference: bool
    dm_v: np.ndarray
    dm_cost_move: np.ndarray
    dm_cost_eat: np.ndarray
    dm_cost_rest: np.ndarray
    dm_resting_metabolism: np.ndarray
    dm_visibility_floor: np.ndarray
    all_visibility_floor: np.ndarray
    vis_floor_mat: np.ndarray
    has_pair_vis_floor: bool
    dm_max_energy_reserve: np.ndarray
    dm_impact_tables: List[list]
    dm_min_split: np.ndarray
    dm_split_thr: np.ndarray
    dm_split_thr_any: bool
    obs_others_idx: List[np.ndarray]
    obs_vis_floor: List[np.ndarray]
    n_obs_imp: int
    per_dm_in_dim: np.ndarray
    max_in_dim: int


@dataclass
class ActionProbabilities:
    move: np.ndarray
    rest: np.ndarray
    eat: np.ndarray
    # Section 276: the predation's foraging shares, eat + (1 - tau) M q with
    # q the policy's eat preference before the unit collapse and merge
    # (``decisions.forage_shares``); None = derived from ``eat``.
    forage: Optional[np.ndarray] = None


@dataclass
class ActionSettlement:
    stationary_biomass: np.ndarray
    stationary_reserve: np.ndarray
    moving_biomass: np.ndarray
    moving_reserve: np.ndarray
    # Juvenile compartments (stages.py), DM order; None without one.
    stationary_juvenile: Optional[np.ndarray] = None
    moving_juvenile: Optional[np.ndarray] = None


@dataclass
class ObservationBatch:
    features: np.ndarray
    raw_features: np.ndarray
    action_mask: np.ndarray
    subthreshold_mask: Optional[np.ndarray]
    dm_ids: List[str]
    global_fg_order: List[str]


@dataclass
class PolicyBatch:
    ready: bool = False
    weights: Optional[List[torch.Tensor]] = None
    biases: Optional[List[torch.Tensor]] = None
    in_dim: int = 0
    out_dim: int = 0


@dataclass
class Diagnostics:
    loss_predation: Dict[str, float]
    loss_starvation: Dict[str, float]
    intake_by_pred_prey: Dict[str, Dict[str, float]]


def build_static_caches(env):
    H, W = env.grid.height, env.grid.width
    env.H, env.W = H, W
    env.dtype = np.float32

    env.dm_ids = [
        fid for fid in env.global_fg_order
        if env.fgs[fid].is_decision_maker
    ]
    env.N_dm = len(env.dm_ids)
    env.N_all = len(env.global_fg_order)
    env.dm_index_in_all = np.array(
        [env.global_fg_order.index(fid) for fid in env.dm_ids],
        dtype=np.int64,
    )

    for fg in env.fgs.values():
        if fg.biomass is not None and fg.biomass.dtype != env.dtype:
            fg.biomass = fg.biomass.astype(env.dtype)
        if fg.energy_reserve is not None and fg.energy_reserve.dtype != env.dtype:
            fg.energy_reserve = fg.energy_reserve.astype(env.dtype)
        if fg.temp_energy_gains is not None and fg.temp_energy_gains.dtype != env.dtype:
            fg.temp_energy_gains = fg.temp_energy_gains.astype(env.dtype)

    env.move_mask = grid_masks.build_movement_mask(
        env.grid, env.migration, env.dtype)
    env._edge_imm_weights = grid_masks.build_edge_immigration_weights(
        env.grid, env.dtype)

    matrices = interactions.build_interaction_matrices(env)
    eat_static = matrices.eat_static
    handling_time = matrices.handling_time
    env.eat_static_mask = eat_static
    env.max_intake_mat = matrices.max_intake
    env.energy_gain_mat = matrices.energy_gain
    env.assimilation_mat = matrices.assimilation
    # Prey whose energy reserve is eaten with it (section 140): per prey
    # column the max reserve and the reference fill already folded into
    # ``energy_gain_mat``; the tick corrects to the cell's actual fill.
    env.prey_reserve_max = np.zeros(env.N_all, dtype=env.dtype)
    env.prey_reserve_fill = np.zeros(env.N_all, dtype=env.dtype)
    env.prey_reserve_food = np.zeros(env.N_all, dtype=bool)
    for j, fid in enumerate(env.global_fg_order):
        settings = interactions.reserve_food_settings(env.fgs[fid])
        if settings is not None:
            env.prey_reserve_max[j], env.prey_reserve_fill[j] = settings
            env.prey_reserve_food[j] = True
    env._has_reserve_food = bool(np.any(env.prey_reserve_food))
    env.handling_time_mat = handling_time
    env._has_holling2 = bool(np.any(handling_time > 0.0))
    # Section 208: per-pair accessible fraction of the prey.
    env.access_mat = (matrices.access if matrices.access is not None
                      else np.ones_like(handling_time)).astype(env.dtype, copy=False)
    env._has_pair_access = bool(np.any((env.access_mat < 1.0) & (eat_static > 0.0)))
    # Section 223.12: benthic refuge groups (accessible part in the
    # reserve slot).
    refuge.build_tables(env)
    # Default: a predator with exactly one active prey gets Type III, one
    # with several Type II. No library group has a single prey, so in
    # practice the type comes from each pair's ``functional_response``
    # (2 or 3, section 141). Under shared handling (242) a Type III pair
    # is positive switching (b = 2); the fish do not learn attack choice
    # (265.1), so their switching is only what these types encode
    # (section 309). Shape (N_dm, N_all, 1, 1).
    n_prey_per_predator = eat_static.sum(axis=1)
    specialist = (n_prey_per_predator == 1).astype(env.dtype)
    pair_type3 = np.tile(specialist[:, None], (1, env.N_all))
    pair_type3 = np.where(matrices.response_type == 3, 1.0,
                          np.where(matrices.response_type == 2, 0.0,
                                   pair_type3))
    env._type3_pred_mask = (
        (pair_type3 * eat_static)
        .astype(env.dtype)
        .reshape(env.N_dm, env.N_all, 1, 1)
    )
    env._has_holling3 = bool(np.any(env._type3_pred_mask > 0.0))

    # Daylight calendar (section 137): per-tick attack-rate multipliers
    # for light-dependent pairs and the light observation channel. Off
    # unless the project enables it. The water temperature (section 143)
    # reads the same calendar: Q10 multipliers on resting_metabolism.
    interactions.build_daylight_tables(env)
    interactions.build_temperature_tables(env)
    # Section 295: seasonal energy content of a prey (same calendar).
    prey_energy.build_table(env)
    # Juvenile compartments (stages.py): per-pair stage access, the
    # recruitment and graduation tables on the same calendar.
    stages.build_tables(env)
    # Nutrient pools of light-limited producers (section 172), on the
    # same year tick.
    interactions.build_nutrient_tables(env)
    # Section 245: open pools (outside density, exchange, season) and the
    # per-cell depth multiplier of the pairs that carry a depth table.
    open_pool.build_tables(env)
    _build_edge_closure(env)
    interactions.build_pair_depth_maps(env)
    # Section 180: a subsurface producer without the two-layer column
    # (no nutrients.subsurface_layer, or no calendar at all) is inert.
    env.inert_producers = frozenset(
        fid for fid in env.global_fg_order
        if not env.fgs[fid].is_decision_maker
        and nutrients.species_layer(env.fgs[fid].params) == "subsurface"
        and not getattr(env, "layer_exchange", None))
    # Grazing non decision makers (section 177: microzooplankton).
    interactions.build_ndm_grazing(env)
    # Section 202: consumer M1 returned to the nutrient pools.
    regeneration.build(env)

    # Beddington-DeAngelis interference coefficient w_X [1/ton], per DM.
    # Broadcast shape (N_dm, 1, 1, 1) so it multiplies the predator's own
    # per-cell biomass in ``predation.apply_predation``. All-zero (the
    # default) keeps the pure Holling code path and is bit-identical.
    env.dm_interference = np.array(
        [float(getattr(env.fgs[fid], "interference", 0.0) or 0.0)
         for fid in env.dm_ids],
        dtype=env.dtype,
    ).reshape(env.N_dm, 1, 1, 1)
    env._has_interference = bool(np.any(env.dm_interference > 0.0))

    env.dm_v = np.array(
        [float(np.clip(env.fgs[fid].speed, 0.0, 1.0)) for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env.dm_cost_move = np.array(
        [env.fgs[fid].params.get("movement_cost", 3.0) for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env.dm_cost_eat = np.array(
        [env.fgs[fid].params.get("feeding_cost", 3.0) for fid in env.dm_ids],
        dtype=env.dtype,
    )
    # Section 276: the share of the tick a one-cell move takes
    # (``relocation_tau``, from the library's ``relocation_speed``; 1 = the
    # old rule, a move costs the whole tick's food).
    env.dm_tau = np.array(
        [float(env.fgs[fid].params.get("relocation_tau", 1.0) or 1.0)
         for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env._has_tau = bool(np.any(env.dm_tau < 1.0))
    env.dm_cost_rest = np.array(
        [env.fgs[fid].params.get("resting_cost", 1.0) for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env.dm_resting_metabolism = np.array(
        [env.fgs[fid].resting_metabolism for fid in env.dm_ids],
        dtype=env.dtype,
    )
    # Section 324 (lib/world/haul_out.py): the rest cost of the time ashore,
    # as a multiple of resting_metabolism, paid by every tonne at sea.
    env.dm_ashore = np.array(
        [haul_out.cost_multiplier(env.fgs[fid].params, fid) for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env._has_ashore = bool(np.any(env.dm_ashore > 0.0))
    env.dm_visibility_floor = np.array(
        [float(getattr(env.fgs[fid], "visibility_floor", 0.0))
         for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env._all_visibility_floor = np.zeros(env.N_all, dtype=env.dtype)
    for i, _fid in enumerate(env.dm_ids):
        j = int(env.dm_index_in_all[i])
        env._all_visibility_floor[j] = env.dm_visibility_floor[i]

    # Exposure-weighted natural mortality (section 139); needs the
    # visibility floors above and the daylight calendar (built earlier).
    natural_mortality.build(env)

    # (N_dm, N_all) pair-resolved visibility floor. Base = the prey FG's
    # own floor (column broadcast), overridden where the interaction
    # definition carries an explicit ``visibility_floor``.
    # ``_has_pair_vis_floor`` is False when every override equals the
    # column default, in which case both the predation and the
    # observation path take the cheaper legacy vector code path with
    # bit-identical results.
    vis_floor_base = np.tile(env._all_visibility_floor[None, :], (env.N_dm, 1))
    env.vis_floor_mat = np.where(
        matrices.vis_floor_has, matrices.vis_floor_over, vis_floor_base
    ).astype(env.dtype, copy=False)
    env._has_pair_vis_floor = bool(
        np.any(env.vis_floor_mat != vis_floor_base))

    env.dm_max_energy_reserve = np.array(
        [env.fgs[fid].max_energy_reserve for fid in env.dm_ids],
        dtype=env.dtype,
    )
    # Section 240: DMs whose intake is capped at the room left in the
    # reserve (``appetite: reserve_room``) instead of the hunger gate.
    env.dm_reserve_room = np.array(
        [getattr(env.fgs[fid], "appetite", "gate") == "reserve_room"
         for fid in env.dm_ids], dtype=bool)
    env._has_reserve_room = bool(env.dm_reserve_room.any())
    _build_set_point(env)
    _build_spawning(env)
    # Section 265: DMs that attack every prey they meet (p = 1 on each
    # pair of the menu, ``attack_choice: fixed``); their eat shares set
    # only the foraging time.
    env.dm_fixed_attack = np.array(
        [getattr(env.fgs[fid], "attack_choice", "learned") == "fixed"
         for fid in env.dm_ids], dtype=bool)
    env._has_fixed_attack = bool(env.dm_fixed_attack.any())
    # Section 347: such a DM has ONE eat action, its foraging time T. Its
    # eat block keeps the layout's width, but only the slot of its first
    # menu prey is open (wherever any menu prey is present), so the
    # softmax no longer gives eat more weight the more menu prey a cell
    # holds. -1 = no single slot (a learned DM, or an empty menu).
    env.dm_eat_slot = np.full(env.N_dm, -1, dtype=np.int64)
    for i in np.flatnonzero(env.dm_fixed_attack):
        menu = np.flatnonzero(env.eat_static_mask[i] > 0)
        if menu.size:
            env.dm_eat_slot[i] = int(menu[0])
    # Section 241: growth cost c per DM (a new tonne costs ec + c (ec + s ME)).
    env.dm_growth_cost = np.array(
        [float(getattr(env.fgs[fid], "growth_cost", 0.0)) for fid in env.dm_ids],
        dtype=env.dtype)

    # Section 184: income-funded growth, kappa per DM (0 = the
    # reserve-funded law). Read by ``movement.apply_energy_costs`` (the
    # growth) and the DM population step (its growth branch is off).
    _build_income_growth(env)
    _build_regional_capacity(env)

    # Per-DM cached impact tables for ALL impacts the FG is affected by.
    # Consumed by ``movement.apply_energy_costs`` (energy_factor -> extra
    # metabolic cost) and ``impacts.apply_impact_mortality``
    # (biomass_factor -> mortality).
    env.dm_impact_tables = impacts.build_dm_impact_tables(env)

    # Per-DM minimum biomass for splitting via movement. 0 = no threshold.
    env.dm_min_split = np.array(
        [getattr(env.fgs[fid], "min_split_biomass", 0.0) for fid in env.dm_ids],
        dtype=env.dtype,
    )

    # Per-DM extinction threshold thr = extinction_threshold_factor *
    # min_split_biomass, i.e. the exact bound the extinction sweep in
    # ``population_change.apply_extinction_threshold`` works with. Used by
    # ``movement.suppress_subthreshold_splits`` so a move action never
    # splits biomass into cells that would immediately be zeroed. 0 = off,
    # matching the extinction sweep's own opt-out.
    env._dm_split_thr = np.array(
        [(getattr(env.fgs[fid], "min_split_biomass", 0.0) or 0.0)
         * (getattr(env.fgs[fid], "extinction_threshold_factor", 0.0) or 0.0)
         for fid in env.dm_ids],
        dtype=env.dtype,
    )
    env._dm_split_thr_any = bool(np.any(env._dm_split_thr > 0.0))

    env.obs_others_idx = []
    for i, fid in enumerate(env.dm_ids):
        own_idx = int(env.dm_index_in_all[i])
        observes = env.fgs[fid].params.get("observes")
        if observes is None:
            idx = [j for j in range(env.N_all) if j != own_idx]
        else:
            observed_set = set(observes)
            idx = [
                j for j, other_id in enumerate(env.global_fg_order)
                if j != own_idx and other_id in observed_set
            ]
        env.obs_others_idx.append(np.asarray(idx, dtype=np.int64))

    # Observation-side visibility floor, per DM, aligned with the compact
    # ``obs_others_idx`` layout (shape (k_i,)). Row i of ``vis_floor_mat``
    # already resolves to the prey FG's own floor for non-prey columns, so
    # "what I can see" and "what I can eat" stay consistent per observer.
    env._obs_vis_floor = [
        env.vis_floor_mat[i, env.obs_others_idx[i]]
        for i in range(env.N_dm)
    ]

    # Juvenile channels (stages.py): per DM, the staged groups it observes
    # or is, in global order; each adds one channel after the observed
    # biomasses, in the centre and in every neighbour.
    env.obs_juvenile_idx = []
    for i in range(env.N_dm):
        own_idx = int(env.dm_index_in_all[i])
        seen = set(int(j) for j in env.obs_others_idx[i]) | {own_idx}
        env.obs_juvenile_idx.append(np.asarray(
            [int(j) for j in getattr(env, "stage_rows", []) if int(j) in seen],
            dtype=np.int64))

    # Section 273: neighbour weight w per neighbour channel, aligned with
    # the neighbour block [B_own, observed others (k_i), J (m_i)] (impacts
    # keep 1). The neighbour slot shows c + w (n - c), c the same channel
    # in the own cell; w = 1 (no key) is today's observation. The own
    # biomass and the own J take the self pair's weight.
    env.obs_nbr_w = []
    for i, fid in enumerate(env.dm_ids):
        weights = env.fgs[fid].params.get("neighbour_weight") or {}
        own_idx = int(env.dm_index_in_all[i])
        w_own = float(weights.get(fid, 1.0))
        row = [w_own]
        row += [float(weights.get(env.global_fg_order[int(j)], 1.0))
                for j in env.obs_others_idx[i]]
        row += [w_own if int(j) == own_idx
                else float(weights.get(env.global_fg_order[int(j)], 1.0))
                for j in env.obs_juvenile_idx[i]]
        env.obs_nbr_w.append(np.asarray(row, dtype=env.dtype))
    env._has_nbr_w = any(bool(np.any(w < 1.0)) for w in env.obs_nbr_w)

    # Section 275: encounter observation (encounter.py). Per DM and channel
    # of [B_own, observed others, J]: the target's global index, the channel
    # whose draw it follows (a J channel follows its group's biomass
    # channel) and, per drawing channel, the pair's components per region,
    # or None for a pair without them (always met, today's full view).
    env.obs_encounter = []
    env._encounter_plans = None      # observations' draw plans, rebuilt lazily
    for i, fid in enumerate(env.dm_ids):
        table = env.fgs[fid].params.get("encounter") or {}
        own_idx = int(env.dm_index_in_all[i])
        bio = [own_idx] + [int(j) for j in env.obs_others_idx[i]]
        juv = [int(j) for j in env.obs_juvenile_idx[i]]
        targets = bio + juv
        source = list(range(len(bio))) + [bio.index(j) for j in juv]
        comps = [table.get(env.global_fg_order[j]) for j in bio]
        env.obs_encounter.append({"targets": targets, "source": source,
                                  "components": comps})
    env._has_encounter = any(any(c is not None for c in e["components"])
                             for e in env.obs_encounter)
    if env._has_encounter and env._has_nbr_w:
        raise ValueError("neighbour_weight (section 273) and the encounter "
                         "observation (section 275) exclude each other")

    # Number of impact observation channels. Stored here so observation
    # dim calculations stay consistent in one place.
    n_obs_imp = len(env.observable_impact_vars)
    # Section 300: 1 where the DM observes the impact, 0 where its slots read
    # zero (``unobserved_impacts`` from the loader's ``observed_by``).
    env.dm_impact_obs = np.ones((env.N_dm, n_obs_imp), dtype=env.dtype)
    for i, fid in enumerate(env.dm_ids):
        blind = set(env.fgs[fid].params.get('unobserved_impacts') or ())
        for k, impact_id in enumerate(env.observable_impact_vars):
            if impact_id in blind:
                env.dm_impact_obs[i, k] = 0.0
    # Per-DM input dimension. Each DM sees:
    #   center : [B_own, s_own (reserve fill R/(B ME)), B_obs_others (k_i),
    #             J (m_i), impacts (n_obs_imp)]
    #   neighbour (N/E/S/W) : [B_own, B_obs_others (k_i), J (m_i), impacts]
    # so center_dim_i = 2 + k_i + m_i + n_obs_imp and nbr_dim_i =
    # 1 + k_i + m_i + n_obs_imp; m_i = 0 without juvenile compartments.
    # With the daylight calendar one more channel, the light level F of
    # the tick, is appended after the neighbours, so the layout of
    # everything before it is unchanged. A DM with an observed reserve set
    # point (section 271) has one more after that: its own room to the
    # target, max(s_T - s, 0) per cell. A DM with the bed-depth observation
    # (section 311) has five more: own cell, then N, E, S, W. A DM with the
    # water-temperature observation (section 403) has one more LAST.
    # Section 311: an observing DM has five bed-depth inputs LAST, its own
    # cell and its N, E, S, W neighbours (lib/world/depth_observation.py).
    env.dm_depth_obs = np.zeros(env.N_dm, dtype=bool)
    env.depth_obs_field = None
    for i, fid in enumerate(env.dm_ids):
        field = getattr(env.fgs[fid], "depth_obs_map", None)
        if field is None:
            continue
        field = np.asarray(field, dtype=env.dtype)
        if field.shape != (H, W):
            raise ValueError(f"{fid}: depth observation field {field.shape} != grid {(H, W)}")
        if env.depth_obs_field is not None and not np.array_equal(field, env.depth_obs_field):
            raise ValueError("the decision makers' depth observation fields differ")
        env.depth_obs_field = field
        env.dm_depth_obs[i] = True
    env.per_dm_in_dim = np.zeros(env.N_dm, dtype=np.int64)
    for i in range(env.N_dm):
        k_i = int(env.obs_others_idx[i].shape[0]) + int(env.obs_juvenile_idx[i].shape[0])
        center_dim_i = 2 + k_i + n_obs_imp
        nbr_dim_i = 1 + k_i + n_obs_imp
        env.per_dm_in_dim[i] = (center_dim_i + 4 * nbr_dim_i
                                + (1 if env._has_daylight else 0)
                                + (1 if env.dm_set_point_obs[i] else 0)
                                + (DEPTH_SLOTS if env.dm_depth_obs[i] else 0)
                                + (1 if env.dm_temp_obs[i] else 0))
    env.max_in_dim = int(env.per_dm_in_dim.max()) if env.N_dm > 0 else 0
    env.n_obs_imp = n_obs_imp

    env.prev_hidden_frac = np.zeros((env.N_all, H, W), dtype=env.dtype)

    env.cache = EcosystemCache(
        H=H,
        W=W,
        dtype=env.dtype,
        dm_ids=list(env.dm_ids),
        global_fg_order=list(env.global_fg_order),
        dm_index_in_all=env.dm_index_in_all,
        move_mask=env.move_mask,
        edge_immigration_weights=env._edge_imm_weights,
        eat_static_mask=env.eat_static_mask,
        max_intake=env.max_intake_mat,
        energy_gain=env.energy_gain_mat,
        handling_time=env.handling_time_mat,
        has_holling2=env._has_holling2,
        type3_pred_mask=env._type3_pred_mask,
        has_holling3=env._has_holling3,
        dm_interference=env.dm_interference,
        has_interference=env._has_interference,
        dm_v=env.dm_v,
        dm_cost_move=env.dm_cost_move,
        dm_cost_eat=env.dm_cost_eat,
        dm_cost_rest=env.dm_cost_rest,
        dm_resting_metabolism=env.dm_resting_metabolism,
        dm_visibility_floor=env.dm_visibility_floor,
        all_visibility_floor=env._all_visibility_floor,
        vis_floor_mat=env.vis_floor_mat,
        has_pair_vis_floor=env._has_pair_vis_floor,
        dm_max_energy_reserve=env.dm_max_energy_reserve,
        dm_impact_tables=env.dm_impact_tables,
        dm_min_split=env.dm_min_split,
        dm_split_thr=env._dm_split_thr,
        dm_split_thr_any=env._dm_split_thr_any,
        obs_others_idx=env.obs_others_idx,
        obs_vis_floor=env._obs_vis_floor,
        n_obs_imp=env.n_obs_imp,
        per_dm_in_dim=env.per_dm_in_dim,
        max_in_dim=env.max_in_dim,
    )

    from lib.environments.ecosystem_env import policies
    policies.rebuild_batched_weights(env)
    grid_masks.apply_accessibility_biomass_mask(env)
    env._static_built = True


def _build_set_point(env):
    """Section 271: the reserve set point s_T per year tick and DM.

    ``env.set_point_table`` (T, N_dm) is the group target (1 for a DM
    without a ``reserve_set_point`` block), read with ``light_index``;
    ``env.dm_set_point`` marks the DMs whose room it sets and
    ``env.dm_set_point_obs`` those that also observe it. Inert (None,
    all False) without the daylight calendar: the block has no latitude
    to run on, and the growth budget then ignores it too."""
    env._has_set_point = False
    env.set_point_table = None
    env.set_point_growth = None
    env.dm_set_point = np.zeros(env.N_dm, dtype=bool)
    env.dm_set_point_obs = np.zeros(env.N_dm, dtype=bool)
    configs = {}
    for i, fid in enumerate(env.dm_ids):
        cfg = set_point.settings(env.fgs[fid].params)
        if cfg is not None:
            configs[i] = cfg
    if not configs or not getattr(env, "_has_daylight", False):
        return
    latitude = float(env.daylight["latitude_deg"])
    tick_hours = int(env.daylight["tick_hours"])
    table = np.ones((env.light_period, env.N_dm), dtype=env.dtype)
    window = np.ones((env.light_period, env.N_dm), dtype=env.dtype)
    for i, cfg in configs.items():
        fid = env.dm_ids[i]
        if growth_law(env.fgs[fid].params) is None:
            raise ValueError(
                f"'{fid}': reserve_set_point needs a growth law that runs on the "
                "tick's food (material_growth_share or income_growth_kappa): its "
                "growth window acts there (section 271)")
        table[:, i] = set_point.tick_table(cfg, latitude, tick_hours)
        window[:, i] = set_point.growth_window_table(cfg, latitude, tick_hours)
        env.dm_set_point[i] = True
        env.dm_set_point_obs[i] = bool(cfg["observed"])
    env.set_point_table = table
    # Form 2 (section 271): the growth branch runs only while the target
    # is not falling (``movement.income_growth``, GPU ``income_growth``).
    env.set_point_growth = window
    env._has_set_point = True


def _build_spawning(env):
    """Section 279: spawning in the box (``lib/world/spawning.py``).

    ``env.spawn_shed_table`` (T, N_dm) is the gamete energy each DM sheds
    per tonne and tick (0 without a ``spawning`` block) and ``env.dm_spawning``
    marks those DMs. The spawners' deficit lowers the top of the reserve room:
    it is subtracted from ``env.set_point_table`` (all ones without a set
    point), so the room cap and the observed room of both engines read it;
    the growth window stays the set point's own (ones without one). Inert
    without the daylight calendar."""
    env._has_spawning = False
    env.spawn_shed_table = None
    env.dm_spawning = np.zeros(env.N_dm, dtype=bool)
    blocks = [i for i, fid in enumerate(env.dm_ids)
              if spawning.settings(env.fgs[fid].params) is not None]
    if not blocks or not getattr(env, "_has_daylight", False):
        return
    latitude = float(env.daylight["latitude_deg"])
    tick_hours = int(env.daylight["tick_hours"])
    cut = np.zeros((env.light_period, env.N_dm), dtype=np.float64)
    shed = np.zeros((env.light_period, env.N_dm), dtype=np.float64)
    for i in blocks:
        fg = env.fgs[env.dm_ids[i]]
        spec = dict(fg.params)
        spec["max_energy_reserve"] = float(fg.max_energy_reserve)
        cut[:, i], shed[:, i] = spawning.tick_tables(spec, latitude, tick_hours)
        env.dm_spawning[i] = True
    top = (np.asarray(env.set_point_table, dtype=np.float64)
           if getattr(env, "_has_set_point", False)
           else np.ones_like(cut))
    top = top - cut
    for i in blocks:
        floor = float(env.fgs[env.dm_ids[i]].maintenance_level or 0.0)
        if float(top[:, i].min()) <= floor:
            raise ValueError(
                f"'{env.dm_ids[i]}': spawning lowers the reserve room to "
                f"{top[:, i].min():.4g}, at or below maintenance_level {floor:.4g}")
    if not getattr(env, "_has_set_point", False):
        env.set_point_growth = np.ones((env.light_period, env.N_dm), dtype=env.dtype)
    env.set_point_table = top.astype(env.dtype)
    env._has_set_point = True
    env.spawn_shed_table = shed.astype(env.dtype)
    env._has_spawning = True


def _build_edge_closure(env):
    """Per-DM move masks ``env.dm_move_mask`` (N_dm, 4, H, W) and
    ``env.dm_edge_closed`` (N_dm,) (section 266.16).

    With migration on, biomass a DM moves over the grid edge re-enters evenly
    on the edge cells (``movement._edge_emigration`` /
    ``_concentrate_immigration``). A DM that already exchanges with the
    outside on its own - an open pool (``outside_density``, section 246) or
    an open population's recruit import or emigration (section 250) - gets
    the closed-box mask instead: for it the edge was a second, unphysical
    route (a fish leaving into the Trench came back on the coast; resume
    266.14-266.15). Every other DM keeps ``env.move_mask``. Must run after
    ``stages.build_tables`` and ``open_pool.build_tables``.
    """
    outside = (set(getattr(env, "open_dm_ids", ()) or ())
               | set(getattr(env, "stage_exchange_ids", ()) or ()))
    env.dm_edge_closed = np.array([fid in outside for fid in env.dm_ids],
                                  dtype=bool)
    masks = np.repeat(env.move_mask[None], env.N_dm, axis=0)
    if env.dm_edge_closed.any():
        masks[env.dm_edge_closed] = grid_masks.build_movement_mask(
            env.grid, False, env.dtype)
    # Section 349: a DM with ``descend_only_bed_depths`` cannot move into a
    # shallower bed-depth class (lib/world/habitat.descend_move_mask).
    for i, fid in enumerate(env.dm_ids):
        extra = getattr(env.fgs[fid], "descend_move_mask", None)
        if extra is not None:
            masks[i] = masks[i] * np.asarray(extra, dtype=masks.dtype)
    env.dm_move_mask = masks.astype(env.dtype, copy=False)


def _build_income_growth(env):
    """``env.dm_income_kappa`` and ``env.dm_material_share`` (N_dm,) and
    ``env._has_income_growth`` (either law: the DM grows in the movement
    step, its reserve-funded branch is off; sections 184, 244)."""
    for fid in env.global_fg_order:
        fg = env.fgs[fid]
        law = growth_law(fg.params)
        if law is not None and fid not in env.dm_ids:
            raise ValueError(f"'{fid}' has {_law_key(law)} but is not a "
                             "decision maker (sections 184, 244)")
    kappa = np.zeros(env.N_dm, dtype=env.dtype)
    share = np.zeros(env.N_dm, dtype=env.dtype)
    for i, fid in enumerate(env.dm_ids):
        fg = env.fgs[fid]
        law = growth_law(fg.params)
        if law is None:
            continue
        if temperature.growth_q10(fg.params) is not None:
            raise ValueError(f"'{fid}' has both {_law_key(law)} and "
                             "growth_q10 (sections 184, 244)")
        if not fg.starve_rate > 0.0:
            raise ValueError(f"'{fid}' has {_law_key(law)} but no "
                             "starve_rate (sections 184, 244)")
        if income_growth(fg.params) is not None:
            kappa[i] = law[1]
        else:
            share[i] = law[1]
    env.dm_income_kappa = kappa
    env.dm_material_share = share
    env._has_income_growth = bool((kappa > 0.0).any() or (share > 0.0).any())


def _law_key(law):
    """The library key of a ``growth_law`` result."""
    return ("income_growth_kappa" if law[0] == "income"
            else "material_growth_share")


def _build_regional_capacity(env):
    """``env.dm_capacity_rate`` (N_dm,) and ``env._has_regional_capacity``.

    Section 185: c = r_max / (ticks per year * K) per tick per (t/km2),
    derived by the loader as ``capacity_loss_rate``; the population step
    removes the fraction c * B_region of the group in every cell.
    """
    def rate(fid):
        raw = env.fgs[fid].params.get("capacity_loss_rate", None)
        if raw in (None, ""):
            return 0.0
        value = float(raw)
        if not (np.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"'{fid}' capacity_loss_rate must be in [0, 1], "
                             f"got {raw!r} (section 185)")
        return value

    for fid in env.global_fg_order:
        if fid not in env.dm_ids and rate(fid) > 0.0:
            raise ValueError(f"'{fid}' has a regional carrying capacity but "
                             "is not a decision maker (section 185)")
    env.dm_capacity_rate = np.array([rate(fid) for fid in env.dm_ids],
                                    dtype=np.float64)
    env._has_regional_capacity = bool((env.dm_capacity_rate > 0.0).any())
