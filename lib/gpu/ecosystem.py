"""Ecological equations on fixed-shape tensors.

State fields are [ecosystem, functional_group, cell]. Actions are
[ecosystem, decision_maker, action, cell]. Only construction/fixture import
touch NumPy; every numerical method supports CPU tensors and CUDA tensors.
"""

import math

import numpy as np
import torch
from lib.environments.ecosystem_env import encounter, unit_draws
from lib.environments.ecosystem_env.constants import MAX_HARVEST_FRAC
from lib.environments.ecosystem_env.currents import direction_fractions
from lib.environments.ecosystem_env.impacts import extract_impact_table, interp_impact
from lib.gpu.device import resolve_device, wide_dtype
from lib.gpu.random import fold_in, uniform_bits_i32
from lib.world import nutrients
from lib.world import temperature as _temperature
from lib.world.temperature_observation import UNIT_C as TEMP_OBS_UNIT
from lib.world.energy_balance import tonne_price

# Relative harvest cap, imported rather than repeated so the two engines
# cannot drift apart again (Fix 2 / Section 73: an absolute epsilon in the
# denominator left a residue below float32 precision and drove overharvested
# cells to exactly 0.0, an absorbing state).
HARVEST_FRACTION = float(MAX_HARVEST_FRAC)


def _book(record, key, value):
    """Add ``value`` [B, G] to ``record[key]`` (section 370's books)."""
    record[key] = value if key not in record else record[key] + value


class TensorEcosystem:
    def __init__(self, env, device="auto"):
        self.device = resolve_device(device)
        # Accumulator dtype: float64, float32 on MPS (lib/gpu/device.py).
        self.wide = wide_dtype(self.device)
        self.H, self.W = env.H, env.W
        self.C = self.H * self.W
        self.G, self.D = env.N_all, env.N_dm
        if self.D == 0:
            raise ValueError("At least one decision maker is required")
        self.A, self.F = 5 + self.G, env.max_in_dim
        self.ids, self.dm_ids = tuple(env.global_fg_order), tuple(env.dm_ids)
        self.in_dims = tuple(int(n) for n in env.per_dm_in_dim)
        self.dm_positions = tuple(self.ids.index(fid) for fid in self.dm_ids)
        self.ndm_positions = tuple(i for i in range(self.G) if i not in self.dm_positions)
        self.migration = env.migration
        self.currents = env.currents
        self.current_world_seed = env.current_world_seed
        self.holling = env._has_holling2 or env._has_holling3
        tensor = self.tensor
        self.dm_index = tensor(self.dm_positions, torch.long)
        self.ndm_index = tensor(self.ndm_positions, torch.long)
        # Drifting is per group, not per kind: a decision maker with
        # current_response > 0 is advected too, on top of the move its
        # policy chose. FunctionalGroup defaults the response so a
        # library without the key keeps the old decision-makers-never-
        # drift behaviour, which is why this set is usually the NDMs.
        self.drift_positions = tuple(
            i for i in range(self.G)
            if env.fgs[self.ids[i]].current_response > 0)
        self.drift_index = tensor(self.drift_positions, torch.long)
        self.current_response = tensor([
            env.fgs[self.ids[i]].current_response for i in self.drift_positions
        ])[None, :, None, None]
        self.is_dm = tensor([i in self.dm_positions for i in range(self.G)], torch.bool)[None, :, None]
        self.move_mask = tensor(env.move_mask.reshape(4, self.C))
        # Section 266.16: the policies' per-DM move masks (closed edge for a
        # DM with its own outside exchange); the currents keep move_mask.
        dm_mask = getattr(env, "dm_move_mask", None)
        if dm_mask is None:
            dm_mask = np.repeat(env.move_mask[None], len(env.dm_ids), axis=0)
        self.dm_move_mask = tensor(np.asarray(dm_mask).reshape(len(env.dm_ids), 4, self.C))
        self.eat_mask = tensor(env.eat_static_mask)
        self.intake_rate = tensor(env.max_intake_mat)[None, :, :, None]
        self.energy_gain = tensor(env.energy_gain_mat)[None, :, :, None]
        # Prey whose reserve is eaten with it (section 140): the static
        # quality holds the reference fill, the tick adds the difference
        # to the cell's reserve per tonne.
        self.reserve_food = bool(getattr(env, "_has_reserve_food", False))
        if self.reserve_food:
            self.assimilation = tensor(env.assimilation_mat)[None, :, :, None]
            self.reserve_food_mask = tensor(env.prey_reserve_food)[None, :, None]
            self.reserve_reference = tensor(
                env.prey_reserve_fill * env.prey_reserve_max)[None, :, None]
        self.handling = tensor(env.handling_time_mat)[None, :, :, None]
        # Section 295: (T, G) seasonal energy factor per prey
        # (``prey_energy.build_table``), on the gain and the handling time.
        self.prey_energy = (tensor(env.prey_energy_table)
                            if getattr(env, "_has_prey_energy", False) else None)
        # Section 240: DMs with the reserve-room appetite (h = 1, intake
        # capped at B ME - R), mirroring ``predation._reserve_room_cap``.
        # Section 265: DMs with ``attack_choice: fixed`` attack every prey
        # of their menu (p = 1), mirroring ``interactions.fixed_attack``.
        self.fixed_attack = bool(getattr(env, "_has_fixed_attack", False))
        if self.fixed_attack:
            self.fixed_attack_mask = (
                tensor(env.dm_fixed_attack, torch.bool)[:, None]
                & (tensor(env.eat_static_mask) > 0.0))[None, :, :, None]
            # Section 347: one eat action per fixed DM (``dm_eat_slot``),
            # open wherever any menu prey is present
            # (``decisions.eat_action_mask``).
            slots = torch.as_tensor(env.dm_eat_slot, device=self.device)
            self.eat_slot_dm = (slots >= 0)[None, :, None, None]
            self.eat_slot_onehot = (
                torch.arange(self.G, device=self.device)[None, :]
                == slots[:, None])[None, :, :, None]
        self.reserve_room = bool(getattr(env, "_has_reserve_room", False))
        if self.reserve_room:
            self.reserve_room_mask = tensor(
                env.dm_reserve_room, torch.bool)[None, :, None]
        # Section 271: (T, D) defended reserve level s_T per year tick
        # (``env.set_point_table``, 1 for a DM without one), the top of the
        # reserve room; ``set_point_obs`` lists the DMs observing their room.
        self.set_point_on = bool(getattr(env, "_has_set_point", False))
        self.set_point = (tensor(env.set_point_table) if self.set_point_on else None)
        # Form 2: (T, D) growth window, 1 while the target is not falling.
        self.set_point_growth = (tensor(env.set_point_growth)
                                 if self.set_point_on else None)
        self.set_point_obs = (
            [int(d) for d in np.flatnonzero(env.dm_set_point_obs)]
            if self.set_point_on else [])
        # Section 311: the DMs with the bed-depth observation and the static
        # field [1, 1, C] (one bank channel, after the set-point block).
        self.depth_obs = [int(d) for d in np.flatnonzero(
            getattr(env, "dm_depth_obs", np.zeros(len(env.dm_ids), dtype=bool)))]
        self.depth_obs_field = (
            self.tensor(np.asarray(env.depth_obs_field, dtype=np.float32).reshape(1, 1, -1))
            if self.depth_obs else None)
        # Section 279: (T, D) gamete energy shed per tonne and tick
        # (``env.spawn_shed_table``); the spawners' room cut is already in
        # ``set_point`` (``state._build_spawning``).
        self.spawning_on = bool(getattr(env, "_has_spawning", False))
        self.spawn_shed = (tensor(env.spawn_shed_table) if self.spawning_on else None)
        # Per-pair Holling type mask (section 141): [1, D, G, 1].
        self.type3 = tensor(env._type3_pred_mask.reshape(self.D, self.G))[None, :, :, None]
        # Beddington-DeAngelis interference w_X [1/ton], per DM. Mirrors
        # the reference's ``dm_interference`` / ``_has_interference``; the
        # all-zero default keeps the pure Holling path bit-identical.
        self.interference = tensor(
            env.dm_interference.reshape(self.D))[None, :, None, None]
        self.has_interference = bool((self.interference > 0).any())
        self.visibility = tensor(env._all_visibility_floor)[None, :, None]
        # Per-(predator, prey) detection floor. ``None`` keeps the cheaper
        # shared-vector path, which is bit-identical whenever every override
        # equals the prey's own floor - the same switch the reference makes
        # with ``_has_pair_vis_floor``. Detection is a property of the PAIR:
        # porpoise biosonar is unaffected by the crypsis that hides herring
        # from seabirds.
        self.pair_visibility = (
            tensor(env.vis_floor_mat)[None, :, :, None]
            if getattr(env, "_has_pair_vis_floor", False) else None)
        # Section 208: per-pair accessible fraction of the prey (None =
        # every pair reaches all of it), mirror of
        # ``interactions.apply_pair_access``.
        self.pair_access = (
            tensor(env.access_mat)[None, :, :, None]
            if getattr(env, "_has_pair_access", False) else None)
        # Daylight calendar (section 137). ``light_obs`` is F per year
        # tick (the extra observation channel), ``light_mult`` the
        # (T, D, G) attack-rate multiplier, None when no pair is
        # modulated. Both are indexed per world by ``light_index`` =
        # (start + tick) % light_period, exactly as the reference's
        # ``interactions.light_index``.
        self.daylight = bool(getattr(env, "_has_daylight", False))
        self.light_pairs = bool(getattr(env, "_has_light_pairs", False))
        # The calendar also exists without the observation channel when
        # only producers are light-limited; ``calendar`` is the switch
        # for the year-tick index, ``daylight`` for the channel.
        self.calendar = getattr(env, "daylight", None) is not None
        self.light_period = int(env.light_period) if self.calendar else 1
        self.light_random_start = bool(
            self.calendar and env.daylight.get("random_start", False))
        self.light_fixed_start = int(env.light_start) if self.calendar else 0
        # Light-limited growth of producers (section 138): (T, G, 1)
        # multiplier on growth_rate, exactly 1 for every other group.
        self.growth_light_on = bool(getattr(env, "_has_growth_light", False))
        if self.growth_light_on:
            table = np.ones((self.light_period, self.G), dtype=np.float32)
            for j, fid in enumerate(self.ids):
                if fid in env.growth_light:
                    table[:, j] = env.growth_light[fid]
            self.growth_light = tensor(table)[:, :, None]
        else:
            self.growth_light = None
        # Nutrient pools of producers (section 172): the pool rides in the
        # producer's reserve slot. (T, G, 1) tables, exactly inert (keep 1,
        # supply 0) for every other group; ``nutrient`` masks the groups.
        self.nutrients_on = bool(getattr(env, "_has_nutrients", False))
        if self.nutrients_on:
            keep = np.ones((self.light_period, self.G), dtype=np.float32)
            supply = np.zeros((self.light_period, self.G), dtype=np.float32)
            half = np.ones((self.light_period, self.G), dtype=np.float32)
            regen = np.zeros(self.G, dtype=np.float32)
            stress_max = np.zeros(self.G, dtype=np.float32)
            stress_shape = np.ones(self.G, dtype=np.float32)
            stress_regen = np.zeros(self.G, dtype=np.float32)
            initial = np.zeros((self.light_period, self.G), dtype=np.float32)
            for j, fid in enumerate(self.ids):
                if fid not in env.nutrient_tables:
                    continue
                tables = env.nutrient_tables[fid]
                keep[:, j], supply[:, j], half[:, j] = (
                    tables["keep"], tables["supply"], tables["half"])
                regen[j] = env.nutrient_regeneration[fid]
                if fid in getattr(env, "nutrient_stress", {}):
                    stress_max[j], stress_shape[j] = env.nutrient_stress[fid]
                stress_regen[j] = getattr(
                    env, "nutrient_stress_regeneration", {}).get(fid, 0.0)
                initial[:, j] = [nutrients.initial_pool(
                    env.nutrient_config, env.nutrient_yield[fid], t,
                    getattr(env, "nutrient_layer", {}).get(fid, "mixed"))
                    for t in range(self.light_period)]
            self.nutrient = tensor(np.array(
                [fid in env.nutrient_tables for fid in self.ids]),
                torch.bool)[None, :, None]
            self.nutrient_keep = tensor(keep)[:, :, None]
            self.nutrient_supply = tensor(supply)[:, :, None]
            self.nutrient_half = tensor(half)[:, :, None]
            self.nutrient_regen = tensor(regen)[None, :, None]
            # Section 175: stress loss L_s c (1 - f)/(f + c); L_s 0 = none.
            self.stress_max = tensor(stress_max)[None, :, None]
            self.stress_shape = tensor(stress_shape)[None, :, None]
            self.stress_regen = tensor(stress_regen)[None, :, None]
            self.nutrient_initial = tensor(initial)[:, :, None]
        # Two-layer water column (section 180), mirror of
        # ``population_change.apply_layer_exchange``: (T, 1) tables of the
        # linear map between the mixed and the subsurface producer.
        ex = getattr(env, "layer_exchange", None)
        if ex:
            self.layer = {"m": self.ids.index(ex["mixed"]),
                          "d": self.ids.index(ex["subsurface"])}
            for key in ("n_mm", "n_md", "n_dm", "n_dd", "n_s",
                        "b_mm", "b_md", "b_dm", "b_dd"):
                self.layer[key] = tensor(np.asarray(ex[key], dtype=np.float32))[:, None]
        else:
            self.layer = None
        # Grazing non decision makers (section 177), mirror of
        # ``population_change.apply_ndm_grazing``: one entry per pair, in
        # the reference's order, with (T, 1) temperature / scale tables.
        self.ndm_grazers = []
        for entry in getattr(env, "ndm_grazers", []):
            period = self.light_period
            def table(values):
                if values is None:
                    return None
                return tensor(np.asarray(values, dtype=np.float32))[:, None]
            self.ndm_grazers.append({
                "g": self.ids.index(entry["grazer"]),
                "p": self.ids.index(entry["prey"]),
                "a": float(entry["a"]), "h": float(entry["h"]),
                "threshold": float(entry.get("threshold", 0.0)),
                "edibility": (None if entry.get("edibility") is None else
                              (float(entry["edibility"][0]),
                               table(entry["edibility"][1]))),
                "gge": float(entry["gge"]),
                "pool": (float(entry.get("pool", entry["regen"] * (1.0 - entry["gge"])))
                         if entry["prey"] in getattr(env, "nutrient_regeneration", {})
                         else 0.0),
                "temperature": table(entry["temperature"]),
                # Section 403: ln q10 of the grazing Q10 (0 when inert), the
                # per-world shift's factor q10**(s/10).
                "log_q10": (math.log(float(env.fgs[entry["grazer"]].params["grazing_q10"]))
                            if entry["temperature"] is not None else 0.0),
                "scale": table(entry["scale"])})
        # Section 202, mirror of ``regeneration``: a share of each group's
        # M1 back to the mixed / subsurface pool, split by where it fed.
        self.regen_on = bool(getattr(env, "_has_regeneration", False))
        if self.regen_on:
            R = env.regen
            self.regen_share = tensor([R["shares"].get(f, 0.0) for f in self.ids])[None, :, None]
            self.regen_m = self.ids.index(R["mixed"])
            self.regen_d = None if R["subsurface"] is None else self.ids.index(R["subsurface"])
            self.regen_fallback = tensor(np.asarray(R["fallback"], dtype=np.float32))
            self.regen_grazers = [self.ids.index(g) for g in R["grazers"]]
            self.regen_groups = [self.ids.index(f) for f in self.ids if f in R["shares"]]
            # Host-side (row, group) pairs of the regenerating DMs: no
            # device readback inside a captured tick.
            self.regen_dm_rows = [(i, self.ids.index(f)) for i, f in enumerate(env.dm_ids)
                                  if f in R["shares"]]
        self.light_obs = tensor(env.light_obs_table) if self.daylight else None
        self.light_mult = (tensor(env.light_mult_table)[:, :, :, None]
                           if self.light_pairs else None)
        # Water temperature (section 143): (T, D) Q10 multiplier on the
        # metabolism, indexed by the same year tick as the light tables.
        self.temperature_on = bool(getattr(env, "_has_temperature", False))
        self.metabolism_temp = (tensor(env.metabolism_temp_table)
                                if self.temperature_on else None)
        # Section 181: (T, D) Q10 multiplier on each DM's whole intake.
        self.ingestion_temp = (
            tensor(env.ingestion_temp_table)
            if getattr(env, "_has_ingestion_temperature", False) else None)
        # Section 183: (T, G, 1) Q10 multiplier on each DM's growth rate,
        # 1 for every other group.
        self.growth_temp = None
        if getattr(env, "_has_growth_temperature", False):
            table = np.ones((self.light_period, self.G), dtype=np.float32)
            for i, fid in enumerate(env.dm_ids):
                table[:, self.ids.index(fid)] = env.growth_temp_table[:, i]
            self.growth_temp = tensor(table)[:, :, None]
        # Section 403: per-world climate (``train_gpu.py --climate-share``).
        # At a shift s every Q10 table is exactly its table x q10**(s/10)
        # (anchored normalisers, section 376), so a world's shift is one
        # factor per group, ``climate_factors``; ln q10 per row here (0 =
        # no such Q10, factor 1).
        def _ln(value):
            return math.log(float(value)) if value not in (None, "", 0, 0.0) else 0.0
        met_ln, ing_ln = [], []
        for fid in env.dm_ids:
            params = env.fgs[fid].params
            settings = _temperature.species_settings(params) if params.get("temperature") else None
            met_ln.append(_ln(settings[0]) if settings is not None else 0.0)
            ing_ln.append(_ln(_temperature.ingestion_q10(params)) if params.get("temperature") else 0.0)
        growth_ln = [0.0] * self.G
        for fid in env.dm_ids:
            params = env.fgs[fid].params
            if params.get("temperature"):
                growth_ln[self.ids.index(fid)] = _ln(_temperature.growth_q10(params))
        self.climate_ln_met = tensor(met_ln) if self.temperature_on else None
        self.climate_ln_ing = tensor(ing_ln) if self.ingestion_temp is not None else None
        self.climate_ln_growth = tensor(growth_ln) if self.growth_temp is not None else None
        # The water-temperature observation (section 403): (T, D) layer
        # temperature in UNIT_C deg C at env's shift; one bank block of D
        # channels after the bed depth, read by the observing DMs.
        self.temp_obs = [int(d) for d in np.flatnonzero(
            getattr(env, "dm_temp_obs", np.zeros(len(env.dm_ids), dtype=bool)))]
        self.temp_obs_table = (tensor(env.temperature_obs_table) if self.temp_obs else None)
        self.velocity = tensor(env.dm_v)[None, :, None, None]
        self.metabolism = tensor(env.dm_resting_metabolism)[None, :, None]
        self.cost_rest = tensor(env.dm_cost_rest)[None, :, None]
        self.cost_eat = tensor(env.dm_cost_eat)[None, :, None]
        self.cost_move = tensor(env.dm_cost_move)[None, :, None]
        # Section 324 mirror (lib/world/haul_out.py): the time-ashore rest cost.
        self.ashore_on = bool(getattr(env, "_has_ashore", False))
        self.ashore = tensor(getattr(env, "dm_ashore", np.zeros(self.D, dtype=np.float32)))[None, :, None]
        # Section 276 mirror (``decisions.forage_shares``,
        # ``movement.apply_energy_costs``): the share of the tick a move takes.
        self.tau_on = bool(getattr(env, "_has_tau", False))
        self.tau = tensor(getattr(env, "dm_tau", np.ones(self.D, dtype=np.float32)))[None, :, None]
        self.can_move = tensor(env.dm_v > 0, torch.bool)[None, :, None, None]
        self.min_split = tensor(env.dm_min_split)[None, :, None]
        # Section 159 mirror of ``decisions.merge_subunit_fractions``.
        # Section 242: shared handling (``predation.apply_predation``).
        self.shared_handling = bool(getattr(env, "shared_handling", True))
        if self.fixed_attack and not (self.holling and self.shared_handling):
            # Section 347 (``predation.apply_predation``): a fixed-attack DM
            # has one eat action; only the shared response spreads it.
            raise ValueError(
                "attack_choice: fixed needs shared handling and a saturating "
                "response (section 265, 347)")
        self.unit_splits = (bool(getattr(env, "unit_splits", True))
                            and bool((env.dm_min_split > 0).any()))
        self.fraction_indices = torch.arange(5, device=self.device)[None, None, :, None]
        # Section 313 mirror of ``unit_draws``: whole units drawn, one
        # uniform per (tick, DM, cell); the per-cell half of the hash fixed.
        self.unit_draws = (bool(getattr(env, "unit_draws", True))
                           and bool((env.dm_min_split > 0).any()))
        unit_counters = (np.arange(self.D, dtype=np.int64)[:, None] * self.C
                         + np.arange(self.C, dtype=np.int64)[None])
        self.unit_cell_hash = tensor(
            encounter.hash32(unit_counters.reshape(-1) + 1).astype(np.uint32).view(np.int32)
            .reshape(unit_counters.shape), torch.int32)
        self.action_indices = torch.arange(self.A, device=self.device)[None, None, :, None]

        groups = [env.fgs[fid] for fid in self.ids]
        def parameter(attr, default=0):
            return tensor([getattr(fg, attr, default) for fg in groups])[None, :, None]
        self.max_reserve = parameter("max_energy_reserve")
        self.growth = parameter("growth_rate")
        self.starve = parameter("starve_rate")
        self.starve = torch.where(self.starve > 0, self.starve, self.growth)
        # Section 180: a subsurface producer without the layer is inert.
        inert = getattr(env, "inert_producers", ())
        if inert:
            self.growth = torch.where(tensor(
                [fid in inert for fid in self.ids], torch.bool)[None, :, None],
                0.0, self.growth)
        self.maintenance = parameter("maintenance_level")
        # Section 247: the start fill centre per year tick [T, G] (the
        # group's ``start_fill`` on the day the tick starts, as the
        # loader's start_day; the annual mean without the calendar), NaN
        # for a group without a table (``WorldSpawner.reserves``).
        fills = np.full((self.light_period, self.G), np.nan, dtype=np.float64)
        for j, fg in enumerate(groups):
            if getattr(fg, "start_fill", None) is None:
                continue
            if self.calendar:
                days = np.arange(self.light_period) * float(env.daylight["tick_hours"]) / 24.0
                fills[:, j] = [fg.start_fill_centre(d) for d in days]
            else:
                fills[:, j] = fg.start_fill_centre(None)
        self.start_fill_on = bool(np.isfinite(fills).any())
        self.start_fill = tensor(fills.astype(np.float32)) if self.start_fill_on else None
        # Section 184: income-funded growth (``movement.income_growth``).
        # kappa per DM in dm order; such a DM's reserve-funded branch is
        # off in ``population``.
        # Section 244: material-capped growth rides on the same path, with
        # its own share per DM (0 for every other DM).
        self.income_on = bool(getattr(env, "_has_income_growth", False))
        if self.income_on:
            share = getattr(env, "dm_material_share", None)
            if share is None:
                share = [0.0] * len(env.dm_ids)
            self.income_kappa = tensor(env.dm_income_kappa)[None, :, None]
            self.material_share = tensor(share)[None, :, None]
            self.income_off_growth = tensor(
                [fid in env.dm_ids and (
                    env.dm_income_kappa[env.dm_ids.index(fid)] > 0
                    or share[env.dm_ids.index(fid)] > 0)
                 for fid in self.ids], torch.bool)[None, :, None]
        # Section 185: regional logistic loss c * grid-mean B per decision
        # maker (``population_change``; c = 0 for every other group).
        self.capacity_on = bool(getattr(env, "_has_regional_capacity", False))
        if self.capacity_on:
            self.capacity_rate = tensor(
                [float(env.dm_capacity_rate[env.dm_ids.index(fid)])
                 if fid in env.dm_ids else 0.0 for fid in self.ids])[None, :, None]
        self.seed_rate = parameter("seed_rate").clamp_min(0)
        self.has_seeding = any(fg.seed_rate > 0 and not fg.is_decision_maker for fg in groups)
        self.capacity = tensor([fg.params.get("max_carrying_capacity", 100.0) for fg in groups])[None, :, None]
        if any(getattr(fg, "capacity_map", None) is not None for fg in groups):
            # Section 207: a depth-habitat group carries K per cell.
            self.capacity = tensor(np.stack([
                np.full(self.C, fg.params.get("max_carrying_capacity", 100.0), dtype=np.float32)
                if getattr(fg, "capacity_map", None) is None
                else np.asarray(fg.capacity_map, dtype=np.float32).reshape(-1)
                for fg in groups]))[None]
        self.energy_content = tensor([fg.params.get("energy_content", 0.0) or 0.0 for fg in groups])[None, :]
        # Section 241: growth cost c (a new tonne costs ec + c (ec + s ME)).
        self.growth_cost = tensor([float(getattr(fg, "growth_cost", 0.0) or 0.0)
                                   for fg in groups])[None, :]
        # Section 223.12: benthic refuge groups, mirror of
        # ``ecosystem_env/refuge.py``: the accessible part A rides in the
        # reserve slot; phi its equilibrium share, relax = exp(-k).
        refuge_rows = set(int(j) for j in getattr(env, "refuge_index", ()))
        # The benthic groups (a depth habitat, no policy) that the
        # training worlds' depleted patches act on (section 223.12).
        self.benthic_mask = tensor([
            (not fg.is_decision_maker) and getattr(fg, "capacity_map", None) is not None
            for fg in groups], torch.bool)[None, :, None]
        self.refuge_on = bool(refuge_rows)
        # Section 274: groups scaled back to their start totals after the
        # warm-up (``lib/runners/warmup.py``), and which of them carry a
        # tissue reserve that scales with the tonnes.
        from lib.runners.warmup import carries_tissue_reserve
        self.reanchor_mask = tensor([bool(getattr(fg, "warmup_reanchor", False)) for fg in groups],
                                    torch.bool)
        self.reanchor_tissue = tensor([carries_tissue_reserve(fg) for fg in groups], torch.bool)
        self.refuge_mask = tensor([j in refuge_rows for j in range(self.G)],
                                  torch.bool)[None, :, None]
        self.refuge_phi = tensor([float(fg.exposed_share) if j in refuge_rows else 0.5
                                  for j, fg in enumerate(groups)])[None, :, None]
        self.refuge_relax = tensor([float(np.exp(-fg.refuge_exchange_rate))
                                    if j in refuge_rows else 1.0
                                    for j, fg in enumerate(groups)])[None, :, None]
        # Juvenile compartments, mirror of ``ecosystem_env/stages.py``: J
        # rides inside B as its own [E, G, C] state (zero for an unstaged
        # group), moves with B and is eaten per pair [f_J, f_A].
        self.stages_on = bool(getattr(env, "_has_stages", False))
        self.stage_cols = tuple(int(j) for j in getattr(env, "stage_rows", ())) if self.stages_on else ()
        if self.stages_on:
            self.stage_index = tensor(self.stage_cols, torch.long)
            self.stage_mask = tensor([j in self.stage_cols for j in range(self.G)],
                                     torch.bool)[None, :, None]
            self.stage_kappa = tensor(env.stage_kappa)[None, :, None]
            self.stage_keep = tensor(env.stage_keep)[None, :, None]
            self.stage_rho = tensor(env.stage_rho)[:, :, None]
            self.stage_start = tensor(env.stage_start)[:, :, None]
            self.stage_f_j = tensor(env.stage_f_j)[None, :, :, None]
            self.stage_f_a = tensor(env.stage_f_a)[None, :, :, None]
        # Section 321 (stages.py): stage M1 per tick (keep factors J / A,
        # with --mortality and --mortality_multiplier) and stage growth.
        m1_mask = np.asarray(getattr(env, "stage_m1_mask", np.zeros(self.G, bool)), dtype=bool)
        self.stage_m1_on = (self.stages_on and bool(m1_mask.any())
                            and bool(env.apply_natural_mortality))
        if self.stage_m1_on:
            scale = max(0.0, float(getattr(env, "mortality_multiplier", 1.0)))
            rate = np.asarray(env.stage_m1_rate, dtype=np.float64) * scale
            self.stage_m1_mask = tensor(m1_mask, torch.bool)[None, :, None]
            self.stage_m1_keep_j = tensor(np.clip(1.0 - rate[0], 0.0, None))[None, :, None]
            self.stage_m1_keep_a = tensor(np.clip(1.0 - rate[1], 0.0, None))[None, :, None]
        growth_mask = np.asarray(getattr(env, "stage_growth_mask", np.zeros(self.G, bool)), dtype=bool)
        self.stage_growth_on = self.stages_on and bool(growth_mask.any())
        if self.stage_growth_on:
            self.stage_growth_mask = tensor(growth_mask, torch.bool)[None, :, None]
            self.stage_growth_ref = tensor(env.stage_growth_ref)[None, :, None]
        # Section 250: open-population groups, mirror of ``stages.exchange``:
        # emigration per stage and the recruit import into J (per cell and
        # tick) at the month's fill; since section 270 shaped over the cells
        # by ``env.stage_import_map`` (equal-cell mean 1; ones = uniform).
        exchange_ids = tuple(getattr(env, "stage_exchange_ids", ()) or ()) if self.stages_on else ()
        self.stage_exchange_on = bool(exchange_ids)
        if self.stage_exchange_on:
            self.stage_exchange_mask = tensor([fid in exchange_ids for fid in self.ids],
                                              torch.bool)[None, :, None]
            self.stage_import = tensor(env.stage_import)[:, :, None]
            # Section 305: the adult import per cell and tick (even), into A.
            self.stage_adult_import = tensor(env.stage_adult_import)[:, :, None]
            self.stage_import_map = tensor(np.asarray(env.stage_import_map, dtype=np.float32)
                                           .reshape(len(self.ids), self.C))[None]
            self.stage_fill = tensor(env.stage_fill)[:, :, None]
            self.stage_emig_keep_j = tensor(env.stage_emig_keep[0])[None, :, None]
            self.stage_emig_keep_a = tensor(env.stage_emig_keep[1])[None, :, None]
        # Section 245: open pools, mirror of ``ecosystem_env/open_pool.py``:
        # B <- T + (B (1 + g) - T) exp(-k) after M1, no logistic, no K.
        open_ids = tuple(getattr(env, "open_ids", ()))
        self.open_on = bool(open_ids)
        if self.open_on:
            self.open_mask = tensor([fid in open_ids for fid in self.ids],
                                    torch.bool)[None, :, None]
            self.open_target = tensor(np.stack([
                np.asarray(env.open_target[fid], dtype=np.float32).reshape(-1)
                if fid in open_ids else np.zeros(self.C, dtype=np.float32)
                for fid in self.ids]))[None]
            self.open_keep = tensor([
                float(np.exp(-env.fgs[fid].open_pool["rate"])) if fid in open_ids else 1.0
                for fid in self.ids])[None, :, None]
            # Section 295: per-month targets (12, G, C) and the tick ->
            # month weights (T, 12) of a pool with ``outside_depth_season``
            # (``open_pool.target``); pools without it repeat their target.
            months = getattr(env, "open_target_months", {}) or {}
            self.open_months = None
            if months:
                self.open_months = tensor(np.stack([
                    np.asarray(months[fid], dtype=np.float32).reshape(12, -1)
                    if fid in months else np.repeat(
                        (np.asarray(env.open_target[fid], dtype=np.float32).reshape(1, -1)
                         if fid in open_ids else np.zeros((1, self.C), dtype=np.float32)), 12, axis=0)
                    for fid in self.ids], axis=1))
                self.open_month_weights = tensor(env.open_month_weights)
            seasons = [env.open_season.get(fid) for fid in open_ids]
            self.open_season = None
            if any(t is not None for t in seasons):
                period = next(len(t) for t in seasons if t is not None)
                self.open_season = tensor(np.stack([
                    np.asarray(env.open_season[fid], dtype=np.float32)
                    if fid in open_ids and env.open_season.get(fid) is not None
                    else np.ones(period, dtype=np.float32)
                    for fid in self.ids], axis=1))[:, :, None]
        # Section 246: migrating decision makers, mirror of
        # ``open_pool.migrate``: the group total relaxes towards
        # density x N_cells x season(t); export pro rata with the reserve,
        # import on the entry cells with fill(t) x max_energy_reserve.
        dm_open = tuple(getattr(env, "open_dm_ids", ()))
        self.open_dm_on = bool(dm_open)
        if self.open_dm_on:
            self.open_dm_mask = tensor([fid in dm_open for fid in self.ids],
                                       torch.bool)[None, :, None]
            # The reward ledger reads it per DM row: [1, D].
            self.open_dm_rows = tensor([fid in dm_open for fid in self.dm_ids],
                                       torch.bool)[None, :]
            self.open_dm_total = tensor([env.open_dm_total.get(fid, 0.0)
                                         for fid in self.ids])[None, :, None]
            self.open_dm_keep = tensor([
                float(np.exp(-env.fgs[fid].open_pool["rate"])) if fid in dm_open else 1.0
                for fid in self.ids])[None, :, None]
            # 1 - exp(-k) and the target in float64, as the reference: for a
            # small k the float32 keep loses ~1e-5 of the net (section 250).
            self.open_dm_flux64 = torch.tensor([
                -math.expm1(-float(env.fgs[fid].open_pool["rate"])) if fid in dm_open else 0.0
                for fid in self.ids], dtype=self.wide, device=self.device)[None, :, None]
            self.open_dm_total64 = torch.tensor([env.open_dm_total.get(fid, 0.0) for fid in self.ids],
                                                dtype=self.wide, device=self.device)[None, :, None]
            self.open_dm_entry = tensor(np.stack([
                np.asarray(env.open_dm_entry[fid], dtype=np.float32).reshape(-1)
                if fid in dm_open else np.zeros(self.C, dtype=np.float32)
                for fid in self.ids]))[None]
            # Section 364: groups whose arrivals join the residents (pro rata
            # with the adults of the cells holding a unit; the entry cells
            # when none does), as ``open_pool.resident_weights``.
            residents = getattr(env, "open_dm_residents", {})
            self.open_dm_resident_on = any(residents.get(fid, False) for fid in dm_open)
            if self.open_dm_resident_on:
                self.open_dm_resident = tensor([bool(residents.get(fid, False)) for fid in self.ids],
                                               torch.bool)[None, :, None]
                self.open_dm_unit = tensor([float(getattr(env.fgs[fid], "min_split_biomass", 0.0) or 0.0)
                                            for fid in self.ids])[None, :, None]
            daylight_on = bool(getattr(env, "_has_daylight", False))
            self.open_dm_tables = daylight_on
            if daylight_on:
                period = int(env.light_period)

                def per_tick(table, fid):
                    value = table.get(fid) if fid in dm_open else None
                    return (np.asarray(value, dtype=np.float32) if value is not None
                            else np.ones(period, dtype=np.float32))
                self.open_dm_season = tensor(np.stack(
                    [per_tick(env.open_dm_season, fid) for fid in self.ids], axis=1))[:, :, None]
                self.open_dm_season64 = torch.tensor(np.stack(
                    [np.asarray(env.open_dm_season[fid], dtype=np.float64)
                     if fid in dm_open and env.open_dm_season.get(fid) is not None
                     else np.ones(period) for fid in self.ids], axis=1),
                    dtype=self.wide, device=self.device)[:, :, None]
                self.open_dm_fill = tensor(np.stack(
                    [per_tick(env.open_dm_fill, fid) for fid in self.ids], axis=1))[:, :, None]
            else:
                self.open_dm_season = None
                self.open_dm_fill = tensor([float(env.open_dm_fill.get(fid, 0.0))
                                            for fid in self.ids])[None, :, None]
        # Section 409: staged, migrating groups whose juveniles exchange with
        # the outside too, mirror of ``stages.outside_exchange``: the J total
        # relaxes at the group's rate towards the adults' target x s / (1 - s);
        # arrivals join the cells holding a unit (``stages.outside_unit``).
        outside_ids = tuple(getattr(env, "stage_outside_ids", ()) or ()) if self.stages_on else ()
        self.stage_outside_on = bool(outside_ids)
        if self.stage_outside_on:
            from lib.environments.ecosystem_env import stages as _stages
            self.stage_outside_mask = tensor([fid in outside_ids for fid in self.ids],
                                             torch.bool)[None, :, None]
            self.stage_outside_unit = tensor([_stages.outside_unit(env.fgs[fid])
                                              for fid in self.ids])[None, :, None]
        # The reward ledger (energy_ledger.py) covers every DM that exchanges
        # with the outside: the migrating ones and the open-population
        # groups (section 250). [1, D].
        ledger_ids = set(dm_open) | set(exchange_ids)
        self.ledger_on = bool(ledger_ids)
        if self.ledger_on:
            self.ledger_rows = tensor([fid in ledger_ids for fid in self.dm_ids],
                                      torch.bool)[None, :]
        # Section 245: per-cell depth multiplier on a pair's attack rate,
        # mirror of ``interactions.build_pair_depth_maps``: [1, D, G, C].
        self.pair_depth = (
            tensor(np.asarray(env.pair_depth_mult, dtype=np.float32).reshape(
                self.D, self.G, self.C))[None]
            if getattr(env, "_has_pair_depth", False) else None)
        self.threshold = tensor([max(0.0, fg.min_split_biomass * fg.extinction_threshold_factor) for fg in groups])[None, :, None]
        # Same product, per DM and broadcast over the direction axis of
        # ``b_out``, for the sub-threshold split suppression in
        # ``movement``. Mirrors the reference's ``_dm_split_thr`` /
        # ``_dm_split_thr_any`` (see state.py); 0 opts out, exactly as the
        # extinction sweep itself does.
        self.split_thr = self.threshold[:, self.dm_index][:, :, :, None]
        self.split_thr_any = bool((self.threshold[:, self.dm_index] > 0).any())
        # ``--mortality_multiplier`` scales every FG's rate, exactly as
        # the reference does in ``population_change``; the default 1.0
        # keeps this vector bit-identical.
        # ``--mass-balance`` mirror of the reference's
        # ``_charge_growth_to_reserve``; False keeps ``population``
        # bit-identical to the pre-change kernel.
        self.mass_balance = bool(getattr(env, "mass_balance", False))
        mortality_scale = max(0.0, float(getattr(env, "mortality_multiplier", 1.0)))
        # Every group: a non decision maker's M1 (section 173) scales its
        # biomass before growth, never its reserve slot.
        self.mortality_keep = tensor([
            max(0.0, 1.0 - max(0.0, fg.natural_mortality) * mortality_scale)
            if env.apply_natural_mortality else 1.0
            for fg in groups
        ])[None, :, None]
        # Exposure-weighted M1 (section 139), mirroring
        # ``natural_mortality.components``: per group [1, G, 1] shares,
        # depth-risk ratio, floor and references, and a (T, G, 1) visual
        # light multiplier. Groups without it keep ``mortality_keep``.
        exposure = getattr(env, "m1_exposure", {}) or {}
        self.m1_exposure_on = bool(exposure) and env.apply_natural_mortality
        if self.m1_exposure_on:
            def column(key, default):
                return tensor([float(exposure[f][key]) if f in exposure
                               else default for f in self.ids])[None, :, None]
            self.m1_flag = tensor([f in exposure for f in self.ids],
                                  torch.bool)[None, :, None]
            self.m1_rate = 1.0 - self.mortality_keep
            self.m1_visual = column("visual", 0.0)
            self.m1_tactile = column("tactile", 0.0)
            self.m1_rho = column("rho", 1.0)
            self.m1_floor = column("floor", 0.0)
            self.m1_v_ref = column("v_ref", 1.0)
            self.m1_d_ref = column("d_ref", 1.0)
            light = np.ones((self.light_period, self.G), dtype=np.float32)
            for j, fid in enumerate(self.ids):
                table = exposure.get(fid, {}).get("light")
                if table is not None:
                    light[:, j] = table
            self.m1_light = tensor(light)[:, :, None]
            self.m1_light_on = any(exposure[f].get("light") is not None
                                   for f in exposure)
        # Impact pressure (section 161). Mortality tables for every group
        # (non decision makers too: bottom trawling on the benthos), cost
        # tables for the DMs only (the reference's ``dm_impact_tables``;
        # a group without actions has no cost to scale). A field belongs
        # to a world, so ``impact_fields`` turns the fields into per-cell
        # rates once per world on the host and the tick only multiplies.
        # No table keeps the tick bit-identical.
        self.impact_loss_tables = []
        for fid in self.ids:
            entries = []
            for impact_id, block in (env.fgs[fid].params.get("impact") or {}).items():
                table = extract_impact_table(block)
                if table is not None:
                    entries.append((impact_id, table))
            self.impact_loss_tables.append(entries)
        self.impact_tables = [list(entries) for entries in env.dm_impact_tables]
        self.impact_ids = tuple(sorted(
            {impact_id for entries in self.impact_loss_tables + self.impact_tables
             for impact_id, _ in entries}))
        self.has_impacts = bool(self.impact_ids)
        # The loss field carries one more row per staged group: the
        # juveniles' rate sum(bf s_J) (stages.py fishing selectivity).
        self.juvenile_selectivity = [
            getattr(env, "juvenile_selectivity", {}).get(self.ids[j], {}) for j in self.stage_cols]
        self.impact_rows = self.G + len(self.stage_cols)
        # Observable impacts (section 161): raw field values read into the
        # compact layout after the observed groups, in the own cell and in
        # each neighbour, exactly as ``observations.build_observation_batch``.
        self.observed_impacts = tuple(env.observable_impact_vars)
        self.n_obs_imp = len(self.observed_impacts)
        self._build_indices(env)

    def refresh_temperature(self, env):
        """Section 376: copy ``env``'s Q10 tables (after
        ``interactions.set_temperature_shift``) into the model's tensors in
        place - metabolism, ingestion and growth of the decision makers and
        the grazing NDMs' - so a running rollout and its captured CUDA
        graphs take the new water temperature from the next tick."""
        with torch.no_grad():
            if self.metabolism_temp is not None:
                self.metabolism_temp.copy_(self.tensor(env.metabolism_temp_table))
            if self.ingestion_temp is not None:
                self.ingestion_temp.copy_(self.tensor(env.ingestion_temp_table))
            if self.growth_temp is not None:
                table = np.ones((self.light_period, self.G), dtype=np.float32)
                for i, fid in enumerate(env.dm_ids):
                    table[:, self.ids.index(fid)] = env.growth_temp_table[:, i]
                self.growth_temp.copy_(self.tensor(table)[:, :, None])
            if self.temp_obs_table is not None:
                # Section 403: the observed layer temperature follows the shift.
                self.temp_obs_table.copy_(self.tensor(env.temperature_obs_table))
            for mine, entry in zip(self.ndm_grazers, getattr(env, "ndm_grazers", [])):
                if mine["temperature"] is not None and entry["temperature"] is not None:
                    mine["temperature"].copy_(self.tensor(
                        np.asarray(entry["temperature"], dtype=np.float32))[:, None])

    def refresh_open_targets(self, env):
        """Section 366: copy ``env``'s open-pool targets and migrating
        totals (after ``open_pool.set_outside_scale``) into the model's
        tensors in place, so a running rollout and its captured CUDA
        graphs take them from the next tick. The layout is the one
        ``__init__`` built."""
        open_ids = tuple(getattr(env, "open_ids", ()))
        with torch.no_grad():
            if self.open_on:
                self.open_target.copy_(self.tensor(np.stack([
                    np.asarray(env.open_target[fid], dtype=np.float32).reshape(-1)
                    if fid in open_ids else np.zeros(self.C, dtype=np.float32)
                    for fid in self.ids]))[None])
                months = getattr(env, "open_target_months", {}) or {}
                if self.open_months is not None:
                    self.open_months.copy_(self.tensor(np.stack([
                        np.asarray(months[fid], dtype=np.float32).reshape(12, -1)
                        if fid in months else np.repeat(
                            (np.asarray(env.open_target[fid], dtype=np.float32).reshape(1, -1)
                             if fid in open_ids else np.zeros((1, self.C), dtype=np.float32)),
                            12, axis=0)
                        for fid in self.ids], axis=1)))
            if self.open_dm_on:
                totals = [env.open_dm_total.get(fid, 0.0) for fid in self.ids]
                self.open_dm_total.copy_(self.tensor(totals)[None, :, None])
                self.open_dm_total64.copy_(torch.tensor(
                    totals, dtype=self.wide, device=self.device)[None, :, None])

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def _build_indices(self, env):
        yy, xx = np.indices((self.H, self.W))
        self.current_x = self.tensor(xx.ravel())
        self.current_y = self.tensor(yy.ravel())
        coords = ((yy - 1, xx), (yy, xx + 1), (yy + 1, xx), (yy, xx - 1))
        neighbors, valid = [], []
        for y, x in coords:
            valid.append(((y >= 0) & (y < self.H) & (x >= 0) & (x < self.W)).ravel())
            neighbors.append((np.clip(y, 0, self.H - 1) * self.W + np.clip(x, 0, self.W - 1)).ravel())
        self.neighbors = self.tensor(np.array(neighbors), torch.long)
        self.neighbor_valid = self.tensor(np.array(valid))
        self.outside = 1.0 - self.neighbor_valid

        # Pack the CPU observation contract directly into [D, C, F], avoiding
        # per-species tensor stacking and transposes during every tick.
        obs_indices = np.zeros((self.D, self.C, self.F), dtype=np.int64)
        obs_valid = np.zeros_like(obs_indices, dtype=np.float32)
        # Section 273: each neighbour slot's own-cell twin and its weight w;
        # the slot reads c + w (n - c) where w < 1 (``observations``).
        obs_centre = np.zeros_like(obs_indices)
        obs_weight = np.ones_like(obs_valid)
        nbr_w = getattr(env, "obs_nbr_w", None)
        cells = np.arange(self.C)
        # Channel layout of the bank assembled in ``observations``:
        #   [biomass (G)] [visible] [energy_level (G)]
        # where the visible block is one vector of G channels in the shared
        # case and one block of G channels PER OBSERVER when a pair floor
        # exists, because then "what I can see" depends on who is looking.
        #   [biomass (G)] [visible] [energy_level (G)] [light] [impacts]
        # With juvenile compartments two blocks follow the impacts:
        #   [juvenile (G)] [juvenile visible (G, or D x G with pair floors)]
        # an observer reads its own J raw and another group's J visible-
        # scaled, after the observed biomasses (stages.py).
        pair = self.pair_visibility is not None
        visible_base = self.G
        energy_base = self.G + (self.D * self.G if pair else self.G)
        impact_base = energy_base + self.G + (1 if self.daylight else 0)
        impacts = [impact_base + k for k in range(self.n_obs_imp)]
        juvenile_base = impact_base + self.n_obs_imp
        juvenile_visible_base = juvenile_base + self.G
        # Section 271: the set-point room block (D channels) closes the bank.
        set_point_base = juvenile_base + (
            (self.G + (self.D * self.G if pair else self.G)) if self.stages_on else 0)
        # Section 311: the bed-depth channel.
        depth_base = set_point_base + (self.D if self.set_point_obs else 0)
        # Section 403: the water-temperature block (D channels) closes the bank.
        temp_base = depth_base + (1 if self.depth_obs else 0)
        for d, own in enumerate(self.dm_positions):
            others = list(env.obs_others_idx[d])
            visible = [visible_base + (d * self.G + j if pair else j)
                       for j in others]
            for j in (getattr(env, "obs_juvenile_idx", None) or [[]] * self.D)[d]:
                j = int(j)
                visible.append(juvenile_base + j if j == own else
                               juvenile_visible_base + (d * self.G + j if pair else j))
            channels = [own, energy_base + own] + visible + impacts
            # Section 300: a DM outside an impact's ``observed_by`` reads its
            # slots as zero (``env.dm_impact_obs``), centre and neighbours.
            imp_seen = [float(x) for x in getattr(env, "dm_impact_obs", np.ones((self.D, len(impacts))))[d]]
            for k, channel in enumerate(channels):
                obs_indices[d, :, k] = channel * self.C + cells
                obs_valid[d, :, k] = imp_seen[k - (len(channels) - len(impacts))] if k >= len(channels) - len(impacts) else 1.0
            offset = len(channels)
            weights = (list(nbr_w[d]) if nbr_w is not None
                       else [1.0] * (1 + len(visible)))
            weights = weights + [1.0] * len(impacts)
            for direction in range(4):
                nbr_channels = [own] + visible + impacts
                for k, channel in enumerate(nbr_channels):
                    obs_indices[d, :, offset] = channel * self.C + neighbors[direction]
                    obs_valid[d, :, offset] = valid[direction] * (
                        imp_seen[k - (len(nbr_channels) - len(impacts))]
                        if k >= len(nbr_channels) - len(impacts) else 1.0)
                    obs_centre[d, :, offset] = channel * self.C + cells
                    obs_weight[d, :, offset] = weights[k]
                    offset += 1
            if self.daylight:
                # One broadcast light channel after the energy block, read
                # into the last slot of the DM's compact layout (the one
                # before the set-point room, section 271).
                obs_indices[d, :, offset] = (energy_base + self.G) * self.C + cells
                obs_valid[d, :, offset] = 1.0
                offset += 1
            if d in self.set_point_obs:
                obs_indices[d, :, offset] = (set_point_base + d) * self.C + cells
                obs_valid[d, :, offset] = 1.0
                offset += 1
            if d in self.depth_obs:
                # Section 311: own bed depth, then N, E, S, W. Off the grid
                # the clipped index is the edge cell itself: it reads its own
                # depth, not 0 (section 384, depth_observation.neighbour_fields).
                obs_indices[d, :, offset] = depth_base * self.C + cells
                obs_valid[d, :, offset] = 1.0
                offset += 1
                for direction in range(4):
                    obs_indices[d, :, offset] = depth_base * self.C + neighbors[direction]
                    obs_valid[d, :, offset] = 1.0
                    offset += 1
            if d in self.temp_obs:
                # Section 403: the own layer's temperature, the last slot.
                obs_indices[d, :, offset] = (temp_base + d) * self.C + cells
                obs_valid[d, :, offset] = 1.0
                offset += 1
            if offset != self.in_dims[d]:
                raise AssertionError(f"{self.dm_ids[d]}: compact layout {offset} != in_dim {self.in_dims[d]}")
        self.obs_indices = self.tensor(obs_indices, torch.long)
        self.obs_valid = self.tensor(obs_valid)
        self.nbr_blend = bool((obs_weight < 1.0).any())
        if self.nbr_blend:
            self.obs_centre = self.tensor(obs_centre, torch.long)
            self.obs_weight = self.tensor(obs_weight)
            self.obs_blend_mask = self.tensor(obs_weight < 1.0, torch.bool)
        self._build_encounter(env)

        # Match the reference's edge tie order, including NumPy's argsort
        # behavior. This is immutable metadata, computed only once.
        edge_weights = env._edge_imm_weights.ravel()
        edge_indices = np.flatnonzero(edge_weights > 0)
        order = np.argsort(-edge_weights[edge_indices])
        edge_indices = edge_indices[order]
        self.edge_indices = self.tensor(edge_indices, torch.long)
        self.edge_weights = self.tensor(edge_weights[edge_indices])
        self.edge_cumsum = self.edge_weights.cumsum(0)
        self.edge_ranks = torch.arange(1, len(edge_indices) + 1, device=self.device)

    def _build_encounter(self, env):
        """Section 275: the encounter draws in the compact layout.

        One draw per (observer d, drawing channel s, region r): read at the
        slot holding the channel's density in that region, keyed by the
        counter ((d G + j) 5 + r) C + cell (``encounter``). Every slot then
        follows a draw (``enc_follow``: its channel's source in its region,
        -1 = none, shown as read), and a neighbour slot not entered falls back
        to its channel's own-cell slot (``enc_fallback``)."""
        self.encounter_on = bool(getattr(env, "_has_encounter", False))
        if not self.encounter_on:
            return
        n_imp = self.n_obs_imp
        follow = np.full((self.D, self.F), -1, dtype=np.int64)
        fallback = np.tile(np.arange(self.F, dtype=np.int64), (self.D, 1))
        draws = []
        slot_draw = []          # (d, slot, draw key) to resolve after ordering
        for d in range(self.D):
            enc = env.obs_encounter[d]
            n_ch = len(enc["targets"])
            centre_len = 2 + (n_ch - 1) + n_imp
            nbr_len = n_ch + n_imp

            def slot(k, r):
                if r == 0:
                    return 0 if k == 0 else 1 + k
                return centre_len + (r - 1) * nbr_len + k

            kind = {}
            for s, comp in enumerate(enc["components"]):
                if comp is None:
                    continue
                for r in range(encounter.REGIONS):
                    if r == 0 and s == 0:
                        continue
                    sh, ka = comp["own" if r == 0 else "neighbour"]
                    entered = encounter.entered_share(sh)
                    finite = [(x, k) for x, k in zip(sh, ka) if not np.isinf(k)]
                    if r == 0 and not finite:
                        continue        # diffuse in the own cell: shown as read
                    if entered == 0.0:
                        kind[(s, r)] = "away"      # never there: the own reading
                        continue
                    kind[(s, r)] = ("draw", len(draws))
                    draws.append({"d": d, "f": slot(s, r), "finite": finite,
                                  "diffuse": encounter.diffuse_share(sh, ka),
                                  "entered": entered,
                                  "base": encounter.counter_base(
                                      d, enc["targets"][s], r, self.G, self.C)})
            for k in range(n_ch):
                for r in range(encounter.REGIONS):
                    how = kind.get((enc["source"][k], r))
                    if how is None:
                        continue
                    slot_draw.append((d, slot(k, r), how))
                    if r > 0:
                        fallback[d, slot(k, r)] = slot(k, 0)
        # Order the draws by their number of finite components so the
        # component loop runs over slices of equal width.
        order = sorted(range(len(draws)), key=lambda i: len(draws[i]["finite"]))
        position = {old: new for new, old in enumerate(order)}
        draws = [draws[i] for i in order]
        P = len(draws)
        for d, f, how in slot_draw:
            follow[d, f] = P + 1 if how == "away" else position[how[1]]
        follow[follow < 0] = P          # shown as read
        self.enc_P = P
        self.enc_groups = []
        start = 0
        while start < P:
            width = len(draws[start]["finite"])
            end = start
            while end < P and len(draws[end]["finite"]) == width:
                end += 1
            if width:
                share = np.array([[x for x, _ in dr["finite"]] for dr in draws[start:end]], np.float32)
                kappa = np.array([[k for _, k in dr["finite"]] for dr in draws[start:end]], np.float32)
                self.enc_groups.append((start, end, self.tensor(share[None, :, None, :]),
                                        self.tensor(kappa[None, :, None, :])))
            start = end
        self.enc_draw_d = self.tensor([dr["d"] for dr in draws], torch.long)
        self.enc_draw_f = self.tensor([dr["f"] for dr in draws], torch.long)
        counters = (np.asarray([dr["base"] for dr in draws], dtype=np.int64)[:, None]
                    + np.arange(self.C, dtype=np.int64)[None])
        # The per-cell half of the hash is fixed: computed once (int32 bits).
        self.enc_cell_hash = self.tensor(
            encounter.hash32(counters.reshape(-1) + 1).astype(np.uint32).view(np.int32)
            .reshape(counters.shape), torch.int32)
        self.enc_diffuse = self.tensor(np.asarray([dr["diffuse"] for dr in draws],
                                                  np.float32)[None, :, None])
        self.enc_entered = self.tensor(np.asarray([dr["entered"] for dr in draws],
                                                  np.float32)[None, :, None])
        self.enc_follow = self.tensor(follow, torch.long)
        self.enc_fallback = self.tensor(fallback, torch.long)

    def encounter_view(self, raw, keys, tick):
        """Apply the encounter rule to the raw compact observation [E, D, C, F]."""
        E = raw.shape[0]
        density = raw.permute(0, 1, 3, 2)[:, self.enc_draw_d, self.enc_draw_f]   # [E, P, C]
        key = fold_in(fold_in(keys, tick), encounter.STREAM).to(torch.int32)
        u = uniform_bits_i32(key[:, None, None] ^ self.enc_cell_hash[None])
        p = self.enc_diffuse * (density > 0).to(density.dtype)
        for start, end, share, kappa in self.enc_groups:
            n = density[:, start:end, :, None]
            part = p[:, start:end]
            for k in range(share.shape[-1]):
                part = part + share[..., k] * -torch.expm1(-kappa[..., k] * n[..., 0])
            p[:, start:end] = part
        p = torch.minimum(p, self.enc_entered)
        # 0 met, 1 entered and met nothing, 2 never there; two constant rows
        # for slots shown as read (0) and never entered (2).
        code = (u >= p).to(torch.uint8) + (u >= self.enc_entered).to(torch.uint8)
        code = torch.cat((code, torch.zeros((E, 1, self.C), dtype=torch.uint8, device=raw.device),
                          torch.full((E, 1, self.C), 2, dtype=torch.uint8, device=raw.device)), 1)
        code = code[:, self.enc_follow].permute(0, 1, 3, 2)                       # [E, D, C, F]
        seen = raw * (code == 0).to(raw.dtype)
        back = torch.gather(seen, 3, self.enc_fallback[None, :, None, :].expand_as(seen))
        return torch.where(code == 2, back, seen)

    def import_state(self, environments):
        """Explicit host boundary for reference fixtures or initial uploads."""
        b = np.stack([np.stack([e.fgs[f].biomass for f in self.ids]) for e in environments])
        r = np.stack([np.stack([e.fgs[f].energy_reserve for f in self.ids]) for e in environments])
        h = np.stack([e.prev_hidden_frac for e in environments])
        return (self.tensor(b).flatten(2), self.tensor(r).flatten(2),
                self.tensor(h).flatten(2))

    def impact_fields(self, maps):
        """Per-world impact loss rate [N, G, C] and cost surcharge [N, D, C].

        ``maps`` holds one ``{impact_id: (H, W) field}`` per world. Each
        group sums, over the impacts it is affected by, its tables'
        ``biomass_factor`` (the fraction of standing biomass removed per
        tick, ``impacts.compute_impact_mortality``); each DM also sums the
        ``energy_factor`` (the extra multiple of every action cost,
        ``impacts.impact_energy_cost_factor``). A missing field is skipped,
        as there. Host side, once per world, never inside a tick.
        """
        loss = np.zeros((len(maps), self.impact_rows, self.C), dtype=np.float32)
        cost = np.zeros((len(maps), self.D, self.C), dtype=np.float32)
        for w, fields in enumerate(maps):
            for rows, out, column in ((self.impact_loss_tables, loss, 0),
                                      (self.impact_tables, cost, 1)):
                for i, entries in enumerate(rows):
                    for impact_id, table in entries:
                        field = fields.get(impact_id)
                        if field is None:
                            continue
                        factors = interp_impact(
                            table, np.asarray(field, dtype=np.float32).reshape(-1))
                        out[w, i] += factors[column]
            # Juvenile rows (stages.py): sum over impacts of bf x s_J.
            for k, j in enumerate(self.stage_cols):
                for impact_id, table in self.impact_loss_tables[j]:
                    field = fields.get(impact_id)
                    if field is None:
                        continue
                    factors = interp_impact(
                        table, np.asarray(field, dtype=np.float32).reshape(-1))
                    s = float(self.juvenile_selectivity[k].get(impact_id, 1.0))
                    loss[w, self.G + k] += factors[0] * np.float32(s)
        return self.tensor(loss), self.tensor(cost)

    def impact_observations(self, maps):
        """Observable impact fields per world, [N, n_obs_imp, C].

        Raw values, a missing field as zeros, in ``observable_impact_vars``
        order (``impacts.observable_impact_layers``).
        """
        out = np.zeros((len(maps), self.n_obs_imp, self.C), dtype=np.float32)
        for w, fields in enumerate(maps):
            for k, impact_id in enumerate(self.observed_impacts):
                field = fields.get(impact_id)
                if field is not None:
                    out[w, k] = np.asarray(field, dtype=np.float32).reshape(-1)
        return self.tensor(out)

    def import_impact_observations(self, environments):
        """Observable impact fields of reference envs (fixture upload)."""
        return self.impact_observations([
            {impact_id: env.grid.get_map(impact_id) for impact_id in self.observed_impacts
             if env.grid.get_map(impact_id) is not None}
            for env in environments])

    def import_impacts(self, environments):
        """Impact fields of reference envs (fixture upload)."""
        maps = []
        for env in environments:
            fields = {}
            for impact_id in self.impact_ids:
                field = env.grid.get_map(impact_id)
                if field is not None:
                    fields[impact_id] = field
            maps.append(fields)
        return self.impact_fields(maps)

    def impact_mortality(self, biomass, reserve, loss_rate, juvenile=None):
        """Direct impact mortality, before predation (Method.pdf 1-6).

        Mirrors ``impacts.apply_impact_mortality``: the loss is
        ``B * loss_rate`` per cell of every group ([E, G, C]), the reserve
        shrinks with the biomass, and the cell cannot go below zero. With
        juvenile compartments ``loss_rate`` carries one more row per staged
        group (``impact_fields``) and the third value is J after its share
        of the group's loss, clipped to [0, min(J, group loss)].
        """
        group_rate = loss_rate[:, :self.G] if self.stages_on else loss_rate
        loss = biomass * group_rate
        reduction = torch.where(loss > 0, ((biomass - loss) / (biomass + 1e-9)).clamp(0.0, 1.0), 1.0)
        if self.nutrients_on:
            # A producer's nutrient pool is not removed with it (172).
            reduction = torch.where(self.nutrient, 1.0, reduction)
        after = (biomass - loss).clamp_min(0)
        if juvenile is None:
            return after, reserve * reduction
        rate = torch.zeros_like(biomass).index_copy(1, self.stage_index, loss_rate[:, self.G:])
        actual = torch.minimum(loss, biomass)
        j_loss = torch.minimum((juvenile * rate).clamp_min(0), torch.minimum(juvenile, actual))
        juvenile = torch.minimum(juvenile - j_loss, after)
        return after, reserve * reduction, juvenile

    def energy_level(self, biomass, reserve):
        safe_b = torch.where(biomass > 1e-9, biomass, 1.0)
        safe_max = torch.where(self.max_reserve != 0, self.max_reserve, 1.0)
        return torch.where((biomass > 1e-9) & (self.max_reserve != 0),
                           reserve / safe_b / safe_max, 0.0)

    def initial_nutrients(self, reserve, light_start):
        """``reserve`` with every producer's pool set to the surface
        climatology of each world's start tick (section 172); the CPU
        environment does the same in ``initialise_nutrient_pools``."""
        if not self.nutrients_on:
            return reserve
        pools = self.nutrient_initial[light_start.reshape(-1)]   # [E, G, 1]
        return torch.where(self.nutrient, pools.expand_as(reserve), reserve)

    def light_starts(self, environments):
        """Per-world year tick of the reference envs (fixture upload)."""
        return self.tensor([getattr(e, "light_start", 0) for e in environments],
                           torch.long)

    def light_index(self, light_start, tick):
        """Year tick per world, or None without the daylight calendar."""
        if not self.calendar:
            return None
        if light_start is None:
            light_start = torch.zeros((), dtype=torch.long, device=self.device)
        return torch.remainder(light_start + tick, self.light_period)

    def observations(self, biomass, reserve, hidden, light_index=None,
                     impact_obs=None, juvenile=None, tick=None, keys=None,
                     climate_shift=None):
        """Compact per-DM observations [E, D, C, F].

        ``climate_shift`` [E] (deg C, section 403) is each world's own
        temperature shift on top of the model's (env's) shift; None = 0.
        It only moves the water-temperature slot here; ``step`` takes it
        for the rates.

        ``impact_obs`` [E, n_obs_imp, C] holds the observable impact fields
        (``impact_observations``); None reads them as zero, as the
        reference does for a missing map. With the encounter observation
        (section 275) ``tick`` is required and ``keys`` [E] are the worlds'
        keys (default: the reference env's ``current_world_seed``).
        """
        if self.pair_visibility is None:
            visible = biomass * (1.0 - hidden * (1.0 - self.visibility))
        else:
            # [E, D, G, C] -> D consecutive blocks of G channels, indexed by
            # ``_build_indices`` so every observer reads its own row.
            visible = (biomass[:, None] * (1.0 - hidden[:, None]
                                           * (1.0 - self.pair_visibility))).flatten(1, 2)
        energy = self.energy_level(biomass, reserve)
        if self.refuge_on:
            # Observers see a refuge group's accessible part (223.12).
            seen = self.accessible(biomass, reserve)
            if self.pair_visibility is None:
                visible = seen * (1.0 - hidden * (1.0 - self.visibility))
            else:
                visible = (seen[:, None] * (1.0 - hidden[:, None]
                                            * (1.0 - self.pair_visibility))).flatten(1, 2)
            biomass = seen
        parts = [biomass, visible, energy]
        if self.daylight:
            if light_index is None:
                raise ValueError("light_index is required with the daylight calendar")
            light = self.light_obs[light_index].reshape(-1, 1, 1)
            parts.append(light.expand(biomass.shape[0], 1, self.C))
        if self.n_obs_imp:
            if impact_obs is None:
                impact_obs = torch.zeros((biomass.shape[0], self.n_obs_imp, self.C),
                                         device=self.device)
            parts.append(impact_obs)
        if self.stages_on:
            if juvenile is None:
                raise ValueError("juvenile is required with juvenile compartments")
            parts.append(juvenile)
            if self.pair_visibility is None:
                parts.append(juvenile * (1.0 - hidden * (1.0 - self.visibility)))
            else:
                parts.append((juvenile[:, None] * (1.0 - hidden[:, None]
                                                   * (1.0 - self.pair_visibility))).flatten(1, 2))
        if self.set_point_obs:
            # Section 271: each DM's room to its defended level,
            # max(s_T - s, 0), one block of D channels (read by the DMs
            # that observe it).
            if light_index is None:
                raise ValueError("light_index is required with a reserve set point")
            target = self.set_point[light_index.reshape(-1)][:, :, None]
            own = energy[:, self.dm_index]
            parts.append((target - own).clamp_min(0.0).expand(biomass.shape[0], self.D, self.C))
        if self.depth_obs:
            parts.append(self.depth_obs_field.expand(biomass.shape[0], 1, self.C))
        if self.temp_obs:
            # Section 403: each DM's layer temperature this tick, plus the
            # world's own shift, one block of D channels.
            if light_index is None:
                raise ValueError("light_index is required with the temperature observation")
            temp = self.temp_obs_table[light_index.reshape(-1)]
            if climate_shift is not None:
                temp = temp + (climate_shift / TEMP_OBS_UNIT)[:, None]
            parts.append(temp[:, :, None].expand(biomass.shape[0], self.D, self.C))
        bank = torch.cat(parts, dim=1).flatten(1)
        raw = bank[:, self.obs_indices]
        if self.nbr_blend:
            # Section 273: c + w (n - c) on the weighted neighbour slots,
            # in the reference's operation order (float parity).
            centre = bank[:, self.obs_centre]
            raw = torch.where(self.obs_blend_mask,
                              centre + self.obs_weight * (raw - centre), raw)
        if self.encounter_on:
            if tick is None:
                raise ValueError("tick is required with the encounter observation")
            if keys is None:
                keys = torch.full((raw.shape[0],), int(self.current_world_seed),
                                  dtype=torch.int64, device=self.device)
            raw = self.encounter_view(raw, keys, tick)
        return raw * self.obs_valid

    def action_mask(self, biomass):
        batch = biomass.shape[0]
        move = (self.dm_move_mask[None] > 0) & self.can_move
        move = move.expand(batch, self.D, 4, self.C)
        rest = torch.ones((batch, self.D, 1, self.C), device=self.device, dtype=torch.bool)
        eat = (self.eat_mask[None, :, :, None] > 0) & (biomass[:, None] > 0)
        if self.fixed_attack:
            single = eat.any(2, keepdim=True) & self.eat_slot_onehot
            eat = torch.where(self.eat_slot_dm, single, eat)
        return torch.cat((move, rest, eat), dim=2)

    def masked_probabilities(self, logits, biomass, temperature):
        """The masked softmax of logits [..., E, D, C, A] -> [..., E, D, A, C];
        a leading axis holds the frames of an averaged policy (section 312)."""
        logits = logits.transpose(-2, -1)
        masked = logits + torch.where(self.action_mask(biomass), 0.0, -1e9)
        return torch.softmax(masked / temperature, dim=-2)

    def action_probabilities(self, logits, biomass, temperature, forage=False, probs=None,
                             keys=None, tick=None):
        # logits [E,D,C,A]; the -1e9 mask and its temperature treatment match
        # the NumPy implementation, including argmax's first-index tie rule.
        # ``forage=True`` returns ``(probs, forage)``, forage the section 276
        # foraging shares (None without a relocation speed). ``probs``
        # [E,D,A,C] given (a frame-averaged policy, section 312) replaces
        # the masked softmax of ``logits``. ``keys`` [E] (default: the reference
        # env's world seed) and ``tick`` (required) seed the section 313 unit draws.
        if probs is None:
            probs = self.masked_probabilities(logits, biomass, temperature)
        preference = self.eat_preference(probs[:, :, 5:]) if (forage and self.tau_on) else None
        b_dm = biomass[:, self.dm_index]
        small = (b_dm > 0) & (b_dm < self.min_split)
        if self.unit_draws:
            u = self.unit_uniforms(probs.shape[0], keys, tick)
            probs = self.draw_units(probs, b_dm, small, u)
        else:
            # one_hot performs value checks on some Torch backends/releases. A
            # fixed arange comparison has no scalar extraction or dynamic output.
            one_hot = (self.action_indices == probs.argmax(dim=2)[:, :, None]).to(probs.dtype)
            probs = torch.where(small[:, :, None], one_hot, probs)
            if self.unit_splits:
                probs = self.merge_subunit_fractions(probs, b_dm)
        if not forage:
            return probs
        if preference is None:
            return probs, None
        return probs, self.forage_with(probs, preference)

    def unit_uniforms(self, E, keys, tick):
        """[E, D, C] uniforms of ``unit_draws.uniforms`` (section 313)."""
        if tick is None:
            # As the encounter rule: a fixed tick would repeat one draw per cell.
            raise ValueError("tick is required with the section 313 unit draws")
        if keys is None:
            keys = torch.full((E,), int(self.current_world_seed), dtype=torch.int64,
                              device=self.device)
        key = fold_in(fold_in(keys, tick), unit_draws.STREAM).to(torch.int32)
        return uniform_bits_i32(key[:, None, None] ^ self.unit_cell_hash[None])

    def draw_units(self, probs, b_dm, small, u):
        """``unit_draws.apply``: a sub-unit cell takes one action drawn from
        the distribution; a cell of n >= 1 units splits in the shares k / floor(n)
        of a systematic allocation of its floor(n) units, from MAX_UNITS units
        section 159's merge (section 313). ``u`` [E, D, C] the tick's uniforms."""
        cum = probs.cumsum(2)
        target = u[:, :, None] * cum[:, :, -1:]
        index = (cum <= target).sum(2).clamp_max(self.A - 1)
        drawn = (self.action_indices == index[:, :, None]).to(probs.dtype)
        out = torch.where(small[:, :, None], drawn, probs)
        if not self.unit_splits:
            return out
        merged_159 = self.merge_subunit_fractions(out, b_dm)
        stay = probs[:, :, 4:].sum(2, keepdim=True)
        fractions = torch.cat((probs[:, :, :4], stay), dim=2)
        unit = self.min_split[:, :, None]
        n = b_dm / torch.where(self.min_split > 0, self.min_split, 1.0)
        nf = torch.floor(n)[:, :, None]
        part = fractions.cumsum(2)
        part = part / part[:, :, -1:].clamp_min(1e-30) * nf
        # At most nf: float32 rounds nf + u up to nf + 1 for u within half
        # an ulp of 1 (unit_draws.systematic_shares, section 373).
        edges = torch.minimum(torch.floor(part + u[:, :, None]), nf)
        lower = torch.cat((torch.floor(u[:, :, None]), edges[:, :, :-1]), dim=2)
        shares = torch.where(nf >= 1, (edges - lower) / nf.clamp_min(1.0), 0.0)
        scale = shares[:, :, 4:] / stay.clamp_min(1e-30)
        merged = torch.cat((shares[:, :, :4], probs[:, :, 4:] * scale), dim=2)
        drawn_cells = ((unit > 0) & (b_dm[:, :, None] >= unit)
                       & (n[:, :, None] < unit_draws.MAX_UNITS))
        return torch.where(drawn_cells, merged, merged_159)

    @staticmethod
    def eat_preference(eat):
        """``decisions.eat_preference``: eat shares [E, D, N, C] normalised
        per cell, 0 where the cell has none."""
        total = eat.sum(2, keepdim=True)
        return torch.where(total > 0, eat / torch.where(total > 0, total, 1.0), 0.0)

    def forage_with(self, actions, preference):
        """``decisions.forage_with``: eat + (1 - tau) M q."""
        moving = (1.0 - self.tau) * actions[:, :, :4].sum(2)
        return actions[:, :, 5:] + moving[:, :, None] * preference

    def forage_shares(self, actions, forage=None):
        """``decisions.forage_shares``: the predation's foraging shares."""
        if not self.tau_on:
            return actions[:, :, 5:]
        if forage is not None:
            return forage
        return self.forage_with(actions, self.eat_preference(actions[:, :, 5:]))

    def merge_subunit_fractions(self, probs, b_dm):
        # A cell holding >= one unit never hands off less than one unit:
        # sub-unit spatial fractions (stay = rest + eat, and the four
        # moves) go to the fractions holding one, proportionally; with
        # none such the largest takes the cell (first index on ties).
        stay = probs[:, :, 4:].sum(2, keepdim=True)
        fractions = torch.cat((probs[:, :, :4], stay), dim=2)
        unit = self.min_split[:, :, None]
        keep = fractions * b_dm[:, :, None] >= unit
        top = self.fraction_indices == fractions.argmax(dim=2)[:, :, None]
        keep = torch.where(keep.any(dim=2, keepdim=True), keep, top)
        kept = fractions * keep.to(probs.dtype)
        kept = kept / kept.sum(2, keepdim=True).clamp_min(1e-30)
        scale = kept[:, :, 4:] / stay.clamp_min(1e-30)
        merged = torch.cat((kept[:, :, :4], probs[:, :, 4:] * scale), dim=2)
        active = (self.min_split > 0) & (b_dm >= self.min_split)
        return torch.where(active[:, :, None], merged, probs)

    def action_statistics(self, biomass, actions):
        active = (biomass[:, self.dm_index] > 0).to(actions.dtype)
        count = active.sum(-1)
        denom = count.clamp_min(1)
        entropy = -(actions * torch.log(actions + 1e-12)).sum(2)
        move = actions[:, :, :4].sum(2)
        rest = actions[:, :, 4]
        eat = actions[:, :, 5:].sum(2)
        stats = torch.stack([(v * active).sum(-1) / denom for v in (entropy, move, rest, eat)], dim=-1)
        return stats.to(self.wide), (count > 0).to(self.wide)

    def deplete(self, biomass, reserve, factor):
        """Apply a depleted-patch factor [E, 1, C] to the benthic groups
        (section 223.12): a refuge group loses accessible tonnes (its
        refuge stays), any other benthic group biomass and reserve."""
        f = torch.where(self.benthic_mask, factor, torch.ones_like(factor))
        b, r = biomass * f, reserve * f
        if self.refuge_on:
            a = torch.minimum(reserve.clamp_min(0), biomass)
            kept = a * f
            b = torch.where(self.refuge_mask, biomass - (a - kept), b)
            r = torch.where(self.refuge_mask, kept, r)
        return b, r

    def accessible(self, biomass, reserve):
        """Biomass with every refuge group's row replaced by its
        accessible part A (section 223.12)."""
        return torch.where(self.refuge_mask,
                           torch.minimum(reserve.clamp_min(0), biomass), biomass)

    def growth_share(self, b, juvenile, light_index, rows=None):
        """Share w_J of new tonnes that goes to J (``stages.growth_share``);
        ``rows`` indexes the group axis of b/J (None = every group)."""
        if light_index is None:   # no calendar: one annual-mean row
            rho = self.stage_rho[:1].expand(b.shape[0], -1, -1)
        else:
            rho = self.stage_rho[light_index.reshape(-1)]
        kappa = self.stage_kappa
        if rows is not None:
            kappa, rho = kappa[:, rows], rho[:, rows]
        adult = (b - juvenile).clamp_min(0)
        weight = kappa * juvenile + rho * adult
        total = weight + adult
        return torch.where(total > 0, weight / torch.where(total > 0, total, 1.0), 0.0)

    def initial_juvenile(self, biomass, light_start=None):
        """J at the start share of each world's start day (stages.initialise)."""
        if light_start is None:
            light_start = torch.full((biomass.shape[0],), self.light_fixed_start,
                                     dtype=torch.long, device=self.device)
        rows = self.stage_start.shape[0]
        share = self.stage_start[torch.remainder(light_start.reshape(-1), rows)]
        return torch.where(self.stage_mask, biomass * share, 0.0)

    def import_juvenile(self, environments):
        """Juvenile state of reference envs (fixture upload), [E, G, C]."""
        j = np.stack([np.stack([
            e.fgs[f].juvenile if getattr(e.fgs[f], "juvenile", None) is not None
            else np.zeros_like(e.fgs[f].biomass) for f in self.ids]) for e in environments])
        return self.tensor(j).flatten(2)

    def predation(self, biomass, reserve, actions, light_index=None, juvenile=None,
                  forage=None, climate=None):
        b_dm = biomass[:, self.dm_index]
        prey = self.accessible(biomass, reserve) if self.refuge_on else biomass
        # h = min(1, max(0, (1 - s) / (1 - u))), as FunctionalGroup.get_hunger
        # (section 133); u >= 1 closes the window.
        u_dm = self.maintenance[:, self.dm_index]
        hunger = torch.where(
            u_dm < 1.0,
            ((1.0 - self.energy_level(biomass, reserve)[:, self.dm_index])
             / (1.0 - u_dm).clamp_min(1e-12)).clamp(0.0, 1.0),
            torch.zeros_like(u_dm))
        if self.reserve_room:
            hunger = torch.where(self.reserve_room_mask, 1.0, hunger)
        hidden = torch.zeros_like(biomass).index_copy(1, self.dm_index, actions[:, :, 4])
        pair_visible = None
        if self.pair_visibility is None:
            visible = prey * (1.0 - hidden * (1.0 - self.visibility))
        else:
            pair_visible = prey[:, None] * (1.0 - hidden[:, None]
                                            * (1.0 - self.pair_visibility))
            # Shared availability cap: total removal from prey j is bounded
            # by what the BEST-detecting predator of j can see. Rows that do
            # not prey on j are excluded so they cannot inflate the cap.
            visible = torch.where(self.eat_mask[None, :, :, None] > 0.0,
                                  pair_visible, 0.0).amax(1)
        if self.pair_access is not None:
            base = pair_visible if pair_visible is not None else visible[:, None]
            pair_visible = base * self.pair_access
            visible = torch.where(self.eat_mask[None, :, :, None] > 0.0,
                                  pair_visible, 0.0).amax(1)
        # The per-predator bound below exists only with per-pair
        # visibility; the stage split's own per-pair tensor does not set it.
        per_pair_bound = pair_visible is not None
        if juvenile is not None:
            # Juvenile compartments (stages.py): a staged prey is seen per
            # pair as f_J J + f_A (B - J) of its visible share.
            if self.pair_visibility is None:
                frac = (1.0 - hidden * (1.0 - self.visibility))[:, None]
            else:
                frac = 1.0 - hidden[:, None] * (1.0 - self.pair_visibility)
            juv = torch.minimum(juvenile.clamp_min(0), biomass)
            vis_j = frac * self.stage_f_j * juv[:, None]
            vis_a = frac * self.stage_f_a * (biomass - juv).clamp_min(0)[:, None]
            base = pair_visible if pair_visible is not None else visible[:, None].expand_as(vis_j)
            pair_visible = torch.where(self.stage_mask[:, None], vis_j + vis_a, base)
            visible = torch.where(self.stage_mask,
                                  torch.where(self.eat_mask[None, :, :, None] > 0.0,
                                              vis_j + vis_a, 0.0).amax(1), visible)
        # Interference term I = w_X * B_X(c): the predator's own biomass in
        # the cell, intraspecific only, shaped (B, D, 1, C) so it broadcasts
        # over the prey axis exactly as the reference does.
        inter = self.interference * b_dm[:, :, None] if self.has_interference else 0.0
        # Attack rate of this tick: [1, D, G, 1], or [B, D, G, 1] when the
        # daylight calendar modulates a pair (section 137).
        a = self.intake_rate
        if self.light_pairs:
            if light_index is None:
                raise ValueError("light_index is required with the daylight calendar")
            a = a * self.light_mult[light_index.reshape(-1)]
        if self.pair_depth is not None:
            a = a * self.pair_depth
        # Section 295: the prey's seasonal energy content on the handling
        # time and the gain per tonne (``predation.energy_gain_matrix``).
        handling, energy_gain = self.handling, self.energy_gain
        if self.prey_energy is not None:
            if light_index is None:
                raise ValueError("light_index is required with a prey's energy_season")
            factor = self.prey_energy[light_index.reshape(-1)][:, None, :, None]
            handling = handling * factor
            energy_gain = energy_gain * factor
        # Section 276: the moving share forages 1 - tau of the tick too.
        eat = self.forage_shares(actions, forage)
        if self.holling and self.shared_handling:
            # Section 242 (``interactions.attack_choice`` and
            # ``multi_prey_rate``): foraging time T = sum eat, attack
            # probabilities p = eat / max eat, one handling budget.
            forage = eat.sum(2, keepdim=True)
            top = eat.amax(2, keepdim=True)
            attack = torch.where(top > 0.0, eat / torch.where(top > 0.0, top, 1.0), 0.0)
            if self.fixed_attack:
                attack = torch.where(self.fixed_attack_mask, 1.0, attack)
            prey = pair_visible if pair_visible is not None else visible[:, None]
            lam = self.type3 * (a * prey * prey) + (1.0 - self.type3) * (a * prey)
            busy = (attack * handling * lam).sum(2, keepdim=True)
            rate = lam / (1.0 + busy + inter)
            eat = forage * attack
        elif self.holling:
            prey = pair_visible if pair_visible is not None else visible[:, None]
            squared = prey * prey
            type2 = a * prey / (1.0 + a * handling * prey + inter)
            type3 = a * squared / (1.0 + a * handling * squared + inter)
            rate = self.type3 * type3 + (1.0 - self.type3) * type2
        elif self.has_interference:
            rate = a / (1.0 + inter)
        else:
            rate = a
        if self.ingestion_temp is not None:
            if light_index is None:
                raise ValueError("light_index is required with ingestion_q10")
            rate = rate * self.ingestion_temp[light_index.reshape(-1)][:, :, None, None]
            if climate is not None and "ing" in climate:
                rate = rate * climate["ing"][:, :, None, None]
        demand = b_dm[:, :, None] * eat * rate * hunger[:, :, None]
        if per_pair_bound:
            # Per-predator bound: no predator may demand more than the
            # fraction of the prey IT can detect, even when a better-
            # detecting predator raised the shared cap.
            demand = torch.minimum(demand, pair_visible)
        if self.reserve_room:
            # Cap a reserve-room DM's demand at the room left in its store
            # (``predation._reserve_room_cap``).
            potential = (demand * energy_gain).sum(2)
            if self.reserve_food:
                density = torch.where(biomass > 1e-9,
                                      reserve / biomass.clamp_min(1e-9), 0.0)
                offset = (density - self.reserve_reference) * self.reserve_food_mask
                potential = potential + (demand * self.assimilation
                                         * offset[:, None]).sum(2)
            top = b_dm * self.max_reserve[:, self.dm_index]
            if self.set_point_on:
                # Section 271: the room ends at s_T B ME.
                if light_index is None:
                    raise ValueError("light_index is required with a reserve set point")
                top = top * self.set_point[light_index.reshape(-1)][:, :, None]
            room = (top - reserve[:, self.dm_index]).clamp_min(0.0)
            capped = self.reserve_room_mask & (potential > room)
            demand = demand * torch.where(
                capped, room / potential.clamp_min(1e-30), 1.0)[:, :, None]
        total = demand.sum(1)
        harvest = visible * HARVEST_FRACTION
        scale = torch.where(total > harvest, harvest / total.clamp_min(1e-30), 1.0)
        actual = demand * scale[:, None]
        if juvenile is not None:
            # The harvest cap per compartment of every staged column
            # (``predation._stage_harvest``).
            seen = vis_j + vis_a
            share = torch.where(seen > 0, vis_j / torch.where(seen > 0, seen, 1.0), 0.0)
            d_j = demand * share
            d_a = demand - d_j
            eats = self.eat_mask[None, :, :, None] > 0.0
            parts = []
            for part, vis in ((d_j, vis_j), (d_a, vis_a)):
                cap = torch.where(eats, vis, 0.0).amax(1) * HARVEST_FRACTION
                tot = part.sum(1)
                s = torch.where(tot > cap, cap / tot.clamp_min(1e-30), 1.0)
                parts.append(part * s[:, None])
            actual = torch.where(self.stage_mask[:, None], parts[0] + parts[1], actual)
            juvenile_intake = torch.where(self.stage_mask, parts[0].sum(1), 0.0)
        gains = (actual * energy_gain).sum(2)
        if self.reserve_food:
            density = torch.where(biomass > 1e-9,
                                  reserve / biomass.clamp_min(1e-9), 0.0)
            offset = (density - self.reserve_reference) * self.reserve_food_mask
            gains = gains + (actual * self.assimilation
                             * offset[:, None]).sum(2)
        intake = actual.sum(1)
        reduction = torch.where(biomass > 1e-9, (biomass - intake) / (biomass + 1e-9), 0.0)
        reserve_after = reserve * reduction
        if self.refuge_on:
            # Predation removes from the accessible part (223.12).
            reserve_after = torch.where(self.refuge_mask,
                                        (reserve - intake).clamp_min(0), reserve_after)
        if self.nutrients_on:
            # Grazing leaves a producer's nutrient pool in place and
            # excretes a fraction of what it removed back into it (172).
            reserve_after = torch.where(
                self.nutrient, reserve + self.nutrient_regen * intake,
                reserve_after)
        if juvenile is not None:
            after = biomass - intake
            j_after = torch.minimum((juvenile - juvenile_intake).clamp_min(0), after.clamp_min(0))
            return after, reserve_after, gains, hidden, actual, j_after
        return biomass - intake, reserve_after, gains, hidden, actual

    def immigration(self, b_emig, r_emig, group_index=None):
        """Shared boundary redistribution for active and passive movement."""
        weights = self.edge_weights[None, None]
        threshold = self.threshold[:, self.dm_index if group_index is None else group_index]
        per_cell = b_emig[:, :, None] * weights / self.edge_cumsum.clamp_min(1e-30)
        valid = (per_cell >= threshold) & (threshold > 0) & (b_emig[:, :, None] > 0)
        keep = torch.where(valid, self.edge_ranks, 0).amax(-1, keepdim=True)
        # No viable prefix means retain the reference's ordinary distribution.
        mask = (self.edge_ranks <= keep) | (keep == 0)
        weights = weights * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
        shape = (b_emig.shape[0], b_emig.shape[1], self.C)
        b = torch.zeros(shape, device=self.device).index_copy(2, self.edge_indices, b_emig[:, :, None] * weights)
        r = torch.zeros(shape, device=self.device).index_copy(2, self.edge_indices, r_emig[:, :, None] * weights)
        return b, r

    def shed_gametes(self, biomass, reserve, light_index):
        """Section 279: take this tick's shed gametes out of the DMs'
        reserves (``movement.apply_energy_costs``' first step on the CPU).
        Returns the reserve and the energy shed per world and DM [E, D]."""
        if light_index is None:
            raise ValueError("light_index is required with spawning")
        b, r = biomass[:, self.dm_index], reserve[:, self.dm_index]
        rate = self.spawn_shed[light_index.reshape(-1)][:, :, None]
        shed = torch.minimum(b * rate, r.clamp_min(0))
        return reserve.index_copy(1, self.dm_index, r - shed), shed.sum(-1)

    def movement(self, biomass, reserve, gains, actions, track=False,
                 light_index=None, impact_cost=None, juvenile=None, record=None,
                 climate=None):
        """Move, split and settle; ``track`` also returns the source flow.

        With ``track`` the third return value is
        ``(b_stay, b_out, b_total)``, the biomass that remained in each
        source cell, what left it per direction, and the resulting
        per-cell biomass. The local reward (``--local_reward``) needs all
        three to attribute the destination cells' end-of-tick energy back
        to the cell the population started in.

        ``light_index`` is the year tick per world; the water temperature
        (section 143) scales every action cost by its Q10 multiplier.
        ``impact_cost`` [E, D, C] is the impacts' summed ``energy_factor``,
        which scales them by ``1 + impact_cost`` per cell (section 161).
        """
        b, r = biomass[:, self.dm_index], reserve[:, self.dm_index]
        metabolism = self.metabolism
        if self.temperature_on:
            if light_index is None:
                raise ValueError("light_index is required with the water "
                                 "temperature")
            metabolism = (metabolism
                          * self.metabolism_temp[light_index.reshape(-1)][:, :, None])
            if climate is not None and "met" in climate:
                metabolism = metabolism * climate["met"][:, :, None]
        # Section 324: the time ashore pays rest at the temperature-scaled
        # metabolism, never the impacts' factor (the animals are on land).
        ashore = metabolism * self.ashore if self.ashore_on else None
        if impact_cost is not None:
            metabolism = metabolism * (1.0 + impact_cost)
        move, rest = actions[:, :, :4], actions[:, :, 4]
        eat = actions[:, :, 5:].sum(2)
        move_fraction = move.sum(2)
        cost_move = self.cost_move
        if self.tau_on:
            # Section 276: tau of the tick travelling, the rest foraging.
            cost_move = self.tau * cost_move + (1.0 - self.tau) * self.cost_eat
        rest_c = b * rest * metabolism * self.cost_rest
        eat_c = b * eat * metabolism * self.cost_eat
        move_c = b * move_fraction * metabolism * cost_move
        if ashore is not None:
            rest_c = rest_c + b * rest * ashore
            eat_c = eat_c + b * eat * ashore
            move_c = move_c + b * move_fraction * ashore
        rest_r = (r * rest - rest_c).clamp_min(0)
        eat_r = (r * eat - eat_c).clamp_min(0) + gains
        move_r = (r * move_fraction - move_c).clamp_min(0)
        safe = torch.where(move_fraction > 0, move_fraction, 1.0)
        moving_r = move / safe[:, :, None] * move_r[:, :, None]
        moving_b = move * b[:, :, None]
        b_out, r_out = moving_b * self.velocity, moving_r * self.velocity
        if juvenile is not None:
            # Juvenile compartments (stages.py) move as the biomass.
            j = juvenile[:, self.dm_index]
            moving_j = move * j[:, :, None]
            j_out = moving_j * self.velocity
        stay_b, stay_r = b * rest + b * eat, rest_r + eat_r
        if juvenile is not None:
            stay_j = j * (rest + eat)
        base_b, base_r = stay_b, stay_r
        if juvenile is not None:
            base_j = stay_j
        if self.income_on:
            before = stay_b
            growth_scale = None
            if self.stage_growth_on and juvenile is not None:
                # Section 321 (stages.growth_factor): g -> g phi(J/B).
                kap = self.stage_kappa[:, self.dm_index]
                ref = self.stage_growth_ref[:, self.dm_index]
                jd = juvenile[:, self.dm_index].clamp_min(0)
                jb = torch.where(b > 0, jd / torch.where(b > 0, b, 1.0), ref).clamp(max=1.0)
                phi = (1.0 + (kap - 1.0) * jb) / (1.0 + (kap - 1.0) * ref)
                growth_scale = torch.where(self.stage_growth_mask[:, self.dm_index], phi,
                                           torch.ones_like(phi))
            stay_b, stay_r = self.income_growth(b, r, gains, metabolism, rest,
                                                eat, move_fraction, stay_b, stay_r,
                                                light_index, cost_move=cost_move,
                                                growth_scale=growth_scale)
            if juvenile is not None:
                share = self.growth_share(b, j, light_index, self.dm_index)
                stay_j = stay_j + (stay_b - before).clamp_min(0) * share
            if record is not None:
                # Section 370: the new tonnes before section 276's split
                # (``movement.apply_energy_costs``).
                grown = torch.zeros((b.shape[0], self.G), dtype=b.dtype, device=b.device)
                _book(record, "growth", grown.index_copy(1, self.dm_index, (stay_b - before).sum(-1)))
                if juvenile is not None:
                    _book(record, "growth_juvenile", grown.index_copy(
                        1, self.dm_index, ((stay_b - before).clamp_min(0) * share).sum(-1)))
        if self.tau_on:
            # Section 276 (``movement.apply_energy_costs``): the moving share
            # takes its foraging share of the intake net of new tissue, and
            # of the tissue's tonnes (and J).
            travel = (1.0 - self.tau) * move_fraction
            total = eat + travel
            share = torch.where(total > 0, travel / torch.where(total > 0, total, 1.0), 0.0)
            paid = (base_r - stay_r).clamp_min(0)
            energy = torch.minimum(share * (gains - paid).clamp_min(0), stay_r.clamp_min(0))
            tonnes = share * (stay_b - base_b)
            direction = move / safe[:, :, None]
            stay_r, stay_b = stay_r - energy, stay_b - tonnes
            moving_r = moving_r + direction * energy[:, :, None]
            moving_b = moving_b + direction * tonnes[:, :, None]
            b_out, r_out = moving_b * self.velocity, moving_r * self.velocity
            if juvenile is not None:
                grown = share * (stay_j - base_j)
                stay_j = stay_j - grown
                moving_j = moving_j + direction * grown[:, :, None]
                j_out = moving_j * self.velocity
        if self.migration and self.split_thr_any:
            # What is taken out of the off-grid outflow lands in the stay
            # terms below by construction (moving minus outflow).
            if juvenile is not None:
                _b, j_out = self.cancel_emigration(b_out, j_out)
            b_out, r_out = self.cancel_emigration(b_out, r_out)
        b_stay = stay_b + (moving_b - b_out).sum(2)
        b_total, r_total, b_cancel, residue, b_push = self._settle(
            b_out, r_out, b_stay, stay_r + (moving_r - r_out).sum(2))
        r_total = torch.minimum(r_total.clamp_min(0), b_total * self.max_reserve[:, self.dm_index])
        settled = (biomass.index_copy(1, self.dm_index, b_total),
                   reserve.index_copy(1, self.dm_index, r_total))
        if juvenile is not None:
            _b, j_total, _c, _r, _p = self._settle(
                b_out, j_out, b_stay, stay_j + (moving_j - j_out).sum(2))
            j_total = torch.minimum(j_total.clamp_min(0), b_total)
            juvenile = juvenile.index_copy(1, self.dm_index, j_total)
            settled = settled + (juvenile,)
        if not track:
            return settled[0], settled[1], None, *settled[2:]
        if b_cancel is not None:
            # Cancelled splits stayed home and followed residues left, so
            # the tracked flow moves the former from the outflow back into
            # the stay term and the latter the other way; only then does
            # it still sum to ``b_total``.
            b_stay = torch.where(residue, 0.0, b_stay + b_cancel.sum(2))
            b_out = b_out - b_cancel + b_push
        return settled[0], settled[1], (b_stay, b_out, b_total), *settled[2:]

    def _settle(self, b_out, r_out, b_stay, r_stay):
        """Transfers, migration and the sub-threshold rules of one move.
        Every decision reads the biomass; the second quantity follows
        linearly (``movement._settle``). Returns ``(b_total, r_total,
        b_cancel, residue, b_push)``, the last three None without the
        split threshold."""
        b_total, r_total = b_stay, r_stay
        for direction in range(4):
            source = (direction + 2) % 4
            index, valid = self.neighbors[source], self.neighbor_valid[source]
            b_total = b_total + b_out[:, :, direction, index] * valid
            r_total = r_total + r_out[:, :, direction, index] * valid
        if self.migration:
            b_emig = (b_out * self.outside).sum((2, 3))
            r_emig = (r_out * self.outside).sum((2, 3))
            b_imm, r_imm = self.immigration(b_emig, r_emig)
            b_total, r_total = b_total + b_imm, r_total + r_imm
        b_cancel = residue = b_push = None
        if self.split_thr_any:
            b_total, r_total, b_cancel = self.suppress_splits(b_out, r_out, b_total, r_total)
            b_total, r_total, residue, b_push = self.follow_residues(
                b_out - b_cancel, b_total, r_total)
        return b_total, r_total, b_cancel, residue, b_push

    def income_growth(self, b, r, gains, metabolism, rest, eat, move_fraction,
                      stay_b, stay_r, light_index=None, cost_move=None, growth_scale=None):
        """Sections 184, 244 mirror of ``movement.income_growth``: per
        cell G = min(kappa I - C, B g (s - u) p), at most the settling
        reserve (income law), or G = min(B g (s - u) p, kappa_m I p / ec,
        max(I - C, 0), R' - u ME B') (material law, 244.10), moved from
        the stationary reserve
        into G / p new tonnes; p the price of a tonne, ec + c (ec + s ME)
        (section 241)."""
        cost = (b * rest * metabolism * self.cost_rest
                + b * eat * metabolism * self.cost_eat
                + b * move_fraction * metabolism
                * (self.cost_move if cost_move is None else cost_move))
        growth = self.growth[:, self.dm_index]
        if growth_scale is not None:
            growth = growth * growth_scale
        maintenance = self.maintenance[:, self.dm_index]
        ec = self.energy_content[:, self.dm_index][:, :, None]
        capacity = b * self.max_reserve[:, self.dm_index]
        fill = torch.where(capacity > 0, r / torch.where(capacity > 0, capacity, 1.0), 0.0)
        price = tonne_price(ec, self.growth_cost[:, self.dm_index][:, :, None], fill,
                            self.max_reserve[:, self.dm_index])
        ceiling = b * growth * (fill - maintenance).clamp_min(0) * price
        if self.set_point_on:
            # Section 271 (form 2): growth only in the set point's window.
            if light_index is None:
                raise ValueError("light_index is required with a reserve set point")
            ceiling = ceiling * self.set_point_growth[light_index.reshape(-1)][:, :, None]
        paid = torch.minimum((self.income_kappa * gains - cost).clamp_min(0), ceiling)
        paid = torch.minimum(paid, stay_r.clamp_min(0))
        paid = torch.where((self.income_kappa > 0) & (ec > 0), paid, 0.0)
        material = (self.material_share * gains.clamp_min(0) * price
                    / torch.where(ec > 0, ec, 1.0))
        above = (stay_r - maintenance * self.max_reserve[:, self.dm_index]
                 * stay_b).clamp_min(0)
        paid_m = torch.minimum(torch.minimum(torch.minimum(ceiling, material), above),
                               (gains - cost).clamp_min(0))
        paid = torch.where((self.material_share > 0) & (ec > 0), paid_m, paid)
        return (stay_b + paid / torch.where(price > 0, price, 1.0), stay_r - paid)

    def cancel_emigration(self, b_out, r_out):
        """Keep a DM's off-grid outflow home when its pool is below thr.

        Section 156, mirrored from
        ``movement.cancel_subthreshold_emigration``: a pool below ``thr``
        has no viable edge cell, so ``immigration`` would spread it over
        the whole edge and ``population`` would sweep all of it. Returns
        ``(b_out, r_out)`` with those outflows removed; the caller's stay
        terms (moving minus outflow) pick them up.
        """
        b_emig = (b_out * self.outside).sum((2, 3))
        small = (b_emig > 0) & (b_emig < self.split_thr[:, :, 0, 0])
        back = self.outside * small[:, :, None, None]
        return b_out - b_out * back, r_out - r_out * back

    def follow_residues(self, b_out, b_total, r_total):
        """Move a sub-threshold residue along its remaining outflows.

        Section 156, mirrored from
        ``movement.follow_subthreshold_residues``. ``b_out`` is the
        outflow left after ``suppress_splits``. A cell with ``0 < b_total
        < thr`` that still sends biomass to an in-grid neighbour hands
        all of its biomass and reserve to those neighbours, in proportion
        to what it sends each. Returns ``(b_total, r_total, residue,
        b_push)`` with ``b_push`` the extra outflow per direction.
        """
        in_grid = b_out * self.neighbor_valid
        sent = in_grid.sum(2)
        residue = (b_total > 0) & (b_total < self.split_thr[:, :, :, 0]) & (sent > 0)
        share = in_grid / torch.where(residue, sent, 1.0)[:, :, None]
        b_push = share * torch.where(residue, b_total, 0.0)[:, :, None]
        r_push = share * torch.where(residue, r_total, 0.0)[:, :, None]
        b_total = torch.where(residue, 0.0, b_total)
        r_total = torch.where(residue, 0.0, r_total)
        for direction in range(4):
            source = (direction + 2) % 4
            index, valid = self.neighbors[source], self.neighbor_valid[source]
            b_total = b_total + b_push[:, :, direction, index] * valid
            r_total = r_total + r_push[:, :, direction, index] * valid
        return b_total, r_total, residue, b_push

    def suppress_splits(self, b_out, r_out, b_total, r_total):
        """Cancel move outflows that would land in a sub-threshold cell.

        Section 69, mirrored from
        ``lib/environments/ecosystem_env/movement.py``. ``population``
        ends the tick by zeroing every cell below ``thr =
        extinction_threshold_factor * min_split_biomass``, so a splitting
        decision maker bleeds biomass through that sweep. An outflow whose
        DESTINATION would still be below ``thr`` after receiving it is
        therefore undone: biomass and reserve stay in the source cell.

        Monotone-safe -- sources only gain, and the cells that lose inflow
        were going to be zeroed anyway -- so the number of sub-threshold
        cells cannot grow and no viable cell is made non-viable.

        Off-grid directions count as unblocked, leaving the migration
        emigration/immigration path (with its own top-k concentration)
        alone. Returns ``(b_total, r_total, b_cancel)``.
        """
        # Tentative destination totals, aligned on the SOURCE cell:
        # ``neighbors[d][c]`` is where a direction-d move from c lands.
        dest = b_total[:, :, self.neighbors]
        dest = torch.where(self.neighbor_valid[None, None] > 0, dest, float("inf"))
        blocked = (b_out > 0.0) & (dest < self.split_thr)
        b_cancel = torch.where(blocked, b_out, 0.0)
        r_cancel = torch.where(blocked, r_out, 0.0)
        b_total = b_total + b_cancel.sum(2)
        r_total = r_total + r_cancel.sum(2)
        for direction in range(4):
            # Exactly the settle loop's gather with the sign flipped.
            source = (direction + 2) % 4
            index, valid = self.neighbors[source], self.neighbor_valid[source]
            b_total = b_total - b_cancel[:, :, direction, index] * valid
            r_total = r_total - r_cancel[:, :, direction, index] * valid
        # float32 round-off on the +/- pair can leave tiny negatives.
        return b_total.clamp_min(0), r_total.clamp_min(0), b_cancel

    def local_energy(self, biomass, reserve):
        """``Q(c) = B(c)*energy_content + R(c)`` per DM, shape [E, D, C]."""
        b, r = biomass[:, self.dm_index], reserve[:, self.dm_index]
        return b * self.energy_content[:, self.dm_index][:, :, None] + r

    def tracked_energy(self, flow, biomass, reserve, drift=None):
        """End-of-tick energy attributed back to the source cell.

        ``tracked[e, i, c]`` is ``B(c, t+1)`` of the local reward: the
        share of the plus-shaped destination set ``{c, N, E, S, W}`` that
        the population starting in ``c`` is entitled to. Everything after
        the movement is cell-wise multiplicative, so splitting a
        destination cell's energy in proportion to the biomass each
        source delivered is an identity, not an approximation.

        ``drift`` is ``advect(..., track=True)``'s third value. The
        current runs after the movement and is linear and uniform within
        a cell, so it composes with the move shares rather than breaking
        them: each destination's unit value is first pushed back through
        the field's shares. Mirrors ``source_tracking``.

        ``frac_in`` is the fraction of the source cell's post-movement
        biomass that stayed on the grid. Outflow across the border has no
        in-grid destination, so it is removed from the denominator (``A``
        is scaled by ``frac_in``) instead of being booked as a loss.
        """
        b_stay, b_out, b_total = flow
        b_final = b_total if drift is None else drift[1]
        unit = torch.where(b_final > 0.0, self.local_energy(biomass, reserve)
                           / b_final.clamp_min(1e-30), 0.0)
        if drift is not None:
            phi = drift[0]
            carried = torch.zeros_like(unit)
            for direction in range(4):
                index, valid = self.neighbors[direction], self.neighbor_valid[direction]
                carried = carried + phi[:, :, direction] * valid * unit[:, :, index]
            unit = (1.0 - phi.sum(2)) * unit + carried
        tracked = b_stay * unit
        b_move_in = torch.zeros_like(b_stay)
        for direction in range(4):
            # ``neighbors[direction]`` is the cell a direction-d move from
            # the source lands in, the inverse of the settle loop above.
            index, valid = self.neighbors[direction], self.neighbor_valid[direction]
            out = b_out[:, :, direction] * valid
            tracked = tracked + out * unit[:, :, index]
            b_move_in = b_move_in + out
        b_source = b_stay + b_out.sum(2)
        frac_in = torch.where(b_source > 0.0,
                              (b_stay + b_move_in) / b_source.clamp_min(1e-30), 1.0)
        return tracked, frac_in

    def local_min_energy(self, factor=1.0):
        """Lower bound on ``A(c, t)`` for a cell to take part, [1, D, 1].

        ``factor * extinction_threshold * energy_content``, i.e. the cell
        held a viable population at the start of the tick. Mirrors
        ``source_tracking._min_energy``, which reads the reference's
        ``_dm_split_thr`` -- the same product stored in ``threshold``.
        """
        floor = (self.threshold[:, self.dm_index]
                 * self.energy_content[:, self.dm_index][:, :, None])
        return (floor.to(self.wide) * float(factor)).clamp_min(1e-12)

    def mortality_keep_field(self, hidden, light_index=None):
        """Per-cell survival of M1 this tick: [B, G, C] or [1, G, 1]."""
        if not self.m1_exposure_on:
            return self.mortality_keep
        light = 1.0
        if self.m1_light_on:
            if light_index is None:
                raise ValueError("light_index is required with visual M1")
            light = self.m1_light[light_index.reshape(-1)]
        visible = (1.0 - hidden * (1.0 - self.m1_floor)) * light
        deep = (1.0 - hidden) + self.m1_rho * hidden
        factor = ((1.0 - self.m1_visual - self.m1_tactile)
                  + self.m1_visual * visible / self.m1_v_ref
                  + self.m1_tactile * deep / self.m1_d_ref)
        keep = 1.0 - (self.m1_rate * factor).clamp(0.0, 1.0)
        return torch.where(self.m1_flag, keep, self.mortality_keep)

    def ndm_grazing(self, biomass, reserve, light_index=None, climate=None):
        """Section 177: grazing non decision makers, before the rest of
        the population step (mirror of ``apply_ndm_grazing``)."""
        if not self.ndm_grazers:
            return biomass, reserve, []
        biomass, reserve = biomass.clone(), reserve.clone()
        t = None if light_index is None else light_index.reshape(-1)
        totals = []
        graze = climate.get("graze") if climate is not None else None
        for k, entry in enumerate(self.ndm_grazers):
            g, p = entry["g"], entry["p"]
            prey, grazer = biomass[:, p], biomass[:, g]
            a, threshold = entry["a"], entry["threshold"]
            if entry["scale"] is not None:
                a = a * entry["scale"][t]
                threshold = threshold / entry["scale"][t]
            food = prey
            if entry["edibility"] is not None:
                if t is None:
                    raise ValueError("light_index is required with edibility")
                floor, half = entry["edibility"]
                pool = reserve[:, p].clamp_min(0)
                food = prey * (floor + (1.0 - floor) * pool / (pool + half[t]))
            if entry["threshold"] > 0.0:
                food = food * food / (food + threshold)
            rate = a * food / (1.0 + a * entry["h"] * food)
            if entry["temperature"] is not None:
                rate = rate * entry["temperature"][t]
                if graze is not None and graze[k] is not None:
                    rate = rate * graze[k][:, None]
            intake = torch.minimum(grazer * rate, HARVEST_FRACTION * prey
                                   ).clamp_min(0)
            biomass[:, p] = prey - intake
            biomass[:, g] = grazer + entry["gge"] * intake
            if entry["pool"]:
                reserve[:, p] = reserve[:, p] + entry["pool"] * intake
            totals.append(intake.sum(-1))
        return biomass, reserve, totals

    def regen_fraction(self, dm_feed, ndm_totals, light_index, batch):
        """Mixed-layer share [B, G] of each group's feeding this tick
        (mirror of ``regeneration.fraction``; 1 without the subsurface
        layer, the thickness share for a group that fed on neither)."""
        B = batch
        if self.regen_d is None:
            return torch.ones((B, self.G), device=self.device)
        fallback = self.regen_fallback[light_index.reshape(-1)].expand(B)
        f = fallback[:, None].expand(B, self.G).clone()
        m, d = self.regen_m, self.regen_d
        for g in self.regen_grazers:
            num = torch.zeros(B, device=self.device)
            den = torch.zeros(B, device=self.device)
            for entry, total in zip(self.ndm_grazers, ndm_totals):
                if entry["g"] != g or entry["p"] not in (m, d):
                    continue
                den = den + total
                if entry["p"] == m:
                    num = num + total
            f[:, g] = torch.where(den > 0, num / den.clamp_min(1e-30), fallback)
        if dm_feed is not None:
            phi_cols = [(m, None), (d, None)] + [(g, g) for g in self.regen_grazers]
            for i, gi in self.regen_dm_rows:
                num = torch.zeros(B, device=self.device)
                den = torch.zeros(B, device=self.device)
                for col, grazer in phi_cols:
                    v = dm_feed[:, i, col]
                    phi = (1.0 if col == m else 0.0) if grazer is None else f[:, grazer]
                    num = num + v * phi
                    den = den + v
                f[:, gi] = torch.where(den > 0, num / den.clamp_min(1e-30), fallback)
        return f

    def layer_exchange(self, biomass, reserve, light_index=None):
        """Section 180: water and algae between the mixed layer and the
        subsurface layer (mirror of ``apply_layer_exchange``)."""
        if self.layer is None:
            return biomass, reserve
        if light_index is None:
            raise ValueError("light_index is required with the subsurface layer")
        L = self.layer
        t = light_index.reshape(-1)
        m, d = L["m"], L["d"]
        # Slices are read (copied) before either column is written.
        n, nd = reserve[:, m].clone(), reserve[:, d].clone()
        b, bd = biomass[:, m].clone(), biomass[:, d].clone()
        biomass, reserve = biomass.clone(), reserve.clone()
        reserve[:, m] = L["n_mm"][t] * n + L["n_md"][t] * nd
        reserve[:, d] = L["n_dm"][t] * n + L["n_dd"][t] * nd + L["n_s"][t]
        biomass[:, m] = L["b_mm"][t] * b + L["b_md"][t] * bd
        biomass[:, d] = L["b_dm"][t] * b + L["b_dd"][t] * bd
        return biomass, reserve

    def population(self, biomass, reserve, seed_multiplier, light_index=None,
                   hidden=None, dm_feed=None, juvenile=None, record=None, climate=None):
        """``dm_feed`` [B, D, G]: this tick's intake per pair, for the layer
        split of the regenerated M1 (section 202; None = no DM fed).

        ``record``, a dict or None, receives this tick's losses per group
        [B, G] as the reference books them (section 234): ``natural`` (M1,
        the regional-capacity loss and the nutrient-stress loss),
        ``starvation`` (catabolism and the extinction sweep) and
        ``grazing`` (the NDM grazers' intake, one [B] per ``ndm_grazers``
        entry). None adds nothing to the tick."""
        if record is not None and self.layer is not None and light_index is not None:
            # Section 370: each layer's change per cell, gain and loss
            # (direct form, ``population_change.apply_layer_exchange``).
            L, t = self.layer, light_index.reshape(-1)
            bm, bd = biomass[:, L["m"]], biomass[:, L["d"]]
            moved = torch.zeros_like(biomass)
            moved[:, L["m"]] = (L["b_mm"][t] - 1.0) * bm + L["b_md"][t] * bd
            moved[:, L["d"]] = L["b_dm"][t] * bm + (L["b_dd"][t] - 1.0) * bd
            _book(record, "layer_in", moved.clamp_min(0).sum(-1))
            _book(record, "layer_out", (-moved).clamp_min(0).sum(-1))
        biomass, reserve = self.layer_exchange(biomass, reserve, light_index)
        biomass, reserve, ndm_totals = self.ndm_grazing(biomass, reserve, light_index, climate)
        if record is not None:
            record["grazing"] = ndm_totals
            if ndm_totals:
                # Section 370: the grazers' new tonnes, gge x intake.
                grazed = torch.zeros((biomass.shape[0], self.G), dtype=biomass.dtype,
                                     device=biomass.device)
                for entry, total in zip(self.ndm_grazers, ndm_totals):
                    grazed[:, entry["g"]] = grazed[:, entry["g"]] + entry["gge"] * total
                _book(record, "growth", grazed)
        if self.m1_exposure_on:
            if hidden is None:
                raise ValueError("hidden is required with exposure-weighted M1")
            keep = self.mortality_keep_field(hidden, light_index)
        else:
            keep = self.mortality_keep
        if self.stage_m1_on and juvenile is not None:
            # Section 321: M1 per stage on the staged groups that carry one
            # (stages.stage_m1_keep): the cell keeps J k_J + A k_A, the
            # reserve pro rata, J at k_J.
            j_m1 = torch.minimum(juvenile.clamp_min(0), biomass)
            a_m1 = (biomass - j_m1).clamp_min(0)
            new_b = j_m1 * self.stage_m1_keep_j + a_m1 * self.stage_m1_keep_a
            cell_keep = torch.where(biomass > 0, new_b / torch.where(biomass > 0, biomass, 1.0),
                                    torch.ones_like(biomass))
            keep = torch.where(self.stage_m1_mask, cell_keep, keep)
            juvenile = torch.where(self.stage_m1_mask, j_m1 * self.stage_m1_keep_j, juvenile * keep)
        elif juvenile is not None:
            juvenile = juvenile * keep
        b = biomass * keep
        r = reserve * keep
        if record is not None:
            # Direct products, not differences of nearly equal float32
            # fields (a 1e-4 per-tick loss would keep ~3 digits).
            natural = biomass * (1.0 - keep)
        if self.regen_on:
            if light_index is None:
                raise ValueError("light_index is required with regeneration")
            m1_back = self.regen_share * (biomass - b)
            share_m = self.regen_fraction(dm_feed, ndm_totals, light_index,
                                          biomass.shape[0])
        if self.capacity_on:
            capacity_keep = (1.0 - self.capacity_rate
                             * b.mean(dim=-1, keepdim=True)).clamp_min(0)
            if record is not None:
                natural = natural + torch.where(self.is_dm, b * (1.0 - capacity_keep), 0.0)
            b = b * capacity_keep
            r = r * capacity_keep
            if juvenile is not None:
                juvenile = juvenile * capacity_keep
        surplus = self.energy_level(b, r) - self.maintenance
        growth = self.growth
        if self.growth_temp is not None:
            if light_index is None:
                raise ValueError("light_index is required with growth_q10")
            growth = growth * self.growth_temp[light_index.reshape(-1)]
            if climate is not None and "growth" in climate:
                growth = growth * climate["growth"][:, :, None]
        if self.income_on:
            growth = torch.where(self.income_off_growth, 0.0, growth)
        delta = b * torch.where(surplus >= 0, growth, self.starve) * surplus
        if self.mass_balance:
            # Growth buys biomass out of the reserve standing above the
            # maintenance line, and the reserve is debited for it. Same
            # algebra as ``population_change._charge_growth_to_reserve``;
            # see that docstring and section 116.
            ec = self.energy_content[:, :, None]
            # Section 241: a tonne costs ec + c (ec + s ME); ec when c = 0.
            price = tonne_price(ec, self.growth_cost[:, :, None],
                                self.energy_level(b, r), self.max_reserve)
            available = (r - self.maintenance * self.max_reserve * b).clamp_min(0)
            wish = delta.clamp_min(0)
            gain = torch.where(ec > 0,
                               torch.minimum(wish, available / price.clamp_min(1e-30)),
                               wish)
            r = (r - torch.where(self.is_dm & (ec > 0), gain * price,
                                 torch.zeros_like(gain))).clamp_min(0)
            delta = torch.where(delta > 0, gain, delta)
        loss = -torch.minimum(delta, torch.zeros_like(delta))
        starve_loss = torch.where(self.is_dm, torch.minimum(loss, b), 0.0)
        if record is not None:
            # Section 370: a DM's new tonnes after the mass-balance charge.
            dm_growth = torch.where(self.is_dm, delta.clamp_min(0), 0.0)
        reduction = torch.where(loss > 0, (b - loss) / (b + 1e-9), 1.0).clamp(0, 1)
        dm_b, dm_r = (b + delta).clamp_min(0), r * reduction
        if juvenile is not None:
            # Juvenile compartments (stages.py): new tonnes in the share w_J
            # of the state before the growth, losses pro rata, then the
            # graduation into the adults.
            share = self.growth_share(b, juvenile, light_index)
            if record is not None:
                _book(record, "growth_juvenile",
                      torch.where(self.stage_mask, delta.clamp_min(0) * share, 0.0).sum(-1))
            juvenile = (juvenile * reduction + delta.clamp_min(0) * share) * self.stage_keep
            juvenile = torch.where(self.stage_mask, juvenile, 0.0)

        rate = self.growth
        if self.growth_light_on:
            if light_index is None:
                raise ValueError("light_index is required with light-limited growth")
            rate = rate * self.growth_light[light_index.reshape(-1)]
        # Section 173: the M1 of a non decision maker acts before its
        # growth, on the biomass only (``keep`` is 1 for an NDM without it).
        nb = biomass * keep
        ndm_delta = rate * nb * (1.0 - nb / (self.capacity + 1e-9))
        ndm_r = reserve
        if self.refuge_on:
            # Section 223.12, mirror of ``refuge.grow``: M1 on both
            # compartments, the exchange, then logistic per compartment.
            phi = self.refuge_phi
            seed = self.seed_rate * self.capacity * seed_multiplier
            a0 = torch.minimum(reserve.clamp_min(0), biomass) * keep
            a0 = phi * nb + (a0 - phi * nb) * self.refuge_relax
            r0 = nb - a0
            cap_a, cap_r = phi * self.capacity, (1.0 - phi) * self.capacity
            term_a = rate * a0 * (1.0 - a0 / (cap_a + 1e-9)) + phi * seed
            term_r = rate * r0 * (1.0 - r0 / (cap_r + 1e-9)) + (1.0 - phi) * seed
            a1 = torch.minimum((a0 + term_a).clamp_min(0), cap_a)
            r1 = torch.minimum((r0 + term_r).clamp_min(0), cap_r)
            refuge_b = a1 + r1
            refuge_a = torch.minimum(a1, refuge_b)
        if self.nutrients_on:
            if light_index is None:
                raise ValueError("light_index is required with nutrient pools")
            # Section 172, mirror of ``population_change.
            # _nutrient_limited_delta``: supply the pool, grow on it, pay.
            t = light_index.reshape(-1)
            pool = (reserve * self.nutrient_keep[t]
                    + self.nutrient_supply[t]).clamp_min(0)
            limitation = pool / (pool + self.nutrient_half[t])
            stress = (self.stress_max * self.stress_shape * (1.0 - limitation)
                      / (limitation + self.stress_shape))
            lost = torch.where(self.nutrient, nb * stress, 0.0)
            nb = nb - lost
            if record is not None:
                natural = natural + lost
            # Section 177: the lysed share returns to the pool.
            pool = pool + self.stress_regen * lost
            wish = rate * nb * limitation
            limited = torch.minimum(torch.minimum(wish, pool),
                                    (self.capacity - nb).clamp_min(0)
                                    ).clamp_min(0)
            ndm_delta = torch.where(self.nutrient, limited, ndm_delta)
            ndm_r = torch.where(self.nutrient, pool - limited, reserve)
        ndm_delta = ndm_delta + self.seed_rate * self.capacity * seed_multiplier
        ndm_b = torch.minimum((nb + ndm_delta).clamp_min(0), self.capacity)
        if record is not None:
            # Section 370: an NDM's realised change, its gain growth and its
            # loss (logistic above K, the clip at K) natural mortality.
            # Direct form: clip(delta, -B, K - B), not ndm_b - nb.
            change = torch.maximum(torch.minimum(ndm_delta, self.capacity - nb), -nb)
            ndm_gain, ndm_loss = change.clamp_min(0), (-change).clamp_min(0)
        if self.open_on:
            # Section 245: growth and the exchange with the outside density.
            target = self.open_target
            if self.open_months is not None:
                if light_index is None:
                    raise ValueError("light_index is required with an open pool's depth season")
                w = self.open_month_weights[light_index.reshape(-1)]
                target = torch.einsum("bm,mgc->bgc", w, self.open_months)
            if self.open_season is not None:
                if light_index is None:
                    raise ValueError("light_index is required with an open pool's season")
                target = target * self.open_season[light_index.reshape(-1)]
            if climate is not None and climate["outside"] is not None:
                # Section 403: the world's own outside-density scale.
                target = target * climate["outside"][:, :, None]
            grown = nb * (1.0 + rate)
            open_b = (target + (grown - target) * self.open_keep).clamp_min(0)
            ndm_b = torch.where(self.open_mask, open_b, ndm_b)
            if record is not None:
                # Section 370: an open pool's local growth B x rate.
                local = nb * rate
                ndm_gain = torch.where(self.open_mask, local.clamp_min(0), ndm_gain)
                ndm_loss = torch.where(self.open_mask, (-local).clamp_min(0), ndm_loss)
                # The exchange per direction (loss_accounting's books):
                # the export a loss cause, the import its own book.
                flow = torch.where(self.open_mask, open_b - grown, 0.0)
                record["exchange"] = (-flow.clamp_max(0)).sum(-1)
                record["import"] = flow.clamp_min(0).sum(-1)
        if self.refuge_on:
            ndm_b = torch.where(self.refuge_mask, refuge_b, ndm_b)
            ndm_r = torch.where(self.refuge_mask, refuge_a, ndm_r)
            if record is not None:
                # Section 370 (``refuge.grow``): per compartment after the
                # exchange.
                ca = torch.maximum(torch.minimum(term_a, cap_a - a0), -a0)
                cr = torch.maximum(torch.minimum(term_r, cap_r - r0), -r0)
                ndm_gain = torch.where(self.refuge_mask,
                                       ca.clamp_min(0) + cr.clamp_min(0), ndm_gain)
                ndm_loss = torch.where(self.refuge_mask,
                                       (-ca).clamp_min(0) + (-cr).clamp_min(0), ndm_loss)
        if record is not None:
            _book(record, "growth", torch.where(self.is_dm, dm_growth, ndm_gain).sum(-1))
            # The loss above K is natural mortality (``loss_accounting``).
            natural = natural + torch.where(self.is_dm, 0.0, ndm_loss)
        b = torch.where(self.is_dm, dm_b, ndm_b)
        r = torch.where(self.is_dm, dm_r, ndm_r)
        # Section 304: this tick's arrival cells (recruit import, migrating
        # immigrants) are spared by the extinction sweep, as the reference.
        arrived = None
        if self.open_dm_on:
            b, r, arrived = self._migrate(b, r, light_index, record, juvenile, climate)
        if self.stage_exchange_on and juvenile is not None:
            b, r, juvenile, staged_in = self._stage_exchange(b, r, juvenile, light_index, record)
            arrived = staged_in if arrived is None else arrived + staged_in
        if self.stage_outside_on and juvenile is not None:
            b, r, juvenile, joined_in = self._stage_outside_exchange(
                b, r, juvenile, light_index, record, climate)
            arrived = joined_in if arrived is None else arrived + joined_in
        sweep = b < self.threshold
        if arrived is not None:
            sweep = sweep & ~(arrived > 0)
        if record is not None:
            # The extinction sweep is booked as starvation, as
            # ``population_change.apply_extinction_threshold`` does.
            swept = torch.where(sweep, b, 0.0)
            _book(record, "swept", swept.sum(-1))            # section 370
            record["natural"] = natural.sum(-1)
            record["starvation"] = (starve_loss + swept).sum(-1)
        b = torch.where(sweep, 0.0, b)
        empty = b <= 0
        if self.nutrients_on:
            empty = empty & ~self.nutrient
        r = torch.where(empty, 0.0, r)
        if juvenile is not None:
            juvenile = torch.minimum(juvenile.clamp_min(0), b)
        if self.regen_on:
            # Section 202: after every group's growth, as the reference.
            to_mixed = (m1_back * share_m[:, :, None]).sum(1)
            r = r.clone()
            r[:, self.regen_m] = r[:, self.regen_m] + to_mixed
            if self.regen_d is not None:
                r[:, self.regen_d] = r[:, self.regen_d] + (m1_back.sum(1) - to_mixed)
        if juvenile is not None:
            return b, r, starve_loss, juvenile
        return b, r, starve_loss

    def _migrate(self, b, r, light_index, record, juvenile=None, climate=None):
        """Section 246, mirror of ``open_pool.migrate`` on the group total;
        a staged group migrates on its adults (section 250)."""
        target = self.open_dm_total64
        fill = self.open_dm_fill
        if self.open_dm_tables:
            if light_index is None:
                raise ValueError("light_index is required with a migrating decision maker")
            t = light_index.reshape(-1)
            target = target * self.open_dm_season64[t]
            fill = self.open_dm_fill[t]
        if climate is not None and climate["outside"] is not None:
            # Section 403: the world's own outside-density scale.
            target = target * climate["outside"].to(self.wide)[:, :, None]
        adult = b if juvenile is None else (b - torch.minimum(juvenile.clamp_min(0), b)).clamp_min(0)
        # The group total, the net and the export share in float64, as the
        # reference sums them (section 250: the water column's seasonal
        # migration moves enough tonnes for the float32 sum to show).
        total64 = adult.to(self.wide).sum(-1, keepdim=True)
        net64 = torch.where(self.open_dm_mask, (target - total64) * self.open_dm_flux64, 0.0)
        share64 = torch.where(total64 > 0, (-net64).clamp_min(0) / total64.clamp_min(1e-30),
                              0.0).clamp(max=1.0)
        total = total64.to(b.dtype)
        imported = net64.clamp_min(0).to(b.dtype)
        share = share64.to(b.dtype)
        fill_energy = (net64.clamp_min(0) * fill.to(self.wide) * self.max_reserve.to(self.wide)).to(b.dtype)
        keep = (1.0 - share64).to(b.dtype)
        entry = self.open_dm_entry
        if self.open_dm_resident_on:
            unit = self.open_dm_unit
            held = torch.where(torch.where(unit > 0, adult >= unit, adult > 0), adult, 0.0).to(self.wide)
            held_sum = held.sum(-1, keepdim=True)
            joined = (held / held_sum.clamp_min(1e-30)).to(b.dtype)
            entry = torch.where(self.open_dm_resident & (held_sum > 0), joined, entry)
        if juvenile is None:
            leaving = (r * share).sum(-1)
            b = b * keep + imported * entry
            r = r * keep + fill_energy * entry
        else:
            # Staged rows lose adults only (each cell's reserve pro rata with
            # its biomass, as the reference); unstaged rows as above. An
            # empty cell keeps its reserve slot (a producer's nutrient pool
            # rides in it).
            staged = self.stage_mask
            new_b = torch.where(staged, b - adult * share, b * keep)
            ratio = torch.where(staged, torch.where(b > 0, new_b / b.clamp_min(1e-30), 1.0),
                                keep)
            kept = r * ratio
            leaving = (r - kept).sum(-1)
            b = new_b + imported * entry
            r = kept + fill_energy * entry
        if record is not None:
            ec = self.energy_content
            out = (share64 * total64)[..., 0].to(b.dtype)
            record["exchange"] = record.get("exchange", torch.zeros_like(out)) + out
            record["import"] = record.get("import", torch.zeros_like(out)) + imported[..., 0]
            # The tick's net exchange, for the reward ledger (energy_ledger).
            record["exchange_biomass"] = imported[..., 0] - out
            record["exchange_reserve"] = fill_energy[..., 0] - leaving
            record["exchange_energy"] = (record["exchange_biomass"] * ec
                                         + record["exchange_reserve"])
        # Per-cell arrivals, for the sweep (section 304).
        return b, r, imported * entry

    def _stage_exchange(self, b, r, juvenile, light_index, record):
        """Section 250, mirror of ``stages.exchange``: emigration per stage,
        then the recruit import into J and (section 305) the adult import
        into A at the month's fill. Returns the arrivals per cell last (the
        sweep spares their cells, section 304)."""
        if light_index is None or self.stage_import.shape[0] == 1:
            per_cell = self.stage_import[:1].expand(b.shape[0], -1, -1)
            adult_cell = self.stage_adult_import[:1].expand(b.shape[0], -1, -1)
            fill = self.stage_fill[:1].expand(b.shape[0], -1, -1)
        else:
            t = light_index.reshape(-1)
            per_cell, fill = self.stage_import[t], self.stage_fill[t]
            adult_cell = self.stage_adult_import[t]
        mask = self.stage_exchange_mask
        j = torch.minimum(juvenile.clamp_min(0), b)
        a = (b - j).clamp_min(0)
        new_j = torch.where(mask, j * self.stage_emig_keep_j, juvenile)
        new_b = torch.where(mask, new_j + a * self.stage_emig_keep_a, b)
        kept = torch.where(mask & (b > 0), r * (new_b / b.clamp_min(1e-30)), r)
        recruits = torch.where(mask, per_cell * self.stage_import_map, 0.0)
        # Section 305: the adult immigrants (even over the cells) join A.
        imported = recruits + torch.where(mask, adult_cell, 0.0).expand_as(recruits)
        arriving = imported * fill * self.max_reserve
        if record is not None:
            ec = self.energy_content
            out = (b - new_b).sum(-1)
            leaving = (r - kept).sum(-1)
            inn = imported.sum(-1)
            energy_in = arriving.sum(-1)
            zero = torch.zeros_like(out)
            record["exchange"] = record.get("exchange", zero) + out
            record["import"] = record.get("import", zero) + inn
            # Section 370: of which the recruits, the adult import, the
            # emigration.
            _book(record, "recruit", recruits.sum(-1))
            _book(record, "adult_import", (imported - recruits).sum(-1))
            _book(record, "emigration", out)
            record["exchange_biomass"] = record.get("exchange_biomass", zero) + inn - out
            record["exchange_reserve"] = record.get("exchange_reserve", zero) + energy_in - leaving
            record["exchange_energy"] = (record.get("exchange_energy", zero)
                                         + (inn - out) * ec + energy_in - leaving)
        return new_b + imported, kept + arriving, new_j + recruits, imported

    def _stage_outside_exchange(self, b, r, juvenile, light_index, record, climate=None):
        """Section 409, mirror of ``stages.outside_exchange``: the juveniles'
        exchange with the outside on their group total, at the group's
        rate, towards the adults' target of the tick x s / (1 - s). Returns
        last the arrivals on the entry cells (only when no cell holds a
        unit), which the sweep spares; arrivals that join residents are not
        marked."""
        target = self.open_dm_total64
        fill = self.open_dm_fill
        if self.open_dm_tables:
            if light_index is None:
                raise ValueError("light_index is required with a migrating decision maker")
            t = light_index.reshape(-1)
            target = target * self.open_dm_season64[t]
            fill = self.open_dm_fill[t]
        if climate is not None and climate["outside"] is not None:
            # Section 403: the world's own outside-density scale.
            target = target * climate["outside"].to(self.wide)[:, :, None]
        if light_index is None or self.stage_start.shape[0] == 1:
            share = self.stage_start[:1]
        else:
            share = self.stage_start[light_index.reshape(-1)]
        share64 = share.to(self.wide)
        mask = self.stage_outside_mask
        j = torch.minimum(juvenile.clamp_min(0), b)
        total64 = j.to(self.wide).sum(-1, keepdim=True)
        net64 = torch.where(mask, (target * share64 / (1.0 - share64) - total64)
                            * self.open_dm_flux64, 0.0)
        part64 = torch.where(total64 > 0, (-net64).clamp_min(0) / total64.clamp_min(1e-30),
                             0.0).clamp(max=1.0)
        gone = j * part64.to(b.dtype)
        new_b = b - gone
        kept = torch.where(b > 0, r * (new_b / b.clamp_min(1e-30)), r)
        # An import joins the residents at each cell's own fill; the entry
        # cells at the arrival fill only when no cell holds a unit.
        unit = self.stage_outside_unit
        held = torch.where(torch.where(unit > 0, b >= unit, b > 0), b, 0.0).to(self.wide)
        held_sum = held.sum(-1, keepdim=True)
        resident = held_sum > 0
        weights = torch.where(resident, (held / held_sum.clamp_min(1e-30)).to(b.dtype),
                              self.open_dm_entry)
        arrivals = net64.clamp_min(0).to(b.dtype) * weights
        energy = torch.where(resident,
                             arrivals * torch.where(b > 0, r / b.clamp_min(1e-30), 0.0),
                             arrivals * (fill * self.max_reserve))
        if record is not None:
            ec = self.energy_content
            out = (part64 * total64)[..., 0].to(b.dtype)
            inn = net64.clamp_min(0)[..., 0].to(b.dtype)
            leaving = torch.where(mask, r - kept, 0.0).sum(-1)
            energy_in = energy.sum(-1)
            zero = torch.zeros_like(out)
            record["exchange"] = record.get("exchange", zero) + out
            record["import"] = record.get("import", zero) + inn
            _book(record, "juvenile_import", inn)
            _book(record, "juvenile_export", out)
            record["exchange_biomass"] = record.get("exchange_biomass", zero) + inn - out
            record["exchange_reserve"] = record.get("exchange_reserve", zero) + energy_in - leaving
            record["exchange_energy"] = (record.get("exchange_energy", zero)
                                         + (inn - out) * ec + energy_in - leaving)
        # Every other row keeps its tensors untouched.
        b = torch.where(mask, new_b + arrivals, b)
        r = torch.where(mask, kept + energy, r)
        juvenile = torch.where(mask, j - gone + arrivals, juvenile)
        return b, r, juvenile, torch.where(resident, 0.0, arrivals)

    def advect(self, biomass, reserve, tick, keys=None, track=False, juvenile=None):
        """Drift every responding group; ``track`` also returns the shares.

        With ``track`` the third return value is ``(phi, b_after)`` for
        the decision makers: the per-direction share the field carried
        out of each cell and the biomass left standing there. The local
        reward needs both, because a drifting decision maker no longer
        sits where the movement tracker recorded it.
        """
        if self.currents is None or self.currents.strength == 0 or not self.drift_positions:
            extra = () if juvenile is None else (juvenile,)
            return ((biomass, reserve, None) if track else (biomass, reserve)) + extra
        # ``torch.full`` rather than ``as_tensor``: a host scalar copied to the
        # device is not permitted while a CUDA graph is capturing.
        tick = (tick.to(torch.int64) if isinstance(tick, torch.Tensor) else
                torch.full((), int(tick), dtype=torch.int64, device=self.device))
        if keys is None:
            keys = torch.full((biomass.shape[0],), self.current_world_seed,
                              dtype=torch.int64, device=self.device)
        fractions = torch.stack(direction_fractions(
            tick, keys[:, None], self.currents, self.current_x, self.current_y), dim=1)
        fractions = (fractions[:, None] * self.current_response
                     * self.move_mask[None, None])
        b, r = biomass[:, self.drift_index], reserve[:, self.drift_index]
        b_out, r_out = b[:, :, None] * fractions, r[:, :, None] * fractions
        b_total, r_total = b - b_out.sum(2), r - r_out.sum(2)
        for direction in range(4):
            source = (direction + 2) % 4
            index, valid = self.neighbors[source], self.neighbor_valid[source]
            b_total = b_total + b_out[:, :, direction, index] * valid
            r_total = r_total + r_out[:, :, direction, index] * valid
        if self.migration:
            b_emig = (b_out * self.outside).sum((2, 3))
            r_emig = (r_out * self.outside).sum((2, 3))
            b_imm, r_imm = self.immigration(b_emig, r_emig, self.drift_index)
            b_total, r_total = b_total + b_imm, r_total + r_imm
        out_b = biomass.index_copy(1, self.drift_index, b_total)
        out_r = reserve.index_copy(1, self.drift_index, r_total)
        extra = ()
        if juvenile is not None:
            # A drifting group's juveniles drift with it (stages.py).
            j = juvenile[:, self.drift_index]
            j_out = j[:, :, None] * fractions
            j_total = j - j_out.sum(2)
            for direction in range(4):
                source = (direction + 2) % 4
                index, valid = self.neighbors[source], self.neighbor_valid[source]
                j_total = j_total + j_out[:, :, direction, index] * valid
            if self.migration:
                b_emig = (b_out * self.outside).sum((2, 3))
                j_emig = (j_out * self.outside).sum((2, 3))
                _b, j_imm = self.immigration(b_emig, j_emig, self.drift_index)
                j_total = j_total + j_imm
            j_total = torch.minimum(j_total.clamp_min(0), b_total)
            extra = (juvenile.index_copy(1, self.drift_index, j_total),)
        if not track:
            return (out_b, out_r) + extra
        # Re-index the shares on the decision makers, zero for the ones
        # the field does not carry, so the tracker sees one fixed shape.
        phi = torch.zeros((biomass.shape[0], self.G) + fractions.shape[2:],
                          device=self.device, dtype=fractions.dtype)
        phi = phi.index_copy(1, self.drift_index, fractions)
        return (out_b, out_r, (phi[:, self.dm_index], out_b[:, self.dm_index])) + extra

    @property
    def climate_temperature_on(self):
        """Whether a temperature shift moves any rate (section 403)."""
        return (self.climate_ln_met is not None or self.climate_ln_ing is not None
                or self.climate_ln_growth is not None
                or any(e["log_q10"] != 0.0 for e in self.ndm_grazers))

    def climate_factors(self, climate):
        """Section 403: ``climate`` = (shift [E] deg C or None, outside [E, G]
        or None), each world's own temperature shift and outside-density
        scale on top of the model's (env's). Returns None or a dict of the
        per-world factors q10**(s/10) (``met`` [E, D], ``ing`` [E, D],
        ``growth`` [E, G], ``graze`` one [E] per grazer entry) and
        ``outside`` [E, G]. A shift of 0 gives factors of exactly 1."""
        if climate is None:
            return None
        shift, outside = climate
        out = {"outside": outside}
        if shift is not None and self.climate_temperature_on:
            s = (shift / 10.0)[:, None]
            if self.climate_ln_met is not None:
                out["met"] = torch.exp(s * self.climate_ln_met[None])
            if self.climate_ln_ing is not None:
                out["ing"] = torch.exp(s * self.climate_ln_ing[None])
            if self.climate_ln_growth is not None:
                out["growth"] = torch.exp(s * self.climate_ln_growth[None])
            out["graze"] = [torch.exp(s[:, 0] * e["log_q10"]) if e["log_q10"] != 0.0 else None
                            for e in self.ndm_grazers]
        return out

    def step(self, biomass, reserve, actions, tick, seed_multiplier,
             current_keys=None, track_source=False, light_index=None,
             impacts=None, juvenile=None, record=None, forage=None, climate=None):
        """One tick. ``track_source`` appends the local-reward tracking.

        ``record``, a dict or None, receives this tick's diagnostics for the
        inference viewer (section 234): ``impact`` [E, G], ``intake``
        [E, D, G] (prey tonnes per pair) and the entries of
        :meth:`population`. None (training) leaves the tick as it was.

        ``impacts`` is ``(loss_rate, cost)`` from ``impact_fields``, or
        None for a world without impact tables (section 161).

        With ``track_source`` a sixth value ``(start, tracked, frac_in)``
        is returned: ``start`` is ``A(c, t)``, the cell energy the policy
        observed (before the impact mortality and predation), and
        ``tracked``/``frac_in`` come from ``tracked_energy`` once the
        end-of-tick state is final.

        With juvenile compartments ``juvenile`` [E, G, C] is required and
        its updated value is appended as the last return value.

        ``climate`` (section 403) is ``(shift [E], outside [E, G])``, each
        world's own temperature shift and outside-density scale
        (``climate_factors``); None = the model's (env's) climate.
        """
        cf = self.climate_factors(climate)
        if self.stages_on and juvenile is None:
            raise ValueError("juvenile is required with juvenile compartments")
        j = juvenile if self.stages_on else None
        start = self.local_energy(biomass, reserve) if track_source else None
        impact_cost = None
        if impacts is not None:
            out = self.impact_mortality(biomass, reserve, impacts[0], j)
            if record is not None:
                rate = impacts[0][:, :self.G] if self.stages_on else impacts[0]
                # ``impacts.apply_impact_mortality``'s min(demand, standing B).
                record["impact"] = torch.minimum(biomass * rate, biomass).sum(-1)
            biomass, reserve = out[0], out[1]
            if j is not None:
                j = out[2]
            impact_cost = impacts[1]
        out = self.predation(biomass, reserve, actions, light_index, j, forage, cf)
        b, r, gains, hidden, intake = out[:5]
        if record is not None:
            record["intake"] = intake.sum(-1)
        if j is not None:
            j = out[5]
        if self.spawning_on:
            r, shed = self.shed_gametes(b, r, light_index)
            if record is not None:
                record["gamete"] = shed
        out = self.movement(b, r, gains, actions, track=track_source,
                            light_index=light_index, impact_cost=impact_cost, juvenile=j,
                            record=record, climate=cf)
        b, r, flow = out[:3]
        if j is not None:
            j = out[3]
        if track_source:
            out = self.advect(b, r, tick, current_keys, track=True, juvenile=j)
            b, r, drift = out[:3]
        else:
            out = self.advect(b, r, tick, current_keys, juvenile=j)
            b, r = out[:2]
        if j is not None:
            j = out[-1]
        out = self.population(
            b, r, seed_multiplier, light_index, hidden,
            dm_feed=intake.sum(-1) if self.regen_on else None, juvenile=j,
            record=record, climate=cf)
        b, r, starve_loss = out[:3]
        extra = () if j is None else (out[3],)
        if not track_source:
            return (b, r, hidden, intake, starve_loss) + extra
        tracked, frac_in = self.tracked_energy(flow, b, r, drift)
        return (b, r, hidden, intake, starve_loss, (start, tracked, frac_in)) + extra
