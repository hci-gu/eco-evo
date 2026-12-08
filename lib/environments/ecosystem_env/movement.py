import numpy as np
import torch

from lib.environments.ecosystem_env import (impacts, interactions, loss_accounting,
                                            source_tracking, stages)
from lib.environments.ecosystem_env.constants import EAST, NORTH, SOUTH, WEST
from lib.environments.ecosystem_env.grid_masks import build_movement_mask
from lib.environments.ecosystem_env.state import ActionSettlement
from lib.world import energy_balance


def _current_xor(left, right):
    # Tensor/scalar xor needs device-local constants for fullgraph tracing
    # and CUDA graph capture (no host copies during a tick).
    for value in (left, right):
        if isinstance(value, torch.Tensor):
            if not isinstance(left, torch.Tensor):
                left = torch.full((), int(left), dtype=value.dtype, device=value.device)
            if not isinstance(right, torch.Tensor):
                right = torch.full((), int(right), dtype=value.dtype, device=value.device)
            return torch.bitwise_xor(left, right)
    return left ^ right


def _current_hash(value):
    # This multiplier fits signed int64 intermediates on NumPy and Torch.
    value = value & 0xFFFFFFFF
    value = (_current_xor(value, value >> 16) * 0x45D9F3B) & 0xFFFFFFFF
    value = (_current_xor(value, value >> 16) * 0x45D9F3B) & 0xFFFFFFFF
    return _current_xor(value, value >> 16)


def _current_noise(x, y, seed, shift=0):
    """Smooth value noise in [0, 1), with matching NumPy/Torch arithmetic.

    Hash lattice corners instead of storing or repeatedly shifting a texture:
    any tick can be sampled directly, independently of the ecology's RNG.
    Coordinates and seeds follow ordinary broadcasting rules.

    ``shift`` moves the sampled lattice by whole cells without touching the
    coordinate, so a caller can keep a large scroll offset in exact integer
    arithmetic instead of spending float32 mantissa bits on it.
    """
    if isinstance(x, torch.Tensor):
        ix, iy = torch.floor(x).to(torch.int64), torch.floor(y).to(torch.int64)
        fx, fy = x - ix.to(torch.float32), y - iy.to(torch.float32)
    else:
        ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - ix.astype(np.float32), y - iy.astype(np.float32)
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def corner(dx, dy):
        key = _current_xor(_current_hash(ix + dx + shift),
                           _current_hash(iy + dy + shift + 0x9E3779B9))
        bits = _current_hash(_current_xor(key, seed)) >> 8
        value = bits.to(torch.float32) if isinstance(bits, torch.Tensor) else bits.astype(np.float32)
        return value * (1.0 / 16777216.0)

    lower = corner(0, 0) * (1 - sx) + corner(1, 0) * sx
    upper = corner(0, 1) * (1 - sx) + corner(1, 1) * sx
    return lower * (1 - sy) + upper * sy


def current_direction_fractions(tick, world_seed, config, x=0.0, y=0.0):
    """N/E/S/W fractions for a cloud field scrolling towards east/south.

    ``period`` is ticks per cell of texture scrolling, independent of biomass
    transport strength. Two noise scales give broad clouds with finer detail.
    For batched worlds, pass seeds shaped [world, 1] and coordinates [cell].
    """
    # The scroll offset is kept out of the sampled coordinate. Sampling
    # ``x - offset`` directly spends the float32 mantissa on the offset
    # instead of on the position inside a lattice cell: at tick 10000 the
    # offset is ~770 grid cells, which leaves ~14 bits below the cell, and
    # CPU and CUDA then round the same field up to 1e-5 apart. Splitting it
    # into whole lattice cells - exact in the int64 lattice index - and a
    # remainder below one cell keeps full precision at any tick. The two
    # octaves sample at u and 2u, so the finer one shifts by twice as much.
    scalar_sample = False
    if isinstance(tick, torch.Tensor):
        # MPS has no float64: split the offset on the host and send back
        # the int64 cells and the float32 remainder (lib/gpu/device.py).
        host = tick.cpu() if tick.device.type == "mps" else tick
        offset = host.to(torch.float64) / config.period
        whole = torch.floor(offset / config.scale).to(torch.int64)
        remainder = (offset - whole * config.scale).to(torch.float32)
        whole, remainder = whole.to(tick.device), remainder.to(tick.device)
    else:
        scalar_sample = np.ndim(x) == np.ndim(y) == np.ndim(world_seed) == 0
        offset = np.asarray(tick, dtype=np.float64) / np.float64(config.period)
        whole = np.floor(offset / config.scale).astype(np.int64)
        remainder = (offset - whole * config.scale).astype(np.float32)
        # NumPy 1.x promotes zero-dimensional float32 arithmetic with Python
        # scalars to float64. Use arrays to match device-side float32 sampling.
        x = np.array(x, dtype=np.float32, ndmin=1)
        y = np.array(y, dtype=np.float32, ndmin=1)
    x, y = (x - remainder) / config.scale, (y - remainder) / config.scale
    seed = _current_xor(world_seed, config.seed)
    cloud = (_current_noise(x, y, seed, -whole) * 0.75
             + _current_noise(2 * x, 2 * y, _current_xor(seed, 0xA341316C),
                              -2 * whole) * 0.25)
    fraction = cloud * (config.strength * 0.5)
    if scalar_sample:
        fraction = fraction[0]
    zero = fraction * 0
    return zero, fraction, fraction, zero


def apply_currents(env):
    """Conservatively drift every responding group before growth.

    Participation is the per-group ``current_response``, not the
    decision-maker flag: a swimmer that responds is advected on top of
    the move its policy already made. ``FunctionalGroup`` defaults the
    response so that a library without the key keeps the older
    behaviour, where only non decision makers drifted.
    """
    config = env.currents
    if config is None or config.strength == 0:
        return
    ids = [fid for fid in env.global_fg_order
           if env.fgs[fid].current_response > 0]
    if not ids:
        return
    if getattr(env, "_current_coordinates", None) is None:
        env._current_coordinates = np.indices((env.H, env.W), dtype=np.float32)
    y, x = env._current_coordinates
    fractions = np.asarray(current_direction_fractions(
        env.tick_count, env.current_world_seed, config, x, y), dtype=env.dtype)
    # Currents share swimmers' migration boundaries. Blocked habitat flow
    # stays at its source; never renormalize the remaining directions.
    fractions *= build_movement_mask(env.grid, env.migration, env.dtype)
    response = np.asarray([env.fgs[fid].current_response for fid in ids], dtype=env.dtype)
    fractions = fractions[None] * response[:, None, None, None]
    biomass = np.stack([env.fgs[fid].biomass for fid in ids])
    reserve = np.stack([env.fgs[fid].energy_reserve for fid in ids])
    out_b, out_r = biomass[:, None] * fractions, reserve[:, None] * fractions
    b, r = _transfer_to_neighbours(
        biomass - out_b.sum(1), reserve - out_r.sum(1), out_b, out_r)
    if env.migration:
        b_emig, r_emig = _edge_emigration(out_b, out_r)
        b_imm, r_imm = _concentrate_immigration(
            env, b_emig, r_emig, env._edge_imm_weights, group_ids=ids)
        b += b_imm
        r += r_imm
    staged = [i for i, fid in enumerate(ids)
              if getattr(env.fgs[fid], "juvenile", None) is not None]
    if staged:
        # A drifting group's juveniles drift with it (stages.py).
        juv = np.stack([env.fgs[fid].juvenile if i in staged else np.zeros_like(biomass[i])
                        for i, fid in enumerate(ids)])
        out_j = juv[:, None] * fractions
        _b, j = _transfer_to_neighbours(biomass - out_b.sum(1), juv - out_j.sum(1),
                                        out_b, out_j)
        if env.migration:
            b_emig, j_emig = _edge_emigration(out_b, out_j)
            _bi, j_imm = _concentrate_immigration(
                env, b_emig, j_emig, env._edge_imm_weights, group_ids=ids)
            j += j_imm
    for i, fid in enumerate(ids):
        env.fgs[fid].biomass = b[i].astype(env.dtype, copy=False)
        env.fgs[fid].energy_reserve = r[i].astype(env.dtype, copy=False)
        if staged and i in staged:
            env.fgs[fid].juvenile = np.clip(j[i], 0.0, b[i]).astype(env.dtype, copy=False)

    # Local reward: a drifting decision maker is carried between cells
    # after the movement was recorded, so the tracker has to know where
    # the field took it before it can cash the shares in.
    if source_tracking.is_enabled(env):
        source_tracking.record_advection(env, ids, fractions)


def _transfer_to_neighbours(b_stay, r_stay, b_out, r_out):
    b_total = b_stay.copy()
    r_total = r_stay.copy()

    b_total[:, :-1, :] += b_out[:, NORTH, 1:, :]
    r_total[:, :-1, :] += r_out[:, NORTH, 1:, :]

    b_total[:, :, 1:] += b_out[:, EAST, :, :-1]
    r_total[:, :, 1:] += r_out[:, EAST, :, :-1]

    b_total[:, 1:, :] += b_out[:, SOUTH, :-1, :]
    r_total[:, 1:, :] += r_out[:, SOUTH, :-1, :]

    b_total[:, :, :-1] += b_out[:, WEST, :, 1:]
    r_total[:, :, :-1] += r_out[:, WEST, :, 1:]
    return b_total, r_total


def _edge_emigration(b_out, r_out):
    b_emig = (
        b_out[:, NORTH, 0, :].sum(axis=1)
        + b_out[:, SOUTH, -1, :].sum(axis=1)
        + b_out[:, EAST, :, -1].sum(axis=1)
        + b_out[:, WEST, :, 0].sum(axis=1)
    )
    r_emig = (
        r_out[:, NORTH, 0, :].sum(axis=1)
        + r_out[:, SOUTH, -1, :].sum(axis=1)
        + r_out[:, EAST, :, -1].sum(axis=1)
        + r_out[:, WEST, :, 0].sum(axis=1)
    )
    return b_emig, r_emig


def _concentrate_immigration(env, b_emig, r_emig, base_weights, group_ids=None):
    """Redistribute emigrants for swimmers or passive groups with the same rules."""
    weights_flat = base_weights.reshape(-1)
    edge_idx = np.flatnonzero(weights_flat > 0.0)
    b_imm = b_emig[:, None, None] * base_weights[None, :, :]
    r_imm = r_emig[:, None, None] * base_weights[None, :, :]

    if edge_idx.size == 0:
        return b_imm, r_imm

    edge_weights = weights_flat[edge_idx]
    order = np.argsort(-edge_weights)
    sorted_weights = edge_weights[order]
    cumulative_weights = np.cumsum(sorted_weights)

    for i, fid in enumerate(env.dm_ids if group_ids is None else group_ids):
        min_split = float(env.fgs[fid].min_split_biomass or 0.0)
        factor = float(
            getattr(env.fgs[fid], "extinction_threshold_factor", 0.0) or 0.0)
        if min_split <= 0.0 or factor <= 0.0:
            continue

        threshold = factor * min_split
        emigrating_biomass = float(b_emig[i])
        if emigrating_biomass <= 0.0:
            continue

        with np.errstate(divide="ignore", invalid="ignore"):
            min_per_cell = (
                emigrating_biomass
                * sorted_weights
                / np.maximum(cumulative_weights, 1e-30)
            )
        viable = np.flatnonzero(min_per_cell >= threshold)
        if viable.size == 0:
            continue

        keep_count = int(viable.max()) + 1
        if keep_count >= edge_idx.size:
            continue

        keep_flat = edge_idx[order[:keep_count]]
        new_weights = np.zeros_like(weights_flat)
        kept_weights = weights_flat[keep_flat]
        new_weights[keep_flat] = kept_weights / kept_weights.sum()
        new_weights_2d = new_weights.reshape(base_weights.shape)
        b_imm[i] = emigrating_biomass * new_weights_2d
        r_imm[i] = float(r_emig[i]) * new_weights_2d

    return b_imm, r_imm


def apply_energy_costs(env, actions):
    if env.N_dm == 0:
        return None

    biomass = np.stack([env.fgs[fid].biomass for fid in env.dm_ids], axis=0)
    reserve = np.stack(
        [env.fgs[fid].energy_reserve for fid in env.dm_ids], axis=0)
    temp_gains = np.stack(
        [env.fgs[fid].temp_energy_gains for fid in env.dm_ids], axis=0)
    if getattr(env, "_has_spawning", False):
        # Section 279: the gametes shed this tick leave the reserve before
        # the action costs (energy only; ``lib/world/spawning.py``).
        rate = env.spawn_shed_table[interactions.light_index(env)][:, None, None]
        shed = np.minimum(biomass * rate, np.maximum(reserve, np.float32(0.0)))
        reserve = reserve - shed
        book = env.__dict__.setdefault("gamete_energy_shed", {})
        for i in np.flatnonzero(env.dm_spawning):
            fid = env.dm_ids[i]
            book[fid] = float(book.get(fid, 0.0)) + float(shed[i].sum())

    # Per-DM extra energy cost from all impacts the FG is affected by
    # (sum of energy_factor lookups over every impact with a valid table).
    # The factor (1 + sum energy_factor) scales resting / feeding /
    # movement metabolic costs.
    cost_factor = impacts.impact_energy_cost_factor(env)
    resting_metabolism = env.dm_resting_metabolism[:, None, None]
    # Water temperature (section 143): Q10 multiplier of this tick on
    # every action cost; a fresh array, never the cached vector itself.
    temperature_mult = interactions.metabolism_temperature(env)
    if temperature_mult is not None:
        resting_metabolism = (resting_metabolism
                              * temperature_mult[:, None, None])
    cost_rest = env.dm_cost_rest[:, None, None]
    cost_eat = env.dm_cost_eat[:, None, None]
    cost_move = env.dm_cost_move[:, None, None]
    # Section 324 (lib/world/haul_out.py): the at-sea tonnes also pay the
    # rest cost of their animals' time ashore, per unit of biomass on every
    # action share; temperature-scaled, outside the impacts' cost factor.
    ashore = None
    if getattr(env, "_has_ashore", False):
        ashore = resting_metabolism * env.dm_ashore[:, None, None]

    rest_biomass = biomass * actions.rest
    rest_cost = (biomass * actions.rest * resting_metabolism * cost_rest
                 * cost_factor)
    if ashore is not None:
        rest_cost = rest_cost + biomass * actions.rest * ashore
    rest_reserve = np.maximum(
        0,
        reserve * actions.rest
        - rest_cost,
    )

    eat_fraction = actions.eat.sum(axis=1)
    eat_cost = (
        biomass * eat_fraction * resting_metabolism * cost_eat * cost_factor)
    if ashore is not None:
        eat_cost = eat_cost + biomass * eat_fraction * ashore
    eat_reserve = np.maximum(
        0,
        reserve * eat_fraction - eat_cost,
    ) + temp_gains
    eat_biomass = biomass * eat_fraction

    # Charge only the fraction choosing movement. Movement speed is
    # applied later when the settled population moves between cells.
    move_fraction = actions.move.sum(axis=1)
    tau_on = bool(getattr(env, "_has_tau", False))
    if tau_on:
        # Section 276: the moving share travels for tau of the tick and
        # forages for the rest (``decisions.forage_shares``).
        tau = env.dm_tau[:, None, None]
        cost_move = tau * cost_move + (np.float32(1.0) - tau) * cost_eat
    move_cost = (
        biomass * move_fraction * resting_metabolism * cost_move * cost_factor)
    if ashore is not None:
        move_cost = move_cost + biomass * move_fraction * ashore
    move_reserve_pool = np.maximum(
        0,
        reserve * move_fraction - move_cost,
    )
    safe_fraction = np.where(move_fraction > 0, move_fraction, np.float32(1.0))
    direction_fraction = actions.move / safe_fraction[:, None, :, :]
    move_reserve_choices = direction_fraction * move_reserve_pool[:, None, :, :]
    move_biomass_choices = actions.move * biomass[:, None, :, :]

    stationary_biomass = rest_biomass + eat_biomass
    stationary_reserve = rest_reserve + eat_reserve
    juvenile = _dm_juvenile(env)
    if juvenile is not None:
        # Juvenile compartments (stages.py) settle with the biomass.
        stationary_juvenile = juvenile * (actions.rest + eat_fraction)
        moving_juvenile = actions.move * juvenile[:, None, :, :]
    base_biomass, base_reserve = stationary_biomass, stationary_reserve
    if juvenile is not None:
        base_juvenile = stationary_juvenile
    if getattr(env, "_has_income_growth", False):
        before = stationary_biomass
        stationary_biomass, stationary_reserve = income_growth(
            env, biomass, reserve, temp_gains,
            rest_cost + eat_cost + move_cost,
            stationary_biomass, stationary_reserve, juvenile=juvenile)
        # Section 370: the new tonnes, before section 276 hands the moving
        # share its part of them.
        grown = (stationary_biomass.astype(np.float64)
                 - before.astype(np.float64)).sum(axis=(1, 2))
        for i, fid in enumerate(env.dm_ids):
            loss_accounting.book(env, "gain_growth", fid, grown[i])
        if juvenile is not None:
            # New tonnes go to J in the share w_J of the cell's start state.
            to_juvenile = _juvenile_growth(
                env, biomass, juvenile, stationary_biomass - before)
            stationary_juvenile = stationary_juvenile + to_juvenile
            juvenile_tonnes = to_juvenile.astype(np.float64).sum(axis=(1, 2))
            for i, fid in enumerate(env.dm_ids):
                loss_accounting.book(env, "gain_growth_juvenile", fid,
                                     juvenile_tonnes[i])
    if tau_on:
        # Section 276: the intake landed in the stationary reserve and the
        # cell's growth (if any) was laid down there; the moving share
        # takes its foraging share of both - the tick's intake net of the
        # energy that became tissue, and that tissue's tonnes (and J).
        travel = (np.float32(1.0) - tau) * move_fraction
        forage = eat_fraction + travel
        share = np.where(forage > 0, travel / np.where(forage > 0, forage, np.float32(1.0)),
                         np.float32(0.0))
        paid = np.maximum(base_reserve - stationary_reserve, np.float32(0.0))
        energy = np.minimum(share * np.maximum(temp_gains - paid, np.float32(0.0)),
                            np.maximum(stationary_reserve, np.float32(0.0)))
        tonnes = share * (stationary_biomass - base_biomass)
        stationary_reserve = (stationary_reserve - energy).astype(env.dtype, copy=False)
        stationary_biomass = (stationary_biomass - tonnes).astype(env.dtype, copy=False)
        move_reserve_choices = (move_reserve_choices
                                + direction_fraction * energy[:, None]).astype(env.dtype, copy=False)
        move_biomass_choices = (move_biomass_choices
                                + direction_fraction * tonnes[:, None]).astype(env.dtype, copy=False)
        if juvenile is not None:
            grown = share * (stationary_juvenile - base_juvenile)
            stationary_juvenile = (stationary_juvenile - grown).astype(env.dtype, copy=False)
            moving_juvenile = (moving_juvenile
                               + direction_fraction * grown[:, None]).astype(env.dtype, copy=False)

    return ActionSettlement(
        stationary_biomass=stationary_biomass,
        stationary_reserve=stationary_reserve,
        moving_biomass=move_biomass_choices,
        moving_reserve=move_reserve_choices,
        stationary_juvenile=stationary_juvenile if juvenile is not None else None,
        moving_juvenile=moving_juvenile if juvenile is not None else None,
    )


def _dm_juvenile(env):
    """(N_dm, H, W) juvenile biomass, zeros for an unstaged DM; None when
    no group has a juvenile compartment."""
    if not getattr(env, "_has_stages", False):
        return None
    out = np.zeros((env.N_dm, env.H, env.W), dtype=env.dtype)
    for i, fid in enumerate(env.dm_ids):
        juv = getattr(env.fgs[fid], "juvenile", None)
        if juv is not None:
            out[i] = juv
    return out


def _juvenile_growth(env, biomass, juvenile, new_tonnes):
    """The juvenile share of each staged DM's new tonnes (stages.py)."""
    out = np.zeros_like(new_tonnes)
    for i, fid in enumerate(env.dm_ids):
        if getattr(env.fgs[fid], "juvenile", None) is None:
            continue
        j = int(env.dm_index_in_all[i])
        share = stages.growth_share(env, j, biomass[i], juvenile[i])
        out[i] = np.maximum(new_tonnes[i], np.float32(0.0)) * share
    return out


def income_growth(env, biomass, reserve, gains, cost, stationary_biomass,
                  stationary_reserve, juvenile=None):
    """Growth of a DM that grows only while it is fed (sections 184, 244).

    Per cell, with I the assimilated intake (``gains``, net of SDA), C the
    action costs of the tick (MJ), s the reserve fill at the start of the
    tick and p the price of a tonne, ec + c (ec + s ME) (section 241; ec
    when c = 0), the paid energy G is

    - income law (``income_growth_kappa`` kappa, section 184):
      G = min(kappa I - C, B g (s - u) p), at least 0 and at most the
      settling reserve - the costs come out of the income first;
    - material law (``material_growth_share`` kappa_m, section 244):
      G = min(B g (s - u) p, kappa_m I p / ec, max(I - C, 0),
      R' - u ME B') with R', B' the settling reserve and biomass - the
      new tonnes' material comes only from this tick's food (kappa_m I /
      ec tonnes at most) and is laid down only while the tick's energy
      balance is positive (section 244.10): no net lean growth below the
      maintenance ration, so a fish eating less than it spends does not
      turn its fat into tissue. Unlike kappa, the costs are not taken off
      the top of a share of I: above the balance point the material cap
      binds, not the energy.

    G leaves the stationary reserve (where the intake landed) and becomes
    G / p tonnes of new biomass there, before the movement. Nothing to
    eat, no growth: the reserve only pays the costs. The DM's
    reserve-funded growth branch is off in the population step; its
    starvation branch is untouched.
    """
    kappa = env.dm_income_kappa[:, None, None]
    share = getattr(env, "dm_material_share",
                    np.zeros(env.N_dm, dtype=env.dtype))[:, None, None]
    groups = [env.fgs[fid] for fid in env.dm_ids]
    growth = np.array([fg.growth_rate for fg in groups],
                      dtype=env.dtype)[:, None, None]
    maintenance = np.array([fg.maintenance_level for fg in groups],
                           dtype=env.dtype)[:, None, None]
    ec = np.array([float(fg.params.get("energy_content", 0.0) or 0.0)
                   for fg in groups], dtype=env.dtype)[:, None, None]
    max_reserve = env.dm_max_energy_reserve[:, None, None]
    capacity = biomass * max_reserve
    fill = np.where(capacity > 0, reserve / np.where(capacity > 0, capacity,
                                                     np.float32(1.0)),
                    np.float32(0.0))
    # Section 241: a tonne costs ec + c (ec + s ME) (``tonne_price``).
    price = energy_balance.tonne_price(
        ec, getattr(env, "dm_growth_cost",
                    np.zeros(env.N_dm, dtype=env.dtype))[:, None, None],
        fill, max_reserve).astype(env.dtype, copy=False)
    if juvenile is not None and getattr(env, "stage_growth_mask", None) is not None \
            and env.stage_growth_mask.any():
        # Section 321: stage growth, g -> g phi(J/B) per cell
        # (stages.growth_factor; 1 for every other DM).
        growth = np.broadcast_to(growth, biomass.shape).astype(env.dtype, copy=True)
        for i in range(env.N_dm):
            column = int(env.dm_index_in_all[i])
            if env.stage_growth_mask[column]:
                growth[i] = growth[i] * stages.growth_factor(env, column, biomass[i], juvenile[i])
    ceiling = biomass * growth * np.maximum(fill - maintenance,
                                            np.float32(0.0)) * price
    if getattr(env, "_has_set_point", False):
        # Section 271 (form 2): growth only in the reserve set point's
        # window (the target not falling); 1 for every other DM.
        ceiling = ceiling * env.set_point_growth[
            interactions.light_index(env)][:, None, None]
    paid = np.minimum(np.maximum(kappa * gains - cost, np.float32(0.0)),
                      ceiling)
    paid = np.minimum(paid, np.maximum(stationary_reserve, np.float32(0.0)))
    paid = np.where((kappa > 0.0) & (ec > 0), paid, np.float32(0.0))
    # Section 244: the material cap and the store above maintenance;
    # 244.10: and no more than the tick's net energy income.
    safe_ec = np.where(ec > 0, ec, np.float32(1.0))
    material = share * np.maximum(gains, np.float32(0.0)) * price / safe_ec
    above = np.maximum(stationary_reserve - maintenance * max_reserve
                       * stationary_biomass, np.float32(0.0))
    surplus = np.maximum(gains - cost, np.float32(0.0))
    paid_m = np.minimum(np.minimum(np.minimum(ceiling, material), above),
                        surplus)
    paid = np.where((share > 0.0) & (ec > 0), paid_m, paid).astype(env.dtype)
    safe_price = np.where(price > 0, price, np.float32(1.0))
    return ((stationary_biomass + paid / safe_price).astype(env.dtype),
            (stationary_reserve - paid).astype(env.dtype))


def apply_movement(env, settlement):
    if env.N_dm == 0 or settlement is None:
        return

    flux = env.dm_v[:, None, None, None]
    b_out = settlement.moving_biomass * flux
    r_out = settlement.moving_reserve * flux
    b_keep = settlement.moving_biomass - b_out
    r_keep = settlement.moving_reserve - r_out

    b_stay = settlement.stationary_biomass + b_keep.sum(axis=1)
    r_stay = settlement.stationary_reserve + r_keep.sum(axis=1)

    j_total = None
    if settlement.stationary_juvenile is not None:
        # Juvenile compartments (stages.py) move exactly as the biomass:
        # the settle below is linear in its second quantity and decides
        # every transfer on the biomass alone, so running it with J in
        # that slot carries J along the same transfers.
        j_out = settlement.moving_juvenile * flux
        j_stay = (settlement.stationary_juvenile
                  + (settlement.moving_juvenile - j_out).sum(axis=1))
        _b, j_total, _bs, _bo = _settle(env, b_out, j_out, b_stay, j_stay)

    b_total, r_total, b_stay_eff, b_out_eff = _settle(env, b_out, r_out, b_stay, r_stay)

    # Local reward (``--local_reward``): hand the per-source-cell biomass
    # flow to the tracker while it is still available. Cancelled splits
    # are moved from the outflow back into the stay term, and followed
    # residues from the stay term into the outflow, so the flow sums to
    # ``b_total``, exactly as the biomass does.
    if source_tracking.is_enabled(env):
        source_tracking.record_movement(env, b_stay_eff, b_out_eff, b_total)

    max_reserve = b_total * env.dm_max_energy_reserve[:, None, None]
    new_reserve = np.clip(r_total, 0.0, max_reserve)

    for i, fid in enumerate(env.dm_ids):
        env.fgs[fid].biomass = b_total[i].astype(env.dtype, copy=False)
        env.fgs[fid].energy_reserve = new_reserve[i].astype(
            env.dtype, copy=False)
        if j_total is not None and getattr(env.fgs[fid], "juvenile", None) is not None:
            env.fgs[fid].juvenile = np.clip(j_total[i], 0.0, b_total[i]).astype(
                env.dtype, copy=False)


def _settle(env, b_out, r_out, b_stay, r_stay):
    """Transfers, migration and the sub-threshold rules of one move.

    Returns ``(b_total, r_total, b_stay_eff, b_out_eff)``. Every decision
    reads the biomass; the second quantity follows linearly.
    """

    # Emigration below the sweep threshold stays home (section 156): the
    # immigration path has no viable edge cell for it and would spread it
    # as dust over the whole edge, where the sweep zeroes it.
    if env.migration and env._dm_split_thr_any:
        b_out, r_out, b_stay, r_stay = cancel_subthreshold_emigration(
            env, b_out, r_out, b_stay, r_stay)

    b_total, r_total = _transfer_to_neighbours(b_stay, r_stay, b_out, r_out)

    if env.migration:
        b_emig, r_emig = _edge_emigration(b_out, r_out)
        b_imm, r_imm = _concentrate_immigration(
            env, b_emig, r_emig, env._edge_imm_weights)
        b_total += b_imm
        r_total += r_imm

    # Sub-threshold split suppression (Section 69). A move action splits
    # the moving share of a cell across up to 4 directions, and
    # ``apply_extinction_threshold`` zeroes every cell that ends the tick
    # below ``thr = extinction_threshold_factor * min_split_biomass``. A
    # diffusing DM therefore bleeds biomass through the sweep at a rate
    # that can dominate its starvation term (measured for porpoises in
    # Section 68.4: 25.1 of 40 ton lost to the sweep vs. 14.9 ton to
    # starvation).
    #
    # Fix: an outflow whose DESTINATION would still end up below thr
    # after receiving it is cancelled and returned to the source cell.
    # This is monotone-safe: sources only gain biomass, and the only
    # cells that lose inflow are ones that were going to be zeroed
    # anyway, so the number of sub-threshold cells cannot increase and
    # no viable cell is made non-viable. Same principle as the top-k
    # immigration concentration above, generalized to the ordinary
    # 4-direction split.
    #
    # The mirror case (section 156): a cell that sends almost everything
    # away keeps a residue below thr, which the sweep zeroes. Such a
    # residue now follows the cell's remaining in-grid outflows. Those
    # all land in viable cells (the rest were cancelled above), and a
    # residue cell holds only its own biomass (every inflow into it was
    # cancelled), so no cell is made non-viable and one pass suffices.
    b_stay_eff, b_out_eff = b_stay, b_out
    if env._dm_split_thr_any:
        b_total, r_total, b_cancel, _r_cancel = suppress_subthreshold_splits(
            env, b_out, r_out, b_total, r_total, return_cancelled=True)
        b_stay_eff = b_stay + b_cancel.sum(axis=1)
        b_out_eff = b_out - b_cancel
        b_total, r_total, residue, b_push = follow_subthreshold_residues(
            env, b_out_eff, b_total, r_total)
        b_stay_eff = np.where(residue, np.float32(0.0), b_stay_eff)
        b_out_eff = b_out_eff + b_push

    # Local reward (``--local_reward``): hand the per-source-cell biomass
    # flow to the tracker while it is still available. Cancelled splits
    # are moved from the outflow back into the stay term, and followed
    # residues from the stay term into the outflow, so the flow sums to
    # ``b_total``, exactly as the biomass does.
    return b_total, r_total, b_stay_eff, b_out_eff


def suppress_subthreshold_splits(env, b_out, r_out, b_total, r_total,
                                 return_cancelled=False):
    """Cancel move outflows that would land in a still-sub-threshold cell.

    ``b_out[i, d, y, x]`` is the biomass leaving cell (y, x) of DM ``i``
    in direction ``d`` (0=N, 1=E, 2=S, 3=W), and ``b_total`` is the
    tentative post-movement biomass with every transfer applied. For
    each DM with ``thr = extinction_threshold_factor *
    min_split_biomass > 0`` we look up the tentative total of the
    destination cell; where that total is below ``thr`` the transfer is
    undone -- the biomass (and its energy reserve) stays in the source
    cell instead of being swept away by ``apply_extinction_threshold``
    at the end of the tick.

    Only in-grid destinations are considered. Off-grid directions are
    treated as unblocked so the migration emigration/immigration path
    (which has its own top-k concentration) is left untouched.

    Returns the corrected ``(b_total, r_total)``, or
    ``(b_total, r_total, b_cancel, r_cancel)`` when ``return_cancelled``
    is set -- the local-reward source tracking needs the cancelled
    outflow to rebuild the effective per-cell biomass flow.
    """
    thr = env._dm_split_thr[:, None, None, None]     # (N_dm,1,1,1)
    inf = np.array(np.inf, dtype=env.dtype)
    # Tentative destination totals, per direction, aligned on the SOURCE
    # cell. Mirrors the slice-assign offsets used above.
    dest = np.full(b_out.shape, inf, dtype=env.dtype)
    dest[:, NORTH, 1:, :] = b_total[:, :-1, :]       # N: (y,x) -> (y-1,x)
    dest[:, EAST, :, :-1] = b_total[:, :, 1:]        # E: (y,x) -> (y,x+1)
    dest[:, SOUTH, :-1, :] = b_total[:, 1:, :]       # S: (y,x) -> (y+1,x)
    dest[:, WEST, :, 1:] = b_total[:, :, :-1]        # W: (y,x) -> (y,x-1)

    blocked = (b_out > 0.0) & (dest < thr)
    if not np.any(blocked):
        if return_cancelled:
            zero = np.zeros_like(b_out)
            return b_total, r_total, zero, np.zeros_like(r_out)
        return b_total, r_total

    b_cancel = np.where(blocked, b_out, np.float32(0.0))
    r_cancel = np.where(blocked, r_out, np.float32(0.0))
    # Source keeps what it was going to send away.
    b_total = b_total + b_cancel.sum(axis=1)
    r_total = r_total + r_cancel.sum(axis=1)
    # Destination no longer receives it (same offsets as the forward
    # transfer, with the sign flipped).
    b_total[:, :-1, :] -= b_cancel[:, NORTH, 1:, :]
    r_total[:, :-1, :] -= r_cancel[:, NORTH, 1:, :]
    b_total[:, :, 1:] -= b_cancel[:, EAST, :, :-1]
    r_total[:, :, 1:] -= r_cancel[:, EAST, :, :-1]
    b_total[:, 1:, :] -= b_cancel[:, SOUTH, :-1, :]
    r_total[:, 1:, :] -= r_cancel[:, SOUTH, :-1, :]
    b_total[:, :, :-1] -= b_cancel[:, WEST, :, 1:]
    r_total[:, :, :-1] -= r_cancel[:, WEST, :, 1:]
    # float32 round-off on the +/- pair can leave tiny negatives.
    np.maximum(b_total, 0.0, out=b_total)
    np.maximum(r_total, 0.0, out=r_total)
    if return_cancelled:
        return b_total, r_total, b_cancel, r_cancel
    return b_total, r_total


def _off_grid_mask(shape):
    """``(4, H, W)``: True where a move in direction ``d`` leaves the grid."""
    _, height, width = shape
    off = np.zeros((4, height, width), dtype=bool)
    off[NORTH, 0, :] = True
    off[SOUTH, height - 1, :] = True
    off[EAST, :, width - 1] = True
    off[WEST, :, 0] = True
    return off


def cancel_subthreshold_emigration(env, b_out, r_out, b_stay, r_stay):
    """Return a DM's emigration to its source cells when it is below thr.

    With ``--migration`` the off-grid outflows of a DM are pooled and
    re-enter on the edge (``_concentrate_immigration``). A pool below
    ``thr`` has no viable edge cell, so it is spread over every edge
    cell and the extinction sweep zeroes all of it. Such a pool is
    cancelled instead: each off-grid outflow (and its reserve) stays in
    the cell it came from. Section 156; same principle as
    ``suppress_subthreshold_splits``.

    Returns ``(b_out, r_out, b_stay, r_stay)``, new arrays only when
    something was cancelled.
    """
    b_emig, _ = _edge_emigration(b_out, r_out)
    small = (b_emig > 0.0) & (b_emig < env._dm_split_thr)
    if not np.any(small):
        return b_out, r_out, b_stay, r_stay
    off = _off_grid_mask(b_stay.shape)[None] & small[:, None, None, None]
    b_back = np.where(off, b_out, np.float32(0.0))
    r_back = np.where(off, r_out, np.float32(0.0))
    return (b_out - b_back, r_out - r_back,
            b_stay + b_back.sum(axis=1), r_stay + r_back.sum(axis=1))


def follow_subthreshold_residues(env, b_out, b_total, r_total):
    """Move a sub-threshold residue along its cell's remaining outflows.

    ``b_out`` is the outflow left after ``suppress_subthreshold_splits``
    (cancelled splits removed) and ``b_total``/``r_total`` the settled
    grid. A cell with ``0 < b_total < thr`` that still sends biomass to
    an in-grid neighbour hands all of its biomass and reserve to those
    neighbours, in proportion to what it sends each; the extinction
    sweep would otherwise zero it. A residue whose only outflow leaves
    the grid stays (and is swept). Section 156.

    Returns ``(b_total, r_total, residue, b_push)``: ``residue`` is the
    ``(N_dm, H, W)`` mask of emptied cells and ``b_push`` the extra
    outflow per direction, for the local-reward flow.
    """
    thr = env._dm_split_thr[:, None, None]
    in_grid = np.where(_off_grid_mask(b_total.shape)[None], np.float32(0.0),
                       b_out)
    sent = in_grid.sum(axis=1)
    residue = (b_total > 0.0) & (b_total < thr) & (sent > 0.0)
    if not np.any(residue):
        return b_total, r_total, residue, np.zeros_like(b_out)
    share = in_grid / np.where(residue, sent, np.float32(1.0))[:, None]
    b_push = share * np.where(residue, b_total, np.float32(0.0))[:, None]
    r_push = share * np.where(residue, r_total, np.float32(0.0))[:, None]
    b_left = np.where(residue, np.float32(0.0), b_total)
    r_left = np.where(residue, np.float32(0.0), r_total)
    b_total, r_total = _transfer_to_neighbours(b_left, r_left, b_push, r_push)
    return b_total, r_total, residue, b_push
