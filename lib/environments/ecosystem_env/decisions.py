import numpy as np
import torch
from lib.environments.ecosystem_env import observations, unit_draws
from lib.environments.ecosystem_env.constants import EAT_START, MOVE_SLICE, REST_INDEX
from lib.environments.ecosystem_env.state import ActionProbabilities, ObservationBatch


def accumulate_observation_stats(env, obs_np):
    dim = obs_np.shape[-1]
    if env.N_dm == 0 or dim == 0:
        # NDM-only project: no decision maker owns an observation, so
        # there are no running statistics to merge for the trainer.
        return
    flat = obs_np.reshape(env.N_dm, -1, dim)
    nsamp = flat.shape[1]
    sample_sum = flat.sum(axis=1, dtype=np.float64)
    sample_sumsq = (flat.astype(np.float64) ** 2).sum(axis=1)

    if not hasattr(env, "_obs_sum") or env._obs_sum is None:
        env._obs_sum = np.zeros((env.N_dm, dim), dtype=np.float64)
        env._obs_sumsq = np.zeros((env.N_dm, dim), dtype=np.float64)
        env._obs_count = 0

    env._obs_sum += sample_sum
    env._obs_sumsq += sample_sumsq
    env._obs_count += nsamp


def normalize_observations(env, obs_np):
    dim = obs_np.shape[-1]
    if not (
        getattr(env, "obs_mean", None) is not None
        and getattr(env, "obs_var", None) is not None
        and env.obs_mean.shape == (env.N_dm, dim)
    ):
        return obs_np

    mean = env.obs_mean.astype(env.dtype, copy=False)
    var = env.obs_var.astype(env.dtype, copy=False)
    frames = getattr(env, "_frames", None)
    if frames is not None:
        # Section 312: a frame-averaged policy reads pooled statistics (a
        # no-op on statistics trained with it), as the tensor engine does.
        from lib.gpu.orientation import pool_stats
        mean, var = pool_stats(mean, var, frames["quads"])
        mean, var = mean.astype(env.dtype), var.astype(env.dtype)
    std = np.sqrt(np.maximum(var, np.float32(1e-2)))
    # The same element-wise float32 arithmetic in torch, which runs it on
    # several threads and without numpy's temporaries: bit-identical to
    # ``clip((obs - mean) / std, -10, 10)`` (section 233). The result
    # is a new array; obs_np is not touched.
    out = torch.from_numpy(np.ascontiguousarray(obs_np, dtype=env.dtype))
    out = out.sub(torch.from_numpy(mean)[:, None, :])
    out.div_(torch.from_numpy(std)[:, None, :]).clamp_(-10.0, 10.0)
    return out.numpy()


def build_action_mask(env, num_actions):
    H, W = env.H, env.W
    full_mask = np.ones((env.N_dm, num_actions, H, W), dtype=env.dtype)
    # Section 266.16: per-DM masks (a DM with its own outside exchange has
    # the closed-box edge); env.move_mask for an env built without them.
    dm_mask = getattr(env, "dm_move_mask", None)
    full_mask[:, MOVE_SLICE] = env.move_mask if dm_mask is None else dm_mask

    full_mask[:, EAT_START:EAT_START + env.N_all] = eat_action_mask(
        env, prey_available(env))

    cannot_move = env.dm_v <= 0
    if np.any(cannot_move):
        full_mask[cannot_move, MOVE_SLICE] = 0.0

    any_valid = full_mask.sum(axis=1, keepdims=True) > 0
    if not np.all(any_valid):
        full_mask[:, REST_INDEX:REST_INDEX + 1] = np.where(
            any_valid,
            full_mask[:, REST_INDEX:REST_INDEX + 1],
            np.float32(1.0),
        )
    return full_mask


def prey_available(env):
    """(N_dm, N_all, H, W): 1 where a prey of the DM's menu has biomass in
    the cell. The per-prey availability; the eat actions are
    ``eat_action_mask``."""
    biomass_all = np.stack(
        [env.fgs[fid].biomass for fid in env.global_fg_order],
        axis=0,
    )
    prey_present = (biomass_all > 0).astype(env.dtype)
    return (env.eat_static_mask[:, :, None, None]
            * prey_present[None, :, :, :]).astype(env.dtype, copy=False)


def eat_action_mask(env, available):
    """The eat block of the action mask from ``prey_available``.

    Section 347: a DM with ``attack_choice: fixed`` attacks every prey it
    meets, so its eat shares only add up to the foraging time T. It has
    one eat action, the slot ``env.dm_eat_slot`` (its first menu prey),
    open wherever ANY menu prey is present; its other eat slots are
    closed. A learned DM keeps one eat action per present prey.
    """
    slots = getattr(env, "dm_eat_slot", None)
    if slots is None or not np.any(slots >= 0):
        return available
    out = available.copy()
    for i in np.flatnonzero(slots >= 0):
        any_prey = available[i].max(axis=0)
        out[i] = 0.0
        out[i, int(slots[i])] = any_prey
    return out


def fold_eat(env, eat):
    """Section 347: per-prey eat shares written as legal actions. A DM
    with one eat action (``env.dm_eat_slot``) gets its total eat share in
    that slot; others are returned as they are. Under ``attack_choice:
    fixed`` (shared handling) the predation is unchanged, since it reads
    only the total T. For hand-coded behaviour (the viability rig)."""
    slots = getattr(env, "dm_eat_slot", None)
    if slots is None or not np.any(slots >= 0):
        return eat
    out = eat.copy()
    for i in np.flatnonzero(slots >= 0):
        total = eat[i].sum(axis=0)
        out[i] = 0.0
        out[i, int(slots[i])] = total
    return out


def subthreshold_mask(env):
    if not np.any(env.dm_min_split > 0):
        return None
    biomass_dm = np.stack([env.fgs[fid].biomass for fid in env.dm_ids], axis=0)
    return (
        (biomass_dm > 0)
        & (biomass_dm < env.dm_min_split[:, None, None])
    )


def masked_softmax(env, logits, full_mask):
    logits = logits.transpose(0, 2, 1).reshape(
        env.N_dm, logits.shape[-1], env.H, env.W
    ).astype(env.dtype, copy=False)

    add_mask = np.where(
        full_mask > 0,
        np.float32(0.0),
        np.float32(-1e9),
    ).astype(env.dtype, copy=False)
    logits = logits + add_mask

    temperature = float(getattr(env, "softmax_temperature", 1.0) or 1.0)
    if temperature != 1.0:
        logits = logits / np.float32(temperature)

    logits_max = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def collapse_subthreshold_actions(probs, subthreshold_mask):
    if subthreshold_mask is None or not np.any(subthreshold_mask):
        return probs

    argmax_idx = np.argmax(probs, axis=1)
    one_hot = np.zeros_like(probs)
    dm_idx, h_idx, w_idx = np.where(subthreshold_mask)
    action_idx = argmax_idx[dm_idx, h_idx, w_idx]
    one_hot[dm_idx, action_idx, h_idx, w_idx] = np.float32(1.0)
    return np.where(subthreshold_mask[:, None, :, :], one_hot, probs)


def merge_subunit_fractions(env, probs):
    """Keep every spatial fraction of a split at one unit or more (section 159).

    ``min_split_biomass`` is one indivisible unit (porpoises: one animal).
    A cell holding at least one unit splits over five spatial fractions:
    stay (rest and every eat action) and the four moves. A fraction whose
    mass ``B * p`` is below one unit is handed to the fractions that hold
    at least one, in proportion to their size; the eat/rest mix inside
    stay is kept. With no fraction at one unit the whole cell goes to the
    largest one (first index on ties), which is the sub-unit argmax
    collapse above applied to the spatial split. Cells below one unit
    and DMs with ``min_split_biomass`` 0 are left untouched.
    """
    if not getattr(env, "unit_splits", True) or not np.any(env.dm_min_split > 0):
        return probs
    unit = env.dm_min_split.astype(env.dtype)[:, None, None]
    biomass = np.stack([env.fgs[fid].biomass for fid in env.dm_ids], axis=0)
    active = (unit > 0) & (biomass >= unit)
    if not np.any(active):
        return probs

    stay = probs[:, REST_INDEX:].sum(axis=1, keepdims=True)
    fractions = np.concatenate([probs[:, MOVE_SLICE], stay], axis=1)
    keep = fractions * biomass[:, None] >= unit[:, None]
    top = np.arange(fractions.shape[1])[None, :, None, None] == (
        np.argmax(fractions, axis=1)[:, None])
    keep = np.where(np.any(keep, axis=1, keepdims=True), keep, top)
    kept = np.where(keep, fractions, np.float32(0.0))
    kept = kept / np.maximum(kept.sum(axis=1, keepdims=True), np.float32(1e-30))
    scale = kept[:, 4:] / np.maximum(stay, np.float32(1e-30))
    merged = np.concatenate(
        [kept[:, :4], probs[:, REST_INDEX:] * scale], axis=1).astype(
            probs.dtype, copy=False)
    return np.where(active[:, None], merged, probs)


def update_action_diagnostics(env, probs):
    if env.N_dm == 0:
        # NDM-only project: no actions are taken, so there is nothing to
        # aggregate for the action-mix diagnostics.
        return
    eps = np.float32(1e-12)
    ent_cell = -np.sum(probs * np.log(probs + eps), axis=1)
    biomass_dm = np.stack([env.fgs[fid].biomass for fid in env.dm_ids], axis=0)
    active = (biomass_dm > 0).astype(env.dtype)
    active_sum = active.sum(axis=(1, 2))
    ent_mean = np.where(
        active_sum > 0,
        (ent_cell * active).sum(axis=(1, 2)) / np.maximum(active_sum, 1.0),
        ent_cell.mean(axis=(1, 2)),
    )

    move_mass = probs[:, MOVE_SLICE].sum(axis=1)
    rest_mass = probs[:, REST_INDEX]
    eat_mass = probs[:, EAT_START:EAT_START + env.N_all].sum(axis=1)
    max_entropy = float(np.log(probs.shape[1]))

    if not hasattr(env, "_action_entropy_sum") or env._action_entropy_sum is None:
        env._action_entropy_sum = np.zeros(env.N_dm, dtype=np.float64)
        env._action_entropy_count = 0
        env._action_active_ticks = np.zeros(env.N_dm, dtype=np.int64)
        env._action_move_frac = np.zeros(env.N_dm, dtype=np.float64)
        env._action_rest_frac = np.zeros(env.N_dm, dtype=np.float64)
        env._action_eat_frac = np.zeros(env.N_dm, dtype=np.float64)
        env._action_max_entropy = max_entropy

    env._action_entropy_count += 1
    for i in range(env.N_dm):
        mask_i = active[i] > 0
        n_cells = int(mask_i.sum())
        if n_cells == 0:
            continue
        env._action_active_ticks[i] += 1
        env._action_entropy_sum[i] += float(ent_mean[i])
        inv = 1.0 / float(n_cells)
        env._action_move_frac[i] += float(move_mass[i][mask_i].sum()) * inv
        env._action_rest_frac[i] += float(rest_mass[i][mask_i].sum()) * inv
        env._action_eat_frac[i] += float(eat_mass[i][mask_i].sum()) * inv


def update_hidden_state(env, actions):
    env.prev_hidden_frac = np.zeros(
        (env.N_all, env.H, env.W), dtype=env.dtype)
    for i, _fid in enumerate(env.dm_ids):
        j = int(env.dm_index_in_all[i])
        env.prev_hidden_frac[j] = actions.rest[i].astype(
            env.dtype, copy=False)


def build_observation(env):
    if not env._static_built:
        env.build_static_caches()

    obs_np = observations.build_observation_batch(env)
    if getattr(env, "collect_observation_stats", True):
        raw_obs = obs_np.copy()
        accumulate_observation_stats(env, raw_obs)
    else:
        # Nothing accumulates, and normalize_observations returns a new
        # array without touching obs_np, so the raw batch needs no copy.
        raw_obs = obs_np
    features = normalize_observations(env, obs_np)

    if env._batched_ready and features.shape[-1] == env._in_dim:
        num_actions = env._out_dim
    else:
        num_actions = EAT_START + env.N_all

    return ObservationBatch(
        features=features,
        raw_features=raw_obs,
        action_mask=build_action_mask(env, num_actions),
        subthreshold_mask=subthreshold_mask(env),
        dm_ids=list(env.dm_ids),
        global_fg_order=list(env.global_fg_order),
    )


def actions_from_probabilities(env, probs, subthreshold):
    # Section 276: the eat preference is read off the policy's distribution
    # before a sub-unit cell collapses to one action or a split is merged,
    # so a whole-cell move still forages with the prey choice the policy
    # gave it.
    preference = (eat_preference(probs[:, EAT_START:EAT_START + env.N_all])
                  if getattr(env, "_has_tau", False) else None)
    if getattr(env, "unit_draws", True):
        # Section 313: whole units drawn with the policy's expectation.
        probs = unit_draws.apply(env, probs, subthreshold)
    else:
        probs = collapse_subthreshold_actions(probs, subthreshold)
        probs = merge_subunit_fractions(env, probs)
    if getattr(env, "collect_action_diagnostics", True):
        update_action_diagnostics(env, probs)
    actions = ActionProbabilities(
        move=probs[:, MOVE_SLICE],
        rest=probs[:, REST_INDEX],
        eat=probs[:, EAT_START:EAT_START + env.N_all],
    )
    if preference is not None:
        actions.forage = forage_with(env, actions.eat, actions.move, preference)
    return actions


def eat_preference(eat):
    """(N_dm, N_all, H, W) eat shares normalised to sum 1 per cell (0 where
    the cell has no eat share): the prey choice q of section 276."""
    total = eat.sum(axis=1, keepdims=True)
    return np.where(total > 0, eat / np.where(total > 0, total, np.float32(1.0)),
                    np.float32(0.0)).astype(eat.dtype, copy=False)


def forage_with(env, eat, move, preference):
    """Section 276: eat + (1 - tau) M q, the shares that forage this tick:
    the moving share M spends 1 - tau of the tick foraging in the cell it
    leaves, with the prey choice q."""
    moving = ((np.float32(1.0) - env.dm_tau)[:, None, None]
              * move.sum(axis=1)).astype(eat.dtype, copy=False)
    return (eat + moving[:, None] * preference).astype(eat.dtype, copy=False)


def forage_shares(env, actions):
    """The predation's foraging shares: ``actions.eat`` without a
    relocation speed (bit-identical), else ``actions.forage``, or for an
    ActionProbabilities built without it (tests, the viability rig) the
    eat shares' own prey choice (a cell with no eat share then forages
    nothing while it moves)."""
    if not getattr(env, "_has_tau", False):
        return actions.eat
    forage = getattr(actions, "forage", None)
    if forage is not None:
        return forage
    return forage_with(env, actions.eat, actions.move, eat_preference(actions.eat))
