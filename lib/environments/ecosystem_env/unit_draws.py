"""Whole units drawn, not rounded away (section 313).

``min_split_biomass`` is one indivisible unit (porpoises: one animal;
section 159). Section 159's rule D kept every spatial fraction of a split at
one unit or more by handing the sub-unit fractions to the others, and a cell
below one unit took the argmax action. Both are deterministic roundings: a
move share worth less than one animal in every direction never happens, so
it has no payoff and ARS sees no gradient on it. Under a frame-averaged
policy (section 312) an untrained move wish is spread evenly over the four
directions, and the rounding erased the mammals' moves entirely (fix112:
porpoises 0.39 move wish, 0.001 realised; seals 0.45, 0).

This module draws the units instead, with expectation exactly the policy's:

- A cell holding n >= 1 units (n = B / unit) allocates its whole units
  nf = floor(n) over the five spatial fractions (the four moves, then stay
  = rest + every eat action) by systematic sampling on the policy's shares
  p: with one uniform u, k_i = floor(C_i + u) - floor(C_{i-1} + u),
  C_i = nf (p_1 + ... + p_i). Each k_i is floor or ceil of nf p_i, they sum
  to nf, and E[k_i] = nf p_i. The cell then splits in the shares k_i / nf,
  so the partial unit rides with the fractions in proportion (every
  nonzero fraction holds at least one unit) and E[share_i] = p_i exactly.
  The eat / rest mix inside stay is kept. From MAX_UNITS units a cell
  keeps section 159's deterministic merge: there it drops only fractions
  below 1 / MAX_UNITS of the cell, while a draw over thousands of units
  (the fish, 0.5 t units) would flip on the engines' 1e-6 float
  differences without changing anything that matters.
- A cell below one unit takes one action, drawn from the whole action
  distribution (inverse CDF on the same uniform): E = the distribution.

The uniform is the counter-based hash of the encounter draws
(``encounter.uniform_at``; ``lib.gpu.random.uniform_at``), key =
fold_in(fold_in(world_key, tick), STREAM), counter = d C + cell (d the DM
index, cell = row W + column), so both engines draw the same numbers and
the +/- candidates of a world share them (common random numbers).
``env.unit_draws = False`` restores section 159's deterministic rule.
"""
import numpy as np

from lib.environments.ecosystem_env import encounter
from lib.environments.ecosystem_env.constants import MOVE_SLICE, REST_INDEX

STREAM = 7002
MAX_UNITS = 256


def uniforms(env):
    """[D, H, W] float32 uniforms of this tick."""
    key = encounter.fold_in(encounter.fold_in(
        int(getattr(env, "current_world_seed", 0) or 0), int(env.tick_count)), STREAM)
    cells = env.H * env.W
    counters = (np.arange(env.N_dm, dtype=np.int64)[:, None] * cells
                + np.arange(cells, dtype=np.int64)[None]).reshape(env.N_dm, env.H, env.W)
    return encounter.uniform_at(key, counters)


def systematic_shares(fractions, n, u):
    """Systematic allocation of floor(n) whole units over ``fractions``
    [D, K, H, W] (each cell summing to 1); returns the shares k / floor(n)
    (float32; cells with n < 1 return 0). ``n`` [D, H, W], ``u`` [D, H, W]."""
    f32 = np.float32
    nf = np.floor(n).astype(f32)
    # Normalised by the last partial sum, so it ends at exactly nf and a
    # zero share (a masked move, an empty stay) repeats its predecessor
    # bitwise: such a fraction draws no unit.
    cum = np.cumsum(fractions.astype(f32), axis=1)
    cum = cum / np.maximum(cum[:, -1:], f32(1e-30)) * nf[:, None]
    # At most nf: exact for u < 1, but in float32 nf + u rounds up to nf + 1
    # when u is within half an ulp of 1 (u = 0.99999994: 1 + u = 2.0), and
    # the cell's shares then summed to 2 - its biomass counted twice, ~once
    # per 1e7 cell-ticks (a porpoise or seal out of nothing; section 373).
    edges = np.minimum(np.floor(cum + u[:, None].astype(f32)), nf[:, None])
    lower = np.concatenate([np.floor(u[:, None].astype(f32)), edges[:, :-1]], axis=1)
    k = edges - lower
    return np.where(nf[:, None] >= 1, k / np.maximum(nf[:, None], f32(1.0)), f32(0.0)).astype(f32)


def categorical(probs, u):
    """One-hot [D, A, H, W] of the action drawn by inverse CDF on ``u``."""
    cum = np.cumsum(probs, axis=1)
    target = u[:, None] * cum[:, -1:]
    index = np.minimum((cum <= target).sum(axis=1), probs.shape[1] - 1)
    return (np.arange(probs.shape[1])[None, :, None, None] == index[:, None]).astype(probs.dtype)


def apply(env, probs, subthreshold, u=None):
    """Section 313's draw on the action distribution [D, A, H, W]: sub-unit
    cells one drawn action, cells of 1 to MAX_UNITS units whole units per
    fraction, larger cells section 159's merge (when ``env.unit_splits``); DMs with ``min_split_biomass`` 0 untouched.
    ``u`` [D, H, W] replaces the tick's uniforms (tests)."""
    if not np.any(env.dm_min_split > 0):
        return probs
    if u is None:
        u = uniforms(env)
    out = probs
    if subthreshold is not None and np.any(subthreshold):
        out = np.where(subthreshold[:, None], categorical(probs, u), out)
    if not getattr(env, "unit_splits", True):
        return out.astype(probs.dtype, copy=False)
    from lib.environments.ecosystem_env.decisions import merge_subunit_fractions
    merged = merge_subunit_fractions(env, out)
    unit = env.dm_min_split.astype(np.float32)[:, None, None]
    biomass = np.stack([env.fgs[fid].biomass for fid in env.dm_ids], axis=0).astype(np.float32)
    active = (unit > 0) & (biomass >= unit)
    if not np.any(active):
        return merged.astype(probs.dtype, copy=False)
    stay = probs[:, REST_INDEX:].sum(axis=1, keepdims=True)
    fractions = np.concatenate([probs[:, MOVE_SLICE], stay], axis=1)
    n = biomass / np.where(unit > 0, unit, np.float32(1.0))
    shares = systematic_shares(fractions, n, u)
    scale = shares[:, 4:] / np.maximum(stay, np.float32(1e-30))
    drawn = np.concatenate([shares[:, :4], probs[:, REST_INDEX:] * scale], axis=1)
    drawn_cells = active & (n < np.float32(MAX_UNITS))
    return np.where(drawn_cells[:, None], drawn, merged).astype(probs.dtype, copy=False)
