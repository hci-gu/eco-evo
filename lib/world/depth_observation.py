"""Bed-depth observation of the decision makers (section 311).

Fish sense depth (hydrostatic pressure), and the field places the demersal
groups by bed depth. Without a depth input today's policies used compass
direction as their only depth cue (section 310.10: rotated or mirrored they
stand on other beds), which frame-averaged policies cannot use (section 312,
``lib/gpu/orientation.py``). This module gives them the cue directly.

``simulation_settings.depth_observation`` (manifest)::

    depth_observation:
      enabled: true
      observers: [benthivorous_fish, whiting]   # optional; absent = every DM

needs ``simulation_settings.depth_map``. Each observing DM gets five more
inputs at the END of its compact layout (after the light and set-point
slots): the bed depth of its own cell and of its N, E, S, W neighbours, in
units of ``DEPTH_UNIT_M`` metres. Off the grid a neighbour reads the edge
cell's own depth (section 384; ``neighbour_fields``): every other
neighbour reading is 0 there, but a depth of 0 is the shallowest bed there
is, so a group that seeks shallow water read the closed wall as a coast and
stayed on it (frozen fix130 porpoises: at equal depth 3.7x denser in the
corners than inland after ten unfished years, a fifth of it from this
reading). The field is static and exact (no encounter draw,
no hide floor). Turning it on changes the observation layout: checkpoints
trained without it are refused by the policy loaders.
"""
import numpy as np

SETTINGS_KEY = "depth_observation"
DEPTH_UNIT_M = 100.0
SLOTS = 5                      # own cell + N, E, S, W


def parse_settings(project):
    """``None`` (off) or ``{"observers": list or None}``; refuses a
    malformed block."""
    settings = (project or {}).get("simulation_settings") or {}
    block = settings.get(SETTINGS_KEY)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"simulation_settings.{SETTINGS_KEY} must be a mapping")
    unknown = set(block) - {"enabled", "observers"}
    if unknown:
        raise ValueError(f"simulation_settings.{SETTINGS_KEY}: unknown keys {sorted(unknown)}")
    enabled = block.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"simulation_settings.{SETTINGS_KEY}.enabled must be true or false")
    if not enabled:
        return None
    observers = block.get("observers")
    if observers is not None:
        if (not isinstance(observers, (list, tuple))
                or not all(isinstance(x, str) and x for x in observers)):
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers must be a list of group ids")
        observers = list(observers)
    return {"observers": observers}


def observation_field(depth):
    """The observed field: bed depth in ``DEPTH_UNIT_M`` (float32)."""
    return (np.asarray(depth, dtype=np.float64) / DEPTH_UNIT_M).astype(np.float32)


def neighbour_fields(field):
    """[own, N, E, S, W] depth fields; off the grid the edge cell's own
    depth (section 384), the tensor engine's clipped neighbour index."""
    f = np.asarray(field)
    padded = np.pad(f, 1, mode="edge")
    H, W = f.shape
    return [f,
            padded[0:H, 1:W + 1],        # N: the row above
            padded[1:H + 1, 2:W + 2],    # E: the column to the right
            padded[2:H + 2, 1:W + 1],    # S: the row below
            padded[1:H + 1, 0:W]]        # W: the column to the left


def check(settings, depth_field, spec_defs, dm_ids):
    """Refuse an enabled block without a depth map or with an observer that
    is not a decision maker of the library."""
    if settings is None:
        return
    if depth_field is None:
        raise ValueError(f"simulation_settings.{SETTINGS_KEY} needs simulation_settings.depth_map")
    for gid in settings["observers"] or ():
        if gid not in spec_defs:
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers: unknown group {gid!r}")
        if not spec_defs[gid].get("is_decision_maker", False):
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers: {gid} is not a decision maker")


def observes(settings, gid):
    if settings is None:
        return False
    return settings["observers"] is None or gid in settings["observers"]


__all__ = ["DEPTH_UNIT_M", "SETTINGS_KEY", "SLOTS", "check", "observation_field",
           "observes", "parse_settings"]
