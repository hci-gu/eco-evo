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
slots): the bed depth of its own cell and of its N, E, S, W neighbours (0
outside the grid, as every other neighbour reading), in units of
``DEPTH_UNIT_M`` metres. The field is static and exact (no encounter draw,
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
