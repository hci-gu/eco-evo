"""Water-temperature observation of the decision makers (section 403).

Fish and copepods sense the water temperature. Training worlds may run at a
drawn temperature shift (``train_gpu.py --climate-share``, section 403), and
a scenario may shift it (``inference.py --temperature-shift``, the viewer's
slider, section 376); without an input a policy could only learn one
behaviour for every temperature. This module gives each observing decision
maker one input: the temperature of its own layer this tick (the monthly
table of ``simulation_settings.temperature.layers`` at the tick, plus the
shift), in units of ``UNIT_C`` deg C.

``simulation_settings.temperature_observation`` (manifest)::

    temperature_observation:
      enabled: true
      observers: [zooplankton, planktivorous_fish]   # optional

needs ``simulation_settings.temperature``. Absent observers = every decision
maker with a layer in ``temperature.group_layers``; an observer without a
layer is refused (the mammals have none). The slot is one value per tick,
the same in every cell, appended LAST (after the bed-depth block), so it is
invariant under the D4 frames (section 312). It is not shift-only
information: the sea lags the sun, so the temperature also tells March from
September, which the light level does not (resume 403). Turning it on
changes the observation layout: checkpoints trained without it are refused.
"""

SETTINGS_KEY = "temperature_observation"
UNIT_C = 10.0
SLOTS = 1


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


def check(settings, temperature_settings, spec_defs):
    """Refuse an enabled block without the temperature block, or with an
    observer that is not a decision maker of the library."""
    if settings is None:
        return
    if temperature_settings is None:
        raise ValueError(f"simulation_settings.{SETTINGS_KEY} needs simulation_settings.temperature")
    for gid in settings["observers"] or ():
        if gid not in spec_defs:
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers: unknown group {gid!r}")
        if not spec_defs[gid].get("is_decision_maker", False):
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers: {gid} is not a decision maker")


def observer_config(settings, gid, layer_cfg):
    """The ``params['temperature_obs']`` of decision maker ``gid`` (its
    layer's ``{"layer", "monthly_c"}``), or None when it does not observe.
    ``layer_cfg`` is ``temperature.runtime_config(...)`` for ``gid``."""
    if settings is None:
        return None
    listed = settings["observers"]
    if listed is not None and gid not in listed:
        return None
    if layer_cfg is None:
        if listed is not None:
            raise ValueError(f"simulation_settings.{SETTINGS_KEY}.observers: {gid} has no layer "
                             "in simulation_settings.temperature.group_layers")
        return None
    return dict(layer_cfg)


__all__ = ["SETTINGS_KEY", "SLOTS", "UNIT_C", "check", "observer_config", "parse_settings"]
