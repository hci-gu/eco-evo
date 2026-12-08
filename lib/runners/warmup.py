"""Warm-up before a training rollout (section 200).

A world starts from sampled totals that ignore the season: phytoplankton
far above the model's own level for the date, zooplankton 8-30x its
winter stock. The first month or two of every rollout was the world
settling, and the zooplankton policy partly learned in that transient.

With ``--warmup-days D`` each world first runs D days with the
UNPERTURBED policies (the current theta), shared by every candidate
evaluated on that world, and the reward starts from the state it
reaches. Shared, not per candidate, so the +/- candidates still start
from the same state (common random numbers, section 150) and nothing a
candidate does goes unscored. The calendar runs on through the warm-up:
the scored rollout starts D days after the sampled start day, which is
still uniform over the year with ``start_day_of_year: random``.

Both trainers use it: the GPU trainer once per world and update, the CPU
trainer inside every rollout task (the +/- tasks of a pair share seed
and base weights, and the warm-up runs on a stream seeded from that seed,
so they reach the same state).
"""
import math

import numpy as np

from lib.world.tick_time import ticks_per_day


# ---- Re-anchoring after the warm-up (section 274) --------------------------
#
# The warm-up settles the plankton and the spatial patterns, but it also
# moved the levels: fix101's porpoises lost half their tonnes in days 5-20
# of a fresh start while the planktivores left their spawn cells, so every
# scored rollout began at about 0.4 of the drawn total. The groups the
# manifest lists under ``simulation_settings.warmup.reanchor`` are scaled
# back to their start totals after the warm-up, keeping the settled layout,
# each cell's reserve fill and the juvenile share. A group whose level an
# outside exchange sets (an open pool or a migrating window) is refused by
# the loader: re-anchoring it would restart its relaxation instead.

def carries_tissue_reserve(fg):
    """True when ``energy_reserve`` belongs to the group's tonnes: a
    decision maker's reserve (MJ) or a refuge's accessible part (t). A
    nutrient producer keeps its pool there - water, not tissue - and any
    other non decision maker's slot means nothing."""
    return bool(getattr(fg, "is_decision_maker", False)) or getattr(fg, "exposed_share", None) is not None


def reanchor_snapshot(env):
    """The start state of every re-anchored group: {fid: (total, biomass,
    reserve, juvenile)} (copies; juvenile None without a stage)."""
    out = {}
    for fid, fg in env.fgs.items():
        if not getattr(fg, "warmup_reanchor", False):
            continue
        reserve = getattr(fg, "energy_reserve", None)
        juvenile = getattr(fg, "juvenile", None)
        out[fid] = (float(np.asarray(fg.biomass, dtype=np.float64).sum()),
                    np.array(fg.biomass, copy=True),
                    None if reserve is None else np.array(reserve, copy=True),
                    None if juvenile is None else np.array(juvenile, copy=True))
    return out


def reanchor(env, snapshot):
    """Scale each group in ``snapshot`` back to its start total.

    Biomass, juveniles and (for a tissue reserve) the reserve take the same
    factor, so the layout, every cell's fill and the juvenile share are the
    warmed ones. A group that died out in the warm-up gets its start fields
    back. Returns {fid: factor} (None = restored)."""
    factors = {}
    for fid, (target, biomass, reserve, juvenile) in snapshot.items():
        fg = env.fgs[fid]
        current = float(np.asarray(fg.biomass, dtype=np.float64).sum())
        if target <= 0.0:
            continue
        if current <= 0.0:
            # In place, so references the env holds to the arrays follow.
            fg.biomass[...] = biomass
            if reserve is not None:
                fg.energy_reserve[...] = reserve
            if juvenile is not None:
                fg.juvenile = juvenile.copy()
            factors[fid] = None
            continue
        k = target / current
        fg.biomass[...] = np.asarray(fg.biomass, dtype=np.float64) * k
        if carries_tissue_reserve(fg) and getattr(fg, "energy_reserve", None) is not None:
            fg.energy_reserve[...] = np.asarray(fg.energy_reserve, dtype=np.float64) * k
        if getattr(fg, "juvenile", None) is not None:
            fg.juvenile = (np.asarray(fg.juvenile, dtype=np.float64) * k).astype(
                fg.juvenile.dtype, copy=False)
        factors[fid] = k
    return factors


def warmup_ticks(days, tick_hours=None):
    """Whole ticks in ``days`` at the run's tick length (0 = off)."""
    days = float(days or 0.0)
    if not math.isfinite(days) or days < 0.0:
        raise ValueError("--warmup-days must be a finite number >= 0")
    return int(round(days * ticks_per_day(tick_hours)))


def add_warmup_argument(parser):
    """Register ``--warmup-days`` (shared by train.py and train_gpu.py)."""
    parser.add_argument(
        "--warmup-days", "--warmup_days", dest="warmup_days", type=float,
        default=0.0,
        help=("Days each training world runs with the unperturbed policies "
              "before the reward starts (default 0 = off). Lets the "
              "plankton settle from the sampled start totals; shared by "
              "the +/- candidates of a world. Section 200. The groups in "
              "the manifest's simulation_settings.warmup.reanchor are then "
              "scaled back to their start totals, and the probes start "
              "after the same warm-up (section 274)."))


def run_warmup(env, ticks, seed=None, progress=None, pump=None):
    """Advance a CPU env ``ticks`` ticks with its current policies.

    The tick reads the env's batched copy of the weights when it has one, so
    a caller that swaps the policies' weights calls
    ``env.rebuild_batched_weights()`` before this and again after swapping
    back.

    The CPU tick draws its FG order and the seeding noise from the global
    ``np.random``, which is not re-seeded per rollout task. With ``seed``
    (the delta pair's world seed) the warm-up runs on its own stream, so
    the +/- tasks of a pair reach the same state on any worker; the
    previous global state is restored afterwards, so the scored rollout
    draws exactly as it did without a warm-up.

    The observation-normalisation and action-statistic accumulators are
    cleared afterwards, so the scored rollout reports only its own ticks
    (the GPU trainer never merges warm-up observations either).

    ``progress(done, ticks)`` is called about every tenth of the warm-up.

    ``pump(done, ticks)`` is called after every tick (a viewer's event
    pump, :func:`viewer_pump`, so its window keeps answering); an
    explicit False stops the warm-up there. Returns True when every tick
    ran, False when ``pump`` stopped it.
    """
    saved = None
    snapshot = reanchor_snapshot(env) if int(ticks) > 0 else {}
    if seed is not None:
        saved = np.random.get_state()
        np.random.seed((int(seed) ^ 0x5EED200) & 0x7FFFFFFF)
    ticks = int(ticks)
    every = max(1, ticks // 10)
    completed = True
    try:
        for done in range(1, ticks + 1):
            observation = env.get_observation()
            actions = env.policy_controller.forward(observation)
            env.step(actions)
            if progress is not None and (done % every == 0 or done == ticks):
                progress(done, ticks)
            if pump is not None and pump(done, ticks) is False:
                completed = False
                break
    finally:
        if saved is not None:
            np.random.set_state(saved)
    _finish_warmup(env, snapshot)
    return completed


def _finish_warmup(env, snapshot):
    """Section 274: the re-anchored groups start the scored part at their
    start totals, on the settled layout; the warm-up's observation and
    action accumulators are cleared."""
    reanchor(env, snapshot)
    env._obs_sum = None
    env._obs_sumsq = None
    env._obs_count = 0
    env._action_entropy_sum = None


def _reset_books(env):
    """Zero the loss, exchange and intake books (as the env starts them),
    so a probe or inference rollout after a warm-up reports its own ticks."""
    from lib.environments.ecosystem_env.loss_accounting import (
        LOSS_CAUSES, reset_flow_books)
    for _name, attr in LOSS_CAUSES:
        setattr(env, attr, {fid: 0.0 for fid in env.fgs})
    env.gain_exchange = {fid: 0.0 for fid in env.fgs}
    reset_flow_books(env)           # section 370
    env.loss_natural_parts = {}
    env._extinction_events = {fid: 0 for fid in env.fgs}
    env.intake_by_pred_prey = {fid: {} for fid in env.fgs}
    if hasattr(env, "gamete_energy_shed"):
        env.gamete_energy_shed = {}
    if hasattr(env, "intake_juvenile_by_pred_prey"):
        env.intake_juvenile_by_pred_prey = {}


def rebase_calendar(env):
    """Make the env's current tick its tick 0: ``light_start`` moves on by
    the ticks run, ``tick_count`` restarts. Everything on the calendar
    reads ``light_start + tick_count``, so the date is unchanged, and the
    tensor engine (which uploads ``light_start`` and counts its own ticks)
    then reads the same day as the CPU engine. The currents' phase, keyed on
    ``tick_count``, jumps once here."""
    period = getattr(env, "light_period", None)
    if period:
        ran = int(env.tick_count)
        env.light_start = (int(getattr(env, "light_start", 0)) + ran) % int(period)
        # The viewer (month, day-length frame, the plot's date band) reads
        # the calendar from the FGs' ``params['daylight']``: each FG has its
        # own copy, and the env's is another. They move with light_start,
        # or the recorded rollout was labelled the warm-up's length early.
        for cfg_owner in [env] + [fg.params for fg in env.fgs.values()
                                  if isinstance(getattr(fg, "params", None), dict)]:
            cfg = (getattr(cfg_owner, "daylight", None) if cfg_owner is env
                   else cfg_owner.get("daylight"))
            if not isinstance(cfg, dict):
                continue
            moved = dict(cfg)
            moved["start_tick"] = (int(cfg.get("start_tick", 0)) + ran) % int(period)
            if cfg_owner is env:
                env.daylight = moved
            else:
                cfg_owner["daylight"] = moved
    env.tick_count = 0


def settle(env, ticks, seed=None, policies=None, obs=None, engine="cpu", device="auto",
           progress=None, pump=None, live=False):
    """The training warm-up for a probe or inference world (section 274).

    Runs ``ticks`` ticks with ``policies`` (default the env's own) and the
    observation statistics ``obs`` = (mean, var) (default the env's),
    re-anchors the listed groups, makes the settled state the env's tick 0
    and clears the books. The scored start is the start day plus the
    warm-up, as in training. A no-op for ``ticks`` <= 0.

    ``engine="gpu"`` runs the ticks on the tensor engine on ``device``
    (section 277; ``lib.gpu.inference.warm_up``), ~an order of magnitude
    faster at 60 x 60, equal to the CPU warm-up to float32 rounding per
    tick; the re-anchoring and the rest are the same. ``progress(done,
    ticks)`` reports the ticks run.

    ``pump(done, ticks)`` keeps a viewer answering while the warm-up runs
    on the main thread (:func:`viewer_pump`): after every CPU tick, and
    every ~50 ms while the tensor engine computes. An explicit False
    stops the warm-up early (the world is then finished as if the warm-up
    had been that long); the return value is False in that case, True
    otherwise.

    ``live=True`` keeps ``env`` the world reached at every pump, so the pump
    can show it (``viewer_pump(..., env=)``): the CPU warm-up always does;
    the tensor engine then runs one tick per block and copies the world back
    after each. The world reached is the same either way.
    """
    ticks = int(ticks or 0)
    if ticks <= 0:
        return True
    if engine == "gpu":
        from lib.gpu.inference import warm_up
        snapshot = reanchor_snapshot(env)
        mean, var = obs if obs is not None else (getattr(env, "obs_mean", None),
                                                 getattr(env, "obs_var", None))
        completed = warm_up(env, ticks, policies if policies is not None else env.policies,
                            mean, var, device=device, progress=progress, pump=pump,
                            live=live)
        _finish_warmup(env, snapshot)
        rebase_calendar(env)
        _reset_books(env)
        return completed
    saved_policies = saved_obs = None
    if policies is not None:
        saved_policies = env.policies
        env.policies = policies
    if obs is not None:
        saved_obs = (getattr(env, "obs_mean", None), getattr(env, "obs_var", None))
        env.obs_mean, env.obs_var = obs
    if policies is not None and hasattr(env, "rebuild_batched_weights"):
        env.rebuild_batched_weights()
    try:
        completed = run_warmup(env, ticks, seed=seed, progress=progress, pump=pump)
    finally:
        if saved_policies is not None:
            env.policies = saved_policies
            if hasattr(env, "rebuild_batched_weights"):
                env.rebuild_batched_weights()
        if saved_obs is not None:
            env.obs_mean, env.obs_var = saved_obs
    rebase_calendar(env)
    _reset_books(env)
    return completed


def viewer_pump(viz, stop=None, env=None, baseline=None):
    """A ``pump`` for :func:`settle` that keeps a live viewer answering.

    The warm-up runs on the viewer's thread, so without it the window
    stopped answering (the OS marked it "not responding") until the
    warm-up was done. Each call drains the viewer's events
    (``viz.pump_events``, frame-capped repaint) and shows the warm-up's
    progress as the status row's ``warmup`` entry, {"done", "ticks"} (and
    ``baseline`` = (k, n) for inference.py's k-th of n random-baseline
    worlds), changed only when the whole
    percent or the whole day moves so the CPU warm-up pays for at most a
    few hundred repaints. The entry is removed with
    :func:`clear_viewer_pump`.

    ``env`` (inference.py's recorded world, run with ``settle(...,
    live=True)``) also shows the warm-up in the heatmaps: each pump whose
    ``done`` moved pushes the world as a warm-up frame,
    ``viz.update_biomass(env.fgs, tick=done - ticks, warmup=ticks)`` (the
    scored rollout's tick 0 is the warm-up's end, so its ticks count up to
    it), and the frames keep to the viewer's speed slider
    (``viz.pace_rollout``) as the rollout's ticks do. The caller pushes the
    start field itself with ``pump(0, ticks)`` before the warm-up.

    ``stop()`` (optional) is asked after each pump: True stops the
    warm-up early (inference.py: the window was closed or a control that
    restarts the rollout was released, so the warm-up is already stale).
    Without ``stop`` the warm-up always runs to its end (the training
    probes record their result). None for ``viz`` gives None.
    """
    if viz is None:
        return None
    shown = [None]
    shown_tick = [None]
    per_day = ticks_per_day(getattr(viz, "tick_hours", None))

    def pump(done, ticks):
        done, ticks = int(done), int(ticks)
        if env is not None and done != shown_tick[0]:
            shown_tick[0] = done
            update = getattr(viz, "update_biomass", None)
            if update is not None:
                update(env.fgs, tick=done - ticks, warmup=ticks)
            pace = getattr(viz, "pace_rollout", None)
            if pace is not None:
                pace()
        percent = int(100 * done // max(1, ticks))
        day = int(done // per_day)
        if (percent, day) != shown[0]:
            shown[0] = (percent, day)
            update = getattr(viz, "update_status", None)
            if update is not None:
                entry = {"done": done, "ticks": ticks}
                if baseline is not None:
                    entry["baseline"] = tuple(baseline)
                update(warmup=entry)
        viz.pump_events()
        return not (stop is not None and stop())

    return pump


def clear_viewer_pump(viz):
    """Remove the warm-up entry :func:`viewer_pump` put in the status row."""
    update = getattr(viz, "update_status", None)
    if update is not None:
        update(warmup=None)
