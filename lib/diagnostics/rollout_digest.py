"""The rollout digest (section 371): an inference rollout's budget per group
and period, read from the env's cumulative books (loss_accounting's
LOSS_CAUSES, ``gain_exchange`` and FLOW_BOOKS, section 370) and the diet
books, with a deterministic ranking of the flows that carried each group's
change (``drivers``). Accounting only: it says which flow moved a group,
not why the flow changed.

Periods are the rollout's whole years and a final partial period, split
where a live change (an impact or outside density slider with "Restart on
change" unticked, sections 225 and 366) took effect: the books are
cumulative and a live change does not zero them, so a period never mixes
two regimes. The change is found by comparing the env's impact maps and
outside scales with the period's start each tick, so no call site has to
report it.

The ``diets`` and ``year_biomass`` blocks use the long-run probe's format
(training_progress.probe, sections 248-249), so tools/probes/probe_diets.py
can compare them with the booked diets.
"""
import copy
import json
import math
import os

import numpy as np

from lib.environments.ecosystem_env.loss_accounting import FLOW_BOOKS, LOSS_CAUSES

DIGEST_VERSION = 1
BOOK_ATTRS = ([attr for _name, attr in LOSS_CAUSES] + ["gain_exchange"]
              + [attr for _name, attr in FLOW_BOOKS])
ACTION_ATTRS = ("_action_move_frac", "_action_rest_frac", "_action_eat_frac",
                "_action_active_ticks")
# The budget rows, inflows positive and outflows negative in ``drivers``.
INFLOWS = (("growth", "gain_growth"), ("import", "gain_exchange"),
           ("layer_in", "gain_layer"))
OUTFLOWS = tuple((name, attr) for name, attr in LOSS_CAUSES) + (("layer_out", "loss_layer"),)
DRIVER_COUNT = 3
FLOW_FLOOR = 1e-6       # of the mean biomass: smaller flows are float residue


def _book_copy(env):
    return {attr: dict(getattr(env, attr, None) or {}) for attr in BOOK_ATTRS}


def _diet_copy(env, attr):
    return copy.deepcopy(getattr(env, attr, None) or {})


def _actions_copy(env):
    out = {}
    for attr in ACTION_ATTRS:
        value = getattr(env, attr, None)
        if value is not None:
            out[attr] = np.array(value, dtype=np.float64, copy=True)
    return out


def _fingerprint(env, impact_ids):
    """The live-changeable settings: each impact map's mean, the outside
    density scales and the water temperature shift (section 377: a live
    temperature change splits the period too)."""
    impacts = {}
    for iid in impact_ids:
        field = env.grid.get_map(iid)
        if field is not None:
            impacts[iid] = float(np.asarray(field, dtype=np.float64).mean())
    outside = {str(k): float(v) for k, v in (getattr(env, "outside_scale", None) or {}).items()}
    return {"impact_mean": impacts, "outside_scale": outside,
            "temperature_shift": float(getattr(env, "temperature_shift", 0.0) or 0.0)}


class RolloutDigest:
    """Collects one rollout's periods. Call :meth:`add_tick` after every
    tick (``tick`` = the 0-based index of the tick just run) and
    :meth:`finish` at the end."""

    def __init__(self, env, ticks_per_year, run=None, library=None, impact_ids=()):
        self.env = env
        self.ticks_per_year = int(ticks_per_year)
        self.run = dict(run or {})
        self.library = library
        self.groups = list(env.fgs)
        self.dm_ids = [f for f, fg in env.fgs.items() if fg.is_decision_maker]
        self.events = []
        self.periods = []
        self.impact_ids = list(impact_ids)
        self._fp = _fingerprint(env, self.impact_ids)
        self._fp0 = copy.deepcopy(self._fp)
        self._last = self._state()          # the books after the last tick seen
        self._last_tick = 0                 # ticks run at ``_last``
        self._open(self._last, 0)

    # --- collection -------------------------------------------------------
    def _state(self):
        env = self.env
        return {
            "books": _book_copy(env),
            "diet": _diet_copy(env, "intake_by_pred_prey"),
            "diet_j": _diet_copy(env, "intake_juvenile_by_pred_prey"),
            "actions": _actions_copy(env),
            "biomass": {f: float(fg.biomass.astype(np.float64).sum())
                        for f, fg in env.fgs.items()},
        }

    def _open(self, state, tick):
        self._start = state
        self._start_tick = tick
        self._b_sum = {f: 0.0 for f in self.groups}
        self._fill_num = {f: 0.0 for f in self.dm_ids}
        self._fill_den = {f: 0.0 for f in self.dm_ids}
        self._n = 0

    def add_tick(self, tick):
        done = int(tick) + 1
        fp = _fingerprint(self.env, self.impact_ids)
        if fp != self._fp:
            # A live change took effect in this tick: the period before it
            # ends with the books before this tick.
            if self._n > 0:
                self._close(self._last, self._last_tick)
            self.events.append({"tick": self._last_tick, "kind": _event_kind(self._fp, fp),
                                **self._scales(fp)})
            self._open(self._last, self._last_tick)
            self._fp = fp
        env = self.env
        for f, fg in env.fgs.items():
            self._b_sum[f] += float(fg.biomass.astype(np.float64).sum())
        for f in self.dm_ids:
            fg = env.fgs[f]
            if fg.energy_reserve is None:
                continue
            self._fill_num[f] += float(fg.energy_reserve.astype(np.float64).sum())
            self._fill_den[f] += (float(fg.biomass.astype(np.float64).sum())
                                  * float(fg.max_energy_reserve or 0.0))
        self._n += 1
        self._last = self._state()
        self._last_tick = done
        if done % self.ticks_per_year == 0:
            self._close(self._last, done)
            self._open(self._last, done)

    def _scales(self, fp):
        """The impact scales (the run's start scales x the change of each
        map's mean) and the outside density scales after a change."""
        start = self.run.get("impact_scales") or {}
        impact = {}
        for iid, mean in fp["impact_mean"].items():
            m0 = self._fp0["impact_mean"].get(iid, 0.0)
            k0 = float(start.get(iid, 1.0))
            impact[iid] = k0 * mean / m0 if m0 > 0 else None
        return {"impact_scales": impact, "outside_scales": dict(fp["outside_scale"]),
                "temperature_shift": fp.get("temperature_shift", 0.0)}

    def _close(self, state, tick):
        period = self._period(state, tick)
        if period is not None:
            self.periods.append(period)

    def _period(self, state, tick):
        """The running period up to ``state`` (not stored)."""
        n = self._n
        if n <= 0:
            return None
        start = self._start
        years = n / self.ticks_per_year
        mean_b = {f: self._b_sum[f] / n for f in self.groups}
        groups = {}
        for f in self.groups:
            d = {attr: state["books"][attr].get(f, 0.0) - start["books"][attr].get(f, 0.0)
                 for attr in BOOK_ATTRS}
            groups[f] = _group_block(f, d, start["biomass"][f], state["biomass"][f],
                                     mean_b[f], years, state, start)
            if f in self.dm_ids and self._fill_den[f] > 0:
                groups[f]["fill"] = self._fill_num[f] / self._fill_den[f]
        _add_actions(groups, self.dm_ids, start["actions"], state["actions"])
        diets = _diets(start["diet"], state["diet"], start["diet_j"], state["diet_j"],
                       mean_b, years)
        index = len(self.periods)
        return {
            "index": index,
            "start_tick": self._start_tick,
            "end_tick": tick,
            "years": years,
            "whole_year": n == self.ticks_per_year and self._start_tick % self.ticks_per_year == 0,
            "year": self._start_tick // self.ticks_per_year + 1,
            "regime": len(self.events),
            "groups": groups,
            "diets": diets,
        }

    # --- output -----------------------------------------------------------
    def finish(self, tick_done, partial=False, score=None):
        """The digest dict up to now, the running period as its last one.
        The recorder is left as it was: a rollout that goes on after a
        digest was written (the viewer's live continuation) keeps its
        period."""
        periods = list(self.periods)
        running = self._period(self._last, self._last_tick)
        if running is not None:
            periods.append(running)
        whole = [p for p in periods if p["whole_year"]]
        return {
            "version": DIGEST_VERSION,
            "partial": bool(partial),
            "ticks_run": int(tick_done),
            "ticks_per_year": self.ticks_per_year,
            "run": self.run,
            "events": list(self.events),
            "periods": periods,
            # The long-run probe's blocks (sections 248-249), whole years only.
            "diets": [p["diets"] for p in whole],
            "year_biomass": [{f: g["budget"]["b_mean"] for f, g in p["groups"].items()}
                             for p in whole],
            "booked": booked_values(self.library, self.groups) if self.library else {},
            "drivers": drivers(periods),
            "score": list(score or []),
        }


def _event_kind(old, new):
    kinds = []
    if old["impact_mean"] != new["impact_mean"]:
        kinds.append("impact")
    if old["outside_scale"] != new["outside_scale"]:
        kinds.append("outside")
    if old.get("temperature_shift", 0.0) != new.get("temperature_shift", 0.0):
        kinds.append("temperature")
    return "+".join(kinds) or "unknown"


def _group_block(f, d, b_start, b_end, b_mean, years, state, start):
    get = lambda attr: float(d.get(attr, 0.0))
    imported = get("gain_exchange")
    recruit, adult = get("gain_recruit"), get("gain_adult_import")
    juvenile_in = get("gain_juvenile_exchange")      # section 409
    budget = {
        "b_start": b_start, "b_end": b_end, "b_mean": b_mean,
        "growth": get("gain_growth"), "growth_juvenile": get("gain_growth_juvenile"),
        "import": imported, "recruit": recruit, "adult_import": adult,
        "juvenile_import": juvenile_in, "juvenile_export": get("loss_juvenile_exchange"),
        "other_import": imported - recruit - adult - juvenile_in,
        "starvation": get("loss_starvation"), "swept": get("loss_swept"),
        "predation": get("loss_predation"), "impact": get("loss_impact"),
        "natural": get("loss_natural"), "exchange": get("loss_exchange"),
        "emigration": get("loss_emigration"),
        "layer_in": get("gain_layer"), "layer_out": get("loss_layer"),
    }
    inflow = sum(get(attr) for _n, attr in INFLOWS)
    outflow = sum(get(attr) for _n, attr in OUTFLOWS)
    budget["residual"] = (b_end - b_start) - (inflow - outflow)
    per = (lambda t: t / (b_mean * years)) if b_mean > 0 and years > 0 else (lambda t: None)
    rates = {name: per(budget[name]) for name in
             ("growth", "import", "recruit", "predation", "impact", "natural",
              "starvation", "exchange", "emigration")}
    rates["net"] = (math.log(b_end / b_start) / years
                    if b_start > 0 and b_end > 0 and years > 0 else None)
    eaten_by = {}
    for pred, row in state["diet"].items():
        t = float(row.get(f, 0.0)) - float(start["diet"].get(pred, {}).get(f, 0.0))
        if t > 0:
            eaten_by[pred] = t
    return {"budget": budget, "rates": rates, "eaten_by": eaten_by,
            "m2_by_predator": {p: per(t) for p, t in eaten_by.items()}}


def _add_actions(groups, dm_ids, start, end):
    if "_action_active_ticks" not in end:
        return
    # The action books are created at the first tick: before it they are 0.
    start = {attr: start.get(attr, np.zeros_like(value)) for attr, value in end.items()}
    ticks = end["_action_active_ticks"] - start["_action_active_ticks"]
    for i, f in enumerate(dm_ids):
        if i >= len(ticks) or ticks[i] <= 0:
            continue
        groups[f]["actions"] = {
            name: float((end[attr][i] - start[attr][i]) / ticks[i])
            for name, attr in (("move", "_action_move_frac"), ("rest", "_action_rest_frac"),
                               ("eat", "_action_eat_frac"))
            if attr in end and attr in start}


def _diets(start, end, start_j, end_j, mean_b, years):
    """{predator: {"ration": t eaten per t of mean biomass per year,
    "tonnes": {prey: t}, "tonnes_juvenile": {prey: t}}} (the probe's form)."""
    out = {}
    for pred, row in end.items():
        tonnes = {q: float(v) - float(start.get(pred, {}).get(q, 0.0)) for q, v in row.items()}
        tonnes = {q: t for q, t in tonnes.items() if t > 0}
        if not tonnes:
            continue
        b = mean_b.get(pred, 0.0)
        entry = {"ration": (sum(tonnes.values()) / (b * years) if b > 0 and years > 0 else None),
                 "tonnes": tonnes}
        jrow = end_j.get(pred) or {}
        juvenile = {q: float(v) - float((start_j.get(pred) or {}).get(q, 0.0))
                    for q, v in jrow.items()}
        juvenile = {q: t for q, t in juvenile.items() if t > 0}
        if juvenile:
            entry["tonnes_juvenile"] = juvenile
        out[pred] = entry
    return out


def booked_values(library, groups):
    """The library's own numbers next to the realised rates: somatic
    production P (/yr), M1 (/yr at the library's tick; per stage where a
    stage M1 replaces it) and the booked M2 of every checked pair (/yr)."""
    from lib.world.tick_time import LIBRARY_TICK_HOURS, ticks_per_year
    per_year = ticks_per_year(LIBRARY_TICK_HOURS)
    species = library.get("species_definitions") or {}
    pairs = library.get("interaction_definitions") or {}
    out = {}
    for f in groups:
        spec = species.get(f) or {}
        entry = {}
        p = spec.get("somatic_production")
        if p not in (None, ""):
            entry["P"] = float(p)
        m1 = spec.get("natural_mortality")
        if m1 not in (None, ""):
            entry["M1"] = float(m1) * per_year
        stage = spec.get("juvenile_stage") or {}
        if isinstance(stage, dict) and stage.get("natural_mortality"):
            entry["M1_stage"] = [float(v) for v in stage["natural_mortality"]]
        m2 = {}
        for key, pair in pairs.items():
            if not key.endswith(f"_preys_on_{f}") or not (pair or {}).get("preys_on"):
                continue
            pred = key[:-len(f"_preys_on_{f}")]
            value = float((pair or {}).get("predation_mortality", 0.0) or 0.0)
            if pred in groups and value > 0:
                m2[pred] = value
        if m2:
            entry["M2"] = m2
        out[f] = entry
    return out


def _flows(group):
    """[(name, signed tonnes)] of a group's budget, inflows positive; flows
    below FLOW_FLOOR of the mean biomass (float residue) are left out."""
    b = group["budget"]
    floor = FLOW_FLOOR * max(b["b_mean"], 0.0)
    rows = [("growth", b["growth"]), ("recruits", b["recruit"]),
            ("adult import", b["adult_import"]),
            ("juvenile exchange import", b.get("juvenile_import", 0.0)),
            ("exchange import", b["other_import"]),
            ("layer in", b["layer_in"])]
    rows += [(name, -b[key]) for name, key in
             (("predation", "predation"), ("natural", "natural"), ("impact", "impact"),
              ("starvation", "starvation"), ("emigration/export", "exchange"),
              ("layer out", "layer_out"))]
    return [(n, t) for n, t in rows if abs(t) > floor]


def _ranked_changes(now, then, key):
    changed = sorted(((n, now.get(n, 0.0) - then.get(n, 0.0)) for n in set(now) | set(then)),
                     key=lambda kv: -abs(kv[1]))[:DRIVER_COUNT]
    return [{key: n, "rate_change": d} for n, d in changed if abs(d) > 0]


def drivers(periods):
    """Per period and group: the largest flows (relative to the mean
    biomass) and, for a whole year after a whole year, the rates (/yr on
    the group's mean biomass) that changed most among its flows and its M2
    per predator ("eaten by") in ``changed``, and for a predator its ration
    per prey (t/t/yr) in ``changed_ration``. A partial
    period (the rollout's last weeks, or one cut by a live change) is not
    compared: its rates carry its season (the recruits arrive in some
    months only), not a change."""
    out = []
    prev = None
    for p in periods:
        for f, g in p["groups"].items():
            b, years = g["budget"]["b_mean"], p["years"]
            if b <= 0 or years <= 0:
                continue
            flows = sorted(_flows(g), key=lambda kv: -abs(kv[1]))[:DRIVER_COUNT]
            entry = {"period": p["index"], "group": f,
                     "net_rate": g["rates"]["net"],
                     "largest": [{"flow": n, "tonnes": t, "rate": t / (b * years)}
                                 for n, t in flows]}
            if (prev is not None and f in prev["groups"] and p["whole_year"]
                    and prev["whole_year"]):
                old = prev["groups"][f]
                ob, oy = old["budget"]["b_mean"], prev["years"]
                if ob > 0 and oy > 0:
                    now = {n: t / (b * years) for n, t in _flows(g)}
                    then = {n: t / (ob * oy) for n, t in _flows(old)}
                    for pred, t in g["eaten_by"].items():
                        now[f"eaten by {pred}"] = -t / (b * years)
                    for pred, t in old["eaten_by"].items():
                        then[f"eaten by {pred}"] = -t / (ob * oy)
                    entry["changed"] = _ranked_changes(now, then, "flow")
                    # The predator side: its ration per prey (t eaten per t
                    # of its own mean biomass per year), ranked apart - a
                    # ration is not a flow of the group's own budget.
                    now_r = {q: t / (b * years) for q, t in
                             ((p["diets"].get(f) or {}).get("tonnes") or {}).items()}
                    then_r = {q: t / (ob * oy) for q, t in
                              ((prev["diets"].get(f) or {}).get("tonnes") or {}).items()}
                    if now_r or then_r:
                        entry["changed_ration"] = _ranked_changes(now_r, then_r, "prey")
            out.append(entry)
        prev = p
    return out


def write(path, digest):
    """Write the digest as JSON (the directory is created)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(digest, fh, indent=1, default=_json_default)
    return path


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")
