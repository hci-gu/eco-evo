#!/usr/bin/env python3
"""Generate a standalone interactive HTML page from a run's biomass.jsonl.

Usage
-----
    uv run tools/biomass_html.py <run_dir> [-o <out.html>]

``<run_dir>`` is a directory inside ``results/`` (or anywhere) that
contains a ``biomass.jsonl`` produced by ``train.py``'s probe. The
output HTML uses Plotly via CDN, so it works offline only after the
first load (Plotly's JS is fetched once). It mirrors the live pygame
plot panel:

  * Tabs (sub-plots) for the metrics actually present in the file,
    matching the live pygame visualiser's tab strip exactly (train
    mode): ``reward`` (= log10_ratio), ``biomass`` (= ratio %),
    ``fill`` (reserve fill 0..1, section 379), ``move``, ``rest``, ``eat``, ``predation``,
    ``starvation``. The loss tabs read the nested
    ``loss_breakdown[fid][<cause>]`` field and plot it as a percentage
    of total biomass loss per FG.
  * One trace per functional group (FG); legend entries are
    click-toggleable (same UX as the live plot's per-FG checkboxes).
  * X-axis = sample index across the file (each JSONL line is one
    probe rollout, so this corresponds 1:1 to live ``iter``).
  * A ``viability`` tab (section 223.20) when ``<run_dir>/progress/
    probe.jsonl`` holds scored probes: each group's viability margin per
    probe (0 = the bound, 1 = the year-1 level / no drift; section 382),
    V (the worst group)
    as a thick line and extinct groups as crosses, x = training update -
    the live viewer's viability tab.

The script has no third-party Python deps — Plotly is loaded purely
client-side, so this runs on the same vanilla Python the project
already uses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

# Repository root, for lib/diagnostics/probe_score.py (pure Python, no deps).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.diagnostics.probe_score import rescore  # noqa: E402


# Metrics we know how to plot, in the order they should appear as tabs.
# Order mirrors the live pygame visualiser's tab strip (train mode) 1:1:
#   reward (= log10_ratio), biomass (= ratio %), fill, move, rest,
#   eat, predation, starvation.
# The fourth tuple element points at the matching random-action
# baseline series inside the optional ``rnd`` sub-dict of each JSONL
# record (empty string if no baseline is available for that metric).
_METRICS: Tuple[Tuple[str, str, str, str], ...] = (
    # (tab key, top-level JSONL field, plot title,        rnd sub-field)
    # Mirrors the live visualizer tab order in train mode: reward,
    # biomass, fill, move, rest, eat, predation, starvation. ``bh``/``b0``
    # are omitted because they are not live-viz tabs. Loss tabs read nested
    # ``loss_breakdown[fid][<cause>]`` fractions and scale them to percent.
    # OBS: titlarna nedan är TRAIN-lägets titlar (probe-medelvärden per
    # ARS-step). I inference-läget överlagras de av ``_INFER_TITLES``
    # nedan (per-tick ögonblicksvärden). ``_build_html(..., mode=...)``
    # väljer set.
    # ``reward``-fliken: pekar nu på ``record["reward"]`` (den faktiska
    # ARS-rewarden per-FG som skrivs av ``_probe_biomass``). Fallback:
    # om ``reward`` saknas i alla records används ``log10_ratio`` som
    # bakåtkompatibilitet för gamla jsonl-filer. Titeln är generisk här
    # och byts dynamiskt i ``_build_html`` baserat på ``__meta__``-
    # headern (reward-formel) om den finns.
    ("reward",     "reward",                 "ARS reward per FG",                  ""),
    ("biomass",    "ratio",                  "bh / b0 per FG — biomass tab",       "ratio"),
    ("fill",       "fill",                   "mean reserve fill over the probe (reserve / maximum reserve) per DM",  "fill"),
    ("move",       "move_frac",              "mean move-action % per DM",          "move_frac"),
    ("rest",       "rest_frac",              "mean rest-action % per DM",          "rest_frac"),
    ("eat",        "eat_frac",               "mean eat-action % per DM",           "eat_frac"),
    ("predation",  "loss_breakdown.predation",  "predation share of total loss (%) per FG",  "loss_breakdown.predation"),
    ("starvation", "loss_breakdown.starvation", "starvation share of total loss (%) per FG", "loss_breakdown.starvation"),
    ("natural",    "loss_breakdown.natural",    "natural mortality (M1) share of total loss (%) per FG", "loss_breakdown.natural"),
)


# Inference-lägets plot-titlar. Speglar ``_tab_labels`` i
# ``lib/viz/pygame_viz.py`` när ``mode="inference"``: värdena är per-tick
# ögonblick, inte medelvärden/kumulativa andelar. reward-fliken finns
# inte i inference (ingen reward-signal) men lämnas kvar för robusthet
# ifall någon record ändå har ``log10_ratio``.
_INFER_TITLES: Dict[str, str] = {
    "reward":     "log10(bh / b0) per FG — reward tab",
    "biomass":    "bh / b0 per FG — biomass tab (per-tick)",
    "fill":       "reserve fill (reserve / maximum reserve) per DM (per-tick)",
    "move":       "move-action % per DM (per-tick)",
    "rest":       "rest-action % per DM (per-tick)",
    "eat":        "eat-action % per DM (per-tick)",
    "predation":  "predation share of tick loss (%) per FG",
    "starvation": "starvation share of tick loss (%) per FG",
    "natural":    "natural mortality (M1) share of tick loss (%) per FG",
}


def _extract_field(record: dict, field: str, rnd: bool = False) -> dict:
    """Hämtar ett ``{fid: value}``-dict från en JSONL-record.

    Stöder två sorters fält:
      * Platt fält, t.ex. ``"ratio"`` → ``record["ratio"]`` (eller
        ``record["rnd"]["ratio"]`` om ``rnd=True``).
      * Nested loss-breakdown, t.ex. ``"loss_breakdown.predation"`` →
        bygger ``{fid: record["loss_breakdown"][fid]["predation"] * 100}``.
        Värdena skalas till procent (0..100) här, så att y-axeln matchar
        live visualizer plot tabs ``predation``/``starvation``.
    """
    root = (record.get("rnd") or {}) if rnd else record
    if "." not in field:
        d = root.get(field) or {}
        return d if isinstance(d, dict) else {}
    parent, child = field.split(".", 1)
    pd = root.get(parent) or {}
    if not isinstance(pd, dict):
        return {}
    out: Dict[str, float] = {}
    for fid, sub in pd.items():
        if isinstance(sub, dict) and isinstance(sub.get(child), (int, float)):
            out[fid] = float(sub[child]) * 100.0
    return out


def _load_jsonl(path: str) -> List[dict]:
    """Läs biomass.jsonl. ``__meta__``-rader (fresh-start-header med
    reward-formel-flaggor) filtreras bort ur den returnerade listan;
    använd ``_load_jsonl_with_meta`` om du behöver meta-headern."""
    records, _meta = _load_jsonl_with_meta(path)
    return records


def _load_jsonl_with_meta(path: str) -> Tuple[List[dict], dict]:
    """Läs biomass.jsonl och returnera ``(records, meta)``.

    ``meta`` är det senaste ``__meta__``-objektet som setts i filen
    (typiskt skrivet som första rad av ``train.py`` vid fresh start med
    reward-formel-flaggor: ``legacy_reward``, ``integral_reward``,
    ``alpha``/``beta``/``cappa``/``survival_bonus``). Saknas ``__meta__``
    (gamla jsonl-filer) returneras ``{}``.
    """
    records: List[dict] = []
    meta: dict = {}
    with open(path, "r") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"WARN: skipping malformed line {ln}: {e}",
                      file=sys.stderr)
                continue
            if isinstance(obj, dict) and "__meta__" in obj:
                m = obj.get("__meta__")
                if isinstance(m, dict):
                    meta = m
                continue
            records.append(obj)
    return records, meta


def _collect_keys(records: List[dict], field: str,
                  rnd_field: str = "") -> List[str]:
    """Stable ordering: insertion order across the whole file.

    Pulls keys from the top-level ``field`` dict on each record; if
    ``rnd_field`` is set, also unions in keys from each record's
    ``rnd.<rnd_field>`` sub-dict so the random-action baseline FGs are
    represented even on records where the main field is empty.
    """
    seen: Dict[str, None] = {}
    for r in records:
        d = _extract_field(r, field, rnd=False)
        for k in d.keys():
            if k not in seen:
                seen[k] = None
        if rnd_field:
            rd = _extract_field(r, rnd_field, rnd=True)
            for k in rd.keys():
                if k not in seen:
                    seen[k] = None
    return list(seen.keys())


def _fg_colour_rgb(idx: int) -> Tuple[int, int, int]:
    """Replicates ``lib/viz/pygame_viz.py::_fg_colour_for`` exactly:
    golden-ratio hue spacing, HSV(hue, 0.65, 0.95) → (R, G, B) ints in
    0..255. The live viz uses the same formula keyed off the FG's
    position in ``env.fg_ids``.
    """
    import colorsys
    hue = (idx * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def _fg_colour_for(idx: int) -> str:
    """Plotly-compatible ``"rgb(r,g,b)"`` string for FG index ``idx``."""
    r, g, b = _fg_colour_rgb(idx)
    return f"rgb({r},{g},{b})"


def _fg_rnd_colour_for(idx: int) -> str:
    """Dimmed colour for the ``_rnd`` random-action baseline trace —
    matches live viz's per-channel ``max(0, c - 90)`` darkening of the
    base FG colour (see ``pygame_viz.py`` ~line 220).
    """
    r, g, b = _fg_colour_rgb(idx)
    return f"rgb({max(0, r - 90)},{max(0, g - 90)},{max(0, b - 90)})"


def _build_traces(records: List[dict], field: str, fg_ids: List[str],
                  rnd_field: str = "",
                  colour_index: Dict[str, int] | None = None) -> List[dict]:
    """One trace per FG, plus optionally one ``<fid>_rnd`` dashed trace
    per FG when the random-action baseline is present in the records.

    X = sample index (1..N), Y = metric value. Missing values become
    ``None`` so Plotly draws a gap rather than a wrong point.

    ``colour_index`` maps each FG-id to a stable global index used to
    pick the same per-FG colour as the live pygame visualiser. If not
    provided, falls back to this metric's local order.
    """
    n = len(records)
    xs = list(range(1, n + 1))
    traces: List[dict] = []
    if colour_index is None:
        colour_index = {fid: i for i, fid in enumerate(fg_ids)}

    # Main policy traces.
    for fid in fg_ids:
        col = _fg_colour_for(colour_index.get(fid, 0))
        ys: List[object] = []
        for r in records:
            d = _extract_field(r, field, rnd=False)
            v = d.get(fid, None)
            ys.append(v if isinstance(v, (int, float)) else None)
        traces.append({
            "x": xs, "y": ys, "name": fid,
            "type": "scatter", "mode": "lines",
            "showlegend": True,
            "legendgroup": fid,
            "line": {"width": 1.6, "color": col},
            "hovertemplate": (
                f"<b>{fid}</b><br>iter=%{{x}}<br>"
                f"{field}=%{{y}}<extra></extra>"),
        })

    # Random-action baseline traces (dashed) — only if any record
    # actually has values for this rnd sub-field, otherwise we skip the
    # whole block to keep the legend clean.
    if rnd_field:
        any_rnd = False
        for r in records:
            rd = _extract_field(r, rnd_field, rnd=True)
            if any(isinstance(v, (int, float)) for v in rd.values()):
                any_rnd = True
                break
        if any_rnd:
            for fid in fg_ids:
                col = _fg_rnd_colour_for(colour_index.get(fid, 0))
                ys = []
                for r in records:
                    rd = _extract_field(r, rnd_field, rnd=True)
                    v = rd.get(fid, None)
                    ys.append(v if isinstance(v, (int, float)) else None)
                traces.append({
                    "x": xs, "y": ys, "name": fid + "_rnd",
                    "type": "scatter", "mode": "lines",
                    "showlegend": True,
                    "legendgroup": fid + "_rnd",
                    "line": {"width": 1.2, "dash": "dash", "color": col},
                    "visible": "legendonly",
                    "hovertemplate": (
                        f"<b>{fid}_rnd</b><br>iter=%{{x}}<br>"
                        f"{field}=%{{y}}<extra></extra>"),
                })
    return traces


def _reward_title_from_meta(meta: dict) -> str:
    """Bygg en reward-flik-titel som beskriver den aktiva rewardformeln.

    ``meta`` kommer från ``__meta__``-headern i biomass.jsonl (skriven
    av ``train.py`` vid fresh start). Om headern saknas eller är tom
    faller vi tillbaka till en generisk titel.
    """
    if not isinstance(meta, dict) or not meta:
        return "ARS reward per FG"
    if meta.get("population_stability"):
        return "ARS reward per FG — population stability (clipped energy, warning and failure penalties)"
    local = meta.get("local_reward")
    if local:
        # Per-cell källspårad reward (``--local_reward``).
        if not isinstance(local, dict):
            local = {}
        metric = local.get("metric", "log")
        norm = local.get("norm", "mean")
        theta = local.get("theta", 0.0)
        expr = "log(B/A)" if metric == "log" else "B/A"
        return (f"ARS reward per FG — local per-cell {expr} "
                f"({norm} over cells, θ={theta})")
    legacy = bool(meta.get("legacy_reward", False))
    integral = bool(meta.get("integral_reward", True))
    if legacy:
        # Legacy linjärkombination: α·Δlog b + β·survival − γ·loss.
        alpha = meta.get("alpha")
        beta = meta.get("beta")
        cappa = meta.get("cappa")
        parts = []
        if alpha is not None:
            parts.append(f"α={alpha}")
        if beta is not None:
            parts.append(f"β={beta}")
        if cappa is not None:
            parts.append(f"γ={cappa}")
        pstr = f" ({', '.join(parts)})" if parts else ""
        return ("ARS reward per FG — legacy "
                "(α·Δlog b + β·survival − γ·loss)" + pstr)
    # Ny total-energi-reward.
    kind = "integral" if integral else "final-value"
    return f"ARS reward per FG — total-energy ({kind})"


# The viability tab's fixed axis (lib/viz/pygame_viz.py _VIABILITY_AXIS):
# margins are <= 1; anything lower, and an extinct group, sits at -1.
_VIABILITY_AXIS = (-1.0, 1.0)


def _load_probe_viability(path: str) -> List[dict]:
    """Probe records with a viability block (section 223.18), by step."""
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record.get("viability"), dict):
                # Section 382: a block from before the year-1 reference is
                # re-scored from its own annual means, so the history is one scale.
                record["viability"] = rescore(record["viability"])
                if record["viability"]:
                    out.append(record)
    return sorted(out, key=lambda r: r.get("step", 0))


def _viability_metric(probes: List[dict],
                      colour_index: Dict[str, int]) -> dict | None:
    """The viability tab (section 223.20) from scored probe records."""
    if not probes:
        return None
    lo, hi = _VIABILITY_AXIS

    def clip(value):
        return None if value is None else min(hi, max(lo, float(value)))

    steps = [int(r.get("step", 0)) for r in probes]
    fg_ids: List[str] = []
    for r in probes:
        for fid in r["viability"].get("groups", {}):
            if fid not in fg_ids:
                fg_ids.append(fid)
    for fid in fg_ids:
        if fid not in colour_index:
            colour_index[fid] = len(colour_index)
    traces: List[dict] = []
    for fid in fg_ids:
        ys, info = [], []
        for r in probes:
            g = r["viability"].get("groups", {}).get(fid)
            margin = None if g is None else g.get("margin")
            ys.append(clip(margin))
            if g is None:
                info.append(["-", "-", "-"])
            else:
                means = g.get("annual_mean") or [None]
                eq = means[-1]
                info.append(["extinct" if margin is None else f"{margin:+.2f}",
                             g.get("binding") or "-",
                             "-" if eq is None else f"{eq:.3g}"])
        traces.append({
            "x": steps, "y": ys, "customdata": info, "name": fid,
            "type": "scatter", "mode": "lines+markers",
            "legendgroup": fid,
            "line": {"width": 1.6, "color": _fg_colour_for(colour_index[fid])},
            "marker": {"size": 4},
            "hovertemplate": (f"<b>{fid}</b><br>update=%{{x}}<br>"
                              "margin=%{customdata[0]} (to %{customdata[1]})<br>"
                              "eq/year 1=%{customdata[2]}<extra></extra>"),
        })
    worst = [r["viability"].get("worst") or "-" for r in probes]
    scores = [r["viability"].get("score") for r in probes]
    passed = [f"{r['viability'].get('viable')}/{r['viability'].get('present')}"
              for r in probes]
    # Drawn first so the worst group's own line stays visible on it.
    traces.insert(0, {
        "x": steps, "y": [lo if v is None else clip(v) for v in scores],
        "customdata": [["extinct" if v is None else f"{v:+.2f}", w, p]
                       for v, w, p in zip(scores, worst, passed)],
        "name": "V (worst group)", "type": "scatter", "mode": "lines+markers",
        "line": {"width": 5, "color": "rgba(215,215,225,0.85)"},
        "marker": {"size": 7},
        "hovertemplate": ("<b>V</b> %{customdata[0]}<br>update=%{x}<br>"
                          "worst: %{customdata[1]}<br>viable %{customdata[2]}"
                          "<extra></extra>"),
    })
    xs, cols, names = [], [], []
    for r in probes:
        for fid, g in r["viability"].get("groups", {}).items():
            if g.get("margin") is None:
                xs.append(int(r.get("step", 0)))
                cols.append(_fg_colour_for(colour_index[fid]))
                names.append(fid)
    if xs:
        traces.append({
            "x": xs, "y": [lo] * len(xs), "text": names, "name": "extinct",
            "type": "scatter", "mode": "markers",
            "marker": {"symbol": "x", "size": 10, "color": cols},
            "hovertemplate": "<b>%{text}</b> extinct<br>update=%{x}<extra></extra>",
        })
    last = probes[-1]["viability"]
    label = ("Viability margin per probe (0 = bound, 1 = year-1 level / no drift); "
             f"latest: {last.get('viable')}/{last.get('present')} viable, worst "
             f"{last.get('worst')}")
    return {
        "key": "viability", "label": label, "fg_ids": fg_ids, "traces": traces,
        "xaxis_title": "training update",
        "yaxis_title": "margin",
        "yaxis_range": [lo - 0.05, hi + 0.05],
        "shapes": [{"type": "line", "xref": "paper", "x0": 0, "x1": 1,
                    "y0": 0, "y1": 0,
                    "line": {"color": "#9696aa", "width": 1, "dash": "dot"}}],
    }


# Inference tabs with the lin/log y switch (section 365; the live
# inference viewer's ``_INFER_LOG_TABS``). Their values are ratios to the
# start. The log axis is the viewer's static one (section 368): labelled
# as multiples of the start, x0.01 .. x10 (section 378), floor 1 % with a "0" row half a decade under it, top the
# whole decade at or above the tab's largest value, at least 1000 %.
_INFER_LOG_TABS = ("biomass",)
_LOG_FLOOR_RATIO = 0.01
_LOG_MIN_TOP_RATIO = 10.0
_LOG_ZERO_DECADES = 0.5

# Page fragments of the inference lin/log switch. Train mode gets none of
# them, so plots.html stays as it was.
_LOG_CSS = """
  #ylog {
    margin-left: auto;
    align-self: center;
    padding: 3px 10px;
    background: #37373f;
    color: #d2dce6;
    border: 1px solid #788291;
    border-radius: 3px;
    cursor: pointer;
    font-size: 12px;
    user-select: none;
  }
  #ylog.on { background: #375a3c; color: #dcf0dc; border-color: #6eb482; }"""

_LOG_JS = """
// Lin/log y switch of the ratio tabs (section 365). On a log axis every
// value below the floor (zero, extinct) is drawn at the floor, as in the
// live viewer; the hover reads the raw value.
let logOn = !!DATA.y_log;
const logBtn = document.createElement("div");
logBtn.id = "ylog";
logBtn.addEventListener("click", () => { logOn = !logOn; render(activeIdx); });
tabsEl.appendChild(logBtn);

// The static axis (section 368): every trace of the tab counts, shown or
// hidden, so the labels stay put; the top steps a decade only when a group
// first passes one.
function logAxis(traces) {
  let high = 0;
  traces.forEach(t => t.y.forEach(v => {
    if (v !== null && isFinite(v) && v > high) high = v;
  }));
  const top = Math.pow(10, Math.ceil(Math.log10(Math.max(high, MIN_TOP)) - 1e-9));
  const zero = FLOOR / Math.pow(10, ZERO_DECADES);
  const vals = [zero], text = ["x0"];
  for (let v = FLOOR; v <= top * (1 + 1e-9); v *= 10) {
    vals.push(v);
    text.push("x" + String(Math.round(v * 1e8) / 1e8));
  }
  return { top, zero, vals, text };
}

function logTraces(metric) {
  const useLog = logOn && !!metric.log_capable;
  logBtn.style.display = metric.log_capable ? "" : "none";
  logBtn.textContent = logOn ? "y: log" : "y: lin";
  logBtn.classList.toggle("on", logOn);
  if (!useLog) return [metric.traces, null];
  const ax = logAxis(metric.traces);
  // Zero (extinct) on the 0 row, under the floor on the floor; the hover
  // reads the raw value as a multiple of the start (section 378).
  return [metric.traces.map(t => Object.assign({}, t, {
    y: t.y.map(v => (v === null ? null : v <= 0 ? ax.zero : Math.max(v, FLOOR))),
    customdata: t.y.map(v => (v === null ? null : v)),
    hovertemplate: t.hovertemplate.replace("%{y}", "x%{customdata:.3~g}"),
  })), ax];
}

// The log axis plots copies of the traces: a legend click hides the copy,
// so carry its visibility back to the tab's own traces (kept across a
// switch or a tab change, as on the linear axis).
function syncVisible() {
  const metric = DATA.metrics[activeIdx];
  (plotEl.data || []).forEach((t, i) => {
    if (metric.traces[i]) metric.traces[i].visible = t.visible;
  });
}

"""

# The ecosystem score under the inference plot (section 369): the viewer's
# yearly points (lib.diagnostics.ecosystem_score.YearlyScore.points()),
# drawn as in its panel - one step per year, a running year dashed, over
# the EQR status-class bands, y from 0 to 1 (raised in 0.25 steps only
# past an LPI of 1.02). x is the main plot's (record index = step + 1),
# zoomed together with it.
_SCORE_LINES = (("lpi", "LPI", "#ebaf50", 1.5),
                ("msa", "MSA", "#6ec8ff", 1.5),
                ("eqr", "EQR (worst group)", "#f5f5f5", 3.0))
_SCORE_BANDS = (("bad", 0.0, 0.2, "#3e1c1c"), ("poor", 0.2, 0.4, "#3c2a1a"),
                ("moderate", 0.4, 0.6, "#36341a"), ("good", 0.6, 0.8, "#1c3422"),
                ("high", 0.8, 1.0, "#1c2842"))
_SCORE_TOP_STEP = 0.25
_SCORE_TOP_SLACK = 0.02


def _score_text(p: dict) -> str:
    sc = p["score"]
    if p["year"] == 1:
        head = f"Year {p['year']} (reference)"
    elif p["complete"]:
        head = f"Year {p['year']}"
    else:
        head = f"Year {p['year']}, {p['ticks']} ticks so far (vs the same ticks of year 1)"
    low = sorted(p.get("ratios", {}).items(), key=lambda kv: kv[1])[:3]
    lines = [f"<b>{head}</b>", f"MSA {sc['msa']:.3f}", f"LPI {sc['lpi']:.3f}",
             f"EQR {sc['eqr']:.3f} ({sc['eqr_class']}), worst: {sc['worst']}"]
    if low:
        lines.append("lowest: " + ", ".join(f"{f} {r:.2f}" for f, r in low))
    return "<br>".join(lines)


def _score_figure(points) -> dict | None:
    """Plotly traces, bands and y top of the score panel; None without a
    scored year."""
    pts = [p for p in (points or ()) if p.get("score")]
    if not pts:
        return None
    top = 1.0
    for p in pts:
        lpi = float(p["score"]["lpi"])
        if lpi > top + _SCORE_TOP_SLACK:
            top = math.ceil(lpi / _SCORE_TOP_STEP) * _SCORE_TOP_STEP
    texts = [_score_text(p) for p in pts]
    traces = []
    for key, name, colour, width in _SCORE_LINES:
        done = [(p, t) for p, t in zip(pts, texts) if p["complete"]]
        xs, ys, tx = [], [], []
        for p, t in done:
            xs += [p["first_step"] + 1, p["last_step"] + 2]
            ys += [p["score"][key]] * 2
            tx += [t, t]
        traces.append({"x": xs, "y": ys, "text": tx, "name": name,
                       "legendgroup": key, "type": "scatter", "mode": "lines",
                       "line": {"color": colour, "width": width},
                       "hovertemplate": "%{text}<extra></extra>"})
        run = [(p, t) for p, t in zip(pts, texts) if not p["complete"]]
        if run:
            p, t = run[-1]
            prev = done[-1][0]["score"][key] if done else p["score"][key]
            traces.append({
                "x": [p["first_step"] + 1, p["first_step"] + 1, p["last_step"] + 1],
                "y": [prev, p["score"][key], p["score"][key]], "text": [t, t, t],
                "name": name + " (running year)", "legendgroup": key,
                "showlegend": False, "type": "scatter", "mode": "lines",
                "line": {"color": colour, "width": width, "dash": "dash"},
                "hovertemplate": "%{text}<extra></extra>"})
    shapes = [{"type": "rect", "xref": "paper", "x0": 0, "x1": 1, "y0": lo, "y1": hi,
               "fillcolor": col, "line": {"width": 0}, "layer": "below"}
              for _c, lo, hi, col in _SCORE_BANDS]
    shapes.append({"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": 1, "y1": 1,
                   "line": {"color": "#6e6e82", "width": 1}})
    step = 0.2 if top <= 1.0 + 1e-9 else 0.25
    ticks = [round(i * step, 6) for i in range(int(math.floor(top / step + 1e-9)) + 1)]
    return {"traces": traces, "shapes": shapes, "top": top, "ticks": ticks}


_SCORE_CSS = """
  #plot { height: calc(70vh - 80px); }
  #score { width: 100%; height: 30vh; }"""

_SCORE_JS = """
// The ecosystem score under the plot (section 369): its x follows the
// main plot's zoom and the other way round.
const scoreEl = document.getElementById("score");
let syncing = false;
function renderScore() {
  const sc = DATA.score;
  Plotly.react(scoreEl, sc.traces, {
    paper_bgcolor: "#1a1a22", plot_bgcolor: "#24242e",
    font: { color: "#e6e6ef" },
    margin: { l: 60, r: 20, t: 30, b: 40 },
    title: { text: "Ecosystem score vs year 1 (year mean / year-1 mean; EQR classes: generic equidistant)",
             font: { size: 13 } },
    xaxis: { title: "tick", gridcolor: "#3a3a48",
             range: (plotEl.layout && plotEl.layout.xaxis) ? plotEl.layout.xaxis.range : undefined },
    yaxis: { range: [0, sc.top], tickvals: sc.ticks, gridcolor: "#3a3a48",
             fixedrange: true, zeroline: false },
    shapes: sc.shapes, showlegend: true,
    legend: { bgcolor: "rgba(0,0,0,0)" }, hovermode: "closest",
  }, { responsive: true, displaylogo: false });
}
function follow(src, dst) {
  src.on("plotly_relayout", ev => {
    if (syncing) return;
    let upd;
    if (ev["xaxis.range[0]"] !== undefined) {
      upd = { "xaxis.range": [ev["xaxis.range[0]"], ev["xaxis.range[1]"]] };
    } else if (ev["xaxis.range"]) {
      upd = { "xaxis.range": ev["xaxis.range"] };
    } else if (ev["xaxis.autorange"]) {
      // A double-click resets both to the main plot's full range.
      upd = src === plotEl ? { "xaxis.range": plotEl.layout.xaxis.range.slice() }
                           : { "xaxis.autorange": true };
    } else return;
    syncing = true;
    Promise.resolve(Plotly.relayout(dst, upd)).then(() => {
      if (dst === plotEl && upd["xaxis.autorange"]) {
        return Plotly.relayout(scoreEl, { "xaxis.range": plotEl.layout.xaxis.range.slice() });
      }
    }).then(() => { syncing = false; });
  });
}
function syncScore() {
  if (!DATA.score) return;
  renderScore();
  if (!scoreEl.followHooked) {
    follow(plotEl, scoreEl);
    follow(scoreEl, plotEl);
    scoreEl.followHooked = true;
  }
}
"""

_TRAIN_REACT = """  Plotly.react(plotEl, metric.traces, layoutFor(metric),
               { responsive: true, displaylogo: false });"""

_INFER_REACT = """  const [traces, ax] = logTraces(metric);
  const layout = layoutFor(metric);
  if (ax) {
    Object.assign(layout.yaxis, {
      type: "log", title: "multiple of start",
      range: [Math.log10(ax.zero) - 0.08, Math.log10(ax.top) + 0.02],
      tickvals: ax.vals, ticktext: ax.text,
    });
    // The 0 row and the start level, drawn like zero lines.
    layout.shapes = (layout.shapes || []).concat([ax.zero, 1].map(y => ({
      type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y,
      line: { color: "#5a5a6e", width: 1 },
    })));
  }
  Plotly.react(plotEl, traces, layout,
               { responsive: true, displaylogo: false });
  if (!plotEl.logHooked) {
    plotEl.on("plotly_restyle", syncVisible);
    plotEl.logHooked = true;
  }
  if (typeof syncScore === "function") syncScore();"""


def _build_html(run_dir: str, records: List[dict],
                mode: str = "train",
                meta: dict | None = None,
                y_log: bool = False,
                score_points=None) -> str:
    """Bygg standalone HTML-plot.

    ``mode`` styr flik-titlar, sidhuvud och x-axel-etikett:
      * ``"train"`` (default): probe-medelvärden per ARS-step, en
        record per rollout — samma semantik som ``biomass.jsonl`` från
        ``train.py``. Titlar från ``_METRICS`` (t.ex. "mean move-action
        % per DM", "predation share of total loss (%)"). X-axel =
        "sample index (one per probe rollout)".
      * ``"inference"``: per-tick ögonblick, en record per tick — samma
        semantik som live-vizen i inference-läget. Titlar från
        ``_INFER_TITLES`` (t.ex. "move-action % per DM (per-tick)",
        "predation share of tick loss (%)"). X-axel = "tick".

    ``y_log`` (inference only, section 365): the biomass tab
    gets a lin/log y switch, starting in log when True. Train mode ignores
    it and its page is unchanged.

    ``score_points`` (inference only, section 369): the viewer's yearly
    ecosystem score points; with a scored year the page gets the score
    panel under the plot.
    """
    is_infer = str(mode).lower().startswith("infer")
    # Build a stable global FG-id -> colour index, shared across all
    # tabs so the same FG keeps the same colour everywhere AND matches
    # the live pygame visualiser (which keys colours off the position
    # of each FG in ``env.fg_ids``).
    #
    # ``env.fg_ids`` insertion order is faithfully preserved in the
    # ``b0`` field of every record (``_probe_biomass`` iterates
    # ``env.fgs`` to build it), so we use ``b0`` as the canonical
    # order. We fall back to ``bh`` then ``ratio`` for safety, and
    # finally union in any extras from other metrics / rnd baselines
    # so unknown FGs still get a stable colour.
    global_order: Dict[str, None] = {}
    for canonical in ("b0", "bh", "ratio"):
        for r in records:
            d = r.get(canonical) or {}
            for k in d.keys():
                if k not in global_order:
                    global_order[k] = None
        if global_order:
            break
    # Union in any stragglers (extras, rnd-only ids, etc.) so they
    # still get a deterministic colour slot.
    for _tab_key, _field, _label, _rnd in _METRICS:
        for fid in _collect_keys(records, _field, rnd_field=_rnd):
            if fid not in global_order:
                global_order[fid] = None
    colour_index: Dict[str, int] = {fid: i for i, fid in enumerate(global_order)}

    # Which metrics actually exist in this file? Skip empty ones.
    metric_blocks: List[Tuple[str, str, List[str], List[dict]]] = []
    for tab_key, field, label, rnd_field in _METRICS:
        eff_field = field
        # ``reward``-fliken: primärt fält ``reward`` (den faktiska ARS-
        # rewarden som skrivs av ``_probe_biomass`` i nya train.py).
        # Om ingen record har det (gamla jsonl-filer) faller vi
        # tillbaka till ``log10_ratio`` så gamla filer fortsätter
        # plotta något meningsfullt under reward-fliken.
        if tab_key == "reward":
            has_reward = any(
                isinstance(r.get("reward"), dict) and r.get("reward")
                for r in records
            )
            if not has_reward:
                eff_field = "log10_ratio"
        fg_ids = _collect_keys(records, eff_field, rnd_field=rnd_field)
        # ``fill``-fliken (section 379; was ``energy``) ska bara visa DMs — NDMs (t.ex. phytoplankton)
        # har ett ``energy_reserve`` som sätts vid init men aldrig
        # uppdateras i tick-loopen (ingen policy, inga action-kostnader,
        # ingen predator-intag-bokföring), så deras ``eh/e0``-linje är i
        # praktiken en konstant artefakt av initialtillståndet. Live-vizen
        # filtrerar redan bort dem via ``_active_plot_ids`` i
        # ``lib/viz/pygame_viz.py`` — samma regel appliceras här på
        # offline-plotten för att hålla de två synkroniserade. NDM-listan
        # läses från ``__meta__``-headern (skriven av train.py vid fresh
        # start); saknas den (gamla jsonl-filer utan dm_ids-fält) behålls
        # det gamla beteendet.
        if tab_key == "fill" and meta:
            _ndm_ids = meta.get("ndm_ids") if isinstance(meta, dict) else None
            if isinstance(_ndm_ids, list) and _ndm_ids:
                _ndm_set = set(_ndm_ids)
                fg_ids = [fid for fid in fg_ids if fid not in _ndm_set]
        if not fg_ids:
            continue
        traces = _build_traces(records, eff_field, fg_ids, rnd_field=rnd_field,
                               colour_index=colour_index)
        # Titel: reward-fliken får dynamisk titel från ``meta`` (vilken
        # rewardformel som var aktiv). Övriga flikar behåller sina
        # _METRICS/_INFER_TITLES-defaulttitlar.
        if tab_key == "reward" and not is_infer:
            effective_label = _reward_title_from_meta(meta or {})
            if eff_field == "log10_ratio":
                # Visa att vi fallade tillbaka pga saknad meta/reward-data.
                effective_label += " — log10(bh/b0) fallback"
        else:
            effective_label = (_INFER_TITLES.get(tab_key, label)
                               if is_infer else label)
        metric_blocks.append((tab_key, effective_label, fg_ids, traces))

    viability = (None if is_infer else _viability_metric(
        _load_probe_viability(os.path.join(run_dir, "progress", "probe.jsonl")),
        colour_index))

    if not metric_blocks:
        raise SystemExit("No known metric fields found in biomass.jsonl "
                         "(expected one of: ratio, log10_ratio, "
                         "fill, move_frac, rest_frac, eat_frac, "
                         "loss_breakdown).")

    # Summary line for the page header.
    n_records = len(records)
    gens = sorted({r.get("gen") for r in records if r.get("gen") is not None})
    iters = sorted({r.get("iter") for r in records if r.get("iter") is not None})
    gen_range = f"{gens[0]}–{gens[-1]}" if gens else "?"
    iter_range = f"{iters[0]}–{iters[-1]}" if iters else "?"
    run_name = os.path.basename(os.path.abspath(run_dir.rstrip("/")))

    # Serialise data + metadata for the page.
    payload = {
        "run_name": run_name,
        "n_records": n_records,
        "gen_range": gen_range,
        "iter_range": iter_range,
        "metrics": [
            dict({"key": k, "label": l, "fg_ids": fg, "traces": tr},
                 # The fill tab's fixed 0..1 axis, as in the viewer (379).
                 **({"yaxis_range": [0, 1]} if k == "fill" else {}))
            for (k, l, fg, tr) in metric_blocks
        ] + ([viability] if viability else []),
    }
    score = _score_figure(score_points) if is_infer else None
    if is_infer:
        payload["y_log"] = bool(y_log)
        payload["score"] = score
        for m in payload["metrics"]:
            m["log_capable"] = m["key"] in _INFER_LOG_TABS
    # ``ensure_ascii=False`` gör att unicode-tecken (α, β, γ, Δ, · osv.
    # i reward-flikens titel) hamnar som läsbara UTF-8-tecken i den
    # genererade HTML:en istället för ``\uXXXX``-escapes. Sidan
    # deklarerar ``<meta charset="utf-8">`` så det renderas korrekt.
    payload_json = json.dumps(payload, ensure_ascii=False)

    # Mode-beroende texter i sidhuvudet. Train-läget pratar om
    # "records" (en per probe-rollout) och "gen/iter"; inference-läget
    # har en record per tick så vi visar "ticks" och döljer gen-raden.
    page_title = (f"Inference plots — {run_name}" if is_infer
                  else f"Biomass training plots — {run_name}")
    header_h1 = page_title
    if is_infer:
        header_meta = (f"{n_records} ticks · tick range {iter_range} · "
                       "per-tick snapshots (no averaging) · click a legend "
                       "entry to toggle that FG on/off · double-click to "
                       "isolate it")
        xaxis_title = "tick"
        footer_src = (f"Generated from live inference viz buffer "
                      f"(run dir: {run_dir}).")
    else:
        header_meta = (f"{n_records} records · gen {gen_range} · iter "
                       f"{iter_range} · click a legend entry to toggle that "
                       "FG on/off · double-click to isolate it (hide all "
                       "others) — same as the live visualiser's per-FG "
                       "checkboxes")
        xaxis_title = "sample index (one per probe rollout)"
        footer_src = (f"Generated from "
                      f"<code>{os.path.join(run_dir, 'biomass.jsonl')}</code>.")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{page_title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 Helvetica, Arial, sans-serif;
    background: #1a1a22;
    color: #e6e6ef;
  }}
  header {{
    padding: 12px 20px;
    background: #24242e;
    border-bottom: 1px solid #3a3a48;
  }}
  header h1 {{ margin: 0 0 4px 0; font-size: 18px; font-weight: 600; }}
  header .meta {{ font-size: 12px; color: #a0a0b0; }}
  #tabs {{
    display: flex;
    gap: 2px;
    padding: 8px 20px 0 20px;
    background: #1a1a22;
    border-bottom: 1px solid #3a3a48;
  }}
  .tab {{
    padding: 6px 14px;
    background: #2a2a36;
    color: #b0b0c0;
    border: 1px solid #3a3a48;
    border-bottom: none;
    border-radius: 4px 4px 0 0;
    cursor: pointer;
    font-size: 13px;
    user-select: none;
  }}
  .tab:hover {{ background: #34344a; color: #e6e6ef; }}
  .tab.active {{ background: #3a3a55; color: #ffffff; font-weight: 600; }}
  #plot {{ width: 100%; height: calc(100vh - 110px); }}
  .footer {{
    padding: 6px 20px;
    font-size: 11px;
    color: #707080;
    border-top: 1px solid #3a3a48;
  }}
</style>
</head>
<body>
<header>
  <h1>{header_h1}</h1>
  <div class="meta">{header_meta}</div>
</header>
<div id="tabs"></div>
<div id="plot"></div>
<div class="footer">
  {footer_src}
  Plotly via CDN; works offline after first load.
</div>

<script>
const DATA = {payload_json};

const tabsEl = document.getElementById("tabs");
const plotEl = document.getElementById("plot");
let activeIdx = 0;

function layoutFor(metric) {{
  return {{
    paper_bgcolor: "#1a1a22",
    plot_bgcolor: "#24242e",
    font: {{ color: "#e6e6ef" }},
    margin: {{ l: 60, r: 20, t: 40, b: 50 }},
    title: {{ text: metric.label, font: {{ size: 14 }} }},
    xaxis: {{
      title: metric.xaxis_title || {json.dumps(xaxis_title)},
      gridcolor: "#3a3a48",
      zerolinecolor: "#3a3a48",
    }},
    yaxis: Object.assign({{
      title: metric.yaxis_title || metric.key,
      gridcolor: "#3a3a48",
      zerolinecolor: "#5a5a6a",
    }}, metric.yaxis_range ? {{ range: metric.yaxis_range, fixedrange: true }} : {{}}),
    shapes: metric.shapes || [],
    showlegend: true,
    legend: {{
      bgcolor: "rgba(0,0,0,0)",
      bordercolor: "#3a3a48",
      borderwidth: 1,
      // Click a legend entry to toggle that FG on/off; double-click
      // to isolate it (hide all others). Matches the live viz's
      // per-FG checkbox behaviour.
      itemclick: "toggle",
      itemdoubleclick: "toggleothers",
    }},
    hovermode: "closest",
  }};
}}

function render(idx) {{
  activeIdx = idx;
  const metric = DATA.metrics[idx];
  Plotly.react(plotEl, metric.traces, layoutFor(metric),
               {{ responsive: true, displaylogo: false }});
  // Refresh tab styling.
  [...tabsEl.children].forEach((el, i) => {{
    el.classList.toggle("active", i === idx);
  }});
}}

DATA.metrics.forEach((m, i) => {{
  const btn = document.createElement("div");
  btn.className = "tab" + (i === 0 ? " active" : "");
  btn.textContent = m.key;
  btn.title = m.label;
  btn.addEventListener("click", () => render(i));
  tabsEl.appendChild(btn);
}});

render(0);
window.addEventListener("resize", () => Plotly.Plots.resize(plotEl));
</script>
</body>
</html>
"""
    if is_infer:
        # The lin/log switch (section 365): its style, its script before
        # the first render, and the render that uses it.
        html = html.replace("\n</style>", _LOG_CSS + "\n</style>", 1)
        html = html.replace("\nrender(0);",
                            f"\nconst FLOOR = {_LOG_FLOOR_RATIO!r};\n"
                            f"const MIN_TOP = {_LOG_MIN_TOP_RATIO!r};\n"
                            f"const ZERO_DECADES = {_LOG_ZERO_DECADES!r};\n"
                            + _LOG_JS + "render(0);", 1)
        assert _TRAIN_REACT in html
        html = html.replace(_TRAIN_REACT, _INFER_REACT, 1)
        if score is not None:
            html = html.replace("\n</style>", _SCORE_CSS + "\n</style>", 1)
            html = html.replace('<div id="plot"></div>',
                                '<div id="plot"></div>\n<div id="score"></div>', 1)
            html = html.replace("\nrender(0);", "\n" + _SCORE_JS + "render(0);", 1)
    return html


def main(argv: List[str]) -> int:
    p = argparse.ArgumentParser(
        description=("Build an interactive HTML page (Plotly) from a "
                     "training run's biomass.jsonl."))
    p.add_argument("run_dir", help="Path to the run directory containing "
                                   "biomass.jsonl")
    p.add_argument("-o", "--output", default=None,
                   help="Output HTML path (default: <run_dir>/plots.html)")
    args = p.parse_args(argv)

    run_dir = args.run_dir
    if not os.path.isdir(run_dir):
        print(f"ERROR: not a directory: {run_dir}", file=sys.stderr)
        return 2
    jsonl = os.path.join(run_dir, "biomass.jsonl")
    if not os.path.isfile(jsonl):
        print(f"ERROR: missing biomass.jsonl in {run_dir}", file=sys.stderr)
        return 2

    records, meta = _load_jsonl_with_meta(jsonl)
    if not records:
        print(f"ERROR: no records in {jsonl}", file=sys.stderr)
        return 1

    html = _build_html(run_dir, records, meta=meta)
    out = args.output or os.path.join(run_dir, "plots.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out} ({len(records)} records, "
          f"{len(html)/1024:.1f} KiB).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
