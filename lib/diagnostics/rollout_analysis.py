"""The rollout digest as text, and the optional analysis text written by
``claude -p`` (section 372; research_notes/Rolloutanalys/design.md 6).

``drivers_text`` renders the digest's deterministic accounting (no model).
``AnalysisJob`` runs ``claude -p`` on the digest in a background thread
when the user asks for it (the viewer's Analyse button); nothing here runs
on its own. The text is cached beside the digest under the digest's hash
and the language, so a second click on the same rollout costs nothing.

The prompt keeps the design's contract: every causal claim cites a digest
number, accounting is kept apart from interpretation, a residual above
tolerance is a data problem, and no parameter is tuned to the outcome.
"""
import atexit
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESIDUAL_TOL = 1e-3          # of the period's mean biomass
TIMEOUT_S = 900
LANG_NAMES = {"en": "English", "sv": "Swedish", "it": "Italian"}
READ_ONLY_TOOLS = "Read,Grep,Glob"
# Part of the cached text's name: a text written by an older prompt (372:
# plain text; 374: Markdown) is not shown for the same digest.
PROMPT_VERSION = 7          # 3: groups by display name only (374.4); 4: units (374.5);
                            # 5: plain words, each ratio explained (377.6); 6: synopsis (377.7);
                            # 7: the bookkeeping named only when a residual is above the limit (377.8)

# Section 377.6 (user): the reader is not a modeller. Terms of the trade
# become plain words, and every ratio says once what it divides by what.
PLAIN_WORDS = """\
{n}. Plain language for a reader who knows the ecosystem but not the model's notation:
   - Avoid technical terms and symbols where a plain word says the same; the first time a term is
     unavoidable, explain it in a few words. Use these {language} equivalents of the digest's terms:
     M2 (realised or booked) -> predation (from the predator: "predation from porpoises", not "M2 from
     porpoises"; booked M2 -> the predation the model was designed for); M1 -> other natural mortality;
     P / growth -> production (new biomass); fill -> reserve fill (the energy reserve as a share of its
     maximum); ration -> food eaten; import, export, exchange -> immigration, emigration, exchange with
     the surroundings; swept -> cleared below one individual; residual -> bookkeeping gap; F -> fishing.
   - Every ratio or rate (a number per year, per tonne, a share, a quotient) gets a short parenthesis the
     first time it appears saying what it divides by what, e.g. "starvation 1.61 /yr (starvation loss /
     mean biomass)", "food eaten 22.1 t/t/yr (tonnes eaten / mean biomass)", "reserve fill 0.49 (reserve
     / maximum reserve)". After that, the number alone.
   - Describe mechanisms in words. A code name (a flag, a key, a file) only where the reader needs it to
     find the thing, in `code` after the plain description, never instead of it."""

# Section 374.5: the unit words of each language (the digest's tonnes are
# metric tonnes; "tonne" is English only).
UNIT_NOTES = {
    "en": "tonnes (t), per year (/yr)",
    "sv": "ton (t), never 'tonne' or 'tonnes'; per år (/år)",
    "it": "tonnellate (t), mai 'tonne'; all'anno (/anno)",
}
# The claude processes running now: stopped when the viewer's process ends,
# so closing the window does not leave an analysis running unseen.
_RUNNING = set()


@atexit.register
def _stop_running():
    for proc in list(_RUNNING):
        try:
            proc.kill()
        except Exception:
            pass


def digest_hash(digest):
    """A short hash of the digest's content (the cache key)."""
    blob = json.dumps(digest, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def period_label(period):
    """'year 2' for a whole year, 'year 3 (part, 0.10 yr)' otherwise."""
    label = f"year {period['year']}"
    if not period.get("whole_year"):
        label += f" (part, {period['years']:.2f} yr)"
    return label


def _fmt_rate(value):
    if value is None:
        return "-"
    return f"{value:+.3f}"


def drivers_text(digest, name=None):
    """The digest's accounting as plain text lines: per period the run's
    events, then per group the net rate, the three largest flows (/yr on
    the mean biomass) and the largest changes since the previous whole
    year. ``name`` maps a group id to a display name."""
    name = name or (lambda f: f)
    lines = []
    run = digest.get("run") or {}
    head = f"Run {run.get('run', '?')}, {digest.get('ticks_run', 0)} ticks"
    if digest.get("partial"):
        head += " (cut short: partial)"
    lines.append(head)
    events = {e["tick"]: e for e in digest.get("events") or []}
    drivers = {}
    for entry in digest.get("drivers") or []:
        drivers.setdefault(entry["period"], []).append(entry)
    for period in digest.get("periods") or []:
        lines.append("")
        event = events.get(period["start_tick"])
        if event is not None and period["start_tick"] > 0:
            scales = {**(event.get("impact_scales") or {}), **(event.get("outside_scales") or {})}
            parts = [f"{k} {v:.2f}x" for k, v in scales.items() if isinstance(v, (int, float))]
            if "temperature" in str(event.get("kind", "")):
                parts.append(f"water temperature {float(event.get('temperature_shift', 0.0)):+.2f} C")
            lines.append(f"-- live change at tick {event['tick']}: " + ", ".join(parts))
        lines.append(f"{period_label(period)}, ticks {period['start_tick']}-{period['end_tick']}")
        rows = sorted(drivers.get(period["index"], []),
                      key=lambda e: -abs(e.get("net_rate") or 0.0))
        for entry in rows:
            g = period["groups"][entry["group"]]
            parts = [f"{name(entry['group'])}: net {_fmt_rate(entry.get('net_rate'))} /yr"]
            parts.append("largest " + ", ".join(
                f"{x['flow']} {x['rate']:+.3f}" for x in entry["largest"]))
            if entry.get("changed"):
                parts.append("changed " + ", ".join(
                    f"{x['flow']} {x['rate_change']:+.3f}" for x in entry["changed"]))
            if entry.get("changed_ration"):
                parts.append("ration " + ", ".join(
                    f"{x['prey']} {x['rate_change']:+.3f}" for x in entry["changed_ration"]))
            b = g["budget"]
            if b["b_mean"] > 0 and abs(b["residual"]) > RESIDUAL_TOL * b["b_mean"]:
                parts.append(f"RESIDUAL {b['residual']:.3g} t (bookkeeping error)")
            lines.append("  " + "; ".join(parts))
    return lines


def digest_groups(digest):
    """Every group id of the digest, in the order the periods list them."""
    seen = {}
    for period in digest.get("periods") or []:
        for fid in period.get("groups") or {}:
            seen.setdefault(fid, None)
    return list(seen)


def _prompt(digest, digest_ref, lang, names=None):
    language = LANG_NAMES.get(lang, "English")
    names = dict(names or {})
    for fid in digest_groups(digest):
        if not names.get(fid):
            s = fid.replace("_", " ").strip()
            names[fid] = s[:1].upper() + s[1:]
    accounting = "\n".join(drivers_text(digest, lambda f: names.get(f, f)))
    name_list = "\n".join(f"{fid} = {names[fid]}" for fid in digest_groups(digest))
    return f"""You are reading the result of one inference rollout of the Mareld ecosystem model
(this repository). Write a short analysis of what happened to the ecosystem and why, in {language}.

The full digest (per period and group: budget in tonnes, rates /yr on the mean biomass, the library's
booked P, M1 and M2, realised M2 per predator, diets, reserve fill, action shares) is the JSON file
{digest_ref}. Read it. Model context: AGENTS.md sections 4-5 (the groups, the pairs, the tick); search
mareld_resume.txt for a section number or topic only when you need it - do not read it whole.

Rules:
1. Every causal claim cites a number from the digest (group, period, flow, value).
2. Keep two parts apart: "Accounting" (what the digest shows: which flows carried each group's change)
   and "Interpretation" (why, marked as interpretation; name the mechanism in the model).
3. A budget residual above {RESIDUAL_TOL:g} of a group's mean biomass is a bookkeeping problem: report it,
   do not explain it biologically. Below that the books close: then say nothing about the bookkeeping at
   all (no "the books close", no largest residual, no section on it).
4. Never suggest tuning a parameter to this outcome (the model's parameters come from biology, not fit).
   You may name realised-vs-booked gaps worth checking against field data.
5. A partial period (cut short, or the last weeks of the rollout) carries its season: do not compare it
   with a whole year.
6. Begin with a synopsis: a first section headed with the {language} word for "Synopsis", two to four
   short sentences or bullets with the most striking conclusions of the whole analysis, each with its
   key number. Then lead with the three to five largest changes in the system; at most about 650 words.
7. Format: Markdown, as the viewer renders it - `#` / `##` / `###` headings, short paragraphs, `-` bullet
   lists (nested by two spaces), **bold** for the key numbers, *italic* to mark interpretation, `code` for
   the code names that rule 10 allows, and a `|` table with a `---` header row where a comparison of
   several numbers reads better as one. No HTML, links, images or emoji.
8. Name every functional group ONLY by its {language} name in this list, never by its id (the digest's
   keys), also not in `code`, tables, pair names or quoted digest fields; write the name as it is (with
   its capital letter at the start of a sentence, lower case inside one where {language} does so):
{name_list}
9. Units in {language}: {UNIT_NOTES.get(lang, UNIT_NOTES["en"])}.
{PLAIN_WORDS.format(n=10, language=language)}

The digest's deterministic accounting (rates /yr on the period's mean biomass):

{accounting}
"""


def _translation_prompt(text, source_lang, lang, source_names, names):
    """Section 374.7: the finished analysis in another language."""
    source = LANG_NAMES.get(source_lang, "English")
    language = LANG_NAMES.get(lang, "English")
    pairs = "\n".join(f"{source_names[f]} -> {names[f]}" for f in names
                      if f in source_names and source_names[f] != names[f])
    return f"""Translate the Markdown text below from {source} into {language}. Do not read any file.
Rules:
1. Keep the Markdown structure exactly: headings, lists, tables, bold, italic, code.
2. Keep every value; write numbers in {language}'s convention (decimal separator, thousands spacing).
3. Functional group names: use exactly the {language} name for each {source} name (also in tables):
{pairs or "(the names are the same in both languages)"}
4. Units in {language}: {UNIT_NOTES.get(lang, UNIT_NOTES["en"])}.
5. Answer with the translated text only, nothing before or after it.

{text}
"""


def _rounded(value, digits=5):
    """``value`` with every float at ``digits`` significant digits."""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, digits) for v in value]
    return value


def write_snapshot(digest, folder, key):
    """The digest the analysis reads, as ``digest_<key>.json`` in
    ``folder``: compact (one entry per line, five significant digits), never
    overwritten by the next rollout's digest.json while the analysis runs."""
    path = os.path.join(folder, f"digest_{key}.json")
    with open(path, "w", encoding="utf-8") as fh:
        # One entry per line (indent 0): short lines, which a file reader
        # never truncates, at about the size of the compact form.
        json.dump(_rounded(digest), fh, indent=0, separators=(",", ":"))
    return path


def _ref(path):
    """``path`` relative to the repository when it lies inside it."""
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


def claude_command():
    """The ``claude`` executable, or None."""
    found = shutil.which("claude")
    if found:
        return found
    local = os.path.expanduser("~/.local/bin/claude")
    return local if os.path.isfile(local) and os.access(local, os.X_OK) else None


def cache_path(digest_path, lang, key):
    """Where the analysis of the digest ``key`` in ``lang`` is kept."""
    return os.path.join(os.path.dirname(os.path.abspath(digest_path)),
                        f"analysis_{lang}_p{PROMPT_VERSION}_{key}.md")


def cached_job(digest, digest_path, lang, key=None):
    """The saved analysis as a finished job, or None (never starts one)."""
    key = key or digest_hash(digest)
    if not os.path.isfile(cache_path(digest_path, lang, key)):
        return None
    return AnalysisJob(digest, digest_path, lang=lang, key=key)


class AnalysisJob:
    """One ``claude -p`` run on a digest, in a background thread. States:
    'running', 'done' (``text``), 'error' (``error``). A cached text for
    the same digest and language is returned at once."""

    def __init__(self, digest, digest_path, lang="en", runner=None, key=None, names=None,
                 translate=None):
        """``translate`` (section 374.7): ``(finished job, its names, the
        names in lang)`` - the job's text is translated, not written anew."""
        self.digest = digest
        self.names = names
        self.translate = translate
        self.source_lang = translate[0].lang if translate else None
        self.digest_path = digest_path
        self.folder = os.path.dirname(os.path.abspath(digest_path))
        self.lang = lang
        self.key = key or digest_hash(digest)
        self._begin(runner)

    def _begin(self, runner):
        """Read the cached text, or start the thread that writes it."""
        self.state = "running"
        self.text = None
        self.error = None
        self.started = time.monotonic()
        self.finished = None
        self.cached = False
        self._runner = runner or _run_claude
        cache = self._cache_file()
        if os.path.isfile(cache):
            with open(cache, encoding="utf-8") as fh:
                self.text = fh.read()
            self.state, self.cached, self.finished = "done", True, self.started
            return
        self._thread = threading.Thread(target=self._work, args=(cache,), daemon=True)
        self._thread.start()

    def elapsed(self):
        return (self.finished or time.monotonic()) - self.started

    def _cache_file(self):
        return cache_path(self.digest_path, self.lang, self.key)

    def _build_prompt(self):
        ref = _ref(write_snapshot(self.digest, self.folder, self.key))
        return _prompt(self.digest, ref, self.lang, self.names)

    def _work(self, cache):
        try:
            if self.translate is not None:
                source, source_names, names = self.translate
                prompt = _translation_prompt(source.text, source.lang, self.lang,
                                             source_names, names)
            else:
                prompt = self._build_prompt()
            text = self._runner(prompt, self.folder)
            with open(cache, "w", encoding="utf-8") as fh:
                fh.write(text)
            self.text, self.state = text, "done"
        except Exception as exc:          # shown in the panel, never raised
            self.error, self.state = str(exc) or type(exc).__name__, "error"
        finally:
            self.finished = time.monotonic()


def _run_claude(prompt, digest_dir):
    """``claude -p`` with read-only tools, the repository as working
    directory and the digest's folder readable; returns its text."""
    exe = claude_command()
    if exe is None:
        raise RuntimeError("the claude command was not found (install Claude Code)")
    # --tools is the whole tool set (no Bash, no Edit, no Write) and
    # --strict-mcp-config with no --mcp-config loads no MCP server, so the
    # session can read the repository and nothing else (checked 2026-12-08:
    # the init message lists Glob, Grep, Read and no MCP server).
    cmd = [exe, "-p", "--output-format", "text", "--tools", READ_ONLY_TOOLS,
           "--allowedTools", READ_ONLY_TOOLS, "--strict-mcp-config",
           "--no-session-persistence"]
    if not os.path.abspath(digest_dir).startswith(ROOT + os.sep):
        cmd += ["--add-dir", digest_dir]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=ROOT)
    _RUNNING.add(proc)
    try:
        out, err = proc.communicate(prompt, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"claude -p took more than {TIMEOUT_S} s")
    finally:
        _RUNNING.discard(proc)
    if proc.returncode != 0:
        tail = (err or out or "").strip().splitlines()[-3:]
        raise RuntimeError(f"claude -p exited with {proc.returncode}: " + " | ".join(tail))
    text = out.strip()
    if not text:
        raise RuntimeError("claude -p returned no text")
    return text


# --- Scenario comparison (section 377) ------------------------------------
# The viewer keeps finished rollouts as scenarios for the session; two of
# them are compared by ``claude -p`` the same way one is analysed. The code
# below gives the model what differs, computed here: the settings (the
# digests' ``run`` blocks, length and live changes) and the outcome per
# group in every period both rollouts share (same ticks).
COMPARE_VERSION = 1
# Settings that name the rollout or its machine, not the world it ran.
_SETTING_SKIP = ("run", "policies_saved", "rnd_baseline")
# A dict setting's value when the key is absent (the project's own value),
# and a plain setting's when an older digest does not carry it.
_SETTING_DEFAULT = {"impact_scales": 1.0, "outside_scales": 1.0}
_PLAIN_DEFAULT = {"temperature_shift": 0.0}
_RATE_KEYS = ("growth", "import", "predation", "impact", "natural", "starvation", "exchange")
SAME_TOL = 1e-3              # relative: closer B ends count as equal
SMALL_EFFECT = 0.05          # 377.7: a group whose end biomass moved less (B/A within 5 %)


def compare_key(key_a, key_b):
    return f"{key_a}_{key_b}"


def compare_cache_path(folder, lang, key_a, key_b):
    """Where the comparison of A = ``key_a`` and B = ``key_b`` in ``lang`` is kept."""
    return os.path.join(os.path.abspath(folder),
                        f"compare_{lang}_p{PROMPT_VERSION}c{COMPARE_VERSION}_{key_a}_{key_b}.md")


def _fmt_value(value):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, dict):
        return ", ".join(f"{k} {_fmt_value(v)}" for k, v in value.items()) or "-"
    if isinstance(value, (list, tuple)):
        return "x".join(_fmt_value(v) for v in value)
    return str(value)


def _flat_settings(digest):
    """The digest's settings as {name: value}: the run block with its
    dicts spread out (absent = the project's value), the length and the
    live changes."""
    run = digest.get("run") or {}
    out = {}
    for k, v in run.items():
        if k in _SETTING_SKIP:
            continue
        if isinstance(v, dict):
            for sub, val in v.items():
                out[f"{k}.{sub}"] = val
        elif v is not None:
            out[k] = v
    tpy = max(int(digest.get("ticks_per_year") or 1), 1)
    out["length_years"] = round(int(digest.get("ticks_run", 0)) / tpy, 3)
    if digest.get("partial"):
        out["cut_short"] = True
    out["live_changes"] = "; ".join(_event_text(e) for e in digest.get("events") or []) or None
    return out


def _event_text(event):
    parts = [f"{k} {v:.2f}x" for k, v in {**(event.get("impact_scales") or {}),
                                          **(event.get("outside_scales") or {})}.items()
             if isinstance(v, (int, float))]
    if "temperature" in str(event.get("kind", "")):
        parts.append(f"water temperature {float(event.get('temperature_shift', 0.0)):+.2f} C")
    return f"tick {event.get('tick')}: " + ", ".join(parts)


def _default_of(name):
    head = name.split(".", 1)[0]
    return _SETTING_DEFAULT.get(head) if "." in name else _PLAIN_DEFAULT.get(name)


def settings_diff(digest_a, digest_b):
    """(different, same): ``different`` a list of (name, A value, B value),
    ``same`` the settings both share, as {name: value}."""
    a, b = _flat_settings(digest_a), _flat_settings(digest_b)
    different, same = [], {}
    for name in sorted(set(a) | set(b)):
        va, vb = a.get(name, _default_of(name)), b.get(name, _default_of(name))
        if va == vb:
            if va is not None:
                same[name] = va
        else:
            different.append((name, va, vb))
    return different, same


def scenario_summary(digest, name=None):
    """A short default name for a scenario: what its settings change from
    the project (seed, slider scales, temperature, overrides, length)."""
    name = name or (lambda f: f)
    run = digest.get("run") or {}
    parts = []
    if run.get("seed") is not None:
        parts.append(f"seed {run['seed']}")
    for iid, k in sorted((run.get("impact_scales") or {}).items()):
        if k is not None and abs(float(k) - 1.0) > 1e-9:
            parts.append(f"{iid} {float(k):.2g}x")
    for fid, k in sorted((run.get("outside_scales") or {}).items()):
        if k is not None and abs(float(k) - 1.0) > 1e-9:
            parts.append(f"{name(fid)} {float(k):.2g}x")
    shift = float(run.get("temperature_shift") or 0.0)
    if shift:
        parts.append(f"{shift:+.1f} C")
    for fid, t in sorted((run.get("b0_overrides") or {}).items()):
        if t is not None:
            parts.append(f"{name(fid)} B0 {float(t):.3g} t")
    for fid, sp in sorted((run.get("spawn_overrides") or {}).items()):
        template = (sp or {}).get("template") if isinstance(sp, dict) else sp
        if template:
            parts.append(f"{name(fid)} {template}")
    if digest.get("events"):
        parts.append(f"{len(digest['events'])} live")
    tpy = max(int(digest.get("ticks_per_year") or 1), 1)
    parts.append(f"{int(digest.get('ticks_run', 0)) / tpy:.3g} yr")
    return ", ".join(parts)


def scenario_lines(digest):
    """A scenario's settings, one per line (the viewer's hover box)."""
    flat = _flat_settings(digest)
    return [f"{k}: {_fmt_value(v)}" for k, v in flat.items() if v is not None]


def _span(period):
    return (period["start_tick"], period["end_tick"])


def compare_text(digest_a, digest_b, name=None):
    """What differs between A and B, as plain text lines: the settings,
    then per period both share (same ticks) each group's end biomass and
    the largest rate differences, groups ordered by the size of their
    difference."""
    name = name or (lambda f: f)
    lines = []
    different, same = settings_diff(digest_a, digest_b)
    lines.append("Settings that differ (A | B; '-' = the project's own value):")
    for key, va, vb in different:
        lines.append(f"  {key}: {_fmt_value(va)} | {_fmt_value(vb)}")
    if not different:
        lines.append("  none: the two rollouts ran with the same settings")
    lines.append("Settings both share: " + ", ".join(
        f"{k} {_fmt_value(v)}" for k, v in same.items()))
    run_a, run_b = digest_a.get("run") or {}, digest_b.get("run") or {}
    if run_a.get("policies_saved") != run_b.get("policies_saved") or run_a.get("run") != run_b.get("run"):
        lines.append("NOTE: the policies differ (run or policy files): behaviour differs too.")
    periods_b = {_span(p): p for p in digest_b.get("periods") or []}
    shared = [p for p in digest_a.get("periods") or [] if _span(p) in periods_b]
    only_a = [period_label(p) + f" ticks {p['start_tick']}-{p['end_tick']}"
              for p in digest_a.get("periods") or [] if _span(p) not in periods_b]
    spans_a = {_span(p) for p in digest_a.get("periods") or []}
    only_b = [period_label(p) + f" ticks {p['start_tick']}-{p['end_tick']}"
              for p in digest_b.get("periods") or [] if _span(p) not in spans_a]
    if only_a:
        lines.append("Periods only in A (not compared): " + "; ".join(only_a))
    if only_b:
        lines.append("Periods only in B (not compared): " + "; ".join(only_b))
    if not shared:
        lines.append("No period has the same ticks in both rollouts: nothing is compared.")
    else:
        lines.extend(_effect_size(shared[-1], periods_b[_span(shared[-1])], name))
    for pa in shared:
        pb = periods_b[_span(pa)]
        lines.append("")
        lines.append(f"{period_label(pa)}, ticks {pa['start_tick']}-{pa['end_tick']}")
        rows, equal = [], []
        for fid, ga in pa["groups"].items():
            gb = pb["groups"].get(fid)
            if gb is None:
                continue
            ea, eb = ga["budget"]["b_end"], gb["budget"]["b_end"]
            ratio = eb / ea if ea > 0 else None
            diffs = []
            for k in _RATE_KEYS:
                ra, rb = ga["rates"].get(k), gb["rates"].get(k)
                if ra is not None and rb is not None and abs(rb - ra) >= 1e-4:
                    diffs.append((k, ra, rb))
            ma, mb = ga.get("m2_by_predator") or {}, gb.get("m2_by_predator") or {}
            for pred in set(ma) | set(mb):
                ra, rb = ma.get(pred) or 0.0, mb.get(pred) or 0.0
                if abs(rb - ra) >= 1e-4:
                    diffs.append((f"M2 by {name(pred)}", ra, rb))
            diffs.sort(key=lambda d: -abs(d[2] - d[1]))
            size = abs(math.log(ratio)) if ratio and ratio > 0 else (0.0 if ea == eb else math.inf)
            if size < SAME_TOL and not diffs:
                equal.append(name(fid))
                continue
            parts = [f"{name(fid)}: B end {ea:.4g} | {eb:.4g} t"
                     + (f" (B/A {ratio:.3f})" if ratio is not None else "")]
            na, nb = ga["rates"].get("net"), gb["rates"].get("net")
            if na is not None or nb is not None:
                parts.append(f"net {_fmt_rate(na)} | {_fmt_rate(nb)} /yr")
            if diffs:
                parts.append("largest rate differences " + ", ".join(
                    f"{k} {ra:.3f} | {rb:.3f} ({rb - ra:+.3f})" for k, ra, rb in diffs[:4]))
            fa, fb = ga.get("fill"), gb.get("fill")
            if fa is not None and fb is not None and abs(fb - fa) >= 0.005:
                parts.append(f"fill {fa:.2f} | {fb:.2f}")
            rows.append((size, "  " + "; ".join(parts)))
        rows.sort(key=lambda r: -r[0])
        lines.extend(text for _size, text in rows)
        if equal:
            lines.append(f"  equal within {SAME_TOL:.1%}: " + ", ".join(equal))
    return lines


def _effect_size(pa, pb, name):
    """Section 377.7: the size of the difference at the end of the last
    shared period, so the synopsis can say when a setting changed little."""
    ratios = []
    for fid, ga in pa["groups"].items():
        gb = pb["groups"].get(fid)
        if gb is None:
            continue
        ea, eb = ga["budget"]["b_end"], gb["budget"]["b_end"]
        if ea > 0 and eb > 0:
            ratios.append((abs(math.log(eb / ea)), fid, eb / ea))
        elif ea != eb:
            ratios.append((math.inf, fid, None))
    if not ratios:
        return []
    ratios.sort(key=lambda r: -r[0])
    moved = [r for r in ratios if r[0] >= math.log1p(SMALL_EFFECT)]
    _size, fid, ratio = ratios[0]
    largest = (f"{name(fid)} B/A {ratio:.3f}" if ratio is not None
               else f"{name(fid)} (gone in one of them)")
    return [f"Size of the difference at the end of {period_label(pa)} (the last shared period): "
            f"largest end-biomass difference {largest}; {len(moved)} of {len(ratios)} groups "
            f"differ by more than {SMALL_EFFECT:.0%}."]


def _compare_prompt(digest_a, digest_b, ref_a, ref_b, lang, names=None):
    language = LANG_NAMES.get(lang, "English")
    names = dict(names or {})
    groups = list(dict.fromkeys(digest_groups(digest_a) + digest_groups(digest_b)))
    for fid in groups:
        if not names.get(fid):
            s = fid.replace("_", " ").strip()
            names[fid] = s[:1].upper() + s[1:]
    accounting = "\n".join(compare_text(digest_a, digest_b, lambda f: names.get(f, f)))
    name_list = "\n".join(f"{fid} = {names[fid]}" for fid in groups)
    return f"""You are comparing two inference rollouts of the Mareld ecosystem model (this repository), the
scenarios A and B. Write a short analysis, in {language}, of how the outcomes of B differ from those of A
and why.

The two digests (per period and group: budget in tonnes, rates /yr on the mean biomass, the library's
booked P, M1 and M2, realised M2 per predator, diets, reserve fill, action shares; `run` = the settings)
are the JSON files {ref_a} (A) and {ref_b} (B). Read them. Model context: AGENTS.md sections 4-5 (the
groups, the pairs, the tick); search mareld_resume.txt for a section number or topic only when you need it
- do not read it whole.

Rules:
1. Every claim about a difference cites the numbers of both scenarios (group, period, flow, A and B value).
2. Three parts: "Settings" (what was set differently: the list below is complete; say if a difference
   there names the cause), "Outcome" (accounting: which groups ended differently, and which flows carried
   the difference) and "Interpretation" (why, marked as interpretation: trace the chain from the changed
   setting through the flows of the food web, naming the mechanism in the model).
3. Compare only periods with the same ticks in both (listed below); a partial period carries its season,
   do not set it against a whole year.
4. The rollouts draw encounters and unit moves from hashed uniforms per seed: with different seeds part of
   every difference is draw noise, and with equal settings all of it is. Mark small differences (a few
   per cent) as possibly noise unless the flows show a consistent cause.
5. A budget residual above {RESIDUAL_TOL:g} of a group's mean biomass is a bookkeeping problem: report it,
   do not explain it biologically. Below that the books close: then say nothing about the bookkeeping at
   all (no "the books close", no largest residual, no section on it).
6. Never suggest tuning a parameter to this outcome (the model's parameters come from biology, not fit).
7. Begin with a synopsis: a first section headed with the {language} word for "Synopsis", two to four
   short sentences or bullets with the most striking conclusions of the comparison, each with its key
   numbers. If the difference in settings had little effect on the outcome (see "Size of the
   difference" below: every group within a few per cent, nothing beyond what draw noise could give, no
   consistent cause in the flows), say so plainly as the synopsis's first sentence, naming the setting
   and the largest difference it made. Only the shared periods count: a setting that acts only in
   periods one rollout lacks (a longer run, a live change after the shared ticks) was not compared, so
   say that instead of calling its effect small. Then lead with the three to five largest differences; at most
   about 750 words.
8. Call the scenarios A and B only (the viewer shows their names).
9. Format: Markdown, as the viewer renders it - `#` / `##` / `###` headings, short paragraphs, `-` bullet
   lists (nested by two spaces), **bold** for the key numbers, *italic* to mark interpretation, `code` for
   the code names that rule 12 allows, and a `|` table with a `---` header row where a comparison of
   several numbers reads better as one. No HTML, links, images or emoji.
10. Name every functional group ONLY by its {language} name in this list, never by its id (the digests'
   keys), also not in `code`, tables, pair names or quoted digest fields; write the name as it is (with
   its capital letter at the start of a sentence, lower case inside one where {language} does so):
{name_list}
11. Units in {language}: {UNIT_NOTES.get(lang, UNIT_NOTES["en"])}.
{PLAIN_WORDS.format(n=12, language=language)}

What differs, computed from the digests (A | B; rates /yr on the period's mean biomass):

{accounting}
"""


class CompareJob(AnalysisJob):
    """One ``claude -p`` comparison of the scenarios A and B (two digests),
    cached in ``folder`` under both digests' hashes and the language; a
    finished comparison can be translated like an analysis (374.7)."""

    def __init__(self, digest_a, digest_b, folder, lang="en", runner=None, keys=None,
                 names=None, translate=None):
        self.digest = digest_a
        self.digest_b = digest_b
        self.names = names
        self.translate = translate
        self.source_lang = translate[0].lang if translate else None
        self.folder = os.path.abspath(folder)
        self.digest_path = os.path.join(self.folder, "digest.json")
        self.lang = lang
        self.keys = tuple(keys) if keys else (digest_hash(digest_a), digest_hash(digest_b))
        self.key = compare_key(*self.keys)
        self._begin(runner)

    def _cache_file(self):
        return compare_cache_path(self.folder, self.lang, *self.keys)

    def _build_prompt(self):
        ref_a = _ref(write_snapshot(self.digest, self.folder, self.keys[0]))
        ref_b = _ref(write_snapshot(self.digest_b, self.folder, self.keys[1]))
        return _compare_prompt(self.digest, self.digest_b, ref_a, ref_b, self.lang, self.names)


def cached_compare_job(digest_a, digest_b, folder, lang, keys):
    """The saved comparison as a finished job, or None (never starts one)."""
    if not os.path.isfile(compare_cache_path(folder, lang, *keys)):
        return None
    return CompareJob(digest_a, digest_b, folder, lang=lang, keys=keys)
