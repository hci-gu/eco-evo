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
PROMPT_VERSION = 4          # 3: groups by display name only (374.4); 4: units (374.5)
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
            lines.append(f"-- live change at tick {event['tick']}: "
                         + ", ".join(f"{k} {v:.2f}x" for k, v in scales.items()
                                     if isinstance(v, (int, float))))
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
   do not explain it biologically.
4. Never suggest tuning a parameter to this outcome (the model's parameters come from biology, not fit).
   You may name realised-vs-booked gaps worth checking against field data.
5. A partial period (cut short, or the last weeks of the rollout) carries its season: do not compare it
   with a whole year.
6. Lead with the three to five largest changes in the system; at most about 600 words.
7. Format: Markdown, as the viewer renders it - `#` / `##` / `###` headings, short paragraphs, `-` bullet
   lists (nested by two spaces), **bold** for the key numbers, *italic* to mark interpretation, `code` for
   flags, files and mechanisms in the code, and a `|` table with a `---` header row where a comparison of
   several numbers reads better as one. No HTML, links, images or emoji.
8. Name every functional group ONLY by its {language} name in this list, never by its id (the digest's
   keys), also not in `code`, tables, pair names or quoted digest fields; write the name as it is (with
   its capital letter at the start of a sentence, lower case inside one where {language} does so):
{name_list}
9. Units in {language}: {UNIT_NOTES.get(lang, UNIT_NOTES["en"])}.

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
        self.lang = lang
        self.key = key or digest_hash(digest)
        self.state = "running"
        self.text = None
        self.error = None
        self.started = time.monotonic()
        self.finished = None
        self.cached = False
        self._runner = runner or _run_claude
        cache = cache_path(digest_path, lang, self.key)
        if os.path.isfile(cache):
            with open(cache, encoding="utf-8") as fh:
                self.text = fh.read()
            self.state, self.cached, self.finished = "done", True, self.started
            return
        self._thread = threading.Thread(target=self._work, args=(cache,), daemon=True)
        self._thread.start()

    def elapsed(self):
        return (self.finished or time.monotonic()) - self.started

    def _work(self, cache):
        try:
            folder = os.path.dirname(os.path.abspath(self.digest_path))
            if self.translate is not None:
                source, source_names, names = self.translate
                prompt = _translation_prompt(source.text, source.lang, self.lang,
                                             source_names, names)
            else:
                ref = write_snapshot(self.digest, folder, self.key)
                if ref.startswith(ROOT + os.sep):
                    ref = os.path.relpath(ref, ROOT)
                prompt = _prompt(self.digest, ref, self.lang, self.names)
            text = self._runner(prompt, folder)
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
