"""Section 372: the digest as text, the claude -p analysis job (only on
request, cached per digest and language) and the viewer's budget and
analysis tabs."""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lib.diagnostics import rollout_analysis  # noqa: E402
from lib.diagnostics import rollout_digest  # noqa: E402
from lib.viz import analysis_panel  # noqa: E402
from test_rollout_digest import TPY, _library, _step, _world  # noqa: E402


@pytest.fixture(scope="module")
def digest():
    env = _world()
    rec = rollout_digest.RolloutDigest(env, TPY, run={"run": "test", "project": "mareld2.yaml"},
                                       library=_library())
    for t in range(2 * TPY + 2):
        _step(env)
        rec.add_tick(t)
    return rec.finish(2 * TPY + 2)


def test_drivers_text_lists_every_period_and_flags_a_residual(digest):
    lines = rollout_analysis.drivers_text(digest)
    assert lines[0].startswith("Run test")
    assert sum(1 for s in lines if s.startswith("year ")) == 3
    assert any("year 3 (part" in s for s in lines)
    assert not any("RESIDUAL" in s for s in lines)
    broken = copy.deepcopy(digest)
    g = broken["periods"][0]["groups"]["whiting"]["budget"]
    g["residual"] = 0.01 * g["b_mean"]
    assert any("RESIDUAL" in s and "Whiting" in s for s in
               rollout_analysis.drivers_text(broken, name=lambda f: f.capitalize()))


def _wait(job):
    deadline = time.monotonic() + 10
    while job.state == "running" and time.monotonic() < deadline:
        time.sleep(0.01)


def test_analysis_job_runs_once_and_caches_per_digest_and_language(tmp_path, digest):
    path = tmp_path / "digest.json"
    rollout_digest.write(str(path), digest)
    calls = []

    def runner(prompt, folder):
        calls.append(prompt)
        return "Accounting: whiting net +0.1 /yr."

    job = rollout_analysis.AnalysisJob(digest, str(path), lang="sv", runner=runner)
    _wait(job)
    assert job.state == "done" and not job.cached and len(calls) == 1
    # The model reads a compact snapshot named by the digest's hash, not the
    # digest.json the next rollout overwrites.
    snapshot = tmp_path / f"digest_{job.key}.json"
    assert snapshot.exists() and snapshot.name in calls[0]
    assert snapshot.stat().st_size < path.stat().st_size
    assert "in Swedish" in calls[0] and "Every causal claim cites a number" in calls[0]
    assert "Never suggest tuning a parameter" in calls[0]
    assert "Format: Markdown" in calls[0]                     # section 374
    # 374.4: groups by display name only; ids without a name get a readable one.
    assert "never by its id" in calls[0] and "whiting = Whiting" in calls[0]
    assert "ton (t), never 'tonne'" in calls[0]                # 374.5
    assert (tmp_path / f"analysis_sv_p{rollout_analysis.PROMPT_VERSION}_{job.key}.md").exists()
    again = rollout_analysis.AnalysisJob(digest, str(path), lang="sv", runner=runner)
    assert again.state == "done" and again.cached and again.text == job.text
    assert len(calls) == 1
    english = rollout_analysis.AnalysisJob(digest, str(path), lang="en", runner=runner)
    _wait(english)
    assert len(calls) == 2


def test_analysis_job_reports_an_error(tmp_path, digest):
    def runner(prompt, folder):
        raise RuntimeError("claude -p exited with 1")

    job = rollout_analysis.AnalysisJob(digest, str(tmp_path / "digest.json"), runner=runner)
    _wait(job)
    assert job.state == "error" and "exited" in job.error


def test_claude_runs_with_read_only_tools(monkeypatch, tmp_path):
    seen = {}

    class Proc:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw

        def communicate(self, prompt, timeout=None):
            seen["input"] = prompt
            assert self in rollout_analysis._RUNNING   # killed at exit if still running
            return "text\n", ""

    monkeypatch.setattr(rollout_analysis, "claude_command", lambda: "/bin/claude")
    monkeypatch.setattr(rollout_analysis.subprocess, "Popen", Proc)
    assert rollout_analysis._run_claude("prompt", str(tmp_path)) == "text"
    cmd = seen["cmd"]
    assert cmd[:2] == ["/bin/claude", "-p"]
    assert cmd[cmd.index("--tools") + 1] == "Read,Grep,Glob"
    assert cmd[cmd.index("--allowedTools") + 1] == "Read,Grep,Glob"
    assert "--strict-mcp-config" in cmd and "--mcp-config" not in cmd
    assert cmd[cmd.index("--add-dir") + 1] == str(tmp_path)   # outside the repository
    assert seen["input"] == "prompt" and seen["kw"]["cwd"] == rollout_analysis.ROOT
    assert not rollout_analysis._RUNNING


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    from lib.viz.pygame_viz import LiveVisualizer
    fgs = ["whiting", "planktivorous_fish"]
    v = LiveVisualizer(fg_ids=fgs, grid_shape=(6, 7), mode="inference", tick_hours=6)
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v.update_biomass({f: np.ones((6, 7), dtype=np.float32) for f in fgs}, tick=1)
    return v


def test_viewer_tabs_draw_and_analyse_only_on_a_click(viewer, digest, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rollout_analysis, "_run_claude",
                        lambda prompt, folder: calls.append(prompt) or "# Summary\nok")
    panel = viewer._analysis_panel
    for tab in ("budget", "analysis"):
        viewer._active_tab = viewer._tabs.index(tab)
        viewer._render_full()                      # empty: no digest yet
    # A digest during the rollout (no file): the budget draws, Analyse is off.
    viewer.set_digest(digest)
    viewer._active_tab = viewer._tabs.index("budget")
    viewer._render_full()
    assert len(panel._bar_rects) == len(digest["periods"])
    rect, fid = [r for r in panel._group_rects if r[1] == "planktivorous_fish"][0]
    viewer._handle_click((rect[0] + 2, rect[1] + 2))
    assert panel.group == "planktivorous_fish"
    viewer._active_tab = viewer._tabs.index("analysis")
    viewer._render_full()
    bx = panel._button_rect
    viewer._handle_click((bx[0] + 2, bx[1] + 2))
    assert panel.job is None and not calls
    # The written digest: nothing runs until the click.
    path = tmp_path / "digest.json"
    rollout_digest.write(str(path), digest)
    viewer.set_digest(digest, str(path))
    viewer._render_full()
    assert panel.job is None and not calls
    viewer._handle_click((bx[0] + 2, bx[1] + 2))
    _wait(panel.job)
    viewer._render_full()
    assert panel.job.state == "done" and len(calls) == 1
    assert f"whiting = {viewer._display_name('whiting')}" in calls[0]
    assert panel._content_h > 0
    assert viewer._handle_plot_wheel_zoom((bx[0] + 20, bx[1] + 60), -1) in (True, False)
    # A restart clears the tabs.
    viewer.set_digest(None)
    viewer._render_full()
    assert panel.digest is None and not panel.can_analyse()


def test_a_click_on_the_panel_never_reaches_a_hidden_control(viewer, digest):
    """The series tabs' legend, scrollbar and save button are not drawn
    under the panel: a click there changes nothing of theirs."""
    viewer._active_tab = viewer._tabs.index("biomass")
    for step in range(5):
        viewer.update_series("biomass", "whiting", 100.0 + step, step=step)
    viewer._render_full()
    legend = [r for r, *_ in viewer._legend_rects]
    assert legend
    viewer.set_digest(digest)
    viewer._active_tab = viewer._tabs.index("analysis")
    viewer._render_full()
    before = dict(viewer._plot_enabled)
    for rect in legend:
        viewer._handle_click((rect[0] + 2, rect[1] + 2))
    assert viewer._plot_enabled == before
    assert viewer._save_plot_button_rect is None and viewer._plot_scroll_track_rect is None
    assert not viewer._dragging_plot_scroll


def test_run_inference_hands_the_written_digest_to_the_viewer(viewer, tmp_path, monkeypatch):
    import inference
    from test_inference_gpu_engine import _policies
    env = _world()
    policies, mean, var = _policies(env)
    monkeypatch.setattr(viewer, "wait_for_close", lambda *a, **k: None)
    monkeypatch.setattr(rollout_analysis, "_run_claude",
                        lambda *a: pytest.fail("the analysis ran without a click"))
    path = tmp_path / "inference" / "digest.json"
    inference.run_inference(env, policies, mean, var, 4, verbose=False, viz=viewer,
                            digest_path=str(path), digest_run={"run": "test"},
                            tick_hours=6, library=_library())
    panel = viewer._analysis_panel
    assert panel.path == str(path) and panel.digest["ticks_run"] == 4
    assert panel.can_analyse() and panel.job is None


def test_a_language_switch_translates_the_finished_analysis(viewer, digest, tmp_path, monkeypatch):
    """Sections 374.6-374.7: at a language switch the finished text stays
    on screen while claude -p translates it (no new analysis); the
    translation is saved, and a text saved in the new language is shown
    without running claude."""
    calls = []
    release = []

    def runner(prompt, folder):
        calls.append(prompt)
        if prompt.startswith("Translate"):
            deadline = time.monotonic() + 10
            while not release and time.monotonic() < deadline:
                time.sleep(0.01)
            return "# Analysis\nEnglish text"
        return "# Analys\nsvensk text"

    monkeypatch.setattr(rollout_analysis, "_run_claude", runner)
    panel = viewer._analysis_panel
    path = tmp_path / "digest.json"
    rollout_digest.write(str(path), digest)
    viewer.set_digest(digest, str(path))
    viewer._active_tab = viewer._tabs.index("analysis")
    viewer._lang = "sv"
    viewer._render_full()
    panel.start()
    _wait(panel.job)
    viewer._render_full()
    swedish = panel.job
    viewer._lang = "en"
    viewer._render_full()                     # the switch starts the translation
    job, other = panel.shown_job()
    assert other and job is swedish and not panel.can_analyse()
    assert len(calls) == 2 and calls[1].startswith("Translate the Markdown text below from Swedish")
    assert "svensk text" in calls[1] and "Do not read any file" in calls[1]
    release.append(True)
    _wait(panel.translation())
    viewer._render_full()
    job, other = panel.shown_job()
    assert not other and job.text == "# Analysis\nEnglish text" and job.source_lang == "sv"
    assert os.path.isfile(rollout_analysis.cache_path(str(path), "en", panel.key))
    viewer._lang = "sv"
    assert panel.shown_job() == (swedish, False) and len(calls) == 2
    # A text saved earlier in Italian is found, not written again.
    with open(rollout_analysis.cache_path(str(path), "it", panel.key), "w", encoding="utf-8") as fh:
        fh.write("# Analisi\ntesto")
    viewer._lang = "it"
    viewer._render_full()
    job, other = panel.shown_job()
    assert not other and job.cached and job.text.startswith("# Analisi") and len(calls) == 2
    viewer._lang = "en"


def test_the_analysis_text_can_be_selected_and_copied(viewer, digest, tmp_path, monkeypatch):
    """Section 374.8: drag to select, Ctrl+C copies the selection as plain
    text, the Copy button without a selection copies the whole Markdown,
    Ctrl+A selects all; the events are the panel's only on its tab."""
    from lib.viz import clipboard
    copied = []
    monkeypatch.setattr(clipboard, "copy", lambda text: copied.append(text) or True)
    monkeypatch.setattr(rollout_analysis, "_run_claude",
                        lambda prompt, folder: "# Title\n\nSome **bold** text here.\n\n- a\n- b")
    panel = viewer._analysis_panel
    path = tmp_path / "digest.json"
    rollout_digest.write(str(path), digest)
    viewer.set_digest(digest, str(path))
    viewer._active_tab = viewer._tabs.index("analysis")
    viewer._render_full()
    panel.start()
    _wait(panel.job)
    viewer._render_full()
    pg = viewer._pg
    x, top, w, view = panel._text_rect
    ev = lambda t, **k: viewer._handle_layout_event(pg.event.Event(t, **k))
    assert ev(pg.MOUSEBUTTONDOWN, button=1, pos=(x + 2, top + 1))
    assert ev(pg.MOUSEMOTION, pos=(x + w - 2, top + view - 2), rel=(0, 0), buttons=(1, 0, 0))
    assert ev(pg.MOUSEBUTTONUP, button=1, pos=(x + w - 2, top + view - 2))
    viewer._render_full()
    assert panel.has_selection()
    assert ev(pg.KEYDOWN, key=pg.K_c, mod=pg.KMOD_LCTRL, unicode="c", scancode=0)
    assert copied[-1] == "Title\n\nSome bold text here.\n\n• a\n• b"
    # Without a selection the button copies the Markdown as written.
    ev(pg.MOUSEBUTTONDOWN, button=1, pos=(x + 2, top + 1))
    ev(pg.MOUSEBUTTONUP, button=1, pos=(x + 2, top + 1))
    assert not panel.has_selection()
    cx, cy, _cw, _ch = panel._copy_rect
    viewer._handle_click((cx + 2, cy + 2))
    assert copied[-1] == panel.job.text
    assert ev(pg.KEYDOWN, key=pg.K_a, mod=pg.KMOD_LCTRL, unicode="a", scancode=0)
    assert panel.has_selection()
    # On another tab the keys and the mouse are not the panel's.
    viewer._active_tab = viewer._tabs.index("budget")
    assert not ev(pg.KEYDOWN, key=pg.K_c, mod=pg.KMOD_LCTRL, unicode="c", scancode=0)
    assert not panel.handle_event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(x + 2, top + 1)),
                                  "budget")


# --- Section 377: scenarios -------------------------------------------------
def _variant(digest, seed=7, scale=0.5, factor=0.8):
    """``digest`` as if run again with bottom trawling at ``scale`` and
    another seed: whiting ends ``factor`` x lower in every period."""
    other = copy.deepcopy(digest)
    other["run"] = {**(other.get("run") or {}), "seed": seed,
                    "impact_scales": {"bottom_trawling": scale}}
    for p in other["periods"]:
        b = p["groups"]["whiting"]["budget"]
        b["b_end"] *= factor
        p["groups"]["whiting"]["rates"]["predation"] = \
            (p["groups"]["whiting"]["rates"]["predation"] or 0.0) + 0.2
    return other


def test_compare_text_lists_the_settings_and_the_outcome_per_shared_period(digest):
    other = _variant(digest)
    different, same = rollout_analysis.settings_diff(digest, other)
    names = {k for k, _a, _b in different}
    assert names == {"seed", "impact_scales.bottom_trawling"}
    assert same["project"] == "mareld2.yaml"
    lines = rollout_analysis.compare_text(digest, other, name=lambda f: f.upper())
    text = "\n".join(lines)
    assert "impact_scales.bottom_trawling: 1 | 0.5" in text       # absent = 1.0
    assert "seed: - | 7" in text
    assert sum(1 for s in lines if s.startswith("year ")) == len(digest["periods"])
    whiting = [s for s in lines if s.strip().startswith("WHITING")]
    assert whiting and "(B/A 0.800)" in whiting[0] and "predation" in whiting[0]
    assert "PLANKTIVOROUS_FISH" in [s for s in lines if "equal within" in s][0]
    # A shorter B: its periods without a match are named, not compared.
    short = copy.deepcopy(other)
    short["periods"] = short["periods"][:1]
    short["ticks_run"] = short["periods"][0]["end_tick"]
    lines = rollout_analysis.compare_text(digest, short)
    assert any(s.startswith("Periods only in A") for s in lines)
    assert sum(1 for s in lines if s.startswith("year ")) == 1


def test_scenario_summary_names_what_the_settings_change(digest):
    summary = rollout_analysis.scenario_summary(_variant(digest))
    assert summary.startswith("seed 7, bottom_trawling 0.5x")
    assert summary.endswith(" yr")


def test_compare_job_reads_both_snapshots_once_and_caches(tmp_path, digest):
    other = _variant(digest)
    calls = []

    def runner(prompt, folder):
        calls.append(prompt)
        return "# Jämförelse\nB lägre."

    job = rollout_analysis.CompareJob(digest, other, str(tmp_path), lang="sv", runner=runner)
    _wait(job)
    assert job.state == "done" and len(calls) == 1
    ka, kb = job.keys
    assert f"digest_{ka}.json" in calls[0] and f"digest_{kb}.json" in calls[0]
    assert (tmp_path / f"digest_{kb}.json").exists()
    assert "the\nscenarios A and B" in calls[0] and "in Swedish" in calls[0]
    assert "seed: - | 7" in calls[0] and "Never suggest tuning a parameter" in calls[0]
    assert os.path.isfile(rollout_analysis.compare_cache_path(str(tmp_path), "sv", ka, kb))
    again = rollout_analysis.cached_compare_job(digest, other, str(tmp_path), "sv", (ka, kb))
    assert again.cached and again.text == job.text and len(calls) == 1
    # B against A is another comparison (the signs turn).
    assert rollout_analysis.cached_compare_job(other, digest, str(tmp_path), "sv", (kb, ka)) is None


def _finished(viewer, digest, folder):
    path = folder / "digest.json"
    rollout_digest.write(str(path), digest)
    viewer.set_digest(digest, str(path))
    return path


def test_scenarios_are_added_kept_across_rollouts_and_compared(viewer, digest, tmp_path,
                                                               monkeypatch):
    calls = []
    monkeypatch.setattr(rollout_analysis, "_run_claude",
                        lambda prompt, folder: calls.append(prompt) or "# Comparison\nB lower")
    panel = viewer._analysis_panel
    viewer._active_tab = viewer._tabs.index("analysis")
    viewer.set_digest(digest)                       # running: nothing to add
    viewer._render_full()
    assert not panel.can_add()
    px, py, _w, _h = panel._plus_rect
    _finished(viewer, digest, tmp_path)
    viewer._render_full()
    viewer._handle_click((px + 2, py + 2))
    assert len(panel.scenarios) == 1 and panel.scenarios[0]["name"].startswith("S1: ")
    assert not panel.can_add()                      # the same rollout once
    # A new rollout clears the digest, not the list.
    viewer.set_digest(None)
    viewer._render_full()
    assert len(panel.scenarios) == 1
    _finished(viewer, _variant(digest), tmp_path)
    viewer._render_full()
    viewer._handle_click((px + 2, py + 2))
    assert [s["name"][:3] for s in panel.scenarios] == ["S1:", "S2:"]
    viewer._render_full()
    assert not panel.can_compare()
    cx, cy, _cw, _ch = panel._compare_rect
    viewer._handle_click((cx + 2, cy + 2))
    assert panel.view is None and not calls
    for box, _name, _key in list(panel._row_rects):
        viewer._handle_click((box[0] + 4, box[1] + 4))
    assert panel.can_compare()
    viewer._handle_click((cx + 2, cy + 2))
    _wait(panel.job)
    viewer._render_full()
    assert len(calls) == 1 and panel.view["keys"] == tuple(s["key"] for s in panel.scenarios)
    job, other = panel.shown_job()
    assert job.state == "done" and not other and panel._content_h > 0
    # The next rollout's digests leave the comparison, its scroll and its
    # selection alone.
    from lib.viz import markdown_render as md
    picked = md.all_positions(panel._rows)
    panel.scroll, panel.selection = 3, picked
    wrapped = panel._wrapped
    viewer.set_digest(None)
    viewer._render_full()
    viewer.set_digest(_variant(digest, seed=11))
    viewer._render_full()
    assert panel._wrapped is wrapped and panel.selection == picked
    assert panel.scroll == min(3, max(0, panel._content_h - panel._text_rect[3]))
    _finished(viewer, _variant(digest), tmp_path)
    # Analyse goes back to the rollout's own text; Compare again reads the cache.
    viewer._handle_click((panel._button_rect[0] + 2, panel._button_rect[1] + 2))
    _wait(panel.job)
    assert panel.view is None and len(calls) == 2
    viewer._render_full()
    viewer._handle_click((cx + 2, cy + 2))
    assert panel.view is not None and len(calls) == 2
    # A third tick drops the oldest; the x removes the marked row.
    viewer._render_full()
    first = panel.scenarios[0]["key"]
    panel.ticked = [first]
    viewer._render_full()
    rx, ry, _rw, _rh = panel._remove_rect
    marked = panel.marked
    viewer._handle_click((rx + 2, ry + 2))
    assert panel._scenario(marked) is None and len(panel.scenarios) == 1


def test_a_scenario_is_renamed_without_reaching_the_hotkeys(viewer, digest, tmp_path):
    pg = viewer._pg
    panel = viewer._analysis_panel
    viewer._active_tab = viewer._tabs.index("analysis")
    _finished(viewer, digest, tmp_path)
    viewer._render_full()
    panel.add_scenario()
    panel.marked = None
    viewer._render_full()
    _box, name, key = panel._row_rects[0]
    viewer._handle_click((name[0] + 4, name[1] + 4))        # mark
    assert panel.marked == key and panel.editing is None
    viewer._handle_click((name[0] + 4, name[1] + 4))        # click again: rename
    assert panel.editing is not None
    viewer._render_full()
    tab = viewer._active_tab
    for _ in range(len(panel.editing["text"])):
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_BACKSPACE, mod=0, unicode="\b",
                                     scancode=0))
    pg.event.post(pg.event.Event(pg.TEXTINPUT, text="Trål halverad"))
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_TAB, mod=0, unicode="\t", scancode=0))
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_q, mod=0, unicode="q", scancode=0))
    assert viewer.pump_events() is not False
    assert viewer._active_tab == tab and not viewer._quit
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN, mod=0, unicode="\r", scancode=0))
    viewer.pump_events()
    assert panel.editing is None and panel.scenarios[0]["name"] == "Trål halverad"
    # Esc drops an edit (and does not close the window).
    panel.start_edit(key)
    pg.event.post(pg.event.Event(pg.TEXTINPUT, text="x"))
    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE, mod=0, unicode="\x1b", scancode=0))
    viewer.pump_events()
    assert panel.scenarios[0]["name"] == "Trål halverad" and not viewer._quit


def test_a_rename_starts_with_the_name_selected_and_repeats_held_keys(viewer, digest, tmp_path,
                                                                      monkeypatch):
    pg = viewer._pg
    panel = viewer._analysis_panel
    viewer._active_tab = viewer._tabs.index("analysis")
    _finished(viewer, digest, tmp_path)
    panel.add_scenario()
    key = panel.scenarios[0]["key"]
    name = panel.scenarios[0]["name"]

    def down(k):
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=k, mod=0, unicode="", scancode=0))

    # The first key typed replaces the whole name.
    panel.start_edit(key)
    viewer._render_full()
    pg.event.post(pg.event.Event(pg.TEXTINPUT, text="Ny"))
    down(pg.K_RETURN)
    viewer.pump_events()
    assert panel.scenarios[0]["name"] == "Ny"
    # Backspace on the selection empties the field.
    panel.start_edit(key)
    down(pg.K_BACKSPACE)
    viewer.pump_events()
    assert panel.editing["text"] == "" and panel.editing["cursor"] == 0
    panel._end_edit()
    # An arrow ends the selection: Left at the start, Right at the end.
    panel.start_edit(key)
    down(pg.K_LEFT)
    pg.event.post(pg.event.Event(pg.TEXTINPUT, text="Fem "))
    down(pg.K_END)
    pg.event.post(pg.event.Event(pg.TEXTINPUT, text="!"))
    down(pg.K_RETURN)
    viewer.pump_events()
    assert panel.scenarios[0]["name"] == "Fem Ny!"
    panel.start_edit(key)
    down(pg.K_RIGHT)
    down(pg.K_BACKSPACE)
    down(pg.K_ESCAPE)
    viewer.pump_events()
    assert panel.editing is None and panel.scenarios[0]["name"] == "Fem Ny!"
    # A click in the field puts the cursor there and ends the selection.
    panel.start_edit(key)
    viewer._render_full()
    x0 = panel._edit_origin
    font = viewer._font
    pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1,
                                 pos=(x0 + font.size("Fem")[0], panel._edit_rect[1] + 4)))
    viewer.pump_events()
    assert panel.editing["cursor"] == 3 and panel.editing["anchor"] is None
    # A held Backspace repeats after the delay until its KEYUP; a key the
    # keyboard state reports up (a KEYUP lost to focus) stops it too.
    pressed = {pg.K_BACKSPACE}
    monkeypatch.setattr(pg.key, "get_pressed", lambda: _Pressed(pressed))
    down(pg.K_END)
    viewer.pump_events()
    text = panel.editing["text"]
    down(pg.K_BACKSPACE)
    viewer.pump_events()
    assert panel.editing["text"] == text[:-1] and viewer._analysis_panel.held is not None
    viewer._render_full()                           # inside the delay: no repeat
    assert panel.editing["text"] == text[:-1]
    panel.held["next"] = time.monotonic() - 2.5 * analysis_panel.REPEAT_EVERY
    viewer._render_full()
    assert panel.editing["text"] == text[:-4]
    pg.event.post(pg.event.Event(pg.KEYUP, key=pg.K_BACKSPACE, mod=0, unicode="", scancode=0))
    viewer.pump_events()
    assert panel.held is None and not viewer._quit
    down(pg.K_BACKSPACE)
    viewer.pump_events()
    pressed.clear()
    panel.held["next"] = time.monotonic() - 1.0
    viewer._render_full()
    assert panel.held is None and panel.editing["text"] == text[:-5]
    # The waiting loop wakes for the repeat, not after its 50 ms.
    pressed.add(pg.K_BACKSPACE)
    down(pg.K_BACKSPACE)
    viewer.pump_events()
    panel.held["next"] = time.monotonic() + 0.005
    t0 = time.monotonic()
    viewer._idle(50)
    assert time.monotonic() - t0 < 0.04
    # Removing the edited scenario ends the edit and the held key.
    panel.remove_scenario(key)
    assert panel.editing is None and panel.held is None
    assert name != "Ny"


class _Pressed:
    def __init__(self, keys):
        self.keys = keys

    def __getitem__(self, key):
        return key in self.keys


def test_an_older_digest_without_a_temperature_shift_is_no_difference(digest):
    old, new = copy.deepcopy(digest), copy.deepcopy(digest)
    old["run"].pop("temperature_shift", None)
    new["run"]["temperature_shift"] = 0.0
    assert rollout_analysis.settings_diff(old, new)[0] == []


def test_both_prompts_ask_for_plain_words_and_explained_ratios(digest):
    other = _variant(digest)
    for prompt in (rollout_analysis._prompt(digest, "d.json", "sv"),
                   rollout_analysis._compare_prompt(digest, other, "a.json", "b.json", "sv")):
        assert "Plain language" in prompt and "Swedish equivalents" in prompt
        assert "predation from porpoises" in prompt
        assert "(starvation loss /\n     mean biomass)" in prompt


def test_both_prompts_open_with_a_synopsis_and_the_comparison_sizes_its_difference(digest):
    analysis = rollout_analysis._prompt(digest, "d.json", "sv")
    assert 'the Swedish word for "Synopsis"' in analysis
    other = _variant(digest)
    compare = rollout_analysis._compare_prompt(digest, other, "a.json", "b.json", "sv")
    assert 'the Swedish word for "Synopsis"' in compare and "had little effect" in compare
    assert "Only the shared periods count" in compare
    size = [s for s in rollout_analysis.compare_text(digest, other) if s.startswith("Size of")]
    assert len(size) == 1 and "B/A" in size[0] and "groups differ by more than 5%" in size[0]
    # Two equal rollouts: no group moved.
    same = [s for s in rollout_analysis.compare_text(digest, copy.deepcopy(digest))
            if s.startswith("Size of")]
    assert same and "0 of " in same[0]


def test_both_prompts_name_the_bookkeeping_only_when_a_residual_is_above_the_limit(digest):
    # Section 377.8 (user): books that close are not worth a sentence.
    analysis = rollout_analysis._prompt(digest, "d.json", "sv")
    compare = rollout_analysis._compare_prompt(digest, _variant(digest), "a.json", "b.json", "sv")
    for text in (analysis, compare):
        assert "say nothing about the bookkeeping" in text
