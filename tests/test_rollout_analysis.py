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
