"""Ecosystem score per simulated year (section 369)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.diagnostics import ecosystem_score as es  # noqa: E402


def test_the_three_indices_differ_on_one_gain_and_one_loss():
    s = es.score({"a": 3.0, "b": 0.3, "c": 1.0, "d": 1.0})
    # LPI: gains offset losses, (3 * 0.3) ** (1/4).
    assert s["lpi"] == pytest.approx(0.9 ** 0.25)
    # MSA: only losses count.
    assert s["msa"] == pytest.approx((1 + 0.3 + 1 + 1) / 4)
    # EQR: one out, all out.
    assert s["eqr"] == pytest.approx(0.3)
    assert s["worst"] == "b" and s["eqr_class"] == "poor"


def test_an_extinct_group_enters_the_lpi_at_its_floor():
    s = es.score({"a": 0.0, "b": 1.0})
    assert s["lpi"] == pytest.approx(math.sqrt(es.LPI_FLOOR))
    assert s["eqr"] == 0.0 and s["eqr_class"] == "bad"
    assert es.score({}) is None


@pytest.mark.parametrize("value,cls", [(1.0, "high"), (0.8, "high"), (0.79, "good"),
                                       (0.6, "good"), (0.5, "moderate"),
                                       (0.2, "poor"), (0.19, "bad"), (0.0, "bad")])
def test_equidistant_classes(value, cls):
    assert es.eqr_class(value) == cls


def test_years_against_year_one_and_the_running_year_against_the_same_days():
    tpy = 4
    sc = es.YearlyScore(tpy, ["a", "b", "x"])
    # a: seasonal 1, 3, 1, 3 in year 1; halved in year 2. b flat 2 -> 4.
    seq_a = [1, 3, 1, 3, 0.5, 1.5]
    seq_b = [2, 2, 2, 2, 4, 4]
    for step, (a, b) in enumerate(zip(seq_a, seq_b)):
        sc.add(step, {"a": a, "b": b, "x": 5.0 if step < 4 else 10.0})
    pts = sc.points()
    assert [p["year"] for p in pts] == [1, 2]
    y1, y2 = pts
    assert y1["complete"] and y1["ratios"] == {"a": 1.0, "b": 1.0, "x": 1.0}
    assert y1["first_step"] == 0 and y1["last_step"] == 3
    # Running year 2 (2 ticks): against year 1's first 2 ticks.
    assert not y2["complete"] and y2["ticks"] == 2
    assert y2["ratios"]["a"] == pytest.approx(0.5)
    assert y2["ratios"]["b"] == pytest.approx(2.0)
    assert y2["ratios"]["x"] == pytest.approx(2.0)
    assert y2["score"]["n"] == 3
    assert y2["score"]["eqr"] == pytest.approx(0.5)
    # Year 2 complete: against the whole of year 1.
    for step in (6, 7):
        sc.add(step, {"a": 0.5 * seq_a[step - 4], "b": 4, "x": 10.0})
    sc.add(8, {"a": 1, "b": 2, "x": 5.0})
    pts = sc.points()
    assert pts[1]["complete"] and pts[1]["ratios"]["a"] == pytest.approx(0.5)
    assert pts[2]["year"] == 3 and pts[2]["ticks"] == 1


def test_a_group_absent_from_the_reference_is_not_scored():
    sc = es.YearlyScore(2, ["a", "b"])
    for step in range(3):
        sc.add(step, {"a": 1.0, "b": 0.0 if step < 2 else 1.0})
    assert set(sc.points()[1]["ratios"]) == {"a"}


# ---- the viewer's panel ---------------------------------------------------------

import numpy as np  # noqa: E402

GRID = (4, 4)
FGS = ["benthivorous_fish", "planktivorous_fish", "mackerel"]


def make_viewer(mode, monkeypatch, tmp_path):
    from lib.viz import pygame_viz as pv
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("MARELD_VIEWER_SETTINGS", str(tmp_path / "viewer.json"))
    v = pv.LiveVisualizer(fg_ids=FGS, grid_shape=GRID, mode=mode, plot_fg_ids=FGS)
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v.update_biomass({f: np.ones(GRID, dtype=np.float32) for f in FGS}, tick=1)
    v._pg.mouse.set_pos((0, 0))
    for step in range(30):
        for f in FGS:
            v.update_series("biomass", f, 100.0, step)
    return v


def _points(tpy=10, years=3.5):
    sc = es.YearlyScore(tpy, FGS)
    for step in range(int(years * tpy)):
        sc.add(step, {"benthivorous_fish": 1.0 - 0.02 * step,
                      "planktivorous_fish": 1.0 + 0.1 * step, "mackerel": 1.0})
    return sc.points()


@pytest.mark.parametrize("mode", ["train", "inference"])
def test_no_panel_unless_inference_py_asks(mode, monkeypatch, tmp_path):
    v = make_viewer(mode, monkeypatch, tmp_path)
    try:
        v._render_full()
        before = v._plot_area_rect
        v.update_score(_points())
        v._render_full()
        assert v._score_rect is None and v._score_points == []
        assert v._plot_area_rect == before
    finally:
        v.close()


def test_the_panel_is_reserved_before_the_first_point_and_stays(monkeypatch, tmp_path):
    v = make_viewer("inference", monkeypatch, tmp_path)
    try:
        v._render_full()
        no_panel = v._plot_area_rect
        v.set_score_panel(True)
        v._render_full()
        empty = (v._plot_area_rect, v._score_rect)
        assert v._score_rect is not None
        assert empty[0][3] < no_panel[3]
        save, live = v._save_plot_button_rect, v._live_button_rect
        v.update_score(_points())
        v._render_full()
        assert (v._plot_area_rect, v._score_rect) == empty
        assert (v._save_plot_button_rect, v._live_button_rect) == (save, live)
        # The score sits under the plot, the save button under the score.
        px, py, pw, ph = v._plot_area_rect
        sx, sy, sw, sh = v._score_rect
        assert sy > py + ph and sx == px and sw == pw
        if save is not None:
            assert save[1] >= sy + sh
        # Hover: the year's box draws.
        v._pg.mouse.set_pos((sx + sw // 2, sy + sh // 2))
        v._render_full()
        # A new rollout scores from its own year 1.
        v.begin_rollout_recording()
        assert v._score_points == [] and v._score_top == 1.0
    finally:
        v.close()


def test_the_y_top_follows_the_largest_lpi_up_only(monkeypatch, tmp_path):
    v = make_viewer("inference", monkeypatch, tmp_path)
    try:
        v.set_score_panel(True)
        v.update_score(_points())
        top = v._score_top
        lpi = max(p["score"]["lpi"] for p in _points())
        assert top >= lpi and top - lpi < 0.25 and top % 0.25 == 0
        # Just over 1: the axis stays at 1.
        v.begin_rollout_recording()
        v.update_score([{"score": {"lpi": 1.01}}])
        assert v._score_top == 1.0
        v.update_score(_points(years=1.2))
        assert v._score_top == top
    finally:
        v.close()


def test_run_inference_feeds_the_panel(monkeypatch):
    sys.path.insert(0, str(ROOT / "tests"))
    from inference import run_inference
    from lib.world import tick_time
    from test_inference_live_change import FakeViz, _trained, _world
    monkeypatch.setattr(tick_time, "ticks_per_year", lambda hours=None: 2)

    class ScoreViz(FakeViz):
        def __init__(self):
            super().__init__()
            self._score_on = True
            self.pushed = []

        def update_score(self, points):
            self.pushed.append(points)

    env = _world()
    policies, mean, var = _trained(env)
    viz = ScoreViz()
    history = run_inference(env, policies, mean, var, 5, verbose=False, viz=viz,
                            base_impact_maps={})
    assert len(viz.pushed) == 5
    last = viz.pushed[-1]
    assert [p["year"] for p in last] == [1, 2, 3]
    assert [p["complete"] for p in last] == [True, True, False]
    # Every group present in year 1 is scored, open pools and migrating
    # groups too (section 369.7).
    year2 = last[1]
    assert set(year2["ratios"]) == {f for f, h in history.items() if h[0] + h[1] > 0}
    from lib.environments.ecosystem_env import open_pool
    assert set(open_pool.outside_groups(env)) & set(year2["ratios"])
    ref = {f: (h[0] + h[1]) / 2 for f, h in history.items()}
    for f, r in year2["ratios"].items():
        assert r == pytest.approx(((history[f][2] + history[f][3]) / 2) / ref[f])


def test_pointer_motion_over_the_panel_repaints_its_box(monkeypatch, tmp_path):
    v = make_viewer("inference", monkeypatch, tmp_path)
    try:
        v.set_score_panel(True)
        v.update_score(_points())
        v._render_full()
        sx, sy, sw, sh = v._score_rect
        pg = v._pg
        pg.event.post(pg.event.Event(pg.MOUSEMOTION, pos=(sx + sw // 2, sy + sh // 2),
                                     rel=(1, 1), buttons=(0, 0, 0)))
        v.pump_events()
        assert v._plot_hover
    finally:
        v.close()


# ---- the HTML export -----------------------------------------------------------

def _bh():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_bh_score", ROOT / "tools" / "biomass_html.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recs(n=40):
    return [{"iter": i, "ratio": {"a": 1.0 - 0.01 * i}, "move_frac": {"a": 10.0}}
            for i in range(n)]


def test_the_inference_page_carries_the_score_panel():
    bh = _bh()
    pts = _points()
    page = bh._build_html("/tmp/run", _recs(), mode="inference", score_points=pts)
    assert '<div id="score"></div>' in page and "function syncScore()" in page
    fig = bh._score_figure(pts)
    done = [p for p in pts if p["complete"]]
    # One step per closed year (two x per year, x = step + 1), the
    # running year dashed, five class bands and the 1 line.
    msa = next(t for t in fig["traces"] if t["name"] == "MSA")
    assert msa["x"][:2] == [done[0]["first_step"] + 1, done[0]["last_step"] + 2]
    assert len(msa["x"]) == 2 * len(done)
    assert any(t["line"].get("dash") == "dash" for t in fig["traces"])
    assert len(fig["shapes"]) == 6 and fig["ticks"][0] == 0.0
    # No scored year, the training page, or no points: no panel.
    for page in (bh._build_html("/tmp/run", _recs(), mode="inference"),
                 bh._build_html("/tmp/run", _recs(), mode="inference", score_points=[]),
                 bh._build_html("/tmp/run", _recs(), mode="train", score_points=pts)):
        assert 'id="score"' not in page
    assert bh._build_html("/tmp/run", _recs(), mode="train", score_points=pts) \
        == bh._build_html("/tmp/run", _recs(), mode="train")


def test_the_html_log_axis_is_the_viewers_static_one():
    bh = _bh()
    page = bh._build_html("/tmp/run", _recs(), mode="inference", y_log=True)
    assert "const FLOOR = 0.01;" in page and "const MIN_TOP = 10.0;" in page
    assert "function logAxis(traces)" in page and "logFloor" not in page


def test_the_viewers_save_button_writes_the_score(monkeypatch, tmp_path):
    v = make_viewer("inference", monkeypatch, tmp_path)
    try:
        out = tmp_path / "inferenceplot.html"
        monkeypatch.setattr(v, "_ask_save_path", lambda name: str(out))
        v.set_score_panel(True)
        v.update_score(_points())
        v._save_inference_plot_html()
        assert '<div id="score"></div>' in out.read_text()
        # Panel off: the page as before.
        v._score_on = False
        v._save_inference_plot_html()
        assert 'id="score"' not in out.read_text()
    finally:
        v.close()


@pytest.mark.parametrize("lang", ["en", "sv", "it"])
def test_each_index_key_has_its_help_box(lang, monkeypatch, tmp_path):
    from lib.viz import i18n
    from lib.viz import pygame_viz as pv
    v = make_viewer("inference", monkeypatch, tmp_path)
    try:
        v._lang = lang
        v.set_score_panel(True)
        v.update_score(_points())
        v._render_full()
        keys = [k for _r, k in v._score_key_rects]
        assert keys == ["msa", "lpi", "eqr"]
        if lang != "en":
            for k in keys:
                for t in pv._SCORE_HELP[k] + (pv._SCORE_HELP_COMMON,):
                    assert t in i18n.CATALOG[lang], t
        # Every key whole, side by side, from the plot's left edge on.
        px, _py, pw, _ph = v._plot_area_rect
        rects = [r for r, _k in v._score_key_rects]
        assert rects[0][0] >= px
        assert all(a[0] + a[2] <= b[0] for a, b in zip(rects, rects[1:]))
        assert rects[-1][0] + rects[-1][2] <= v._screen.get_width()
        drawn = []
        monkeypatch.setattr(v, "_draw_tooltip_box",
                            lambda lines, *a, **kw: drawn.append((lines, kw)))
        x, y, w, h = v._score_key_rects[2][0]
        v._pg.mouse.set_pos((x + w // 2, y + h // 2))
        v._render_full()
        lines, kw = drawn[-1]
        texts = [e[0] for e in lines if e is not None]
        assert texts[0].startswith("EQR")
        # Wrapped to the plot panel the box is held in.
        room = max(120, kw["clamp_rect"][2] - 16)
        assert all(v._font.size(t)[0] <= room for t in texts if " " in t)
        # The pointer over a key repaints (the hover gate).
        pg = v._pg
        pg.event.post(pg.event.Event(pg.MOUSEMOTION, pos=(x + 2, y + 2),
                                     rel=(1, 1), buttons=(0, 0, 0)))
        v.pump_events()
        assert v._plot_hover
    finally:
        v.close()
