"""The inference viewer's log y axis (section 365).

The inference viewer has a true log10 axis in % of start on its biomass
and energy tabs, a "y: lin / log" button in the status bar (and R), and
remembers the choice. The training viewer is unchanged: R keeps the
signed log10 form on every tab but biomass and viability, no button, no
saved key.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.viz import pygame_viz as pv  # noqa: E402

GRID = (4, 4)
FGS = ["benthivorous_fish", "planktivorous_fish", "zooplankton"]


def centre(rect):
    x, y, w, h = rect
    return (x + w // 2, y + h // 2)


def saved():
    try:
        with open(os.environ["MARELD_VIEWER_SETTINGS"], encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return {}


def make_viewer(mode, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    v = pv.LiveVisualizer(fg_ids=FGS, grid_shape=GRID, mode=mode,
                          plot_fg_ids=FGS)
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v.update_biomass({f: np.ones(GRID, dtype=np.float32) for f in FGS}, tick=1)
    v._pg.mouse.set_pos((0, 0))
    return v


@pytest.fixture
def infer(monkeypatch):
    v = make_viewer("inference", monkeypatch)
    v._render_full()
    yield v
    v.close()


@pytest.fixture
def train(monkeypatch):
    v = make_viewer("train", monkeypatch)
    v._render_full()
    yield v
    v.close()


# ---- the axis helpers ------------------------------------------------------

def test_the_axis_is_static_from_the_floor_to_a_whole_decade():
    # Section 368: the floor is fixed, the top a whole decade, at least
    # _LOG_MIN_TOP_PCT, whatever the data inside it.
    for run_max in (0.0, 50.0, 200.0, 999.0, 1000.0, np.nan):
        assert pv._log_axis_range(run_max) == pytest.approx(
            (pv._LOG_FLOOR_PCT, pv._LOG_MIN_TOP_PCT))
    assert pv._log_axis_range(1000.5) == pytest.approx((pv._LOG_FLOOR_PCT, 1e4))
    assert pv._log_axis_range(23000.0) == pytest.approx((pv._LOG_FLOOR_PCT, 1e5))
    assert pv._log_ticks(*pv._log_axis_range(300.0)) == pytest.approx(
        [1.0, 10.0, 100.0, 1000.0])


def test_zero_lies_on_the_zero_row_under_the_floor():
    ymin, ymax = 1.0, 3.0                       # 10 % .. 1000 %
    y = pv._log_plot_y(np.array([1000.0, 10.0, 1e-3, 0.0, -1.0]),
                       ymin, ymax, 100.0, 200.0)
    floor = 100.0 + 200.0 - pv._LOG_ZERO_ROW_PX
    assert y[0] == pytest.approx(100.0)          # top
    assert y[1] == pytest.approx(floor)          # floor
    assert y[2] == pytest.approx(floor)          # under the floor: on it
    assert y[3] == pytest.approx(300.0)          # zero: the 0 row
    assert y[4] == pytest.approx(300.0)


def test_the_pinned_display_max_is_the_top():
    assert pv._log_axis_range(200.0, 300.0) == (pv._LOG_FLOOR_PCT, 300.0)
    lo, hi = pv._log_axis_range(5000.0, 10.0)
    assert hi == 10.0 and lo == pv._LOG_FLOOR_PCT


def test_gridlines_at_decades_then_2_and_5():
    assert pv._log_ticks(0.01, 1000.0) == pytest.approx(
        [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    assert pv._log_ticks(5.0, 200.0) == pytest.approx(
        [5.0, 10.0, 20.0, 50.0, 100.0, 200.0])


def test_a_window_inside_one_step_gets_round_linear_labels():
    # No 1..9 x 10^k lies between 100 and 200: the common biomass window.
    assert pv._log_ticks(105.0, 290.0) == pytest.approx([150.0, 200.0, 250.0])
    assert pv._log_ticks(120.0, 180.0) == pytest.approx(
        [120.0, 140.0, 160.0, 180.0])
    assert [pv._log_label(v) for v in pv._log_ticks(0.012, 0.019)] \
        == ["0.012", "0.014", "0.016", "0.018"]
    # Any window of at least 0.3 decades.
    for lo in np.geomspace(0.01, 5000.0, 157):
        hi = lo * 10.0 ** 0.3
        assert len(pv._log_ticks(lo, hi)) >= 3, lo


def test_labels_are_plain_decimals_in_real_units():
    assert [pv._log_label(v) for v in (0.01, 0.02, 0.5, 1.0, 20.0, 1000.0)] \
        == ["0.01", "0.02", "0.5", "1", "20", "1000"]
    assert pv._log_value_labels([1500.0, 0.03125, 0.0, 12.34]) \
        == ["1500", "0.0312", "0", "12.3"]


def test_the_inference_log_axis_reads_as_multiples_of_the_start():
    # Section 378: % of start -> x0.1, x1, x10; zero (extinct) is x0.
    assert pv._factor_labels([1.0, 10.0, 100.0, 1000.0, 0.0]) \
        == ["x0.01", "x0.1", "x1", "x10", "x0"]
    assert pv._factor_labels([150.0, 0.03125, 1234.0]) == ["x1.5", "x0.000313", "x12.3"]


# ---- the training viewer is unchanged --------------------------------------

def test_the_training_viewer_has_no_button_and_keeps_its_r(train):
    assert train._log_button_rect is None
    assert train._plot_scale("biomass") == "linear"
    train._handle_key(train._pg.K_r)
    assert train._log_plot
    assert train._plot_scale("biomass") == "linear"
    assert train._plot_scale("viability") == "linear"
    assert train._plot_scale("fill") == "linear"      # section 379
    assert train._plot_scale("move") == "symlog"
    assert train._plot_scale("reward") == "symlog"
    train._render_full()
    assert train._log_button_rect is None
    assert pv._LOG_SETTING not in saved()


def test_the_training_viewer_ignores_the_saved_choice(monkeypatch):
    pv._save_settings(**{pv._LOG_SETTING: True})
    v = make_viewer("train", monkeypatch)
    try:
        assert not v._log_plot
    finally:
        v.close()


# ---- the inference viewer ----------------------------------------------------

def test_the_button_toggles_the_ratio_tabs_and_is_remembered(infer, monkeypatch):
    assert not infer._log_plot
    rect = infer._log_button_rect
    norm = infer._hm_norm_button_rect
    assert rect is not None
    infer._handle_click(centre(rect))
    assert infer._log_plot
    assert saved()[pv._LOG_SETTING] is True
    assert infer._plot_scale("biomass") == "log"
    for tab in ("fill", "move", "rest", "eat", "predation", "starvation", "impacts",
                "natural"):
        assert infer._plot_scale(tab) == "linear"
    # Calm: the toggle moves no control.
    infer._render_full()
    assert infer._log_button_rect == rect
    assert infer._hm_norm_button_rect == norm
    v = make_viewer("inference", monkeypatch)
    try:
        assert v._log_plot
    finally:
        v.close()
    infer._handle_key(infer._pg.K_r)
    assert not infer._log_plot
    assert saved()[pv._LOG_SETTING] is False


def _capture_axis(monkeypatch):
    got = []
    real = pv._log_ticks

    def spy(lo, hi):
        got.append((lo, hi))
        return real(lo, hi)
    monkeypatch.setattr(pv, "_log_ticks", spy)
    return got


def test_the_rendered_axis_stays_put(infer, monkeypatch):
    for step in range(20):
        infer.update_series("biomass", FGS[0], max(0.0, 100.0 - 10.0 * step), step)
        infer.update_series("biomass", FGS[1], 100.0 + 40.0 * step, step)
        infer.update_series("biomass", FGS[2], 50.0, step)
    infer._active_tab = infer._tabs.index("biomass")
    infer._log_plot = True
    got = _capture_axis(monkeypatch)
    infer._render_full()
    # The planktivores' 860 % peak: floor 0.01 %, top 1000 %.
    assert got[-1] == pytest.approx((pv._LOG_FLOOR_PCT, 1000.0))
    # Neither a hidden group nor the scroll window moves it.
    infer._plot_enabled[FGS[1]] = False
    infer._render_full()
    assert got[-1] == pytest.approx((pv._LOG_FLOOR_PCT, 1000.0))
    infer._plot_enabled[FGS[1]] = True
    infer._plot_window_width = 5
    infer._plot_scroll_offset = 0.0
    infer._render_full()
    assert got[-1] == pytest.approx((pv._LOG_FLOOR_PCT, 1000.0))
    # A new decade reached: one step up.
    infer.update_series("biomass", FGS[1], 1500.0, 20)
    infer._render_full()
    assert got[-1] == pytest.approx((pv._LOG_FLOOR_PCT, 1e4))
    # The pinned display max is the top.
    infer._set_biomass_display_scale(5.0)
    infer._render_full()
    assert got[-1] == pytest.approx((pv._LOG_FLOOR_PCT, 500.0))
    # Linear again: no log axis drawn.
    infer._log_plot = False
    n = len(got)
    infer._render_full()
    assert len(got) == n


def test_the_share_tabs_stay_linear_in_log_mode(infer, monkeypatch):
    for step in range(5):
        infer.update_series("move", FGS[0], 10.0 * step, step)
    infer._active_tab = infer._tabs.index("move")
    infer._log_plot = True
    got = _capture_axis(monkeypatch)
    infer._render_full()
    assert got == []


# ---- the HTML export ---------------------------------------------------------

def _build(mode, **kw):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_bh_log", ROOT / "tools" / "biomass_html.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    recs = [{"iter": i, "ratio": {"a": 1.0 - 0.1 * i}, "fill": {"a": 0.9},
             "move_frac": {"a": 10.0}} for i in range(11)]
    return mod._build_html("/tmp/run", recs, mode=mode, **kw)


def test_the_inference_page_has_the_switch_and_the_training_page_not():
    page = _build("inference", y_log=True)
    assert 'logBtn.id = "ylog"' in page and '"y_log": true' in page
    assert '"log_capable": true' in page and '"log_capable": false' in page
    assert '"y_log": false' in _build("inference")
    train = _build("train", y_log=True)
    assert "#ylog" not in train and "log_capable" not in train
    assert train == _build("train")


class _FontSpy:
    """Records every text the plot renders, delegating to the real font."""

    def __init__(self, font):
        self.font = font
        self.texts = []

    def render(self, text, *a, **k):
        self.texts.append(text)
        return self.font.render(text, *a, **k)

    def __getattr__(self, name):
        return getattr(self.font, name)


@pytest.mark.parametrize("values", [(50.0, 200.0), (0.0, 100.0), (100.0, 100.0)])
def test_the_log_axis_always_shows_zero(infer, values):
    for step in range(5):
        for fid, value in zip(FGS, values):
            infer.update_series("biomass", fid, value, step)
    infer._active_tab = infer._tabs.index("biomass")
    infer._log_plot = True
    spy = _FontSpy(infer._font)
    infer._font = spy
    try:
        infer._render_full()
    finally:
        infer._font = spy.font
    assert "0" in spy.texts
