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

def test_the_floor_is_the_smallest_value_or_a_decade_under_it_with_a_zero():
    assert pv._log_axis_range(np.array([50.0, 200.0])) == (50.0, 200.0)
    lo, hi = pv._log_axis_range(np.array([0.0, 50.0, 200.0]))
    assert (lo, hi) == pytest.approx((5.0, 200.0))
    # Never under 0.01 % of start, whatever the data.
    lo, _hi = pv._log_axis_range(np.array([1e-6, 100.0]))
    assert lo == pytest.approx(pv._LOG_FLOOR_PCT)
    lo, _hi = pv._log_axis_range(np.array([0.0, 0.015, 100.0]))
    assert lo == pytest.approx(pv._LOG_FLOOR_PCT)
    assert pv._log_axis_range(np.array([np.nan])) is None


def test_the_pinned_display_max_is_the_top():
    assert pv._log_axis_range(np.array([50.0, 200.0]), 300.0) == (50.0, 300.0)
    lo, hi = pv._log_axis_range(np.array([50.0, 200.0]), 10.0)
    assert hi == 10.0 and lo < hi


def test_a_flat_window_still_gets_a_few_labels():
    lo, hi = pv._log_axis_range(np.array([100.0, 100.0]))
    assert np.log10(hi) - np.log10(lo) == pytest.approx(pv._LOG_MIN_SPAN)
    assert lo < 100.0 < hi
    assert len(pv._log_ticks(lo, hi)) >= 3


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
    # Every window the axis can have (at least _LOG_MIN_SPAN decades).
    for lo in np.geomspace(0.01, 5000.0, 157):
        hi = lo * 10.0 ** pv._LOG_MIN_SPAN
        assert len(pv._log_ticks(lo, hi)) >= 3, lo


def test_labels_are_plain_decimals_in_real_units():
    assert [pv._log_label(v) for v in (0.01, 0.02, 0.5, 1.0, 20.0, 1000.0)] \
        == ["0.01", "0.02", "0.5", "1", "20", "1000"]
    assert pv._log_value_labels([1500.0, 0.03125, 0.0, 12.34]) \
        == ["1500", "0.0312", "0", "12.3"]


# ---- the training viewer is unchanged --------------------------------------

def test_the_training_viewer_has_no_button_and_keeps_its_r(train):
    assert train._log_button_rect is None
    assert train._plot_scale("biomass") == "linear"
    train._handle_key(train._pg.K_r)
    assert train._log_plot
    assert train._plot_scale("biomass") == "linear"
    assert train._plot_scale("viability") == "linear"
    assert train._plot_scale("energy") == "symlog"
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
    assert infer._plot_scale("energy") == "log"
    for tab in ("move", "rest", "eat", "predation", "starvation", "impacts",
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


def test_an_extinct_group_lies_on_the_floor_a_decade_under_the_rest(infer, monkeypatch):
    for step in range(20):
        infer.update_series("biomass", FGS[0], max(0.0, 100.0 - 10.0 * step), step)
        infer.update_series("biomass", FGS[1], 100.0 + 10.0 * step, step)
        infer.update_series("biomass", FGS[2], 50.0, step)
    infer._active_tab = infer._tabs.index("biomass")
    infer._log_plot = True
    got = _capture_axis(monkeypatch)
    infer._render_full()
    lo, hi = got[-1]
    assert lo == pytest.approx(1.0)      # smallest positive 10 %, / 10
    assert hi == pytest.approx(290.0)
    # The pinned display max is the top.
    infer._set_biomass_display_scale(5.0)
    infer._render_full()
    assert got[-1][1] == pytest.approx(500.0)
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
    recs = [{"iter": i, "ratio": {"a": 1.0 - 0.1 * i}, "energy_ratio": {"a": 0.9},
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
