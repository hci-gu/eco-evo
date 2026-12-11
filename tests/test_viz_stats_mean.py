"""The inference viewer's header statistics per tick or as rollout means (383).

A button beside the y button (and M) switches the lines above the heatmaps
between this tick's values and the rollout's means so far: biomass over
the rollout's ticks, the loss and diet lines as shares of the tonnes over
the rollout, mv/rs/et as the mean of the ticks. The choice is remembered;
the training viewer has no button.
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
    v._pg.mouse.set_pos((0, 0))
    return v


@pytest.fixture
def infer(monkeypatch):
    v = make_viewer("inference", monkeypatch)
    yield v
    v.close()


def field(value):
    return {f: np.full(GRID, value, dtype=np.float32) for f in FGS}


def run_ticks(v, biomass, losses, diets, moves):
    """A rollout: the start field, then one tick per entry."""
    v.begin_rollout_recording()
    v.update_biomass(field(1.0), tick=0)
    for t, (b, (shares, tonnes), (diet, intake), mv) in enumerate(
            zip(biomass, losses, diets, moves), start=1):
        v.update_biomass(field(b), tick=t)
        v.update_loss_breakdown({"planktivorous_fish": shares},
                                tonnes={"planktivorous_fish": tonnes})
        v.update_diet_breakdown({"planktivorous_fish": diet},
                                tonnes={"planktivorous_fish": intake})
        v.update_action_fracs("planktivorous_fish", mv, 100.0 - mv, 0.0)


ROLLOUT = dict(
    biomass=[1.0, 3.0],  # 16 and 48 t over 16 cells
    losses=[({"predation": 1.0}, 30.0), ({"starvation": 1.0}, 10.0)],
    diets=[({"zooplankton": 1.0}, 1.0), ({"benthivorous_fish": 1.0}, 3.0)],
    moves=[10.0, 30.0],
)


def test_the_means_weigh_the_tonnes_and_the_ticks(infer):
    run_ticks(infer, **ROLLOUT)
    tick = infer._header_stats()
    assert tick["totals"]["planktivorous_fish"] == pytest.approx(48.0)
    assert tick["loss_breakdown"]["planktivorous_fish"]["starvation"] == 1.0
    infer._toggle_stats_mean()
    mean = infer._header_stats()
    assert mean["totals"]["planktivorous_fish"] == pytest.approx(32.0)
    loss = mean["loss_breakdown"]["planktivorous_fish"]
    assert loss["predation"] == pytest.approx(0.75)   # 30 of 40 t
    assert loss["starvation"] == pytest.approx(0.25)
    diet = mean["diet_breakdown"]["planktivorous_fish"]
    assert diet["zooplankton"] == pytest.approx(0.25)  # 1 of 4 t
    assert mean["action_fracs"]["planktivorous_fish"]["move"] == pytest.approx(20.0)


def test_a_new_rollout_starts_the_means_over_and_a_warm_up_is_left_out(infer):
    infer._toggle_stats_mean()
    run_ticks(infer, **ROLLOUT)
    # The next rollout as inference.py runs it: the warm-up (ticks up to 0)
    # BEFORE begin_rollout_recording. The warm-up shows live values and
    # adds nothing; its start field already drops the last rollout's sums.
    infer.update_biomass(field(9.0), tick=-2, warmup=2)
    assert infer._header_stats()["totals"]["planktivorous_fish"] == pytest.approx(144.0)
    assert infer._acc_ticks == 0 and not infer._acc_loss
    infer.update_biomass(field(9.0), tick=-1, warmup=2)
    infer.begin_rollout_recording()
    infer.update_biomass(field(2.0), tick=0)
    infer.update_biomass(field(4.0), tick=1)
    mean = infer._header_stats()
    assert mean["totals"]["planktivorous_fish"] == pytest.approx(64.0)
    infer.update_loss_breakdown({"planktivorous_fish": {"natural": 1.0}},
                                tonnes={"planktivorous_fish": 5.0})
    loss = infer._header_stats()["loss_breakdown"]["planktivorous_fish"]
    assert loss["natural"] == pytest.approx(1.0)
    assert loss["predation"] == 0.0  # the last rollout's 30 t are gone


def test_the_button_sits_left_of_the_y_button_and_is_remembered(infer, monkeypatch):
    infer.update_biomass(field(1.0), tick=1)
    infer._render_full()
    rect = infer._stats_button_rect
    log = infer._log_button_rect
    assert rect is not None and rect[0] + rect[2] <= log[0]
    assert not infer._stats_mean
    infer._handle_click(centre(rect))
    assert infer._stats_mean
    assert saved()[pv._STATS_SETTING] is True
    # Calm: the toggle moves no control.
    infer._render_full()
    assert infer._stats_button_rect == rect and infer._log_button_rect == log
    v = make_viewer("inference", monkeypatch)
    try:
        assert v._stats_mean
    finally:
        v.close()
    infer._handle_key(infer._pg.K_m)
    assert not infer._stats_mean
    assert saved()[pv._STATS_SETTING] is False


def test_a_continued_world_keeps_its_means(infer):
    # An impact change without restart: the film and the sums go on.
    infer._toggle_stats_mean()
    run_ticks(infer, **ROLLOUT)
    infer.end_rollout_recording()
    infer.resume_rollout_recording()
    infer.update_biomass(field(5.0), tick=3)
    assert infer._header_stats()["totals"]["planktivorous_fish"] == pytest.approx(48.0)


def test_a_replayed_frame_shows_the_means_up_to_its_own_tick(infer):
    infer._toggle_stats_mean()
    run_ticks(infer, **ROLLOUT)
    infer.end_rollout_recording()
    frames = infer._current_rollout
    assert frames, "the rollout was not recorded"
    first = [f for f in frames if f["tick"] == 1][0]
    saved_state = infer._swap_in_frame(first)
    try:
        assert infer._header_stats()["totals"]["planktivorous_fish"] == pytest.approx(16.0)
    finally:
        infer._swap_out_frame(saved_state)
    assert infer._header_stats()["totals"]["planktivorous_fish"] == pytest.approx(32.0)


def test_the_mean_view_draws_in_every_language(infer):
    infer._toggle_stats_mean()
    run_ticks(infer, **ROLLOUT)
    for code in ("en", "sv", "it"):
        infer._lang = code
        infer._render_full()


def test_the_training_viewer_has_no_button(monkeypatch):
    pv._save_settings(**{pv._STATS_SETTING: True})
    v = make_viewer("train", monkeypatch)
    try:
        assert not v._stats_mean
        v.update_biomass(field(1.0), tick=1)
        v._render_full()
        assert v._stats_button_rect is None
        v._handle_key(v._pg.K_m)
        assert not v._stats_mean
    finally:
        v.close()
