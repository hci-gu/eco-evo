"""The warm-up keeps a live viewer answering.

The warm-up (section 274) runs on the viewer's thread in inference.py and
in the training viewer's probe; without its events drained the window
stopped answering until the warm-up was done. ``settle(..., pump=)`` calls
the pump after every CPU tick and while the tensor engine computes, the
viewer pump shows the progress in the status row, and an explicit False
from it stops the warm-up early (inference.py: window closed, or a control
that restarts the rollout).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.runners.warmup import clear_viewer_pump, settle, viewer_pump
from test_warmup_reanchor import _env, _policies, _total


class _Viewer:
    """The part of LiveVisualizer the pump uses."""

    def __init__(self):
        self.pumps = 0
        self.status = {}
        self.shown = []

    def pump_events(self):
        self.pumps += 1
        return True

    def update_status(self, **kw):
        for key, value in kw.items():
            if value is None:
                self.status.pop(key, None)
            else:
                self.status[key] = value
                self.shown.append(value)


def test_the_cpu_warmup_pumps_every_tick_and_shows_its_progress():
    env, viewer = _env(), _Viewer()
    assert settle(env, 6, seed=5, policies=_policies(env), pump=viewer_pump(viewer)) is True
    assert viewer.pumps == 6
    assert viewer.shown[-1] == {"done": 6, "ticks": 6}
    done = [entry["done"] for entry in viewer.shown]
    assert done == sorted(done)
    clear_viewer_pump(viewer)
    assert "warmup" not in viewer.status


def test_pumping_leaves_the_settled_world_unchanged():
    a, b = _env(), _env()
    policies = _policies(a)
    settle(a, 6, seed=5, policies=policies)
    settle(b, 6, seed=5, policies=policies, pump=viewer_pump(_Viewer()))
    for fid in a.fgs:
        np.testing.assert_array_equal(a.fgs[fid].biomass, b.fgs[fid].biomass, err_msg=fid)


def test_a_stop_ends_the_warmup_early_and_still_finishes_the_world():
    env, viewer = _env(), _Viewer()
    day = int(env.light_start)
    stop_after = 2
    completed = settle(env, 10, seed=5, policies=_policies(env),
                       pump=viewer_pump(viewer, stop=lambda: viewer.pumps >= stop_after))
    assert completed is False
    assert viewer.pumps == stop_after
    # Finished as a warm-up of the ticks run: tick 0 on that day.
    assert env.tick_count == 0
    assert int(env.light_start) == (day + stop_after) % env.light_period


def test_no_viewer_gives_no_pump():
    assert viewer_pump(None) is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="NVIDIA GPU required"))])
def test_the_tensor_warmup_pumps_while_it_computes(device):
    env, viewer = _env(), _Viewer()
    start = {f: _total(env.fgs[f]) for f in env.fgs}
    assert settle(env, 8, seed=5, policies=_policies(env), engine="gpu", device=device,
                  pump=viewer_pump(viewer)) is True
    assert viewer.pumps >= 1
    assert env.tick_count == 0
    assert all(np.isfinite(_total(env.fgs[f])) for f in start)


def test_the_status_row_drops_an_entry_set_to_none():
    from lib.viz.pygame_viz import LiveVisualizer
    viz = LiveVisualizer.__new__(LiveVisualizer)
    viz.enabled, viz._status, viz._dirty = True, {"gen": 1}, False
    viz.update_status(warmup=40)
    assert viz._status == {"gen": 1, "warmup": 40}
    viz.update_status(warmup=None)
    assert viz._status == {"gen": 1}


# ---- Section 326: the recorded world's warm-up in the heatmaps -------------

class _FrameViewer(_Viewer):
    """A viewer that also takes warm-up frames and paces them."""

    def __init__(self):
        super().__init__()
        self.frames = []
        self.paced = 0

    def update_biomass(self, fgs, tick, extra=None, warmup=None):
        self.frames.append((int(tick), warmup,
                            {f: float(np.asarray(fg.biomass, dtype=np.float64).sum())
                             for f, fg in fgs.items()}))

    def pace_rollout(self):
        self.paced += 1
        return True


def test_a_viewer_without_a_world_gets_no_frames():
    env, viewer = _env(), _FrameViewer()
    settle(env, 4, seed=5, policies=_policies(env), pump=viewer_pump(viewer))
    assert viewer.frames == [] and viewer.paced == 0


def test_the_cpu_warmup_shows_every_tick_counting_up_to_zero():
    env, viewer = _env(), _FrameViewer()
    policies = _policies(env)
    pump = viewer_pump(viewer, env=env)
    pump(0, 6)
    assert settle(env, 6, seed=5, policies=policies, pump=pump, live=True) is True
    assert [t for t, _w, _b in viewer.frames] == [-6, -5, -4, -3, -2, -1, 0]
    assert all(w == 6 for _t, w, _b in viewer.frames)
    assert viewer.paced == 7
    # Each frame is the world at that tick: the start field first.
    assert viewer.frames[0][2] != viewer.frames[-1][2]


def test_showing_the_warmup_leaves_the_settled_world_unchanged():
    a, b = _env(), _env()
    policies = _policies(a)
    settle(a, 6, seed=5, policies=policies)
    viewer = _FrameViewer()
    pump = viewer_pump(viewer, env=b)
    pump(0, 6)
    settle(b, 6, seed=5, policies=policies, pump=pump, live=True)
    for fid in a.fgs:
        np.testing.assert_array_equal(a.fgs[fid].biomass, b.fgs[fid].biomass, err_msg=fid)
        np.testing.assert_array_equal(a.fgs[fid].energy_reserve, b.fgs[fid].energy_reserve,
                                      err_msg=fid)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="NVIDIA GPU required"))])
def test_the_tensor_warmup_shows_each_tick_and_reaches_the_same_world(device):
    a, b = _env(), _env()
    policies = _policies(a)
    settle(a, 8, seed=5, policies=policies, engine="gpu", device=device)
    viewer = _FrameViewer()
    pump = viewer_pump(viewer, env=b)
    pump(0, 8)
    assert settle(b, 8, seed=5, policies=policies, engine="gpu", device=device,
                  pump=pump, live=True) is True
    assert [t for t, _w, _b in viewer.frames] == list(range(-8, 1))
    # The frames are the world as it ran: the CPU totals of the same ticks.
    assert viewer.frames[1][2] != viewer.frames[0][2]
    for fid in a.fgs:
        np.testing.assert_allclose(a.fgs[fid].biomass, b.fgs[fid].biomass,
                                   rtol=1e-6, atol=1e-9, err_msg=fid)


def test_a_baseline_world_is_named_in_the_status_row():
    env, viewer = _env(), _Viewer()
    settle(env, 3, seed=5, policies=_policies(env), pump=viewer_pump(viewer, baseline=(2, 8)))
    assert viewer.shown[-1] == {"done": 3, "ticks": 3, "baseline": (2, 8)}


def test_the_viewers_calendar_follows_the_rebased_clock():
    """The viewer reads the date off the FGs' params['daylight']; after a
    warm-up it stood at the world's start, the warm-up's length early."""
    from lib.world import daylight
    env = _env()
    start = int(env.light_start)
    settle(env, 10, seed=5, policies=_policies(env))
    assert int(env.light_start) == (start + 10) % env.light_period
    assert int(env.daylight["start_tick"]) == int(env.light_start)
    for fid, fg in env.fgs.items():
        cfg = fg.params.get("daylight")
        if cfg:
            assert daylight.calendar_at(cfg, 0)["year_tick"] == int(env.light_start), fid


def test_the_viewer_shows_warmup_frames_live_and_keeps_them_out_of_the_film(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    from lib.viz.pygame_viz import LiveVisualizer
    grid = (3, 3)
    v = LiveVisualizer(fg_ids=["a"], grid_shape=grid, mode="inference")
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v._lang = "en"
    try:
        field = {"a": np.full(grid, 2.0, dtype=np.float32)}
        v.begin_rollout_recording()
        v.update_biomass(field, tick=0)
        v.update_biomass(field, tick=1)
        v.end_rollout_recording()
        n_film = len(v._current_rollout)
        v._playback_mode, v._playback_idx = "paused", 0
        assert not v._film_locked
        v.update_biomass({"a": np.full(grid, 5.0, dtype=np.float32)}, tick=-8, warmup=8)
        assert v._film_locked and v._b0["a"] == pytest.approx(45.0)
        assert v._sim_time_label() == "-0 y 2 d"
        v.update_biomass(field, tick=-4, warmup=8)
        assert v._b0["a"] == pytest.approx(45.0)      # the start field stays the reference
        assert len(v._current_rollout) == n_film and v._pending_rollout == []
        v.update_status(warmup={"done": 4, "ticks": 8})
        assert v._warmup_status(v._status["warmup"]) == "warm-up = 1/2 d (50 %)"
        assert v._warmup_status({"done": 1, "ticks": 4, "baseline": (2, 8)}) == \
            "baseline 2/8 warm-up = 25 %"
        v.begin_rollout_recording()
        v.update_biomass(field, tick=0)
        assert not v._warming
    finally:
        v.close()
