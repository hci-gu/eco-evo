"""Outside density sliders of the inference viewer (section 366).

1. Engine: ``open_pool.set_outside_scale`` scales an open pool's target and
   a migrating group's total (k x the library's), 1x is bit-identical, the
   scale survives a rebuild of the static caches, and the GPU model built
   from a scaled env, or refreshed in place, matches the CPU engine.
2. inference.py: a restart scales the start biomass with the target; a live
   change leaves the biomass alone.
3. Viewer: a slider and a "Restart on change" box per group with an outside
   density, under the b0 slider; each box is the group's own (remembered),
   the b0 slider always restarts; the hover box tells what each slider does.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.environments.ecosystem_env import open_pool  # noqa: E402
from lib.viz import pygame_viz as pv  # noqa: E402
from test_gpu_ecosystem import DEVICES, _assert_parity, device, make_env  # noqa: E402,F401
from test_open_dm import OPEN as DM_OPEN  # noqa: E402

POOL = {"outside_density": 2.0, "outside_exchange_rate": 0.2, "growth_rate": 0.01}


def _env(**kw):
    env = make_env(min_split=0.0, extinction_factor=0.0, regen={"a": DM_OPEN},
                   refuge=POOL, **kw)
    env.build_static_caches()
    return env


# ---- 1. the engine -------------------------------------------------------------

def test_one_x_is_bit_identical_and_ids_without_a_density_are_ignored():
    env = _env()
    assert open_pool.outside_groups(env) == ["a", "c"]
    target = env.open_target["c"].copy()
    total = env.open_dm_total["a"]
    open_pool.set_outside_scale(env, {"a": 1.0, "c": 1.0, "b": 3.0})
    assert env.outside_scale == {"a": 1.0, "c": 1.0}
    np.testing.assert_array_equal(env.open_target["c"], target)
    assert env.open_dm_total["a"] == total


def test_the_targets_scale_and_survive_a_rebuild():
    env = _env()
    target = env.open_target["c"].astype(np.float64)
    total = env.open_dm_total["a"]
    open_pool.set_outside_scale(env, {"a": 2.0, "c": 0.5})
    np.testing.assert_allclose(env.open_target["c"], 0.5 * target, rtol=1e-7)
    assert env.open_dm_total["a"] == pytest.approx(2.0 * total)
    env.build_static_caches()
    np.testing.assert_allclose(env.open_target["c"], 0.5 * target, rtol=1e-7)
    assert env.open_dm_total["a"] == pytest.approx(2.0 * total)
    # Scales are absolute, never compounded.
    open_pool.set_outside_scale(env, {"a": 3.0})
    assert env.open_dm_total["a"] == pytest.approx(3.0 * total)
    np.testing.assert_allclose(env.open_target["c"], target, rtol=1e-7)


def test_monthly_targets_scale_too():
    env = _env()
    months = np.arange(12 * 20, dtype=np.float32).reshape(12, 4, 5)
    env.open_target_months["c"] = months.copy()
    env.open_base_months["c"] = months.copy()
    open_pool.set_outside_scale(env, {"c": 2.0})
    np.testing.assert_allclose(env.open_target_months["c"], 2.0 * months)


def test_outside_info_is_density_and_box_total_at_one_x():
    env = _env()
    open_pool.set_outside_scale(env, {"a": 2.0, "c": 2.0})
    info = open_pool.outside_info(env)
    cells = env.H * env.W
    assert info["a"]["density"] == DM_OPEN["outside_density"]
    assert info["a"]["total"] == pytest.approx(DM_OPEN["outside_density"] * cells)
    assert info["c"]["density"] == POOL["outside_density"]
    assert info["c"]["total"] == pytest.approx(POOL["outside_density"] * cells, rel=1e-6)


def test_gpu_matches_a_scaled_env(device):
    env = _env(mortality=True)
    open_pool.set_outside_scale(env, {"a": 2.0, "c": 0.5})
    _assert_parity(env, device, ticks=6)


def test_gpu_refresh_writes_the_targets_in_place(device):
    from lib.gpu.ecosystem import TensorEcosystem
    env = _env()
    model = TensorEcosystem(env, device)
    target, total, total64 = (model.open_target, model.open_dm_total,
                              model.open_dm_total64)
    ptr = target.data_ptr()
    open_pool.set_outside_scale(env, {"a": 2.0, "c": 0.5})
    model.refresh_open_targets(env)
    fresh = TensorEcosystem(env, device)
    assert model.open_target.data_ptr() == ptr
    torch.testing.assert_close(target, fresh.open_target)
    torch.testing.assert_close(total, fresh.open_dm_total)
    torch.testing.assert_close(total64, fresh.open_dm_total64)


# ---- 2. inference.py --------------------------------------------------------------

def test_a_restart_scales_the_start_and_a_live_change_does_not():
    import inference
    env = _env()
    b_a = float(env.fgs["a"].biomass.sum())
    b_c = float(env.fgs["c"].biomass.sum())
    applied = inference.apply_outside_scales(env, {"a": 2.0, "c": 1.0})
    assert applied == {"a": 2.0}
    assert float(env.fgs["a"].biomass.sum()) == pytest.approx(2.0 * b_a, rel=1e-5)
    assert float(env.fgs["c"].biomass.sum()) == pytest.approx(b_c, rel=1e-6)
    before = env.fgs["a"].biomass.copy()
    inference.apply_outside_scales(env, {"a": 3.0}, scale_start=False)
    np.testing.assert_array_equal(env.fgs["a"].biomass, before)
    assert env.outside_scale["a"] == 3.0


# ---- 3. the viewer ----------------------------------------------------------------

FGS = ["benthivorous_fish", "porpoises", "krill"]
INFO = {"porpoises": {"density": 0.023355, "total": 84.08},
        "krill": {"density": 5.0, "total": 18000.0}}


def centre(rect):
    x, y, w, h = rect
    return (x + w // 2, y + h // 2)


def saved():
    try:
        with open(os.environ["MARELD_VIEWER_SETTINGS"], encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return {}


def make_viewer(monkeypatch, mode="inference", info=INFO):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    # Tall enough for every panel: a panel scrolled out of view takes no clicks.
    monkeypatch.setenv("MARELD_VIZ_MAX_HEIGHT", "1400")
    v = pv.LiveVisualizer(fg_ids=FGS, grid_shape=(4, 4), mode=mode,
                          plot_fg_ids=FGS, ndm_ids=["krill"])
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v.set_b0_defaults({f: 100.0 for f in FGS})
    if info is not None:
        v.set_outside_defaults(info)
    v.update_biomass({f: np.ones((4, 4), dtype=np.float32) for f in FGS}, tick=1)
    v._pg.mouse.set_pos((0, 0))
    v._render_full()
    return v


@pytest.fixture
def viz(monkeypatch):
    v = make_viewer(monkeypatch)
    yield v
    v.close()


def keys(v):
    return [k for _r, k in v._slider_rects]


def rect_of(v, key):
    return next(r for r, k in v._slider_rects if k == key)


def drag(v, key, value):
    v._dragging_slider = key
    v._slider_set(key, value)
    v._slider_release()


def test_only_open_groups_get_a_slider_and_a_box(viz):
    assert sorted(k for k in keys(viz) if k.startswith(pv._OUTSIDE_KEY)) == \
        ["outside:krill", "outside:porpoises"]
    assert sorted(f for _r, f in viz._outside_restart_rects) == ["krill", "porpoises"]
    assert viz.get_outside_scales() == {"porpoises": 1.0, "krill": 1.0}
    # Under the b0 slider, every panel the same height (heatmaps aligned).
    assert rect_of(viz, "outside:porpoises")[1] > rect_of(viz, "porpoises")[1]
    assert viz._title_h == viz._TITLE_H + pv._OUTSIDE_ROWS_H


def test_without_open_groups_the_layout_is_unchanged(monkeypatch):
    v = make_viewer(monkeypatch, info={})
    try:
        assert v._title_h == v._TITLE_H
        assert not any(k.startswith(pv._OUTSIDE_KEY) for k in keys(v))
    finally:
        v.close()


def test_each_box_is_its_groups_own_and_b0_always_restarts(viz, monkeypatch):
    drag(viz, "outside:porpoises", 2.0)
    assert viz._outside_dirty and not viz._outside_live_dirty
    assert viz.consume_outside_change() and not viz._outside_dirty
    box = next(r for r, f in viz._outside_restart_rects if f == "porpoises")
    viz._handle_click(centre(box))
    assert not viz.outside_restarts("porpoises") and viz.outside_restarts("krill")
    assert saved()["outside_restart"] == {"porpoises": False}
    drag(viz, "outside:porpoises", 3.0)
    assert viz._outside_live_dirty and not viz._outside_dirty
    assert viz.consume_outside_live_change()
    drag(viz, "outside:krill", 2.0)
    assert viz._outside_dirty
    # The b0 slider is not tied to any box.
    drag(viz, "porpoises", 50.0)
    assert viz._b0_dirty
    assert viz.get_outside_scales() == {"porpoises": 3.0, "krill": 2.0}
    # Remembered per group by the next viewer.
    v = make_viewer(monkeypatch)
    try:
        assert not v.outside_restarts("porpoises") and v.outside_restarts("krill")
    finally:
        v.close()


def test_the_knob_snaps_to_one_x(viz):
    x, _y, w, _h = rect_of(viz, "outside:porpoises")
    one_x = (x + 2) + (w - 4) / pv._OUTSIDE_SCALE_MAX
    assert viz._slider_value_from_x("outside:porpoises", int(one_x) + 2) == 1.0
    assert viz._slider_value_from_x("outside:porpoises", x + w) == pytest.approx(
        pv._OUTSIDE_SCALE_MAX, rel=0.02)


def _texts(lines):
    return [t for t, _c in (e for e in lines if e is not None)]


def test_the_hover_box_tells_what_each_slider_does(viz):
    viz._outside_scales["porpoises"] = 2.0
    out = _texts(viz._slider_tooltip_lines("outside:porpoises"))
    assert "Outside density" in out
    assert "2.00x = 0.0467 t/km2, 168 t in the box" in out
    assert "Releasing it starts a new run" in out
    viz._outside_restart["porpoises"] = False
    assert ("Releasing it changes the running world from the next tick"
            in _texts(viz._slider_tooltip_lines("outside:porpoises")))
    b0 = _texts(viz._slider_tooltip_lines("porpoises"))
    assert "Start biomass" in b0
    assert "200 t at the start (project: 100 t)" in b0
    assert "Times the outside density: 2.00x" in b0
    assert "Releasing it starts a new run" in b0
    closed = _texts(viz._slider_tooltip_lines("benthivorous_fish"))
    assert not any("outside" in t for t in closed)
    viz._lang = "sv"
    assert "Yttre täthet" in _texts(viz._slider_tooltip_lines("outside:porpoises"))


def test_the_hover_box_is_drawn_over_a_slider(viz, monkeypatch):
    calls = []
    monkeypatch.setattr(viz, "_draw_tooltip_box",
                        lambda lines, *a, **k: calls.append(lines))
    pos = centre(rect_of(viz, "outside:krill"))
    monkeypatch.setattr(viz._pg.mouse, "get_pos", lambda: pos)
    viz._render_full()
    assert any(lines and "Outside density" in _texts(lines) for lines in calls)


def test_the_start_shown_follows_the_outside_slider(viz):
    viz._outside_scales["porpoises"] = 2.0
    assert viz._start_scale("porpoises") == 2.0
    assert viz._start_scale("benthivorous_fish") == 1.0


def test_the_training_viewer_gets_no_sliders(monkeypatch):
    v = make_viewer(monkeypatch, mode="train", info=None)
    try:
        assert v._title_h == v._TITLE_H
        assert not any(k.startswith(pv._OUTSIDE_KEY) for k in keys(v))
        assert v._outside_restart_rects == []
    finally:
        v.close()


# ---- 4. inference.py's run loop ------------------------------------------------------

def _outside_viz():
    from test_inference_live_change import FakeViz

    class OutsideViz(FakeViz):
        def __init__(self):
            super().__init__()
            self._outside_dirty = False
            self._outside_live_dirty = False
            self.outside = {}

        def consume_outside_live_change(self):
            d, self._outside_live_dirty = self._outside_live_dirty, False
            return d

        def get_outside_scales(self):
            return dict(self.outside)

    return OutsideViz()


SCALES = {"porpoises": 2.0, "krill": 0.5}


def _live(v):
    v.outside = dict(SCALES)
    v._outside_live_dirty = True


def test_unticked_outside_change_continues_the_world_after_the_end():
    from inference import run_inference
    from test_inference_live_change import _trained, _world
    env = _world()
    total = env.open_dm_total["porpoises"]
    policies, mean, var = _trained(env)
    viz = _outside_viz()
    viz.on_wait = [_live]
    history = run_inference(env, policies, mean, var, 2, verbose=False, viz=viz,
                            base_impact_maps={})
    assert len(history["phytoplankton"]) == 5
    assert env.open_dm_total["porpoises"] == pytest.approx(2.0 * total)


def test_a_live_change_mid_run_follows_the_cpu_loop(device):
    import inference
    from test_inference_live_change import _trained, _world
    runs = {}
    for engine in ("cpu", "gpu"):
        env = _world()
        policies, mean, var = _trained(env)
        viz = _outside_viz()
        calls = {"n": 0}

        def pump(viz=viz, calls=calls):
            calls["n"] += 1
            if calls["n"] == 2:
                _live(viz)
            return True

        viz.pump_events = pump
        kw = {"engine": "gpu", "device": device} if engine == "gpu" else {}
        runs[engine] = (inference.run_inference(env, policies, mean, var, 6, verbose=False,
                                                viz=viz, base_impact_maps={}, **kw), env)
    (cpu, cpu_env), (gpu, gpu_env) = runs["cpu"], runs["gpu"]
    assert cpu_env.outside_scale == SCALES == gpu_env.outside_scale
    for fid in cpu:
        np.testing.assert_allclose(gpu[fid], cpu[fid], rtol=1e-4, atol=1e-6, err_msg=fid)
    # The change acted: the same run without it ends elsewhere.
    env = _world()
    policies, mean, var = _trained(env)
    plain = inference.run_inference(env, policies, mean, var, 6, verbose=False,
                                    viz=_outside_viz(), base_impact_maps={})
    assert plain["krill"][-1] != pytest.approx(cpu["krill"][-1], rel=1e-4)


# ---- 5. scope, staged groups, 0x ------------------------------------------------------

def test_no_hover_box_without_the_inference_sliders(monkeypatch):
    for mode, info in (("train", None), ("inference", None)):
        v = make_viewer(monkeypatch, mode=mode, info=info)
        try:
            calls = []
            monkeypatch.setattr(v, "_draw_tooltip_box",
                                lambda lines, *a, **k: calls.append(lines))
            pos = centre(rect_of(v, "porpoises"))
            monkeypatch.setattr(v._pg.mouse, "get_pos", lambda: pos)
            v._render_full()
            assert calls == [], mode
        finally:
            v.close()


def test_a_restart_scales_a_staged_groups_adults_only():
    import inference
    from test_inference_live_change import _world
    env = _world()
    fg = env.fgs["planktivorous_fish"]
    b, j = fg.biomass.astype(np.float64), fg.juvenile.astype(np.float64)
    fill = fg.energy_reserve / np.maximum(fg.biomass, 1e-30)
    share = open_pool.outside_info(env)["planktivorous_fish"]["juvenile_share"]
    assert share == pytest.approx(j.sum() / b.sum())
    inference.apply_outside_scales(env, {"planktivorous_fish": 2.0, "porpoises": 2.0})
    np.testing.assert_allclose(fg.juvenile, j, rtol=1e-6)
    np.testing.assert_allclose(fg.biomass, j + 2.0 * (b - j), rtol=1e-6)
    np.testing.assert_allclose(fg.energy_reserve / np.maximum(fg.biomass, 1e-30), fill,
                               rtol=1e-5)


def test_the_start_shown_keeps_a_staged_groups_juveniles(monkeypatch):
    info = dict(INFO, porpoises=dict(INFO["porpoises"], juvenile_share=0.25))
    v = make_viewer(monkeypatch, info=info)
    try:
        v._outside_scales["porpoises"] = 2.0
        assert v._start_scale("porpoises") == pytest.approx(0.25 + 2.0 * 0.75)
        assert "175 t at the start (project: 100 t)" in _texts(
            v._slider_tooltip_lines("porpoises"))
    finally:
        v.close()


def test_zero_x_empties_the_target_on_both_engines(device, viz):
    env = _env(mortality=True)
    open_pool.set_outside_scale(env, {"a": 0.0, "c": 0.0})
    assert env.open_dm_total["a"] == 0.0 and float(env.open_target["c"].max()) == 0.0
    _assert_parity(env, device, ticks=6)
    for fg in env.fgs.values():
        assert np.isfinite(fg.biomass).all() and np.isfinite(fg.energy_reserve).all()
    viz._outside_scales["porpoises"] = 0.0
    assert "0.00x = 0 t/km2, 0 t in the box" in _texts(
        viz._slider_tooltip_lines("outside:porpoises"))
