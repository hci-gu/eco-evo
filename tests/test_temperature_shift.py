"""Water temperature shift (section 376): every layer raised by dT, the Q10
normalisers anchored at today's climate, on both engines and on the
inference viewer's Impacts tab."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.environments.ecosystem_env import interactions  # noqa: E402
from lib.world import temperature  # noqa: E402

LAYER = [6.3, 5.4, 5.2, 6.1, 7.8, 9.9, 12.1, 13.4, 13.8, 12.8, 10.5, 8.4]
PROJECT = ROOT / "mareld2.yaml"


def test_zero_shift_is_the_unshifted_table_exactly():
    for t_ref in (temperature.ANNUAL_MEAN, 14.0):
        before = temperature.metabolism_multiplier(LAYER, 6, 2.3, t_ref)
        assert np.array_equal(
            temperature.metabolism_multiplier(LAYER, 6, 2.3, t_ref, 0.0), before)


@pytest.mark.parametrize("t_ref", [temperature.ANNUAL_MEAN, 14.0])
@pytest.mark.parametrize("shift", [-5.0, -1.5, 2.0, 5.0])
def test_shift_moves_every_tick_by_q10_to_the_shift(t_ref, shift):
    """Anchored: the annual_mean normaliser stays at today's climate, so a
    uniform shift no longer cancels."""
    q10 = 2.25
    base = temperature.metabolism_multiplier(LAYER, 6, q10, t_ref)
    moved = temperature.metabolism_multiplier(LAYER, 6, q10, t_ref, shift)
    np.testing.assert_allclose(moved, base * q10 ** (shift / 10.0), rtol=1e-12)
    np.testing.assert_allclose(temperature.tick_temperatures(LAYER, 6, shift),
                               temperature.tick_temperatures(LAYER, 6) + shift)


@pytest.fixture(scope="module")
def env():
    from inference import build_env
    e = build_env(str(PROJECT), (8, 8), seed=3, verbose=False)
    return e


def _tables(e):
    return {"met": np.array(e.metabolism_temp_table),
            "ing": np.array(e.ingestion_temp_table),
            "gro": np.array(e.growth_temp_table),
            "graze": [None if g["temperature"] is None else np.array(g["temperature"])
                      for g in e.ndm_grazers]}


def test_env_tables_follow_the_shift_and_return(env):
    base = _tables(env)
    assert any(g is not None for g in base["graze"])
    interactions.set_temperature_shift(env, 2.0)
    moved = _tables(env)
    for i, fid in enumerate(env.dm_ids):
        p = env.fgs[fid].params
        spec = temperature.species_settings(p)
        if spec is not None:
            np.testing.assert_allclose(moved["met"][:, i],
                                       base["met"][:, i] * spec[0] ** 0.2, rtol=1e-6)
        else:
            assert np.all(moved["met"][:, i] == 1.0)
        q = temperature.ingestion_q10(p)
        np.testing.assert_allclose(moved["ing"][:, i],
                                   base["ing"][:, i] * (q ** 0.2 if q else 1.0),
                                   rtol=1e-6)
        q = temperature.growth_q10(p)
        np.testing.assert_allclose(moved["gro"][:, i],
                                   base["gro"][:, i] * (q ** 0.2 if q else 1.0),
                                   rtol=1e-6)
    for entry, b, m in zip(env.ndm_grazers, base["graze"], moved["graze"]):
        if b is not None:
            q10 = float(env.fgs[entry["grazer"]].params["grazing_q10"])
            np.testing.assert_allclose(m, b * q10 ** 0.2, rtol=1e-6)
    interactions.set_temperature_shift(env, 0.0)
    back = _tables(env)
    for key in ("met", "ing", "gro"):
        assert np.array_equal(back[key], base[key])
    for b, m in zip(base["graze"], back["graze"]):
        assert (b is None and m is None) or np.array_equal(b, m)


def test_shift_outside_the_slider_range_is_refused(env):
    with pytest.raises(ValueError):
        interactions.set_temperature_shift(env, 5.5)
    assert getattr(env, "temperature_shift", 0.0) == 0.0


def test_tensor_engine_takes_a_live_shift(env):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cuda")
    met = model.metabolism_temp
    interactions.set_temperature_shift(env, -3.0)
    try:
        model.refresh_temperature(env)
        # In place: the captured graphs keep their storage.
        assert model.metabolism_temp is met
        np.testing.assert_allclose(model.metabolism_temp.cpu().numpy(),
                                   env.metabolism_temp_table, rtol=1e-6)
        np.testing.assert_allclose(model.ingestion_temp.cpu().numpy(),
                                   env.ingestion_temp_table, rtol=1e-6)
        for mine, entry in zip(model.ndm_grazers, env.ndm_grazers):
            if entry["temperature"] is not None:
                np.testing.assert_allclose(mine["temperature"].cpu().numpy()[:, 0],
                                           entry["temperature"], rtol=1e-6)
        fresh = TensorEcosystem(env, "cuda")
        np.testing.assert_array_equal(fresh.metabolism_temp.cpu().numpy(),
                                      model.metabolism_temp.cpu().numpy())
    finally:
        interactions.set_temperature_shift(env, 0.0)


def test_inference_applies_the_shift_to_a_fresh_world(env):
    from inference import _temperature_layers, apply_temperature_shift
    layers = _temperature_layers(env)
    assert "bottom" in layers and "planktivorous_fish" in layers["mean_0_50m"]["groups"]
    assert apply_temperature_shift(env, 1.0) == 1.0
    assert env.temperature_shift == 1.0
    apply_temperature_shift(env, 0.0)
    assert env.temperature_shift == 0.0


# ---- the viewer ------------------------------------------------------------
GRID = (60, 60)
DMS = ["zooplankton", "planktivorous_fish"]
NDMS = ["phytoplankton"]
LAYERS = {"mean_0_50m": {"monthly_c": LAYER, "groups": DMS},
          "bottom": {"monthly_c": [7.4] * 12, "groups": ["benthivorous_fish"]}}


@pytest.fixture
def viz(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.delenv("MARELD_VIZ_MAX_HEIGHT", raising=False)
    from lib.viz.pygame_viz import LiveVisualizer
    v = LiveVisualizer(fg_ids=DMS + NDMS, grid_shape=GRID, mode="inference",
                       ndm_ids=NDMS)
    if not v.enabled:
        pytest.skip("pygame display unavailable")
    v.set_b0_defaults({f: 10.0 for f in DMS + NDMS})
    v.update_biomass({f: np.ones(GRID, dtype=np.float32) for f in DMS + NDMS},
                     tick=1)
    yield v
    v.close()


def centre(rect):
    x, y, w, h = rect
    return (x + w // 2, y + h // 2)


def test_temperature_panel_alone_opens_the_impacts_tab(viz):
    from lib.viz.pygame_viz import _TEMP_PANEL
    viz.set_temperature_layers(LAYERS)
    viz._render_full()
    assert {tab for _r, tab in viz._hm_tab_rects} == {"groups", "impacts"}
    viz._set_hm_tab("impacts")
    viz._render_full()
    assert [fid for fid, _x, _y in viz._hm_slots] == [_TEMP_PANEL]
    assert viz.get_temperature_shift() == 0.0


def test_temperature_slider_spans_plus_minus_five_and_restarts(viz):
    from lib.viz.pygame_viz import _TEMP_KEY, _TEMP_PANEL
    viz.set_temperature_layers(LAYERS, shift=1.0)
    assert viz.get_temperature_shift() == 1.0
    viz._set_hm_tab("impacts")
    viz._render_full()
    rect = next(r for r, k in viz._slider_rects if k == _TEMP_KEY)
    track_x, track_w = rect[0] + 2, rect[2] - 4
    y = rect[1] + rect[3] // 2
    viz._handle_click((track_x + track_w - 1, y))
    assert viz._dragging_slider == _TEMP_KEY
    viz._slider_release()
    assert viz.get_temperature_shift() == pytest.approx(5.0, abs=0.1)
    assert viz.consume_temperature_change() is True
    assert viz.consume_temperature_change() is False
    viz._handle_click((track_x + 1, y))
    viz._slider_release()
    assert viz.get_temperature_shift() == pytest.approx(-5.0, abs=0.1)
    # The middle snaps onto today's climate.
    viz._handle_click((track_x + track_w // 2, y))
    viz._slider_release()
    assert viz.get_temperature_shift() == 0.0
    # Never a b0 override or an impact intensity.
    assert viz.get_b0_overrides() == {} and viz.get_impact_scales() == {}
    # Unticked, the running world takes it.
    viz.consume_temperature_change()
    viz._render_full()
    box = next(r for r, k in viz._impact_restart_rects if k == _TEMP_PANEL)
    viz._handle_click(centre(box))
    assert viz.temperature_restarts() is False
    viz._render_full()
    viz._handle_click((track_x + track_w * 3 // 4, y))
    viz._slider_release()
    assert viz.consume_temperature_live_change() is True
    assert viz.consume_temperature_change() is False
    assert viz.get_temperature_shift() == pytest.approx(2.5, abs=0.1)


def test_temperature_panel_sits_after_the_impact_maps(viz):
    from lib.viz.pygame_viz import _TEMP_PANEL
    field = np.zeros(GRID, dtype=np.float32)
    field[:5, :5] = 1.0
    viz.set_impact_maps({"bottom_trawling": field})
    viz.set_temperature_layers(LAYERS)
    viz._set_hm_tab("impacts")
    viz._render_full()
    assert [fid for fid, _x, _y in viz._hm_slots] == ["bottom_trawling", _TEMP_PANEL]
    viz.set_temperature_layers({})
    viz._render_full()
    assert [fid for fid, _x, _y in viz._hm_slots] == ["bottom_trawling"]
