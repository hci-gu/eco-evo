"""Section 379: the viewers' fill tab (was the energy tab): each decision
maker's reserve fill, sum R / (sum B ME), on a fixed 0-1 axis, the hover
naming its starvation line; the training probe records its mean."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lib.diagnostics.reserve_fill import group_fill, starvation_lines  # noqa: E402
from test_gpu_probe_engine import _trainer  # noqa: E402
import train  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return train._ProbeEnvBuilder(str(ROOT / "mareld2.yaml"), (6, 7))()


def test_the_fill_is_the_reserve_over_its_capacity_for_decision_makers_only(env):
    for fid, fg in env.fgs.items():
        value = group_fill(fg)
        if not fg.is_decision_maker:
            assert value is None, fid
            continue
        expected = fg.energy_reserve.sum() / (fg.biomass.sum() * fg.max_energy_reserve)
        assert value == pytest.approx(float(expected)) and 0.0 <= value <= 1.0
    lines = starvation_lines(env.fgs)
    assert set(lines) == set(env.dm_ids)
    fid = env.dm_ids[0]
    assert lines[fid] == pytest.approx(env.fgs[fid].maintenance_level)
    saved = env.fgs[fid].biomass.copy()
    env.fgs[fid].biomass[...] = 0.0
    try:
        assert group_fill(env.fgs[fid]) is None
    finally:
        env.fgs[fid].biomass[...] = saved


def test_the_probe_records_and_shows_each_groups_mean_fill(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from lib.viz.pygame_viz import LiveVisualizer
    builder = train._ProbeEnvBuilder(str(ROOT / "mareld2.yaml"), (6, 7))
    probe_env = builder()
    viz = LiveVisualizer(fg_ids=list(probe_env.fgs), grid_shape=(6, 7), mode="train")
    out = tmp_path / "b.jsonl"
    train._probe_biomass(_trainer(probe_env), builder, n_ticks=4, gen=0, it=0,
                         jsonl_path=str(out), compact=False, viz=viz, viz_step=3,
                         rnd_builder=builder, rnd_mode="all")
    record = json.loads(out.read_text().splitlines()[-1])
    assert set(record["fill"]) == set(probe_env.dm_ids)
    assert all(0.0 <= v <= 1.0 for v in record["fill"].values())
    assert set(record["rnd"]["fill"]) <= set(probe_env.dm_ids) and record["rnd"]["fill"]
    shown = viz._series["fill"]
    for fid, value in record["fill"].items():
        assert list(shown[fid])[-1] == (3, pytest.approx(value))
    assert set(viz._starvation_lines) == set(probe_env.dm_ids)
    # A resumed run's viewer reads the same series back from the record.
    fresh = LiveVisualizer(fg_ids=list(probe_env.fgs), grid_shape=(6, 7), mode="train")
    train._hydrate_viz_history(fresh, str(out), iter_per_gen=1)
    assert {fid: list(buf)[-1][1] for fid, buf in fresh._series["fill"].items()
            if buf and not fid.endswith("_rnd")} == pytest.approx(record["fill"])


def test_the_fill_tab_has_a_fixed_axis_and_names_the_starvation_line(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from lib.viz.pygame_viz import LiveVisualizer
    fgs = ["seals", "whiting"]
    v = LiveVisualizer(fg_ids=fgs, grid_shape=(6, 7), mode="inference", tick_hours=6)
    v.update_biomass({f: np.ones((6, 7), dtype=np.float32) for f in fgs}, tick=1)
    v.set_starvation_lines({"seals": 0.101, "whiting": 0.07})
    for t in range(50):
        v.update_series("fill", "seals", 0.9 - 0.01 * t, step=t)
        v.update_series("fill", "whiting", 0.6, step=t)
    v._active_tab = v._tabs.index("fill")
    assert "energy" not in v._tabs and v._plot_scale("fill") == "linear"
    v._log_plot = True                                # the log switch leaves it linear
    assert v._plot_scale("fill") == "linear"
    v._render_full()
    seen = {}
    monkeypatch.setattr(v, "_draw_tooltip_box",
                        lambda lines, *a, **kw: seen.setdefault("lines", lines))
    x, y, w, h = v._plot_area_rect
    monkeypatch.setattr(v._pg.mouse, "get_pos", lambda: (x + w // 2, y + h // 2))
    v._render_full()
    text = [line[0] for line in seen["lines"] if line]
    assert any(t.endswith(": 0.60 (starves below 0.07)") for t in text), text
    assert any("(starves below 0.10)" in t for t in text), text
