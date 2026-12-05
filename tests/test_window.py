"""Section 354: training worlds cut out of the box (lib/world/window.py).

The four 30 x 30 quadrants of mareld2.yaml's 60 x 60 box must tile back
to the box: every static per-cell map of the env and of every group is
the box's map cut (the equal-cell means are the box's), the totals are
the window's share of the box's, and the window as large as the box is
the ordinary load.
"""
import os

import numpy as np
import pytest

from lib.gpu.config import EnvironmentBuilder, ProjectSpec
from lib.world import window as window_module

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.join(ROOT, "mareld2.yaml")
BOX = (60, 60)
HALF = (30, 30)
QUADS = [(0, 0), (0, 30), (30, 0), (30, 30)]

# Spawned state (random per world) and the maps that are relative to the
# window's own edge by design: the closed edge's move masks, the edge
# immigration segments and the arrival distributions (sum 1 per world;
# their product with the target total is checked separately).
NOT_TILED = {"biomass", "energy_reserve", "juvenile",
             "env.dm_move_mask", "env.move_mask", "env._edge_imm_weights"}


def _builder():
    return EnvironmentBuilder(PROJECT, grid=BOX, migration=True, mortality=True)


@pytest.fixture(scope="module")
def specs():
    builder = _builder()
    box = ProjectSpec(builder, seed=3)
    quads = {rc: ProjectSpec(builder, seed=3,
                             window=window_module.make(*rc, HALF, BOX)) for rc in QUADS}
    return box, quads


def _arrays(obj, prefix):
    out = {}
    for key, value in vars(obj).items():
        if isinstance(value, np.ndarray):
            out[prefix + key] = value
        elif isinstance(value, dict):
            for sub, item in value.items():
                if isinstance(item, np.ndarray):
                    out[f"{prefix}{key}[{sub}]"] = item
    return out


def _collect(spec):
    out = _arrays(spec.env, "env.")
    for fid, fg in spec.env.fgs.items():
        out.update(_arrays(fg, f"{fid}."))
        for iid, idef in (fg.params.get("interaction") or {}).items():
            field = idef.get("_depth_access_map") if isinstance(idef, dict) else None
            if isinstance(field, np.ndarray):
                out[f"{fid}.pair.{iid}"] = field
    return out


def _skipped(name):
    if name in NOT_TILED or name.startswith("env.open_dm_entry["):
        return True
    return name.split(".")[-1] in NOT_TILED


def test_quadrants_tile_the_box(specs):
    box, quads = specs
    whole = _collect(box)
    parts = {rc: _collect(spec) for rc, spec in quads.items()}
    checked = 0
    for name, field in whole.items():
        if field.ndim < 2 or field.shape[-2:] != BOX or _skipped(name):
            continue
        tiled = np.empty_like(field)
        for (r, c), arrays in parts.items():
            assert name in arrays, name
            tiled[..., r:r + HALF[0], c:c + HALF[1]] = arrays[name]
        np.testing.assert_array_equal(tiled, field, err_msg=name)
        checked += 1
    # Depth-shaped maps of every kind: K tables, equilibrium patterns, open
    # pool and import shapes, pair depth access, descend masks.
    assert checked >= 40


def test_window_totals_are_shares_of_the_box(specs):
    box, quads = specs
    for fid, total in box.env.open_dm_total.items():
        assert sum(q.env.open_dm_total[fid] for q in quads.values()) == pytest.approx(total)
        # Where the arrivals go: the target times the arrival distribution
        # tiles the box's for a depth-shaped entry.
        if box.env.fgs[fid].open_pool.get("entry_depth") is not None:
            tiled = np.empty(BOX)
            for (r, c), q in quads.items():
                tiled[r:r + 30, c:c + 30] = q.env.open_dm_total[fid] * q.env.open_dm_entry[fid]
            np.testing.assert_allclose(
                tiled, total * box.env.open_dm_entry[fid], rtol=1e-5, atol=1e-9)
    for fid, (lo, hi) in box.ranges.items():
        scales = [q.env.fgs[fid].total_scale for q in quads.values()]
        assert sum(scales) == pytest.approx(box.env.fgs[fid].total_scale), fid
        if box.env.fgs[fid].equilibrium_map is None:
            assert all(s == pytest.approx(0.25) for s in scales), fid


def test_deep_window_keeps_box_weights(specs):
    """A window keeps the box's normalisation: its shallow-bed shapes are
    not lifted to an equal-cell mean of 1."""
    box, quads = specs
    for fid in ("krill", "predatory_fish"):
        means = [float(np.mean(q.env.fgs[fid].equilibrium_map)) for q in quads.values()]
        assert max(means) / min(means) > 1.05, fid
        assert np.mean(means) == pytest.approx(float(np.mean(box.env.fgs[fid].equilibrium_map)))


def test_box_sized_window_is_the_ordinary_load():
    builder = _builder()
    plain = _collect(ProjectSpec(builder, seed=5))
    framed = _collect(ProjectSpec(builder, seed=5, window=window_module.make(0, 0, BOX, BOX)))
    assert plain.keys() == framed.keys()
    for name, field in plain.items():
        np.testing.assert_array_equal(framed[name], field, err_msg=name)


def test_window_draw_and_bounds():
    seen = {window_module.draw(HALF, BOX, k)[:2] for k in range(200)}
    assert all(0 <= r <= 30 and 0 <= c <= 30 for r, c in seen)
    assert len(seen) > 100
    assert window_module.draw(HALF, BOX, 7) == window_module.draw(HALF, BOX, 7)
    with pytest.raises(ValueError):
        window_module.make(31, 0, HALF, BOX)
    with pytest.raises(ValueError):
        window_module.Window(0, 0, 30, 30, 60, 60).crop(np.zeros((30, 30)))


# --- Stage 2: the trainer moves its worlds between windows in place ----------

def _trainer(window=None, device="cpu", execution="eager"):
    import torch  # noqa: F401
    from lib.gpu.trainer import TensorARSTrainer
    builder = EnvironmentBuilder(PROJECT, grid=BOX, migration=True, mortality=True, crop=HALF)
    spec = ProjectSpec(builder, seed=11, window=window)
    return TensorARSTrainer(spec, device=device, execution=execution, n_deltas=2,
                            hidden_dim=6, worlds=1, seed=11)


def _step(trainer, epoch):
    import torch
    torch.manual_seed(0)
    deltas = trainer.make_deltas()
    trainer.train_step(None, 4, epoch, deltas=deltas)
    return trainer.rewards.clone(), [w.clone() for w in trainer.theta]


def test_swapped_trainer_matches_a_fresh_one():
    """A trainer that moved to window k by the in-place swap runs the same
    rollout as one built in window k."""
    import torch
    moved = _trainer()
    epoch = 3
    target = moved.window_for(epoch)
    assert target != moved.window
    fresh = _trainer(window=target)
    r_moved, th_moved = _step(moved, epoch)
    assert moved.window == target
    r_fresh, th_fresh = _step(fresh, epoch)
    assert torch.equal(r_moved, r_fresh)
    for a, b in zip(th_moved, th_fresh):
        assert torch.equal(a, b)


def test_window_follows_the_epoch_and_is_checkpointed():
    t = _trainer()
    windows = {t.window_for(e) for e in range(12)}
    assert len(windows) > 6
    assert t.window_for(5) == _trainer().window_for(5)
    t.refresh_worlds(7)
    state = t.state_dict()
    assert state["window"] == t.window_for(7).as_dict()
    other = _trainer()
    other.load_state_dict(state)
    assert other.window == t.window


def test_swap_after_graph_capture_matches_fresh_capture():
    """On CUDA graphs the swap writes into the captured storage: a trainer
    that captured in window a and moved to b runs b's rollout as one that
    captured in b."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need CUDA")
    a, b = 2, 9
    moved = _trainer(device="cuda", execution="cuda-graph")
    assert moved.window_for(a) != moved.window_for(b)
    _step(moved, a)
    state = moved.state_dict()
    fresh = _trainer(window=moved.window_for(b), device="cuda", execution="cuda-graph")
    fresh.load_state_dict(state)
    r_moved, th_moved = _step(moved, b)
    r_fresh, th_fresh = _step(fresh, b)
    assert moved.window == fresh.window == moved.window_for(b)
    assert torch.equal(r_moved, r_fresh)
    for x, y in zip(th_moved, th_fresh):
        assert torch.equal(x, y)
