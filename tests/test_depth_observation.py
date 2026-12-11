"""Section 311: the decision makers' bed-depth observation (lib/world/depth_observation.py)."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.environments.ecosystem_env import policies as policy_module
from lib.gpu.ecosystem import TensorEcosystem
from lib.world import depth_observation as dobs
from test_gpu_ecosystem import DEVICES, _assert_parity, make_env  # noqa: E402


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _with_depth(env, observers=None, depth=None):
    H, W = env.H, env.W
    if depth is None:
        depth = 50.0 + 10.0 * np.arange(H * W, dtype=np.float64).reshape(H, W)
    field = dobs.observation_field(depth)
    for fid in env.dm_ids:
        if observers is None or fid in observers:
            env.fgs[fid].depth_obs_map = field
    env.build_static_caches()
    policy_module.rebuild_batched_weights(env)
    env._obs_sum = None          # the layout grew: drop the old running sums
    return field


def test_parse_settings():
    assert dobs.parse_settings({}) is None
    assert dobs.parse_settings({"simulation_settings": {"depth_observation": {"enabled": False}}}) is None
    assert dobs.parse_settings({"simulation_settings": {"depth_observation": {"enabled": True}}}) == {"observers": None}
    got = dobs.parse_settings({"simulation_settings": {"depth_observation": {
        "enabled": True, "observers": ["a"]}}})
    assert got == {"observers": ["a"]}
    for bad in ({"enabled": "yes"}, {"enabled": True, "observers": "a"}, {"enabled": True, "x": 1}, [1]):
        with pytest.raises(ValueError):
            dobs.parse_settings({"simulation_settings": {"depth_observation": bad}})


def test_check_refuses_without_depth_map_or_non_dm():
    s = {"observers": ["b"]}
    with pytest.raises(ValueError, match="depth_map"):
        dobs.check({"observers": None}, None, {}, None)
    with pytest.raises(ValueError, match="unknown"):
        dobs.check(s, np.zeros((2, 2)), {"a": {"is_decision_maker": True}}, None)
    with pytest.raises(ValueError, match="not a decision maker"):
        dobs.check(s, np.zeros((2, 2)), {"b": {"is_decision_maker": False}}, None)
    dobs.check(s, np.zeros((2, 2)), {"b": {"is_decision_maker": True}}, None)


def test_layout_and_values_cpu():
    """Five more inputs LAST: own depth, then N, E, S, W; off the grid the
    edge cell's own depth (section 384); the layout before them is unchanged."""
    env = make_env(min_split=0.0, extinction_factor=0.0)
    before = env.per_dm_in_dim.copy()
    obs0 = env.get_observation().features.copy()
    field = _with_depth(env, observers=["a"])
    i = env.dm_ids.index("a")
    assert env.per_dm_in_dim[i] == before[i] + dobs.SLOTS
    others = [k for k in range(env.N_dm) if k != i]
    assert all(env.per_dm_in_dim[k] == before[k] for k in others)
    feats = env.get_observation().features
    n0 = int(before[i])
    np.testing.assert_array_equal(feats[i, :, :n0], obs0[i, :, :n0])
    H, W = env.H, env.W
    got = feats[i, :, n0:n0 + 5].reshape(H, W, 5)
    np.testing.assert_allclose(got[..., 0], field)
    north = field.copy(); north[1:] = field[:-1]
    east = field.copy(); east[:, :-1] = field[:, 1:]
    south = field.copy(); south[:-1] = field[1:]
    west = field.copy(); west[:, 1:] = field[:, :-1]
    for k, expected in enumerate((north, east, south, west), start=1):
        np.testing.assert_allclose(got[..., k], expected)


def test_depth_with_daylight_keeps_light_slot():
    env = make_env(min_split=0.0, extinction_factor=0.0,
                   daylight={"latitude_deg": 58.15, "tick_hours": 6,
                             "start_tick": 400, "random_start": False})
    i = env.dm_ids.index("a")
    n0 = int(env.per_dm_in_dim[i])
    light = env.get_observation().features[i, :, n0 - 1].copy()
    _with_depth(env)
    feats = env.get_observation().features[i]
    np.testing.assert_allclose(feats[:, n0 - 1], light)


@pytest.mark.parametrize("daylight", [False, True])
def test_parity_with_tensor_engine(device, daylight):
    kw = {}
    if daylight:
        kw["daylight"] = {"latitude_deg": 58.15, "tick_hours": 6, "start_tick": 400,
                          "random_start": False}
    env = make_env(migration=True, min_split=0.0, extinction_factor=0.0, **kw)
    _with_depth(env, observers=["a"])
    model = _assert_parity(env, device, ticks=4)
    i = env.dm_ids.index("a")
    assert model.depth_obs == [i]
    assert model.in_dims == tuple(int(n) for n in env.per_dm_in_dim)


def test_loader_on_project(tmp_path):
    """The manifest switch on mareld2.yaml: every DM gets five slots."""
    import yaml
    from lib.config.config_loader import load_project_config
    root = Path(__file__).resolve().parents[1]
    project = yaml.safe_load(open(root / "mareld2.yaml"))
    project["simulation_settings"]["depth_map"] = str(root / "maps" / "depth.npz")
    project["simulation_settings"]["depth_observation"] = {"enabled": True,
                                                           "observers": ["benthivorous_fish"]}
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(project))
    fgs = load_project_config(str(path), grid_size=(12, 12), seed=1, mode="inference")[0]
    with_map = [fid for fid, fg in fgs.items() if getattr(fg, "depth_obs_map", None) is not None]
    assert with_map == ["benthivorous_fish"]
    field = fgs["benthivorous_fish"].depth_obs_map
    assert field.shape == (12, 12) and 0.3 < float(field.min()) and float(field.max()) < 6.0


def test_pad_payload_appends_zero_columns_and_stats():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from pad_depth_inputs import pad_payload, pad_width
    w = torch.randn(4, 6)
    payload = {"state_dict": {"net.0.weight": w, "net.0.bias": torch.zeros(4),
                              "net.2.weight": torch.randn(3, 4), "net.2.bias": torch.zeros(3)},
               "obs_stats": {"mean": np.arange(9.0), "var": np.ones(9) * 2, "count": 5}}
    out, n = pad_payload(payload, np.full(5, 1.5), np.full(5, 0.7), width=12)
    assert n == 6
    new = out["state_dict"]["net.0.weight"]
    assert new.shape == (4, 11) and torch.equal(new[:, :6], w) and not new[:, 6:].any()
    m = out["obs_stats"]["mean"]
    assert m.shape == (12,) and np.allclose(m[:6], np.arange(6.0)) and np.allclose(m[6:11], 1.5)
    assert m[11] == 0.0 and out["obs_stats"]["var"][11] == 1.0 and out["obs_stats"]["count"] == 5
    kept = pad_width(payload, 12)["obs_stats"]["mean"]
    assert kept.shape == (12,) and np.allclose(kept[:6], np.arange(6.0)) and not kept[6:].any()


def test_train_py_policy_widths_match_the_env(tmp_path):
    """train.py's own in_dim function (the CPU trainer's policies) counts the
    depth slots like state.build_static_caches (it had crashed 77 x 72)."""
    import yaml
    import train
    from lib.config.config_loader import load_project_config
    root = Path(__file__).resolve().parents[1]
    project = yaml.safe_load(open(root / "mareld2.yaml", encoding="utf-8-sig"))
    project["simulation_settings"]["depth_map"] = str(root / "maps" / "depth.npz")
    project["simulation_settings"]["depth_observation"] = {"enabled": True}
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(project))
    fgs, _iv, _ir, obs_imp = load_project_config(str(path), grid_size=(8, 8), seed=1, mode="inference")
    params = train.get_dynamic_policy_params(fgs, len(obs_imp))
    import inference
    env = inference.build_env(str(path), (8, 8), seed=1, verbose=False,
                              apply_natural_mortality=True, migration=True,
                              mass_balance=True, tick_hours=6)
    for i, fid in enumerate(env.dm_ids):
        assert params[fid][0] == int(env.per_dm_in_dim[i]), fid


def test_depth_slots_rotate_with_the_frame(device):
    """The depth channel's four neighbour slots are among the slots a D4
    frame permutes (lib/gpu/orientation.py)."""
    from lib.gpu import orientation
    env = make_env(migration=True, min_split=0.0, extinction_factor=0.0, shape=(5, 5))
    _with_depth(env)
    model = TensorEcosystem(env, device)
    slots = orientation.neighbour_slots(model)
    for d in range(model.D):
        n = model.in_dims[d]
        assert [n - 4, n - 3, n - 2, n - 1] in list(slots[d].values())


def test_off_the_grid_a_neighbour_reads_the_edge_cells_own_depth():
    """Section 384: 0 m is the shallowest bed there is, so the wall read
    as a coast; off the grid the edge cell's own depth instead."""
    field = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    own, north, east, south, west = dobs.neighbour_fields(field)
    np.testing.assert_array_equal(own, field)
    np.testing.assert_array_equal(north[0], field[0])
    np.testing.assert_array_equal(north[1:], field[:-1])
    np.testing.assert_array_equal(south[-1], field[-1])
    np.testing.assert_array_equal(east[:, -1], field[:, -1])
    np.testing.assert_array_equal(west[:, 0], field[:, 0])
    assert min(float(a.min()) for a in (north, east, south, west)) >= 1.0
