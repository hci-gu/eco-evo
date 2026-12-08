"""Section 349: descend-only bed-depth move mask and the bed-depth import shape of a migrating DM."""
import numpy as np
import pytest

from lib.environments.ecosystem_env import open_pool
from lib.environments.ecosystem_env.constants import EAST, NORTH, SOUTH, WEST
from lib.world import habitat


def test_descend_mask_blocks_only_shallower_neighbours():
    depth = np.array([[50.0, 120.0, 200.0],
                      [120.0, 200.0, 300.0],
                      [200.0, 300.0, 300.0]])
    m = habitat.descend_move_mask(np.array([100.0, 150.0, 250.0]), depth)
    cls = np.digitize(depth, [100.0, 150.0, 250.0])
    H, W = depth.shape
    steps = {NORTH: (-1, 0), SOUTH: (1, 0), WEST: (0, -1), EAST: (0, 1)}
    for d, (dr, dc) in steps.items():
        for r in range(H):
            for c in range(W):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < H and 0 <= cc < W):
                    assert m[d, r, c] == 1.0          # off-grid: the edge masks decide
                else:
                    assert m[d, r, c] == float(cls[rr, cc] >= cls[r, c])


def test_descend_edges_parse():
    assert habitat.parse_descend_edges({}) is None
    np.testing.assert_allclose(habitat.parse_descend_edges({habitat.DESCEND_KEY: [100, 150]}), [100, 150])
    for bad in ([150, 100], [0, 100], ["x"]):
        with pytest.raises(ValueError):
            habitat.parse_descend_edges({habitat.DESCEND_KEY: bad}, "g")


def _dm(**kw):
    base = {"is_decision_maker": True, "outside_density": 1.0, "outside_exchange_rate": 0.01,
            "outside_fill": [0.5] * 12}
    base.update(kw)
    return base


def test_entry_depth_table_parse():
    rows = [{"depth_m": 0, "weight": 1.0}, {"depth_m": 200, "weight": 3.0}]
    out = open_pool.parse(_dm(outside_entry_depth_table=rows), "g")
    assert out["entry"] is None and out["entry_depth"] is not None
    with pytest.raises(ValueError):
        open_pool.parse(_dm(outside_entry_depth_table=rows, outside_entry=[{"edge": "west"}]), "g")
    with pytest.raises(ValueError):   # NDM
        open_pool.parse({"outside_density": 1.0, "outside_exchange_rate": 0.01,
                         "outside_entry_depth_table": rows}, "g")
    with pytest.raises(ValueError):   # needs outside_density
        open_pool.parse({"is_decision_maker": True, "outside_entry_depth_table": rows}, "g")


def test_dm_bed_maps_entry_equilibrium_and_mask():
    depth = np.array([[50.0, 200.0], [200.0, 300.0]])
    spec = _dm(outside_entry_depth_table=[{"depth_m": 0, "weight": 1.0}, {"depth_m": 99.99, "weight": 1.0},
                                          {"depth_m": 100, "weight": 3.0}],
               descend_only_bed_depths=[100.0, 250.0], spawn={"mode": "equilibrium"})
    out = {}
    habitat._dm_bed_maps("g", spec, depth, depth.shape, None, out)
    w = out["g"]["outside_entry_weight"]
    np.testing.assert_allclose(w.mean(), 1.0)
    np.testing.assert_allclose(w / w[0, 0], [[1, 3], [3, 3]])
    np.testing.assert_allclose(out["g"]["equilibrium"], w)
    assert out["g"]["descend_mask"].shape == (4, 2, 2)
    assert out["g"]["descend_mask"][NORTH, 1, 0] == 0.0     # 200 m -> 50 m blocked
    assert out["g"]["descend_mask"][SOUTH, 0, 0] == 1.0     # 50 m -> 200 m free
    none = {}
    habitat._dm_bed_maps("g", _dm(descend_only_bed_depths=[100.0]), None, (2, 2), None, none)
    assert "descend_mask" not in none.get("g", {})          # no depth map: the mask is inert


def test_env_and_tensor_engine_read_the_mask():
    import yaml
    import inference
    from lib.diagnostics.field_diet import bed_class
    # Section 375: the entry table and the mask are site values on the
    # project's entry; the spawn pattern is the library's.
    L = yaml.safe_load(open("fgconfig/fg_library.yaml", encoding="utf-8-sig"))
    L["species_definitions"]["predatory_fish"]["spawn"] = {"mode": "equilibrium"}
    man_text = open("mareld2.yaml", encoding="utf-8-sig").read()
    project = yaml.safe_load(man_text)
    wc = next(g for g in project["decision_makers"] if g["group_id"] == "predatory_fish")
    wc.pop("outside_entry", None)
    wc["outside_entry_depth_table"] = [{"depth_m": 0, "weight": 1.0}, {"depth_m": 149.99, "weight": 1.0},
                                       {"depth_m": 150, "weight": 4.0}]
    wc["descend_only_bed_depths"] = [100.0, 150.0, 250.0]
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lib.yaml")
        yaml.safe_dump(L, open(path, "w"), sort_keys=False)
        manifest = os.path.join(tmp, "manifest.yaml")
        root = os.getcwd().replace(os.sep, "/") + "/"
        text = yaml.safe_dump(project, sort_keys=False)
        for rel in ("maps/", "vindparker.npz"):
            text = text.replace(": " + rel, ": " + root + rel)
        open(manifest, "w").write(text)
        env = inference.build_env(manifest, (16, 16), seed=1, verbose=False, apply_natural_mortality=True,
                                  migration=True, mass_balance=True, tick_hours=6, library_path=path)
    man = yaml.safe_load(open("mareld2.yaml", encoding="utf-8-sig"))
    depth = np.asarray(habitat.load_depth_map(man, "mareld2.yaml", (16, 16)), float)
    i = env.dm_ids.index("predatory_fish")
    expect = habitat.descend_move_mask(np.array([100.0, 150.0, 250.0]), depth)
    m = env.dm_move_mask[i]
    assert np.all(m <= expect)                       # descend mask applied (edges closed on top)
    inner = np.ones((4, 16, 16), bool); inner[NORTH, 0] = inner[SOUTH, -1] = False
    inner[WEST, :, 0] = inner[EAST, :, -1] = False
    np.testing.assert_array_equal(m[inner], expect[inner])
    w = env.open_dm_entry["predatory_fish"]
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-5)
    deep = depth >= 150
    np.testing.assert_allclose(w[deep].mean() / w[~deep].mean(), 4.0, rtol=1e-4)
    b = env.fgs["predatory_fish"].biomass
    np.testing.assert_allclose(b[deep].mean() / b[~deep].mean(), 4.0, rtol=1e-3)
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    np.testing.assert_array_equal(model.dm_move_mask[i].cpu().numpy().reshape(4, 16, 16), m)
    assert bed_class(depth).max() >= 2
