"""Section 409: the juveniles' exchange with the outside of a migrating,
staged decision maker (``juvenile_stage.outside_exchange``;
stages.outside_exchange, the GPU ``_stage_outside_exchange``).

Contracts asserted:

1. The key is a boolean, needs ``outside_density`` on the group, and is a
   site value (project entry, merged over the library; the repository
   library carries none). ``mareld2.yaml`` sets it on the planktivores
   since 409.7; the tests here force it on or off in a manifest copy, so
   they hold whatever the manifest carries.
2. Without the key nothing runs: no ids, the step is a no-op, the tensor
   model's flag is off.
3. One step is exact. Target T_J = T_A(t) s / (1 - s) at the group's rate;
   an export leaves pro rata with each cell's J and takes the reserve pro
   rata with the biomass; an import joins the residents pro rata with the
   biomass of the cells holding a unit, at each cell's own fill (no cell
   changes its fill; no cell is marked for the sweep); with no such cell
   the arrivals take the entry cells at the arrival fill and are marked.
   The flows are ADDED to the exchange books and to the tick's net
   exchange (the reward ledger), and booked as the juvenile leg.
4. An outside scale (366, 403) moves the juveniles' target with the adults'.
5. GPU parity: the step alone (state, books, marked cells) and whole
   ticks with a recruit import and emigration beside it, import and
   export, with the ledger's net exchange.
6. The trainer scales the start of such a group on both stages; the crop
   window's in-place swap equals a fresh model with the key on.
7. The FG editor's row round-trips and refuses what the engine refuses.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.config import site_parameters as sp  # noqa: E402
from lib.environments.ecosystem_env import open_pool, stages  # noqa: E402
from lib.environments.ecosystem_env.loss_accounting import FLOW_BOOKS  # noqa: E402
from lib.world.functional_group import FunctionalGroup  # noqa: E402
from test_gpu_ecosystem import _assert_parity, device, numpy  # noqa: E402,F401
from test_open_population import OPEN, block, env_with  # noqa: E402

PROJECT = ROOT / "mareld2.yaml"
K = OPEN["outside_exchange_rate"]              # 0.2 per tick
CELLS = 20                                     # the fixture's 4 x 5 grid
ADULT_TARGET = OPEN["outside_density"] * CELLS  # 40 t
SHARE = 0.3


def window(**kw):
    return dict(block(start=SHARE, **kw), outside_exchange=True)


def target_j(scale=1.0):
    s = float(np.float32(SHARE))
    return scale * ADULT_TARGET * s / (1.0 - s)


def fresh(env, fid="a"):
    """Empty books and a known net exchange to add to."""
    for attr in ("loss_exchange", "gain_exchange", "loss_juvenile_exchange",
                 "gain_juvenile_exchange"):
        setattr(env, attr, {})
    env.tick_import_cells = {}
    env.tick_exchange_biomass[fid] = 1.0
    env.tick_exchange_reserve[fid] = 2.0
    env.tick_exchange_energy[fid] = 3.0


# ---- 1. the key ---------------------------------------------------------------

def test_the_key_is_checked():
    base = {"is_decision_maker": True}
    spec = stages.settings(FunctionalGroup("a", dict(base, juvenile_stage=window(), **OPEN)))
    assert spec["outside"] is True
    assert stages.settings(FunctionalGroup("a", dict(base, juvenile_stage=block())))["outside"] is False
    off = dict(block(), outside_exchange=False)
    assert stages.settings(FunctionalGroup("a", dict(base, juvenile_stage=off)))["outside"] is False
    with pytest.raises(ValueError, match="needs outside_density"):
        stages.settings(FunctionalGroup("a", dict(base, juvenile_stage=window())))
    for bad in ("yes", 1, 0.5):
        with pytest.raises(ValueError, match="true or false"):
            stages.settings(FunctionalGroup("a", dict(
                base, juvenile_stage=dict(block(), outside_exchange=bad), **OPEN)))


def test_it_is_a_site_value():
    assert "outside_exchange" in sp.SITE_STAGE_KEYS
    library = {"species_definitions": {"a": {"juvenile_stage": block()}}}
    project = {"decision_makers": [{"group_id": "a", "outside_density": 2.0,
                                    "juvenile_stage": {"outside_exchange": True}}]}
    merged = sp.merge_library(library, project)["species_definitions"]["a"]
    assert merged["juvenile_stage"]["outside_exchange"] is True
    assert merged["juvenile_stage"]["growth_ratio"] == 4.0
    assert "outside_exchange" not in library["species_definitions"]["a"]["juvenile_stage"]
    spec = {"juvenile_stage": dict(block(), outside_exchange=True)}
    assert sp.pop_site_values(spec) == {"juvenile_stage": {"outside_exchange": True}}
    assert "outside_exchange" not in spec["juvenile_stage"]
    entry = {"group_id": "a"}
    sp.store_site_values(entry, {"juvenile_stage": {"outside_exchange": True}})
    assert entry["juvenile_stage"] == {"outside_exchange": True}
    from lib.config.config_loader import load_config
    assert not sp.library_site_keys(load_config(str(ROOT / "fgconfig" / "fg_library.yaml")))


# ---- 2. off -------------------------------------------------------------------

def test_without_the_key_nothing_runs(device):
    from lib.gpu.ecosystem import TensorEcosystem
    env = env_with({"a": block(start=SHARE)}, regen={"a": OPEN}, daylight=False)
    assert env.stage_outside_ids == []
    a = env.fgs["a"]
    a.biomass = np.full(a.biomass.shape, 5.0, dtype=np.float32)
    a.juvenile = np.full(a.biomass.shape, 0.1, dtype=np.float32)
    before = (a.biomass.copy(), a.juvenile.copy(), a.energy_reserve.copy())
    stages.outside_exchange(env)
    for old, new in zip(before, (a.biomass, a.juvenile, a.energy_reserve)):
        assert np.array_equal(old, new)
    assert not TensorEcosystem(env, device).stage_outside_on


def test_the_flow_books_carry_the_leg():
    names = dict(FLOW_BOOKS)
    assert names["juvenile_import"] == "gain_juvenile_exchange"
    assert names["juvenile_export"] == "loss_juvenile_exchange"
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False)
    assert env.stage_outside_ids == ["a"]
    assert env.gain_juvenile_exchange["a"] == 0.0 and env.loss_juvenile_exchange["a"] == 0.0


# ---- 3. one exact step --------------------------------------------------------

def test_an_export_leaves_pro_rata_with_the_juveniles():
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False)
    a = env.fgs["a"]
    rng = np.random.default_rng(1)
    a.biomass = rng.uniform(4.0, 6.0, a.biomass.shape).astype(np.float32)
    a.juvenile = (a.biomass * rng.uniform(0.3, 0.6, a.biomass.shape)).astype(np.float32)
    a.energy_reserve = (a.biomass * rng.uniform(100.0, 400.0, a.biomass.shape)).astype(np.float32)
    b0, j0, r0 = (x.astype(np.float64).copy() for x in (a.biomass, a.juvenile, a.energy_reserve))
    assert j0.sum() > target_j()
    fresh(env)
    stages.outside_exchange(env)
    export = (j0.sum() - target_j()) * (1.0 - math.exp(-K))
    part = export / j0.sum()
    np.testing.assert_allclose(a.juvenile, j0 * (1.0 - part), rtol=1e-5)
    np.testing.assert_allclose(a.biomass, b0 - j0 * part, rtol=1e-5)
    np.testing.assert_allclose(a.energy_reserve / a.biomass, r0 / b0, rtol=1e-5)     # one fill
    assert float(a.juvenile.astype(np.float64).sum()) == pytest.approx(
        target_j() + (j0.sum() - target_j()) * math.exp(-K), rel=1e-5)
    leaving = float((r0 * j0 * part / b0).sum())
    ec = float(a.params["energy_content"])
    assert env.loss_exchange["a"] == pytest.approx(export, rel=1e-5)
    assert env.loss_juvenile_exchange["a"] == pytest.approx(export, rel=1e-5)
    assert env.gain_exchange["a"] == 0.0 and env.gain_juvenile_exchange["a"] == 0.0
    assert env.tick_exchange_biomass["a"] == pytest.approx(1.0 - export, rel=1e-5)
    assert env.tick_exchange_reserve["a"] == pytest.approx(2.0 - leaving, rel=1e-4)
    assert env.tick_exchange_energy["a"] == pytest.approx(3.0 - export * ec - leaving, rel=1e-4)
    assert env.tick_import_cells == {}


def test_an_import_joins_the_residents_at_their_own_fill():
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False)
    a = env.fgs["a"]
    rng = np.random.default_rng(2)
    a.biomass = rng.uniform(1.0, 3.0, a.biomass.shape).astype(np.float32)
    a.biomass[0, 0] = 0.0                                      # an empty cell stays empty
    a.juvenile = (a.biomass * np.float32(0.05)).astype(np.float32)
    a.energy_reserve = (a.biomass * rng.uniform(100.0, 400.0, a.biomass.shape)).astype(np.float32)
    b0, j0, r0 = (x.astype(np.float64).copy() for x in (a.biomass, a.juvenile, a.energy_reserve))
    assert j0.sum() < target_j()
    fresh(env)
    stages.outside_exchange(env)
    net = (target_j() - j0.sum()) * (1.0 - math.exp(-K))
    x = net / b0.sum()
    np.testing.assert_allclose(a.biomass, b0 * (1.0 + x), rtol=1e-5)
    np.testing.assert_allclose(a.juvenile, j0 + b0 * x, rtol=1e-5)
    np.testing.assert_allclose(a.energy_reserve, r0 * (1.0 + x), rtol=1e-5)          # no fill moved
    assert a.biomass[0, 0] == 0.0 and a.juvenile[0, 0] == 0.0
    ec = float(a.params["energy_content"])
    assert env.gain_exchange["a"] == pytest.approx(net, rel=1e-6)
    assert env.gain_juvenile_exchange["a"] == pytest.approx(net, rel=1e-6)
    assert env.loss_exchange["a"] == 0.0
    assert env.tick_exchange_biomass["a"] == pytest.approx(1.0 + net, rel=1e-5)
    assert env.tick_exchange_reserve["a"] == pytest.approx(2.0 + r0.sum() * x, rel=1e-4)
    assert env.tick_exchange_energy["a"] == pytest.approx(3.0 + net * ec + r0.sum() * x, rel=1e-4)
    assert env.tick_import_cells == {}                          # the sweep spares nothing for it


def test_with_no_resident_cell_the_arrivals_take_the_entry_cells():
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False,
                   min_split=10000.0, extinction_factor=0.5)   # the library's unit is in kg
    a = env.fgs["a"]
    assert stages.outside_unit(a) == 10.0
    a.biomass = np.full(a.biomass.shape, 5.0, dtype=np.float32)   # below one unit everywhere
    a.juvenile = np.full(a.biomass.shape, 0.1, dtype=np.float32)
    a.energy_reserve = (a.biomass * np.float32(200.0)).astype(np.float32)
    b0, r0 = a.biomass.astype(np.float64).copy(), a.energy_reserve.astype(np.float64).copy()
    fresh(env)
    stages.outside_exchange(env)
    net = (target_j() - 0.1 * CELLS) * (1.0 - math.exp(-K))
    arrivals = a.biomass.astype(np.float64) - b0
    assert arrivals.sum() == pytest.approx(net, rel=1e-5)
    assert np.all(arrivals[:, 1:] == 0.0)                       # OPEN enters on the west edge
    np.testing.assert_allclose(arrivals[:, 0], net / 4.0, rtol=1e-5)
    me = float(a.max_energy_reserve)
    np.testing.assert_allclose(a.energy_reserve.astype(np.float64) - r0,
                               arrivals * 0.6 * me, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(env.tick_import_cells["a"][0], arrivals, rtol=1e-5)
    # A unit above the sweep's threshold never hands an arrival to the sweep.
    b = FunctionalGroup("b", {"is_decision_maker": True, "min_split_biomass": 2000.0,
                              "extinction_threshold_factor": 1.5})
    assert stages.outside_unit(b) == 3.0


# ---- 4. the outside scale ------------------------------------------------------

def test_an_outside_scale_moves_the_juveniles_target():
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False)
    a = env.fgs["a"]
    open_pool.set_outside_scale(env, {"a": 2.5})
    a.biomass = np.full(a.biomass.shape, 5.0, dtype=np.float32)
    a.juvenile = np.full(a.biomass.shape, 0.5, dtype=np.float32)
    j0 = 0.5 * CELLS
    fresh(env)
    stages.outside_exchange(env)
    assert float(a.juvenile.astype(np.float64).sum()) == pytest.approx(
        target_j(2.5) + (j0 - target_j(2.5)) * math.exp(-K), rel=1e-5)


def test_the_viewer_slider_shows_both_stages():
    plain = env_with({"a": block(start=SHARE)}, regen={"a": OPEN}, daylight=False)
    both = env_with({"a": window()}, regen={"a": OPEN}, daylight=False)
    assert open_pool.outside_info(plain)["a"] == {"density": 2.0, "total": pytest.approx(ADULT_TARGET)}
    info = open_pool.outside_info(both)["a"]
    s = float(np.float32(SHARE))
    assert info["total"] == pytest.approx(ADULT_TARGET / (1.0 - s), rel=1e-6)
    assert info["density"] == pytest.approx(2.0 / (1.0 - s), rel=1e-6)


# ---- 5. GPU parity -------------------------------------------------------------

def _state(env, low_j, unit_cells=True):
    a = env.fgs["a"]
    rng = np.random.default_rng(3)
    a.biomass = rng.uniform(4.0, 6.0, a.biomass.shape).astype(np.float32)
    if not unit_cells:
        a.biomass[:] = np.float32(5.0)
    a.juvenile = (a.biomass * np.float32(0.02 if low_j else 0.6)).astype(np.float32)
    a.energy_reserve = (a.biomass * rng.uniform(100.0, 400.0, a.biomass.shape)).astype(np.float32)


@pytest.mark.parametrize("case", ["import", "export", "entry", "scaled"])
def test_gpu_step_matches_the_reference(device, case):
    import torch
    from lib.gpu.ecosystem import TensorEcosystem
    kw = dict(min_split=10000.0, extinction_factor=0.5) if case == "entry" else {}
    env = env_with({"a": window()}, regen={"a": OPEN}, daylight=False, **kw)
    _state(env, low_j=case != "export")
    model = TensorEcosystem(env, device)
    assert model.stage_outside_on
    b, r, _hidden = model.import_state([env])
    juv = model.import_juvenile([env])
    climate = None
    if case == "scaled":
        outside = torch.ones((1, model.G), device=model.device)
        outside[0, model.ids.index("a")] = 2.5
        climate = model.climate_factors((None, outside))
        open_pool.set_outside_scale(env, {"a": 2.5})
    record = {}
    nb, nr, nj, marked = model._stage_outside_exchange(b, r, juv, None, record, climate)
    fresh(env)
    env.tick_exchange_biomass["a"] = env.tick_exchange_reserve["a"] = 0.0
    env.tick_exchange_energy["a"] = 0.0
    stages.outside_exchange(env)
    want_b, want_r, _ = model.import_state([env])
    np.testing.assert_allclose(numpy(nb), numpy(want_b), rtol=2e-6, atol=1e-6)
    np.testing.assert_allclose(numpy(nr), numpy(want_r), rtol=2e-6, atol=1e-3)
    np.testing.assert_allclose(numpy(nj), numpy(model.import_juvenile([env])), rtol=2e-6, atol=1e-6)
    g = model.ids.index("a")
    for name, attr in (("juvenile_import", "gain_juvenile_exchange"),
                       ("juvenile_export", "loss_juvenile_exchange"),
                       ("import", "gain_exchange"), ("exchange", "loss_exchange")):
        assert float(record[name][0, g]) == pytest.approx(getattr(env, attr)["a"], rel=1e-5, abs=1e-6)
        others = [k for k in range(model.G) if k != g]
        assert float(record[name][0, others].abs().sum()) == 0.0
    for key in ("biomass", "reserve", "energy"):
        assert float(record[f"exchange_{key}"][0, g]) == pytest.approx(
            getattr(env, f"tick_exchange_{key}")["a"], rel=1e-4, abs=1e-3)
    cells = env.tick_import_cells.get("a")
    if case == "entry":
        np.testing.assert_allclose(numpy(marked[0, g]).reshape(env.H, env.W), cells[0], rtol=1e-5)
    else:
        assert cells is None and float(marked.abs().sum()) == 0.0
    # Every other group's rows come back as they went in.
    for new, old in ((nb, b), (nr, r), (nj, juv)):
        assert torch.equal(new[:, others], old[:, others])


@pytest.mark.parametrize("density", [2.0, 0.01])      # the adults import / export
@pytest.mark.parametrize("share", [0.3, 0.02])        # the juveniles import / export
def test_gpu_ticks_match_the_reference(device, density, share):
    stage = dict(block(start=share, recruit=4.0, emigration=[1.5, 0.3]), outside_exchange=True)
    env = env_with({"a": stage, "b": block(emigration=[0.8, 0.4])},
                   regen={"a": dict(OPEN, outside_density=density)}, mortality=True,
                   handling=0.3)
    model = _assert_parity(env, device, ticks=8, base_tol=1e-5, exchange=True)
    assert model.stage_outside_on and model.stage_exchange_on and model.open_dm_on


def test_gpu_ticks_match_on_the_calendar(device):
    """The start share and the season follow the month on both engines."""
    monthly = [0.42, 0.41, 0.40, 0.40, 0.39, 0.39, 0.41, 0.43, 0.45, 0.44, 0.43, 0.42]
    stage = dict(block(start=monthly, recruit=4.0), outside_exchange=True)
    season = [0.8, 0.8, 0.8, 0.9, 1.1, 1.3, 1.3, 1.3, 1.1, 1.0, 0.8, 0.8]
    env = env_with({"a": stage}, regen={"a": dict(OPEN, outside_season=season)},
                   mortality=True, handling=0.3)
    _assert_parity(env, device, ticks=8, base_tol=1e-5, exchange=True)


# ---- 6. the trainer and the crop window ----------------------------------------

KEY_LINE = "      outside_exchange: true\n"


def manifest_with_the_key(tmp_path, key=True):
    """mareld2.yaml with the planktivores' key forced on (or, ``key=False``,
    off) whatever the repository manifest carries, and absolute map paths."""
    text = open(PROJECT, encoding="utf-8-sig").read()
    assert text.count(KEY_LINE) <= 1
    text = text.replace(KEY_LINE, "")
    old = "      recruit_import: 0.527\n"
    assert text.count(old) == 1
    if key:
        text = text.replace(old, old + KEY_LINE)
    root = str(ROOT).replace(os.sep, "/") + "/"
    for rel in ("maps/", "vindparker.npz"):
        text = text.replace(": " + rel, ": " + root + rel)
    path = tmp_path / ("window.yaml" if key else "closed.yaml")
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_the_project_key_reaches_both_engines(tmp_path):
    from inference import build_env
    from lib.gpu.ecosystem import TensorEcosystem
    env = build_env(manifest_with_the_key(tmp_path), (8, 8), seed=3, verbose=False,
                    apply_natural_mortality=True, migration=True, mass_balance=True, tick_hours=6)
    assert env.stage_outside_ids == ["planktivorous_fish"]
    model = TensorEcosystem(env, "cpu")
    assert model.stage_outside_on
    assert bool(model.stage_outside_mask[0, model.ids.index("planktivorous_fish"), 0])
    assert int(model.stage_outside_mask.sum()) == 1
    plain = build_env(manifest_with_the_key(tmp_path, key=False), (8, 8), seed=3, verbose=False,
                      apply_natural_mortality=True, migration=True, mass_balance=True, tick_hours=6)
    assert plain.stage_outside_ids == []
    assert not TensorEcosystem(plain, "cpu").stage_outside_on


@pytest.mark.usefixtures("pinned_inference_start")
def test_the_budget_closes_with_the_key_on_both_engines(tmp_path, device):
    """Section 370's closure dB = growth + import - losses per tick, and the
    juvenile leg's books inside their parents and equal on both engines."""
    import inference
    from lib.environments.ecosystem_env.currents import CurrentConfig
    from lib.environments.ecosystem_env.loss_accounting import closure
    from lib.gpu.inference import GpuStepper
    from test_budget_books import _check_sub_books, _check_tick, _install, _totals
    from test_inference_gpu_engine import _policies
    project = manifest_with_the_key(tmp_path)

    def world():
        return inference.build_env(project, (6, 7), seed=3, verbose=False,
                                   apply_natural_mortality=True, migration=True,
                                   currents=CurrentConfig(0.1, 20, 0, 12.0), mass_balance=True)

    cpu, gpu = world(), world()
    policies, mean, var = _policies(cpu)
    _install(cpu, policies, mean, var)
    stepper = GpuStepper([gpu], policies, mean, var, device=device)
    fid = "planktivorous_fish"
    try:
        before_cpu, before_gpu = _totals(cpu), _totals(gpu)
        for _ in range(12):
            books_cpu = {f: closure(cpu, f) for f in cpu.fgs}
            books_gpu = {f: closure(gpu, f) for f in gpu.fgs}
            cpu.step(cpu.policy_controller.forward(cpu.get_observation()))
            stepper.step()
            before_cpu = _check_tick(cpu, before_cpu, books_cpu)
            before_gpu = _check_tick(gpu, before_gpu, books_gpu)
    finally:
        stepper.close()
    for env in (cpu, gpu):
        _check_sub_books(env)
        moved = env.gain_juvenile_exchange[fid] + env.loss_juvenile_exchange[fid]
        assert moved > 0.0
        assert (env.gain_recruit[fid] + env.gain_adult_import[fid] + env.gain_juvenile_exchange[fid]
                <= env.gain_exchange[fid] * (1.0 + 1e-6))
        assert (env.loss_emigration[fid] + env.loss_juvenile_exchange[fid]
                <= env.loss_exchange[fid] * (1.0 + 1e-6))
        assert all(v == 0.0 for f, v in env.gain_juvenile_exchange.items() if f != fid)
    scale = float(cpu.fgs[fid].biomass.sum())
    for attr in ("gain_juvenile_exchange", "loss_juvenile_exchange", "gain_exchange", "loss_exchange"):
        got, ref = getattr(gpu, attr)[fid], getattr(cpu, attr)[fid]
        assert abs(got - ref) <= 1e-4 * abs(ref) + 1e-6 * 12 * scale, (attr, got, ref)


def _trainer(project, outside=0.0, worlds=8, **kw):
    import torch
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    torch.set_num_threads(1)
    spec = ProjectSpec(EnvironmentBuilder(project_path=project, grid=(12, 12), migration=True))
    return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=7,
                            worlds=worlds, warmup_ticks=0, spawn_mix=0.0,
                            climate_share=0.0, outside_share=outside, **kw)


def test_the_trainer_scales_the_start_on_both_stages(tmp_path):
    import torch
    project = manifest_with_the_key(tmp_path)
    plain, scaled = _trainer(project), _trainer(project, outside=1.0)
    plain.refresh_worlds(epoch=1)
    scaled.refresh_worlds(epoch=1)
    m = scaled.model
    g = m.ids.index("planktivorous_fish")
    k = scaled.world_outside[:, g, None]
    assert (k != 1).any()
    torch.testing.assert_close(scaled.world_biomass[:, g], k * plain.world_biomass[:, g],
                               rtol=1e-6, atol=0.0)
    torch.testing.assert_close(scaled.world_start_juvenile[:, g],
                               k * plain.world_start_juvenile[:, g], rtol=1e-6, atol=0.0)
    # A staged outside group without the key: none in the project besides
    # the planktivores, so every other outside group keeps the adults' rule.
    for f in scaled.outside_ids:
        h = m.ids.index(f)
        if h == g:
            continue
        kk = scaled.world_outside[:, h].double()
        b0 = plain.world_biomass[:, h].sum(-1).double()
        j0 = scaled.world_start_juvenile[:, h].sum(-1).double()
        torch.testing.assert_close(scaled.world_biomass[:, h].sum(-1).double(),
                                   j0 + kk * (b0 - j0), rtol=1e-5, atol=1e-3)


def test_the_crop_swap_equals_a_fresh_model_with_the_key(tmp_path):
    import torch
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    project = manifest_with_the_key(tmp_path)

    def trainer(window=None):
        builder = EnvironmentBuilder(project, grid=(60, 60), migration=True, mortality=True,
                                     crop=(30, 30))
        return TensorARSTrainer(ProjectSpec(builder, seed=11, window=window), device="cpu",
                                execution="eager", n_deltas=2, hidden_dim=6, worlds=1, seed=11)

    def step(t, epoch):
        torch.manual_seed(0)
        t.train_step(None, 4, epoch, deltas=t.make_deltas())
        return t.rewards.clone(), [w.clone() for w in t.theta]

    moved = trainer()
    assert moved.model.stage_outside_on
    epoch = 3
    target = moved.window_for(epoch)
    assert target != moved.window
    fresh_one = trainer(window=target)
    r_moved, th_moved = step(moved, epoch)
    r_fresh, th_fresh = step(fresh_one, epoch)
    assert torch.equal(r_moved, r_fresh)
    for x, y in zip(th_moved, th_fresh):
        assert torch.equal(x, y)


# ---- 7. the FG editor ----------------------------------------------------------

def test_the_editor_row_round_trips():
    pytest.importorskip("ruamel.yaml")
    sys.path.insert(0, str(ROOT / "fgconfig"))
    fgconfig = pytest.importorskip("fgconfig")
    field_help = pytest.importorskip("field_help")
    app = fgconfig.FGConfigApp
    rows = {"juvenile_growth_ratio": "4.5", "juvenile_graduation_rate": "0.48",
            "juvenile_recruitment": ", ".join(["1"] * 12), "juvenile_start_share": "0.4",
            "juvenile_recruit_import": "0.527", "juvenile_outside_exchange": True}
    species = {"is_decision_maker": True, **OPEN}
    got, error = app._collect_juvenile_block(rows, "planktivorous_fish", species=species)
    assert error is None and got["outside_exchange"] is True
    got, error = app._collect_juvenile_block(dict(rows, juvenile_outside_exchange=False),
                                             "planktivorous_fish", species=species)
    assert error is None and "outside_exchange" not in got
    got, error = app._collect_juvenile_block(rows, "whiting", species={"is_decision_maker": True})
    assert got is None and "needs outside_density" in error
    assert "juvenile_outside_exchange" in field_help.FIELD_HELP
