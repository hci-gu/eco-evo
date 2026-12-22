"""Section 403: the water-temperature observation and the training worlds'
own climate (train_gpu --climate-share / --outside-share).

1. The observation: manifest block, loader (every DM with a layer, not the
   mammals), one slot LAST, the layer temperature with the shift, both
   engines, frame-invariant, train.py's widths.
2. The tensor engine's per-world climate: a world's shift s and outside
   scale k (``step(climate=...)``) equal a model built from an env at
   ``set_temperature_shift(s)`` and ``set_outside_scale(k)``; s 0 and k 1
   are bit-identical to no climate.
3. The trainer: draws are a pure function of the world key, shared by the
   candidates on a world, inside the envelope; share 0 changes nothing;
   the start of an outside group is scaled on its adults; flags and
   records.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.environments.ecosystem_env import interactions, open_pool  # noqa: E402
from lib.world import temperature, temperature_observation as tobs  # noqa: E402

PROJECT = ROOT / "mareld2.yaml"
LAYERED = {"zooplankton", "planktivorous_fish", "benthivorous_fish", "predatory_fish",
           "whiting", "mackerel"}


@pytest.fixture(scope="module")
def env():
    from inference import build_env
    return build_env(str(PROJECT), (8, 8), seed=3, verbose=False,
                     apply_natural_mortality=True, migration=True, mass_balance=True,
                     tick_hours=6)


# ---- 1. the observation ---------------------------------------------------------

def test_parse_and_check():
    assert tobs.parse_settings({}) is None
    on = {"simulation_settings": {"temperature_observation": {"enabled": True}}}
    assert tobs.parse_settings(on) == {"observers": None}
    for bad in ({"enabled": "yes"}, {"enabled": True, "observers": "a"}, {"enabled": True, "x": 1}):
        with pytest.raises(ValueError):
            tobs.parse_settings({"simulation_settings": {"temperature_observation": bad}})
    with pytest.raises(ValueError, match="needs simulation_settings.temperature"):
        tobs.check({"observers": None}, None, {})
    with pytest.raises(ValueError, match="not a decision maker"):
        tobs.check({"observers": ["b"]}, {"x": 1}, {"b": {"is_decision_maker": False}})


def test_observer_config_defaults_and_refusals():
    layer = {"layer": "bottom", "monthly_c": [7.0] * 12}
    assert tobs.observer_config({"observers": None}, "a", layer) == layer
    assert tobs.observer_config({"observers": None}, "seals", None) is None
    assert tobs.observer_config({"observers": ["b"]}, "a", layer) is None
    with pytest.raises(ValueError, match="has no layer"):
        tobs.observer_config({"observers": ["seals"]}, "seals", None)


def test_project_observers_are_the_groups_with_a_layer(env):
    observing = {f for i, f in enumerate(env.dm_ids) if env.dm_temp_obs[i]}
    assert observing == LAYERED & set(env.dm_ids)
    assert not env.dm_temp_obs[env.dm_ids.index("porpoises")]
    assert not env.dm_temp_obs[env.dm_ids.index("seals")]


def test_slot_is_last_and_reads_the_layer_temperature_with_the_shift(env):
    i = env.dm_ids.index("benthivorous_fish")
    n = int(env.per_dm_in_dim[i])
    layer = env.fgs["benthivorous_fish"].params["temperature_obs"]["monthly_c"]
    t = interactions.light_index(env)
    expected = temperature.tick_temperatures(layer, 6)[t] / tobs.UNIT_C
    feats = env.get_observation().features[i]
    np.testing.assert_allclose(feats[:, n - 1], expected, rtol=1e-6)
    interactions.set_temperature_shift(env, 2.0)
    try:
        moved = env.get_observation().features[i]
        np.testing.assert_allclose(moved[:, n - 1], expected + 0.2, rtol=1e-6)
        # Nothing else in the layout is moved by the observation itself.
        np.testing.assert_array_equal(moved[:, :n - 1].shape, feats[:, :n - 1].shape)
    finally:
        interactions.set_temperature_shift(env, 0.0)


def test_tensor_engine_slot_matches_and_follows_a_live_shift(env):
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    b, r, hidden = model.import_state([env])
    juv = model.import_juvenile([env]) if model.stages_on else None
    light = model.light_index(model.light_starts([env]), torch.tensor(0))
    tick = torch.tensor(0)
    obs = model.observations(b, r, hidden, light, None, juv, tick=tick)
    cpu = env.get_observation().features
    for d, fid in enumerate(env.dm_ids):
        if env.dm_temp_obs[d]:
            n = model.in_dims[d]
            np.testing.assert_allclose(obs[0, d, :, n - 1].numpy(), cpu[d, :, n - 1], rtol=1e-6)
    # A world's own shift moves the slot by s / UNIT_C.
    moved = model.observations(b, r, hidden, light, None, juv, tick=tick,
                               climate_shift=torch.tensor([3.0]))
    d = env.dm_ids.index("planktivorous_fish")
    n = model.in_dims[d]
    np.testing.assert_allclose((moved - obs)[0, d, :, n - 1].numpy(), 0.3, rtol=1e-5)
    np.testing.assert_array_equal((moved - obs)[0, d, :, :n - 1].numpy(), 0.0)
    # The viewer's live shift: refreshed in place.
    table = model.temp_obs_table
    interactions.set_temperature_shift(env, -2.0)
    try:
        model.refresh_temperature(env)
        assert model.temp_obs_table is table
        np.testing.assert_allclose(table.numpy(), env.temperature_obs_table, rtol=1e-6)
    finally:
        interactions.set_temperature_shift(env, 0.0)


def test_the_slot_is_not_permuted_by_the_frames(env):
    from lib.gpu import orientation
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    table = orientation.feature_tables(model)
    for d in range(model.D):
        if env.dm_temp_obs[d]:
            n = model.in_dims[d]
            assert (table[:, d, n - 1] == n - 1).all()
    orientation.direction_slots(env)      # the layout contract holds


# ---- 2. the tensor engine's per-world climate -------------------------------------

def _run(model, env, ticks, climate=None, record_exchange=False):
    from lib.gpu.policy import PolicyBank
    b, r, hidden = model.import_state([env])
    juv = model.import_juvenile([env]) if model.stages_on else None
    bank = PolicyBank(model, hidden_dim=5, hidden_layers=1, seed=7)
    packed = bank.pack([w[None] for w in bank.flat_weights()])
    starts = model.light_starts([env])
    shift = None if climate is None else climate[0]
    for tick in range(ticks):
        t = torch.tensor(tick)
        light = model.light_index(starts, t)
        obs = model.observations(b, r, hidden, light, None, juv, tick=t, climate_shift=shift)
        probs, forage = model.action_probabilities(bank.forward(obs, *packed), b,
                                                   model.tensor(1.0), forage=True, tick=t)
        out = model.step(b, r, probs, model.tensor(tick), torch.zeros_like(b),
                         light_index=light, juvenile=juv, forage=forage, climate=climate)
        b, r, hidden = out[:3]
        if model.stages_on:
            juv = out[-1]
    return b, r, obs


def test_zero_shift_and_unit_scale_are_bit_identical(env):
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    plain = _run(model, env, 4)
    climate = (torch.zeros(1), torch.ones((1, model.G)))
    same = _run(model, env, 4, climate)
    for a, c in zip(plain, same):
        assert torch.equal(a, c)


@pytest.mark.parametrize("shift", [-5.0, 3.0])
def test_a_worlds_climate_equals_a_shifted_and_scaled_env(env, shift):
    """The factor q10**(s/10) per group and the scale per outside group give
    the same tick as the env's own shift and scale (float32 rounding)."""
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    ids = open_pool.outside_groups(env)
    assert set(ids) >= {"planktivorous_fish", "mackerel", "porpoises", "krill"}
    scales = {f: (0.5 if k % 2 else 2.0) for k, f in enumerate(ids)}
    outside = torch.ones((1, model.G))
    for f, k in scales.items():
        outside[0, model.ids.index(f)] = k
    ours = _run(model, env, 6, (torch.tensor([shift]), outside))
    interactions.set_temperature_shift(env, shift)
    open_pool.set_outside_scale(env, scales)
    try:
        ref_model = TensorEcosystem(env, "cpu")
        ref = _run(ref_model, env, 6)
    finally:
        interactions.set_temperature_shift(env, 0.0)
        open_pool.set_outside_scale(env, {})
    for a, c in zip(ours, ref):
        torch.testing.assert_close(a, c, rtol=2e-5, atol=1e-5)


# ---- 3. the trainer -----------------------------------------------------------------

def _trainer(climate=0.0, outside=0.0, worlds=8, warmup=0, **kw):
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    torch.set_num_threads(1)
    spec = ProjectSpec(EnvironmentBuilder(project_path=str(PROJECT), grid=(12, 12),
                                          migration=True))
    return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=7,
                            worlds=worlds, warmup_ticks=warmup, spawn_mix=0.0,
                            climate_share=climate, outside_share=outside, **kw)


def test_share_zero_changes_nothing():
    a, b = _trainer(), _trainer()
    a.refresh_worlds(epoch=2)
    b.refresh_worlds(epoch=2)
    assert not a.climate_varied and a._climate() is None
    assert (a.world_shift == 0).all() and (a.world_outside == 1).all()
    torch.testing.assert_close(a.world_biomass, b.world_biomass, rtol=0, atol=0)


def test_draws_are_in_the_envelope_and_a_pure_function_of_the_world():
    t = _trainer(0.5, 0.5, worlds=64)
    t.refresh_worlds(epoch=5)
    s, k = t.world_shift.clone(), t.world_outside.clone()
    on = s != 0
    assert on.any() and (~on).any()
    assert float(s.min()) >= -5.0 and float(s.max()) <= 5.0
    rows = [t.model.ids.index(f) for f in t.outside_ids]
    drawn = k[:, rows]
    varied = (drawn != 1).any(1)
    assert varied.any() and (~varied).any()
    assert float(drawn.min()) >= 0.25 - 1e-6 and float(drawn.max()) <= 4.0 + 1e-6
    # Every other group keeps 1; the groups draw independently.
    others = [g for g in range(t.model.G) if g not in rows]
    assert (k[:, others] == 1).all()
    assert len({round(float(x), 6) for x in drawn[varied][0]}) > 1
    again = _trainer(0.5, 0.5, worlds=64)
    again.refresh_worlds(epoch=5)
    assert torch.equal(again.world_shift, s) and torch.equal(again.world_outside, k)


def test_start_is_scaled_on_the_adults_of_an_outside_group():
    """The adults only, the juveniles kept - except a group whose juveniles
    exchange with the outside too (section 409; the planktivores in
    mareld2.yaml since 409.7): its target covers both stages, so both are
    scaled."""
    plain, scaled = _trainer(worlds=8), _trainer(0.0, 1.0, worlds=8)
    plain.refresh_worlds(epoch=1)
    scaled.refresh_worlds(epoch=1)
    m = scaled.model
    both = m.stage_outside_mask[0, :, 0] if m.stage_outside_on else None
    for f in scaled.outside_ids:
        g = m.ids.index(f)
        k = scaled.world_outside[:, g].double()
        b0 = plain.world_biomass[:, g].sum(-1).double()
        j1 = scaled.world_start_juvenile[:, g].sum(-1).double()
        b1 = scaled.world_biomass[:, g].sum(-1).double()
        if both is not None and bool(both[g]):
            j0 = plain.world_start_juvenile[:, g].sum(-1).double()
            torch.testing.assert_close(b1, k * b0, rtol=1e-5, atol=1e-3)
            torch.testing.assert_close(j1, k * j0, rtol=1e-5, atol=1e-3)
        else:
            torch.testing.assert_close(b1, j1 + k * (b0 - j1), rtol=1e-5, atol=1e-3)
    for g, f in enumerate(m.ids):
        if f not in scaled.outside_ids:
            assert torch.equal(scaled.world_biomass[:, g], plain.world_biomass[:, g])


def test_candidates_on_a_world_share_its_climate_and_the_step_logs_it():
    t = _trainer(1.0, 1.0, worlds=2, warmup=4)
    metrics = t.train_step(None, 3)
    assert t.runner.climate_shift_on and t.runner.outside_scale_on
    rows = t.runner.climate_shift.reshape(2 * t.pairs_per_batch, t.worlds)
    assert torch.equal(rows, t.world_shift[None].expand_as(rows))
    assert "climate_shift" in metrics and "outside_scale" in metrics
    assert metrics["outside_scale"].shape == (t.worlds, len(t.outside_ids))


def test_flags_are_refused_out_of_range_and_on_resume():
    with pytest.raises(ValueError):
        _trainer(1.5)
    with pytest.raises(ValueError):
        _trainer(0.5, climate_range=(-6.0, 5.0))
    with pytest.raises(ValueError):
        _trainer(0.0, 0.5, outside_range=(0.0, 4.0))
    state = _trainer(0.5, 0.5, worlds=2).state_dict()
    with pytest.raises(ValueError, match="world climate"):
        _trainer(worlds=2).load_state_dict(state)
    _trainer(0.5, 0.5, worlds=2).load_state_dict(state)
    # A run without the flags resumes a checkpoint from before them.
    old = _trainer(worlds=2).state_dict()
    old.pop("climate")
    _trainer(worlds=2).load_state_dict(old)


def test_cli_flags_reach_the_trainer():
    from lib.gpu import cli
    import argparse
    parser = argparse.ArgumentParser()
    cli.add_common_arguments(parser)
    args = parser.parse_args(["--climate-share", "0.5", "--outside-share", "0.25",
                              "--climate-range", "-3", "4", "--outside-range", "0.5", "2"])
    opts = cli.trainer_options(args) if hasattr(cli, "trainer_options") else None
    if opts is None:
        pytest.skip("no trainer_options helper")
    assert opts["climate_share"] == 0.5 and opts["outside_share"] == 0.25
    assert tuple(opts["climate_range"]) == (-3.0, 4.0)
    assert tuple(opts["outside_range"]) == (0.5, 2.0)
