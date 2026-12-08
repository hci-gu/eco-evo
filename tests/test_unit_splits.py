"""Section 159: no split hands off less than one ``min_split_biomass`` unit."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.environments.ecosystem_env.decisions import merge_subunit_fractions
from test_gpu_ecosystem import DEVICES, _assert_parity, make_env


def stub_env(biomass, unit=0.05, unit_splits=True):
    """One DM, one cell per entry of ``biomass`` (t), 2 eat actions."""
    b = np.asarray(biomass, dtype=np.float32).reshape(1, 1, -1)
    return SimpleNamespace(
        unit_splits=unit_splits, dtype=np.float32,
        dm_min_split=np.array([unit], dtype=np.float32),
        dm_ids=["porp"], fgs={"porp": SimpleNamespace(biomass=b[0])})


def probs_for(*cells):
    """Each cell: (N, E, S, W, rest, eat1, eat2) -> (1, 7, 1, n)."""
    p = np.asarray(cells, dtype=np.float32).T
    return p.reshape(1, p.shape[0], 1, p.shape[1])


def spatial(p):
    return np.concatenate([p[0, :4, 0], p[0, 4:, 0].sum(axis=0, keepdims=True)])


def test_subunit_fractions_go_to_the_unit_fractions():
    # 200 kg: N 60 kg and stay 120 kg hold an animal, E 20 kg does not.
    env = stub_env([0.2])
    p = probs_for((0.3, 0.1, 0.0, 0.0, 0.2, 0.3, 0.1))
    out = merge_subunit_fractions(env, p)
    np.testing.assert_allclose(spatial(out)[:, 0], [1 / 3, 0, 0, 0, 2 / 3], rtol=1e-6)
    # eat/rest mix inside stay kept: 0.2 : 0.3 : 0.1
    np.testing.assert_allclose(out[0, 4:, 0, 0] / out[0, 4:, 0, 0].sum(),
                               [1 / 3, 1 / 2, 1 / 6], rtol=1e-6)


def test_no_unit_fraction_collapses_to_the_largest():
    # 70 kg: N 21, E 7, stay 42 kg - none holds an animal, stay is largest.
    env = stub_env([0.07, 0.07])
    p = probs_for((0.3, 0.1, 0.0, 0.0, 0.2, 0.4, 0.0),
                  (0.6, 0.0, 0.0, 0.0, 0.1, 0.2, 0.1))
    out = merge_subunit_fractions(env, p)
    np.testing.assert_allclose(spatial(out)[:, 0], [0, 0, 0, 0, 1], atol=1e-7)
    np.testing.assert_allclose(out[0, 4:, 0, 0], [1 / 3, 2 / 3, 0], rtol=1e-6)
    # Second cell: N 42 kg is the largest fraction, the cell moves whole.
    np.testing.assert_allclose(spatial(out)[:, 1], [1, 0, 0, 0, 0], atol=1e-7)


def test_sub_unit_cells_and_the_opt_out_are_untouched():
    p = probs_for((0.3, 0.1, 0.0, 0.0, 0.2, 0.3, 0.1),
                  (0.3, 0.1, 0.0, 0.0, 0.2, 0.3, 0.1))
    out = merge_subunit_fractions(stub_env([0.03, 0.0]), p)
    np.testing.assert_array_equal(out, p)
    one = p[..., :1]
    for env in (stub_env([0.2], unit_splits=False), stub_env([0.2], unit=0.0)):
        np.testing.assert_array_equal(merge_subunit_fractions(env, one), one)


def test_random_distributions_keep_every_fraction_at_a_unit():
    rng = np.random.default_rng(5)
    n = 4000
    biomass = rng.uniform(0.05, 0.4, n)
    raw = rng.dirichlet(np.full(7, 0.6), n)
    env = stub_env(biomass)
    out = merge_subunit_fractions(env, probs_for(*raw))
    frac = spatial(out)                                   # (5, n)
    np.testing.assert_allclose(out[0, :, 0].sum(axis=0), 1.0, atol=2e-6)
    mass = frac * biomass[None].astype(np.float32)
    assert np.all((frac == 0) | (mass >= 0.05 * (1 - 1e-6)))
    # A fraction that already held a unit is never dropped.
    before = spatial(probs_for(*raw)) * biomass[None]
    assert np.all(frac[before >= 0.05] > 0)


def test_env_default_is_on():
    env = make_env()
    assert env.unit_splits is True


@pytest.mark.parametrize("migration", [False, True])
def test_unit_splits_match_reference(device, migration):
    """CPU and tensor engines apply the same merge.

    min_split 1000 kg (1 t) against biomass 0.01-3 t puts cells on both
    sides of one unit, with a 10 kg sweep so splitting cells survive.
    """
    env = make_env(migration=migration, mortality=True,
                   min_split=1000.0, extinction_factor=0.01)
    b = np.stack([env.fgs[f].biomass for f in env.dm_ids])
    assert np.any(b >= 1.0) and np.any((b > 0) & (b < 1.0))
    # Section 242: shared handling lets the random policies graze a prey
    # to the 0.999 harvest cap, where its reserve is a 1e-3 difference
    # and the engines' float32 action probabilities differ by ~1e-7.
    model = _assert_parity(env, device, ticks=8, base_tol=2e-6)
    assert model.unit_splits


@pytest.mark.parametrize("migration", [False, True])
def test_opt_out_matches_reference(device, migration):
    env = make_env(migration=migration, mortality=True,
                   min_split=1000.0, extinction_factor=0.01)
    env.unit_splits = False
    model = _assert_parity(env, device, ticks=4)
    assert not model.unit_splits


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def test_tensor_merge_matches_numpy():
    rng = np.random.default_rng(9)
    n = 500
    biomass = rng.uniform(0.0, 0.3, n).astype(np.float32)
    raw = rng.dirichlet(np.full(7, 0.6), n).astype(np.float32)
    expected = merge_subunit_fractions(stub_env(biomass), probs_for(*raw))
    model = SimpleNamespace(min_split=torch.tensor([[[0.05]]]),
                            fraction_indices=torch.arange(5)[None, None, :, None])
    from lib.gpu.ecosystem import TensorEcosystem
    probs = torch.from_numpy(probs_for(*raw)[:, :, 0])            # [1, A, n] -> E=1
    probs = probs[None]                                           # [E=1, D=1, A, n]
    out = TensorEcosystem.merge_subunit_fractions(
        model, probs, torch.from_numpy(biomass)[None, None])
    np.testing.assert_allclose(out[0].numpy(), expected[:, :, 0], atol=1e-6)


# --- Section 313: whole units drawn with the policy's expectation ---------

from lib.environments.ecosystem_env import unit_draws  # noqa: E402


def stub_draw_env(biomass, unit=0.05, unit_splits=True):
    env = stub_env(biomass, unit=unit, unit_splits=unit_splits)
    env.unit_draws = True
    return env


def test_systematic_shares_are_whole_units_with_the_policy_expectation():
    # 230 kg at a 50 kg unit: 4 whole animals and 30 kg riding along.
    p = probs_for((0.3, 0.1, 0.0, 0.05, 0.2, 0.3, 0.05))
    env = stub_draw_env([0.23])
    u_grid = (np.arange(4000, dtype=np.float32) + 0.5) / 4000
    out = np.stack([unit_draws.apply(env, p, None, u=np.full((1, 1, 1), u, np.float32))
                    for u in u_grid])                       # [n, 1, A, 1, 1]
    frac = np.stack([spatial(o)[:, 0] for o in out])         # [n, 5]
    np.testing.assert_allclose(frac.sum(1), 1.0, atol=1e-6)
    np.testing.assert_allclose(frac.mean(0), spatial(p)[:, 0], atol=2e-4)
    # Every nonzero fraction holds >= one animal; the empty S move never moves.
    mass = frac * 0.23
    assert np.all((frac == 0) | (mass >= 0.05 * (1 - 1e-6)))
    assert np.all(frac[:, 2] == 0)
    # Shares are k / 4: four whole animals per draw.
    np.testing.assert_allclose(frac * 4, np.round(frac * 4), atol=1e-5)
    # The eat/rest mix inside stay is kept.
    stay = out[:, 0, 4:, 0, 0]
    ok = stay.sum(1) > 0
    np.testing.assert_allclose(stay[ok] / stay[ok].sum(1, keepdims=True),
                               np.tile(np.array([0.2, 0.3, 0.05]) / 0.55, (ok.sum(), 1)), rtol=1e-5)


def test_sub_unit_cells_draw_one_action_with_the_policy_expectation():
    p = probs_for((0.3, 0.1, 0.0, 0.05, 0.2, 0.3, 0.05))
    env = stub_draw_env([0.03])
    sub = np.ones((1, 1, 1), bool)
    u_grid = (np.arange(4000, dtype=np.float32) + 0.5) / 4000
    out = np.stack([unit_draws.apply(env, p, sub, u=np.full((1, 1, 1), u, np.float32))[0, :, 0, 0]
                    for u in u_grid])
    assert np.all(out.sum(1) == 1) and np.all(out.max(1) == 1)
    np.testing.assert_allclose(out.mean(0), p[0, :, 0, 0], atol=3e-4)
    assert np.all(out[:, 2] == 0)                              # zero-probability action


def test_draws_leave_unitless_dms_and_continuous_splits_alone():
    p = probs_for((0.3, 0.1, 0.0, 0.05, 0.2, 0.3, 0.05))
    u = np.full((1, 1, 1), 0.3, np.float32)
    np.testing.assert_array_equal(unit_draws.apply(stub_draw_env([0.23], unit=0.0), p, None, u=u), p)
    np.testing.assert_array_equal(
        unit_draws.apply(stub_draw_env([0.23], unit_splits=False), p, None, u=u), p)


def test_tensor_draws_match_numpy():
    rng = np.random.default_rng(11)
    n = 600
    biomass = rng.uniform(0.0, 0.6, n).astype(np.float32)
    biomass[::5] = rng.uniform(12.0, 20.0, biomass[::5].size)      # >= MAX_UNITS: the 159 merge
    raw = rng.dirichlet(np.full(7, 0.6), n).astype(np.float32)
    raw[::7, 2] = 0.0
    raw /= raw.sum(1, keepdims=True)
    u = rng.uniform(0, 1, n).astype(np.float32)
    env = stub_draw_env(biomass)
    sub = ((biomass > 0) & (biomass < 0.05)).reshape(1, 1, -1)
    expected = unit_draws.apply(env, probs_for(*raw), sub, u=u.reshape(1, 1, -1))
    from lib.gpu.ecosystem import TensorEcosystem
    model = SimpleNamespace(min_split=torch.tensor([[[0.05]]]), A=7, unit_splits=True,
                            action_indices=torch.arange(7)[None, None, :, None],
                            fraction_indices=torch.arange(5)[None, None, :, None])
    model.merge_subunit_fractions = lambda p_, b_: TensorEcosystem.merge_subunit_fractions(model, p_, b_)
    probs = torch.from_numpy(probs_for(*raw)[:, :, 0])[None]          # [1, 1, A, n]
    b = torch.from_numpy(biomass)[None, None]
    out = TensorEcosystem.draw_units(model, probs, b, (b > 0) & (b < 0.05),
                                     torch.from_numpy(u)[None, None])
    np.testing.assert_allclose(out[0].numpy(), expected[:, :, 0], atol=1e-6)


def test_engines_draw_the_same_uniforms():
    env = make_env(min_split=1000.0, extinction_factor=0.01)
    env.current_world_seed = 1234
    env.tick_count = 17
    from lib.gpu.ecosystem import TensorEcosystem
    model = TensorEcosystem(env, "cpu")
    gpu = model.unit_uniforms(1, torch.tensor([1234]), torch.tensor(17))
    np.testing.assert_array_equal(gpu[0].numpy().reshape(env.N_dm, env.H, env.W),
                                  unit_draws.uniforms(env))


def test_draws_default_on_and_opt_out_matches_reference():
    env = make_env(mortality=True, min_split=1000.0, extinction_factor=0.01)
    assert env.unit_draws is True
    env.unit_draws = False
    model = _assert_parity(env, "cpu", ticks=4, base_tol=2e-6)
    assert not model.unit_draws


def test_large_cells_keep_the_deterministic_merge():
    rng = np.random.default_rng(3)
    n = 300
    biomass = rng.uniform(12.8, 30.0, n).astype(np.float32)        # 256-600 units of 50 kg
    raw = rng.dirichlet(np.full(7, 0.6), n).astype(np.float32)
    env = stub_draw_env(biomass)
    u = rng.uniform(0, 1, n).astype(np.float32).reshape(1, 1, -1)
    np.testing.assert_array_equal(unit_draws.apply(env, probs_for(*raw), None, u=u),
                                  merge_subunit_fractions(env, probs_for(*raw)))


def test_a_uniform_next_to_one_never_doubles_a_cell():
    """Section 373: u = 0.99999994 (the largest float32 below 1) rounded
    nf + u up to nf + 1, so the shares summed to 2 and the cell's biomass
    was counted twice (frozen fix130: one porpoise or seal out of nothing,
    ~once per 1e7 cell-ticks). Both engines."""
    u_top = np.nextafter(np.float32(1.0), np.float32(0.0))
    p = probs_for((1.0, 0.0, 0.0, 0.0, 0.0063, 0.155, 0.8387))
    for biomass in (0.05212, 0.23, 1.7):
        env = stub_draw_env([biomass])
        out = unit_draws.apply(env, p, None, u=np.full((1, 1, 1), u_top, np.float32))
        assert spatial(out)[:, 0].sum() == pytest.approx(1.0, abs=1e-6), biomass
        from lib.gpu.ecosystem import TensorEcosystem
        model = SimpleNamespace(min_split=torch.tensor([[[0.05]]]), A=7, unit_splits=True,
                                action_indices=torch.arange(7)[None, None, :, None],
                                fraction_indices=torch.arange(5)[None, None, :, None])
        model.merge_subunit_fractions = lambda p_, b_: TensorEcosystem.merge_subunit_fractions(
            model, p_, b_)
        b = torch.tensor([[[biomass]]], dtype=torch.float32)
        got = TensorEcosystem.draw_units(model, torch.from_numpy(p[:, :, 0])[None], b, b < 0.05,
                                         torch.tensor([[[u_top]]]))
        assert got[0, 0].sum().item() == pytest.approx(1.0, abs=1e-6), biomass
        np.testing.assert_allclose(got[0].numpy(), out[:, :, 0], atol=1e-6)
