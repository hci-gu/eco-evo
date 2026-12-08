"""The stage package (section 321, stages.py): stage growth (the growth
ceiling g_A (kappa J + A)) and stage M1 ([M1_J, M1_A] replacing the flat
M1), both engines, the loader's refusals and the FG editor's reader."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.environments.ecosystem_env import stages
from test_gpu_ecosystem import DEVICES, _assert_parity, device, make_env  # noqa: F401
from test_juvenile_stage import DAYLIGHT, PER_YEAR, block, staged_env

SOMATIC = {"somatic_production": 0.5}


def package(kappa=4.0, rho=0.0, gamma=1.0, start=0.3, m1=(0.6, 0.2), growth=True):
    out = block(kappa=kappa, rho=rho, gamma=gamma, start=start)
    if m1 is not None:
        out["natural_mortality"] = list(m1)
    if growth:
        out["stage_growth"] = True
    return out


# ---------------------------------------------------------------- settings
def test_refusals():
    with pytest.raises(ValueError, match="M1_J, M1_A"):
        staged_env(stages={"b": dict(block(), natural_mortality=[0.5])}, regen={"b": SOMATIC})
    with pytest.raises(ValueError, match="needs somatic_production"):
        staged_env(stages={"b": package(growth=False)})
    with pytest.raises(ValueError, match="exposure-weighted"):
        staged_env(stages={"b": package(growth=False)},
                   regen={"b": dict(SOMATIC, m1_visual_share=0.5)})
    with pytest.raises(ValueError, match="needs material_growth_share"):
        staged_env(stages={"b": package()}, regen={"b": SOMATIC})
    with pytest.raises(ValueError, match="needs juvenile_stage.natural_mortality"):
        staged_env(stages={"a": package(m1=None)}, material=(0.5, 12.0))
    with pytest.raises(ValueError, match="true or false"):
        staged_env(stages={"a": dict(package(), stage_growth="yes")}, material=(0.5, 12.0),
                   regen={"a": SOMATIC})


def test_without_the_keys_nothing_is_set():
    env = staged_env(stages={"a": block(kappa=4.0), "b": block(kappa=5.0)})
    assert not env.stage_m1_mask.any() and not env.stage_growth_mask.any()


def test_tables():
    env = staged_env(stages={"a": package(start=0.25)}, material=(0.5, 12.0), regen={"a": SOMATIC})
    j = list(env.global_fg_order).index("a")
    assert env.stage_m1_mask[j] and env.stage_growth_mask[j]
    np.testing.assert_allclose(env.stage_m1_rate[:, j], np.array([0.6, 0.2]) / PER_YEAR)
    assert env.stage_growth_ref[j] == pytest.approx(0.25)


# ---------------------------------------------------------------- growth factor
def test_growth_factor_is_one_at_the_reference_and_follows_the_stage_rates():
    env = staged_env(stages={"a": package(kappa=4.1, start=0.153)}, material=(0.5, 12.0),
                     regen={"a": SOMATIC})
    j = list(env.global_fg_order).index("a")
    b = np.array([[1.0, 2.0, 0.0]], dtype=np.float32)
    juv = np.array([[0.153, 0.0, 0.0]], dtype=np.float32)
    phi = stages.growth_factor(env, j, b, juv)
    assert phi[0, 0] == pytest.approx(1.0, rel=1e-6)          # J/B = j_ref
    g_a = 1.0 / (1.0 + 3.1 * 0.153)                           # all adults: g_A / g
    assert phi[0, 1] == pytest.approx(g_a, rel=1e-6)
    assert phi[0, 2] == pytest.approx(1.0)                    # empty cell
    full = stages.growth_factor(env, j, np.ones((1, 1), np.float32), np.ones((1, 1), np.float32))
    assert full[0, 0] == pytest.approx(4.1 * g_a, rel=1e-6)   # all juveniles: g_J = kappa g_A
    other = list(env.global_fg_order).index("b")
    assert stages.growth_factor(env, other, b, juv) == 1.0


# ---------------------------------------------------------------- stage M1 (CPU)
@pytest.mark.parametrize("mortality,multiplier", [(True, 1.0), (True, 2.0), (False, 1.0)])
def test_stage_m1_one_tick(mortality, multiplier):
    env = staged_env(stages={"b": package(growth=False, m1=(0.8, 0.1))}, regen={"b": SOMATIC},
                     mortality=mortality, mortality_multiplier=multiplier)
    fg = env.fgs["b"]
    b0, j0, r0 = fg.biomass.astype(np.float64), fg.juvenile.astype(np.float64), fg.energy_reserve.astype(np.float64)
    env.loss_natural = {}
    stages.apply_stage_m1(env, "b", fg, list(env.global_fg_order).index("b"))
    if not mortality:
        np.testing.assert_array_equal(fg.biomass, b0.astype(np.float32))
        return
    kj, ka = 1 - 0.8 * multiplier / PER_YEAR, 1 - 0.1 * multiplier / PER_YEAR
    j0c = np.clip(j0, 0, b0)
    expect_b = j0c * kj + (b0 - j0c) * ka
    np.testing.assert_allclose(fg.biomass, expect_b, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(fg.juvenile, j0c * kj, rtol=2e-6, atol=1e-7)
    ratio = np.where(b0 > 0, expect_b / np.where(b0 > 0, b0, 1), 1)
    np.testing.assert_allclose(fg.energy_reserve, r0 * ratio, rtol=2e-6, atol=1e-6)
    assert env.loss_natural["b"] == pytest.approx(float((b0 - expect_b).sum()), rel=1e-4)


# ---------------------------------------------------------------- both engines
@pytest.mark.parametrize("migration,mortality", [(False, True), (True, True), (True, False)])
def test_gpu_matches_reference(device, migration, mortality):
    env = staged_env(migration=migration, mortality=mortality, handling=0.3,
                     stages={"a": package(kappa=4.0, rho=2.0, gamma=1.5, start=0.3),
                             "b": package(kappa=5.0, rho=3.0, gamma=0.7, start=0.4, growth=False)},
                     material=(0.5, 12.0),
                     regen={"a": dict(SOMATIC, appetite="reserve_room"), "b": SOMATIC})
    model = _assert_parity(env, device, ticks=8, base_tol=1e-5)
    assert model.stage_growth_on == True  # noqa: E712
    assert model.stage_m1_on == mortality


def test_stage_growth_moves_the_growth():
    """With every reserve full, cells above j_ref grow more and cells below it less than flat P."""
    from lib.environments.ecosystem_env import movement
    env = staged_env(stages={"a": package(kappa=4.0, start=0.3)}, material=(1.0, 12.0),
                     regen={"a": SOMATIC})
    i = list(env.dm_ids).index("a")
    shape = (env.N_dm, env.H, env.W)
    b = np.ones(shape, np.float32)
    r = b * np.array([env.fgs[f].max_energy_reserve for f in env.dm_ids], np.float32)[:, None, None]
    gains = np.full(shape, 50.0, np.float32)
    cost = np.zeros(shape, np.float32)
    juv = np.zeros(shape, np.float32)
    juv[i, 0, :] = 0.6                                         # J/B 0.6 > 0.3
    juv[i, 1, :] = 0.0                                         # J/B 0 < 0.3
    juv[i, 2:, :] = 0.3                                        # at j_ref
    staged, _ = movement.income_growth(env, b, r, gains, cost, b.copy(), r.copy(), juvenile=juv)
    flat, _ = movement.income_growth(env, b, r, gains, cost, b.copy(), r.copy())
    grown_s, grown_f = staged[i] - 1.0, flat[i] - 1.0
    assert (grown_s[0] > grown_f[0]).all() and (grown_s[1] < grown_f[1]).all()
    np.testing.assert_allclose(grown_s[2:], grown_f[2:], rtol=1e-5)


# ---------------------------------------------------------------- library
def test_library_sets_the_package_on_benthivores_and_whiting():
    import yaml
    from lib.config.config_loader import load_project_library  # section 375: with the site values
    lib = load_project_library(str(Path(__file__).resolve().parents[1] / "mareld2.yaml"))
    spec = lib["species_definitions"]
    for gid, m1 in (("benthivorous_fish", [0.643, 0.303]), ("whiting", [0.626, 0.227])):
        js = spec[gid]["juvenile_stage"]
        assert js["stage_growth"] is True and js["natural_mortality"] == m1
        assert spec[gid].get("somatic_production") and spec[gid].get("material_growth_share")
    assert spec["benthivorous_fish"]["juvenile_stage"]["recruit_import"] == pytest.approx(0.269)
    assert "natural_mortality" not in spec["planktivorous_fish"]["juvenile_stage"]
    assert not spec["planktivorous_fish"]["juvenile_stage"].get("stage_growth", False)


# ---------------------------------------------------------------- FG editor reader
def test_fg_editor_collects_and_checks_the_package():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fgconfig"))
    fgconfig = pytest.importorskip("fgconfig")
    collect = fgconfig.FGConfigApp._collect_juvenile_block if hasattr(fgconfig, "FGConfigApp") else None
    if collect is None:
        cls = next(v for v in vars(fgconfig).values()
                   if isinstance(v, type) and hasattr(v, "_collect_juvenile_block"))
        collect = cls._collect_juvenile_block
    values = {"juvenile_growth_ratio": "4.1", "juvenile_graduation_rate": "1.02",
              "juvenile_recruitment": ", ".join(["0"] * 5 + ["0.2", "0.5", "0.5", "0.2"] + ["0"] * 3),
              "juvenile_start_share": "0.15", "juvenile_natural_mortality": "0.643, 0.303",
              "juvenile_stage_growth": True}
    species = {"somatic_production": 0.74, "material_growth_share": 0.49}
    got, err = collect(values, "benthivorous_fish", species=species)
    assert err is None and got["natural_mortality"] == [0.643, 0.303] and got["stage_growth"] is True
    _, err = collect(values, "benthivorous_fish", species={})
    assert err and "somatic_production" in err
    values_no_m1 = dict(values, juvenile_natural_mortality="")
    _, err = collect(values_no_m1, "benthivorous_fish", species=species)
    assert err and "natural_mortality" in err
