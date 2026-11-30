"""Section 324: the time ashore of a DM whose box tonnes are the animals at sea
(lib/world/haul_out.py). Each tonne pays, on every action share, the rest cost of
its animals' time ashore, rest x h / (1 - h); temperature-scaled, never the
impacts' energy factor. Both engines, the growth budget and the library."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.environments.ecosystem_env import movement  # noqa: E402
from lib.environments.ecosystem_env.state import ActionProbabilities  # noqa: E402
from lib.world import haul_out  # noqa: E402
from lib.world.growth_budget import growth_budget  # noqa: E402
from test_gpu_ecosystem import _assert_parity, device, make_env  # noqa: E402,F401
from test_gpu_impacts import NOISE, OFF, TRAWL  # noqa: E402


def test_settings_and_refusals():
    dm = {"is_decision_maker": True}
    assert haul_out.ashore_share({}) is None and haul_out.cost_multiplier({}) == 0.0
    assert haul_out.ashore_share(dict(dm, ashore_share=0.0)) is None
    assert haul_out.cost_multiplier(dict(dm, ashore_share=0.2)) == pytest.approx(0.25)
    assert haul_out.cost_multiplier(dict(dm, ashore_share=0.2, resting_cost=1.2)) == pytest.approx(0.3)
    for bad in (1.0, -0.1, "x"):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            haul_out.ashore_share(dict(dm, ashore_share=bad))
    with pytest.raises(ValueError, match="not a decision maker"):
        haul_out.ashore_share({"ashore_share": 0.2})
    with pytest.raises(ValueError, match="material_growth_share"):
        haul_out.ashore_share(dict(dm, ashore_share=0.2, material_growth_share=0.4))


def _actions(env, move, eat, rest, prey="b"):
    H, W, D, N = env.H, env.W, env.N_dm, env.N_all
    m = np.zeros((D, 4, H, W), np.float32)
    m[:, 0] = move
    e = np.zeros((D, N, H, W), np.float32)
    e[:, env.global_fg_order.index(prey)] = eat
    return ActionProbabilities(m, np.full((D, H, W), rest, np.float32), e)


def _env(h=None, **kw):
    kw.setdefault("min_split", 0.0)
    kw.setdefault("extinction_factor", 0.0)
    regen = {"a": {"ashore_share": h}} if h is not None else None
    env = make_env(regen=regen, **kw)
    env.build_static_caches()
    return env


def test_without_the_key_nothing_is_set():
    env = _env()
    assert not env._has_ashore and not env.dm_ashore.any()


def test_every_action_share_pays_the_time_ashore():
    plain, ashore = _env(), _env(0.2)
    a = plain.dm_ids.index("a")
    # The fixture's resting_cost multiplies it (rest x h / (1 - h)).
    rest_cost = float(ashore.dm_cost_rest[a])
    assert ashore._has_ashore and ashore.dm_ashore[a] == pytest.approx(rest_cost * 0.25)
    move, eat, rest = 0.3, 0.5, 0.2
    outs = {}
    for name, env in (("plain", plain), ("ashore", ashore)):
        fg = env.fgs["a"]
        fg.energy_reserve = fg.biomass * fg.max_energy_reserve      # nothing clamps at 0
        fg.temp_energy_gains = np.zeros_like(fg.biomass)
        outs[name] = movement.apply_energy_costs(env, _actions(env, move, eat, rest))
    B = plain.fgs["a"].biomass
    extra = B * float(plain.dm_resting_metabolism[a]) * rest_cost * 0.25
    paid_plain = outs["plain"].stationary_reserve[a] + outs["plain"].moving_reserve[a].sum(0)
    paid_ashore = outs["ashore"].stationary_reserve[a] + outs["ashore"].moving_reserve[a].sum(0)
    # A difference of two full float32 reserves (~10 B): float noise ~1e-6.
    np.testing.assert_allclose(paid_plain - paid_ashore, extra, rtol=1e-4, atol=5e-6)
    b = plain.dm_ids.index("b")                                     # the other DM is untouched
    np.testing.assert_array_equal(outs["plain"].stationary_reserve[b],
                                  outs["ashore"].stationary_reserve[b])


def test_tensor_engine_matches(device):
    model = _assert_parity(_env(0.2, migration=True, mortality=True), device, ticks=8)
    assert model.ashore_on


def test_tensor_engine_matches_with_an_impact_energy_factor(device):
    """The impacts' factor scales the action costs but not the time ashore."""
    impacts = {"a": {"trawl": TRAWL, "noise": NOISE}, "b": {"trawl": TRAWL, "noise": OFF}}
    env = make_env(True, True, min_split=0, extinction_factor=0, impacts=impacts,
                   regen={"a": {"ashore_share": 0.3}})
    rng = np.random.default_rng(7)
    env.grid.add_map("trawl", rng.uniform(0, 12, (env.H, env.W)).astype(np.float32))
    env.grid.add_map("noise", rng.uniform(0, 6, (env.H, env.W)).astype(np.float32))
    model = _assert_parity(env, device)
    assert model.ashore_on and model.has_impacts


def test_growth_budget_ideal_cost_includes_it():
    lib = yaml.safe_load(open(ROOT / "fgconfig" / "fg_library.yaml"))
    sd, inter = lib["species_definitions"], lib["interaction_definitions"]
    with_h = growth_budget("seals", sd, inter)
    spec = dict(sd["seals"])
    spec.pop("ashore_share")
    without = growth_budget("seals", sd, inter, species=spec)
    assert with_h.ideal_cost == pytest.approx(without.ideal_cost * (1.5 + 0.25) / 1.5)
    assert with_h.growth_rate == pytest.approx(without.growth_rate)   # s* = 1 either way


def test_library_sets_it_on_the_seals_only():
    sd = yaml.safe_load(open(ROOT / "fgconfig" / "fg_library.yaml"))["species_definitions"]
    assert {f for f, s in sd.items() if s.get("ashore_share")} == {"seals"}
    assert sd["seals"]["ashore_share"] == pytest.approx(0.2)
