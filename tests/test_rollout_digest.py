"""Section 371: the rollout digest - per-period budgets from the books,
periods split at year ends and at live changes, the probe's diet blocks,
the drivers, and the file inference.py writes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import inference  # noqa: E402
from lib.config.config_loader import load_config, resolve_library_path  # noqa: E402
from lib.diagnostics import rollout_digest  # noqa: E402
from lib.diagnostics.rollout_digest import RolloutDigest  # noqa: E402
from lib.environments.ecosystem_env.loss_accounting import LOSS_CAUSES  # noqa: E402
from test_inference_gpu_engine import _policies  # noqa: E402

PROJECT = str(ROOT / "mareld2.yaml")
TPY = 5           # a short "year", so whole periods fit in a few ticks

# A few ticks from the project's inference start: pinned to mid June
# (conftest.PINNED_INFERENCE_START_DAY), where the planktivores grow.
pytestmark = pytest.mark.usefixtures("pinned_inference_start")


def _world():
    env = inference.build_env(PROJECT, (6, 7), seed=3, verbose=False,
                              apply_natural_mortality=True, migration=True, mass_balance=True)
    policies, mean, var = _policies(env)
    env.policies = dict(policies)
    env.obs_mean, env.obs_var = mean, var
    env.rebuild_batched_weights()
    env.collect_action_diagnostics = True
    return env


def _library():
    return load_config(resolve_library_path(load_config(PROJECT), PROJECT))


def _step(env):
    env.step(env.policy_controller.forward(env.get_observation()))


def _impact_ids(env):
    return [iid for iid in ("bottom_trawling", "pelagic_trawling")
            if env.grid.get_map(iid) is not None]


def test_periods_split_at_year_ends_and_sum_to_the_books():
    env = _world()
    digest = RolloutDigest(env, TPY, run={"project": PROJECT}, library=_library(),
                           impact_ids=_impact_ids(env))
    start = {f: float(fg.biomass.astype(np.float64).sum()) for f, fg in env.fgs.items()}
    for t in range(12):
        _step(env)
        digest.add_tick(t)
    d = digest.finish(12)
    spans = [(p["start_tick"], p["end_tick"], p["whole_year"]) for p in d["periods"]]
    assert spans == [(0, 5, True), (5, 10, True), (10, 12, False)]
    assert not d["partial"] and d["ticks_run"] == 12
    for f, fg in env.fgs.items():
        # The periods tile the rollout: their flows add up to the books.
        for name, attr in LOSS_CAUSES:
            total = sum(p["groups"][f]["budget"][name] for p in d["periods"])
            assert total == pytest.approx(getattr(env, attr)[f], rel=1e-9, abs=1e-12)
        growth = sum(p["groups"][f]["budget"]["growth"] for p in d["periods"])
        assert growth == pytest.approx(env.gain_growth[f], rel=1e-9, abs=1e-12)
        first, last = d["periods"][0]["groups"][f], d["periods"][-1]["groups"][f]
        assert first["budget"]["b_start"] == pytest.approx(start[f])
        assert last["budget"]["b_end"] == pytest.approx(float(fg.biomass.astype(np.float64).sum()))
        for p in d["periods"]:
            b = p["groups"][f]["budget"]
            assert abs(b["residual"]) <= 1e-6 * max(b["b_mean"], 1e-9) * TPY, (f, b)
    # The probe's blocks, whole years only; a decision maker's diet in the
    # probe's form.
    assert len(d["diets"]) == len(d["year_biomass"]) == 2
    diet = d["diets"][0]["planktivorous_fish"]
    assert diet["ration"] > 0 and set(diet["tonnes"]) <= set(env.fgs)
    # Booked values from the library.
    assert d["booked"]["whiting"]["M2"]["benthivorous_fish"] > 0
    assert d["booked"]["benthivorous_fish"]["P"] == pytest.approx(0.74)
    # Drivers: the largest flows everywhere, changes only whole year after whole year.
    changed = {x["period"] for x in d["drivers"] if "changed" in x}
    assert changed == {1}
    # A predator also ranks its ration per prey.
    whiting = [x for x in d["drivers"] if x["period"] == 1 and x["group"] == "whiting"][0]
    assert whiting["changed_ration"] and all("prey" in r for r in whiting["changed_ration"])
    assert all(len(x["largest"]) <= rollout_digest.DRIVER_COUNT for x in d["drivers"])
    # Fill and actions for the decision makers.
    g = d["periods"][0]["groups"]["whiting"]
    assert 0.0 < g["fill"] <= 1.0
    assert sum(g["actions"].values()) == pytest.approx(1.0, abs=1e-6)


def test_a_live_change_splits_the_period_and_is_recorded():
    env = _world()
    iid = _impact_ids(env)[0]
    base = np.array(env.grid.get_map(iid), copy=True)
    digest = RolloutDigest(env, TPY, run={"impact_scales": {iid: 1.0}},
                           impact_ids=[iid])
    for t in range(7):
        if t == 3:
            # A live slider at 0.5x, taking effect from the 4th tick on.
            inference.apply_impact_scales(env, {iid: base}, {iid: 0.5})
        _step(env)
        digest.add_tick(t)
    d = digest.finish(7)
    spans = [(p["start_tick"], p["end_tick"], p["regime"]) for p in d["periods"]]
    assert spans == [(0, 3, 0), (3, 5, 1), (5, 7, 1)]
    assert len(d["events"]) == 1
    event = d["events"][0]
    assert event["tick"] == 3 and event["kind"] == "impact"
    assert event["impact_scales"][iid] == pytest.approx(0.5)
    # No whole year after a change: nothing is compared.
    assert not any("changed" in x for x in d["drivers"])


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_run_inference_writes_the_digest(tmp_path, engine):
    """Both engines: the tensor engine's books are mirrored into the env
    each tick (the viewer path), so the digest reads them the same way."""
    env = _world()
    policies, mean, var = _policies(env)
    path = tmp_path / "inference" / "digest.json"
    inference.run_inference(env, policies, mean, var, 6, verbose=False,
                            digest_path=str(path), digest_run={"project": PROJECT},
                            tick_hours=6, library=_library(), engine=engine, device="cpu")
    d = json.loads(path.read_text())
    assert d["version"] == rollout_digest.DIGEST_VERSION
    assert d["partial"] is False and d["ticks_run"] == 6
    assert d["ticks_per_year"] == 1460
    assert [(p["start_tick"], p["end_tick"]) for p in d["periods"]] == [(0, 6)]
    assert d["run"]["project"] == PROJECT
    g = d["periods"][0]["groups"]
    assert g["planktivorous_fish"]["budget"]["growth"] > 0
    assert set(g["whiting"]["actions"]) == {"move", "rest", "eat"}


def test_probe_diets_reads_a_digest(tmp_path, capsys):
    env = _world()
    digest = RolloutDigest(env, TPY, run={"project": PROJECT}, library=_library())
    for t in range(TPY):
        _step(env)
        digest.add_tick(t)
    path = tmp_path / "run" / "inference" / "digest.json"
    rollout_digest.write(str(path), digest.finish(TPY))
    sys.path.insert(0, str(ROOT / "tools" / "probes"))
    import probe_diets
    probe_diets.main(["--digest", str(path)])
    out = capsys.readouterr().out
    assert "run run, probe digest" in out and "planktivorous_fish: ration" in out


def test_a_rollout_cut_short_writes_a_partial_digest(tmp_path, monkeypatch):
    """Ctrl-C at the 4th tick: the digest covers the 3 ticks run and says
    it is partial, never one that looks complete."""
    env = _world()
    policies, mean, var = _policies(env)
    step, calls = env.step, [0]

    def interrupted(actions):
        calls[0] += 1
        if calls[0] == 4:
            raise KeyboardInterrupt
        return step(actions)

    monkeypatch.setattr(env, "step", interrupted)
    path = tmp_path / "inference" / "digest.json"
    inference.run_inference(env, policies, mean, var, 10, verbose=False,
                            digest_path=str(path), digest_run={"project": PROJECT},
                            tick_hours=6, library=_library())
    d = json.loads(path.read_text())
    assert d["partial"] is True and d["ticks_run"] == 3
    assert d["periods"][-1]["end_tick"] == 3


def test_finish_leaves_the_recorder_unchanged():
    """A digest written mid-rollout (the viewer's wait) does not split the
    running period."""
    env = _world()
    digest = RolloutDigest(env, TPY, library=_library())
    for t in range(7):
        _step(env)
        digest.add_tick(t)
        if t == 2:
            assert [(p["start_tick"], p["end_tick"]) for p in digest.finish(3)["periods"]] == [(0, 3)]
    d = digest.finish(7)
    assert [(p["start_tick"], p["end_tick"]) for p in d["periods"]] == [(0, 5), (5, 7)]


def test_a_live_temperature_change_splits_the_period_too():
    """Section 377: the water temperature slider's live change (376) is a
    regime of its own, so a scenario comparison sees it."""
    from lib.diagnostics import rollout_analysis
    env = _world()
    digest = RolloutDigest(env, TPY, run={})
    for t in range(5):
        if t == 2:
            env.temperature_shift = 1.5
        _step(env)
        digest.add_tick(t)
    d = digest.finish(5)
    assert [(p["start_tick"], p["end_tick"]) for p in d["periods"]] == [(0, 2), (2, 5)]
    event = d["events"][0]
    assert event["kind"] == "temperature" and event["temperature_shift"] == pytest.approx(1.5)
    assert any("water temperature +1.50 C" in s for s in rollout_analysis.drivers_text(d))
