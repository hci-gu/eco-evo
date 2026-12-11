import copy
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.gpu.config import EnvironmentBuilder, ProjectSpec
from lib.gpu.trainer import TensorARSTrainer
from lib.runners.trainer import ARSTrainer
from lib.runners.training_progress import (
    TrainingProgress, build_inference_env, evaluation_randomness,
    inference_config, install_current_policies, measure_survival,
)
from train import _EnvBuilder
from train_gpu import main as gpu_main


class BiomassTrace:
    def __init__(self, rows, dm_ids=None):
        self.rows = iter(rows)
        self.fgs = {str(i): SimpleNamespace(biomass=np.array([value], dtype=float))
                    for i, value in enumerate(next(self.rows))}
        self.dm_ids = list(self.fgs) if dm_ids is None else dm_ids
        self.tick_count = 0

    def tick(self):
        for fg, value in zip(self.fgs.values(), next(self.rows)):
            fg.biomass[:] = value
        self.tick_count += 1


def test_first_breach_is_per_species_inclusive_and_never_restarts():
    env = BiomassTrace([
        [10, 10, 10, 0, 10, 10],
        [3, 30, 2, 0, np.nan, 10],  # exact bounds pass; immediate breach scores 0
        [2, 31, 10, 1, 10, 10],
        [10, 10, 10, 1, 10, 2],    # recovery does not restart; breach at cap scores 2
    ])
    result = measure_survival(env, 3, 0.3, 3.0)
    assert result["survival_ticks"] == {"0": 1, "1": 1, "2": 0, "3": None, "4": 0, "5": 2}
    assert measure_survival(BiomassTrace([[10], [10], [10]]), 2, 0.3, 3)["survival_ticks"] == {"0": 2}


def test_evaluation_stops_when_all_decision_makers_leave_bounds():
    env = BiomassTrace([
        [10, 10, 100],
        [2, 10, 100],  # first DM fails, second DM keeps the rollout running
        [10, 31, 100],  # second DM fails; first DM's recovery does not reset it
    ], dm_ids=["0", "1"])
    result = measure_survival(env, 5000, 0.3, 3)
    assert env.tick_count == result["ticks_run"] == 2
    assert result["survival_ticks"] == {"0": 0, "1": 1}
    assert result["initial_biomass"] == {"0": 10, "1": 10}
    assert env.fgs["2"].biomass.sum() == 100  # non-acting group is still alive


@pytest.mark.parametrize("dm_ids", [[], ["0"]])
def test_evaluation_skips_ticks_when_no_decision_makers_have_starting_biomass(dm_ids):
    env = BiomassTrace([[0, 100]], dm_ids=dm_ids)
    result = measure_survival(env, 5000, 0.3, 3)
    assert env.tick_count == result["ticks_run"] == 0


def test_evaluation_rng_restores_all_cpu_generators_even_on_failure():
    np_state, py_state, torch_state = np.random.get_state(), random.getstate(), torch.get_rng_state()
    with pytest.raises(RuntimeError):
        with evaluation_randomness(100):
            np.random.random(20)
            random.random()
            torch.rand(20)
            raise RuntimeError("interrupted evaluation")
    assert np.random.get_state()[0] == np_state[0]
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    assert random.getstate() == py_state
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)


def build_trainer(backend):
    torch.set_num_threads(1)
    if backend == "gpu":
        spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(5, 6)))
        return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=7)
    builder = _EnvBuilder(project_path="mareld2.yaml", grid_size=(5, 6))
    env = builder(seed=10)
    params = {f: (int(env.per_dm_in_dim[i]), env.N_all + 5) for i, f in enumerate(env.dm_ids)}
    return ARSTrainer(builder, params, n_deltas=2, n_workers=1, hidden_dim=7)


def update(trainer, backend):
    if backend == "gpu":
        trainer.train_step(n_eval_ticks=3)
    else:
        trainer.train_step_coevolution(list(trainer.policies), n_eval_ticks=3)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_evaluation_uses_current_weights_and_stats_without_changing_next_update(backend, tmp_path):
    trainer = build_trainer(backend)
    update(trainer, backend)
    config = inference_config(trainer, backend)
    with evaluation_randomness(100):
        env = build_inference_env(config, 100)
        install_current_policies(env, trainer, backend)
    for i, fid in enumerate(env.dm_ids):
        actual = torch.nn.utils.parameters_to_vector(env.policies[fid].parameters())
        expected = trainer.theta[i] if backend == "gpu" else torch.nn.utils.parameters_to_vector(trainer.policies[fid].parameters())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        mean = trainer.obs_mean[i].numpy() if backend == "gpu" else trainer.obs_stats[fid]["mean"]
        np.testing.assert_array_equal(env.obs_mean[i], mean.astype(np.float32))
    monitor = TrainingProgress(backend, 2, 5, 0.3, 3.0, 100, 1.0, tmp_path)
    monitor._start(trainer, 1, tmp_path, False)
    # Compare the actual next update with/without a probe using identical RNGs.
    control = copy.deepcopy(trainer)
    with evaluation_randomness(200):
        first = monitor.evaluate(trainer)
        assert set(first["survival_ticks"]) == set(env.dm_ids)
        assert monitor.evaluate(trainer) == first
        update(trainer, backend)
    with evaluation_randomness(200):
        update(control, backend)
    if backend == "gpu":
        for actual, expected in zip(trainer.theta, control.theta):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(trainer.obs_mean, control.obs_mean, rtol=0, atol=0)
        torch.testing.assert_close(trainer.obs_count, control.obs_count, rtol=0, atol=0)
        assert trainer.iterations_completed == control.iterations_completed
    else:
        for fid in trainer.policies:
            for actual, expected in zip(trainer.policies[fid].parameters(), control.policies[fid].parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            np.testing.assert_array_equal(trainer.obs_stats[fid]["mean"], control.obs_stats[fid]["mean"])
            assert trainer.obs_stats[fid]["count"] == control.obs_stats[fid]["count"]


def test_round_robin_callback_counts_each_optimizer_update(tmp_path):
    observed = []
    gpu_main(["--project", "mareld2.yaml", "--device", "cpu", "--execution", "eager",
              "--grid", "5x6", "--n-deltas", "2", "--ticks", "2", "--generations", "1",
              "--iter-per-gen", "1", "--species", "benthivorous_fish", "planktivorous_fish", "--no-coevolution",
              "--output", str(tmp_path)], on_step=lambda trainer, step, *args: observed.append(step))
    assert observed == [0, 1, 2]


@pytest.mark.parametrize("flags", [
    ["--eval-every", "0"], ["--eval-ticks", "-1"], ["--biomass-bounds", "3", "0.3"],
    ["--biomass-bounds", "nan", "3"], ["--biomass-bounds", "2", "3"],
    ["--eval-temperature", "0"], ["--eval-seed", "-1"],
])
def test_invalid_options_are_rejected_before_training(flags):
    with pytest.raises(SystemExit) as error:
        gpu_main(flags)
    assert error.value.code == 2


def test_resume_rejects_incomparable_evaluation_settings(tmp_path):
    trainer = build_trainer("gpu")
    monitor = TrainingProgress("gpu", 2, 5, 0.3, 3.0, 100, 1.0, tmp_path)
    monitor._start(trainer, 0, tmp_path, False)
    changed = TrainingProgress("gpu", 2, 5, 0.5, 3.0, 100, 1.0, tmp_path)
    with pytest.raises(ValueError, match="settings changed"):
        changed._start(trainer, 0, tmp_path, True)


def _progress_args(**overrides):
    args = SimpleNamespace(eval_ticks=None, biomass_bounds=(0.3, 3.0),
                           eval_seed=20260530, eval_temperature=1.0)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize("rollout", [{"n_eval_ticks": 1460}, {"ticks": 400}])
def test_the_default_probe_is_three_years(rollout):
    """Section 223.12: the probe runs three years, whatever the training
    rollout; section 258: at the run's tick length, which the probe world
    is built at."""
    from lib.runners.training_progress import validate_progress_arguments
    args = _progress_args(**rollout)
    validate_progress_arguments(None, args)
    assert args.eval_ticks == 3 * 1460 and args.eval_ticks_default
    hourly = _progress_args(tick_length=3, **rollout)
    validate_progress_arguments(None, hourly)
    assert hourly.eval_ticks == 3 * 2920


def test_an_explicit_eval_ticks_wins():
    from lib.runners.training_progress import validate_progress_arguments
    args = _progress_args(n_eval_ticks=1460, eval_ticks=500)
    validate_progress_arguments(None, args)
    assert args.eval_ticks == 500 and not args.eval_ticks_default


def test_gpu_parser_resolves_the_three_year_probe():
    from lib.gpu.cli import parse_training_args
    from lib.runners.training_progress import validate_progress_arguments
    from train_gpu import build_parser
    parser = build_parser()
    args = parse_training_args(parser, ["--project", "mareld2.yaml", "--n_eval_ticks", "1460"])
    validate_progress_arguments(parser, args)
    assert (args.ticks, args.eval_ticks) == (1460, 4380)


def test_resume_keeps_the_runs_eval_ticks_unless_one_is_given(tmp_path):
    trainer = build_trainer("gpu")
    TrainingProgress("gpu", 2, 5, 0.3, 3.0, 100, 1.0, tmp_path)._start(trainer, 0, tmp_path, False)
    followed = TrainingProgress("gpu", 2, 9, 0.3, 3.0, 100, 1.0, tmp_path, ticks_default=True)
    followed._start(trainer, 0, tmp_path, True)
    assert followed.ticks == 5 and followed.config["ticks"] == 5
    explicit = TrainingProgress("gpu", 2, 9, 0.3, 3.0, 100, 1.0, tmp_path)
    with pytest.raises(ValueError, match="settings changed"):
        explicit._start(trainer, 0, tmp_path, True)


# ---- viability score on the probe (section 223.18) -------------------------

import json  # noqa: E402
import math  # noqa: E402

from lib.runners.training_progress import format_viability, probe_viability, run_probe  # noqa: E402

YEAR = 10  # ticks per year in the synthetic series; one sample per tick


def yearly(*factors, season=None):
    """A daily ratio series: year k sits at factors[k], times a season."""
    out = [1.0]
    for f in factors:
        out += [f * (1.0 if season is None else season(d)) for d in range(YEAR)]
    return out


def test_a_seasonal_cycle_passes_and_a_slide_fails_on_drift():
    # A tenfold seasonal swing, the same every year: whole-year means
    # cancel the season, so it is stationary (the two-window ratio of the
    # rig would read the phase).
    saw = lambda d: 0.1 + 1.8 * d / (YEAR - 1)  # mean 1, min 0.1
    series = {"plankton": yearly(1, 1, 1, season=saw),
              "slide": yearly(0.9, 0.6, 0.25),       # year 3 / year 2 = 0.42
              "absent": None}
    v = probe_viability(series, 1, YEAR)
    assert v["years"] == [2, 3] and v["present"] == 2 and v["viable"] == 1
    plankton, slide = v["groups"]["plankton"], v["groups"]["slide"]
    assert plankton["viable"] and plankton["drift"] == pytest.approx(1.0)
    assert plankton["margin"] == pytest.approx(1.0) and plankton["binding"] in ("floor", "ceiling")
    assert not slide["viable"] and slide["binding"] == "drift"
    assert slide["drift"] == pytest.approx(2.4)
    assert v["worst"] == "slide" and v["score"] == slide["margin"] < 0
    assert "absent" not in v["groups"]


def test_margins_are_distances_to_the_bounds_not_to_year_one():
    # Section 382: levels over the year-1 mean, which is not scored.
    v = probe_viability({"low": yearly(1, 0.3, 0.3), "high": yearly(1, 20, 20),
                         "settled": yearly(1, 0.25, 0.23)}, 1, YEAR)
    low, high, settled = (v["groups"][f] for f in ("low", "high", "settled"))
    assert v["reference"] == "year 1"
    # 0.3x year 1: log10(3) of the one decade to the floor.
    assert low["viable"] and low["binding"] == "floor"
    assert low["margin"] == pytest.approx(math.log10(3))
    assert not high["viable"] and high["binding"] == "ceiling"
    # A slow decline above the floor passes, with an indicative horizon.
    assert settled["viable"]
    assert settled["years_to_floor"] == pytest.approx(math.log(2.3) / math.log(0.25 / 0.23))


def test_the_start_day_does_not_move_the_verdict():
    # Section 382: the same stationary seasonal group started at its
    # winter low and at its summer high; the start was 1/40 of the annual
    # mean in fix130's day-306 probe and the old ceiling failed it.
    season = lambda d: 0.05 + 1.9 * d / (YEAR - 1)  # mean 1
    winter = {"zoo": [0.05 / 0.05] + [season(d) / 0.05 for d in range(YEAR)] * 3}
    summer = {"zoo": [1.0] + [season(d) / 1.95 for d in range(YEAR)] * 3}
    a = probe_viability(winter, 1, YEAR)["groups"]["zoo"]
    b = probe_viability(summer, 1, YEAR)["groups"]["zoo"]
    assert a["viable"] and b["viable"]
    assert a["margin"] == pytest.approx(b["margin"]) == pytest.approx(1.0)
    assert a["annual_mean"] == pytest.approx(b["annual_mean"])
    assert a["year1_over_start"] == pytest.approx(20.0)
    assert b["year1_over_start"] == pytest.approx(1 / 1.95)


def test_extinction_anywhere_fails_and_has_no_margin():
    series = {"gone": yearly(1, 1, 1), "ok": yearly(1, 1, 1)}
    series["gone"][5] = 0.0  # dips to zero in year 1, recovers
    v = probe_viability(series, 1, YEAR)
    g = v["groups"]["gone"]
    assert g["binding"] == "extinct" and g["margin"] is None and not g["viable"]
    assert v["worst"] == "gone" and v["score"] is None
    json.dumps(v, allow_nan=False)  # the jsonl writer refuses NaN / inf
    assert "worst: gone extinct" in format_viability(v)[0]
    ok = probe_viability({"a": yearly(1, 0.3, 0.3)}, 1, YEAR)
    assert "worst: a +0.48 to floor" in format_viability(ok)[0]


def test_table_columns_never_run_together():
    # '.3g' of a collapsing group is 8 wide (7.27e-07): seen in a smoke run.
    v = probe_viability({"a": yearly(1, 0.00125, 7.27e-7)}, 1, YEAR)
    row = format_viability(v)[2]
    assert "1 1 0.00125 7.27e-07" in " ".join(row.split())


def test_only_complete_years_are_scored():
    assert probe_viability({"a": yearly(1)[:YEAR]}, 1, YEAR) is None
    # One complete year is the reference only: nothing to score (382).
    assert probe_viability({"a": yearly(1, 0.2)[:YEAR + 5]}, 1, YEAR) is None
    two = probe_viability({"a": yearly(1, 0.2)}, 1, YEAR)
    assert two["years"] == [1, 2] and two["groups"]["a"]["drift"] == pytest.approx(5.0)
    # Daily samples of a 6 h tick: 365 per year, day 0 = the start.
    days = [1.0] + [1.0] * 365 + [2.0] * 365
    two = probe_viability({"a": days}, 4, 1460)
    assert two["groups"]["a"]["annual_mean"] == [1.0, 2.0]


def test_a_record_from_before_382_is_rescored_from_its_annual_means():
    # fix130 evaluation 60: zooplankton scored against its winter start.
    from lib.diagnostics.probe_score import rescore
    old = {"years": [2, 3], "floor": 0.1, "ceiling": 10.0, "max_drift": 2.0,
           "present": 2, "viable": 1, "score": -0.64, "worst": "zoo",
           "groups": {
               "zoo": {"annual_mean": [42.45, 43.12, 43.55], "min": 1.0, "drift": 1.01,
                       "margin": -0.64, "binding": "ceiling", "viable": False,
                       "years_to_floor": None},
               "gone": {"annual_mean": [1.0, None, None], "min": None, "drift": None,
                        "margin": None, "binding": "extinct", "viable": False,
                        "years_to_floor": None}}}
    new = rescore(old)
    zoo = new["groups"]["zoo"]
    assert new["reference"] == "year 1" and zoo["viable"]
    assert zoo["annual_mean"][0] == pytest.approx(1.0)
    assert zoo["min"] == pytest.approx(1.0 / 42.45)
    assert zoo["year1_over_start"] == pytest.approx(42.45)
    assert new["groups"]["gone"]["binding"] == "extinct" and new["score"] is None
    assert rescore(new) is new  # a year-1 block is kept as it is
    # The same series scored directly gives the same verdict.
    series = {"zoo": [1.0] + [42.45] * YEAR + [43.12] * YEAR + [43.55] * YEAR}
    direct = probe_viability(series, 1, YEAR)["groups"]["zoo"]
    assert zoo["margin"] == pytest.approx(direct["margin"])
    assert zoo["binding"] == direct["binding"]


class YearTrace:
    """A two-group env whose biomass halves every probe year."""

    def __init__(self):
        self.fgs = {f: SimpleNamespace(biomass=np.array([10.0])) for f in ("fish", "algae")}
        self.dm_ids, self.global_fg_order, self.tick_hours, self.t = ["fish"], ["fish", "algae"], 6, 0

    def tick(self):
        self.t += 1
        self.fgs["fish"].biomass[:] = 10.0 * 0.5 ** (self.t / 1460)


def test_the_probe_record_keeps_the_viability_block(tmp_path, capsys):
    result = run_probe(YearTrace(), 2 * 1460, 0.3, 3.0)
    v = result["viability"]
    assert v["years"] == [1, 2] and v["present"] == 2
    assert v["groups"]["fish"]["drift"] == pytest.approx(2.0, rel=1e-3)
    progress = TrainingProgress("cpu", 1, 2 * 1460, 0.3, 3.0, 0, 1.0)
    progress.history = tmp_path / "probe.jsonl"
    progress.latest_path = tmp_path / "probe_latest.json"
    progress._record(1, 5, 0.0, result)
    stored = json.loads(progress.history.read_text())
    assert stored["viability"]["groups"]["fish"]["annual_mean"] == v["groups"]["fish"]["annual_mean"]
    assert "trajectory" not in stored
    assert "[progress] viability probe=1, step=5:" in capsys.readouterr().out


# ---- Ctrl+C and the live probe's worker process -----------------------------

def _live_with_running_probe(seconds=60):
    import concurrent.futures
    import multiprocessing
    import time as _time
    from lib.runners.training_progress import (
        LiveTrainingProgress, _ignore_sigint, _sigint_ignored_by_children)
    progress = LiveTrainingProgress("cpu", 1, 10, 0.3, 3.0, 0, 1.0)
    progress._pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
        initializer=_ignore_sigint)
    with _sigint_ignored_by_children():  # as _submit does
        future = progress._pool.submit(_time.sleep, seconds)
    progress._pending = (future, 7, 70, _time.perf_counter())
    # No wait for the worker's imports: it must be covered from the start.
    return progress, list(progress._pool._processes.values())


@pytest.mark.parametrize("cancel", ["bool", "flag"])
def test_ctrl_c_neither_kills_the_probe_worker_nor_prints_a_traceback(cancel, capfd):
    import os
    import signal
    import threading
    import time as _time
    progress, workers = _live_with_running_probe()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # restored
    for _ in range(3):  # what the terminal sends the group, while it starts up and after
        for worker in workers:
            os.kill(worker.pid, signal.SIGINT)
        _time.sleep(1.0)
    assert all(w.is_alive() for w in workers)
    started = _time.perf_counter()
    if cancel == "bool":
        progress.wait(cancel=True)
    else:
        # train_gpu's handler only sets a flag; wait polls it.
        stop = threading.Event()
        threading.Timer(1.0, stop.set).start()
        progress.wait(cancel=stop.is_set)
    assert _time.perf_counter() - started < 10
    assert not any(w.is_alive() for w in workers)
    assert progress._pool is None and progress._pending is None
    out, err = capfd.readouterr()
    assert "probe 7 (update 70) cancelled" in out
    assert "Traceback" not in err and "KeyboardInterrupt" not in err


def _policy_nets():
    return {f: torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Tanh()).eval() for f in ("fish", "seal")}


def _same_weights(a, b):
    return all(torch.equal(x, y) for f in a
               for x, y in zip(a[f].state_dict().values(), b[f].state_dict().values()))


def test_the_policies_reach_the_probe_worker_as_bytes_and_unchanged(monkeypatch):
    # A tensor on the worker's queue is a descriptor fetched from this
    # process's resource sharer, whose thread prints a ConnectionResetError
    # when the worker is terminated during the fetch.
    import lib.runners.training_progress as tp
    nets = _policy_nets()
    sent = {}

    class Pool:
        def submit(self, fn, *args):
            sent["fn"], sent["args"] = fn, args
            return None

    def install(env, trainer, backend):
        env.policies = nets

    monkeypatch.setattr(tp, "install_current_policies", install)
    progress = tp.LiveTrainingProgress("cpu", 1, 10, 0.3, 3.0, 0, 1.0)
    progress.template, progress._pool, progress.config = SimpleNamespace(), Pool(), {}
    progress._submit(None, 0)
    packed = sent["args"][6]
    assert sent["fn"] is tp._probe_in_process and isinstance(packed, bytes)
    assert _same_weights(nets, tp._unpack_policies(packed))

    seen = {}

    class Env:
        def rebuild_batched_weights(self):
            seen["policies"] = self.policies

    monkeypatch.setattr(tp, "build_inference_env", lambda config, seed: Env())
    monkeypatch.setattr(tp, "run_probe", lambda env, ticks, lower, upper: "probed")
    threads = torch.get_num_threads()
    try:
        assert tp._probe_in_process({}, 0, 1.0, 10, 0.3, 3.0, packed, None, None, threads) == "probed"
    finally:
        torch.set_num_threads(threads)
    assert _same_weights(nets, seen["policies"])


def test_terminating_the_worker_as_it_receives_the_policies_prints_no_traceback(capfd):
    import concurrent.futures
    import multiprocessing
    import time as _time
    from lib.runners.training_progress import (
        LiveTrainingProgress, _ignore_sigint, _pack_policies, _unpack_policies)
    progress = LiveTrainingProgress("cpu", 1, 10, 0.3, 3.0, 0, 1.0)
    progress._pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
        initializer=_ignore_sigint)
    progress._pool.submit(int).result()  # past its imports, as for any later probe
    packed = _pack_policies(_policy_nets())
    future = progress._pool.submit(_unpack_policies, packed)
    progress._pending = (future, 32, 310, _time.perf_counter())
    progress.wait(cancel=True)
    out, err = capfd.readouterr()
    assert progress._pool is None and progress._pending is None
    assert "Traceback" not in err and "ConnectionResetError" not in err


# ---- The probes follow --tick-length (section 258) -------------------------

def _eco(tick_hours=None):
    config = dict(project="mareld2.yaml", library="fgconfig/fg_library.yaml", grid=[6, 7],
                  mortality=True, migration=True, mass_balance=True)
    if tick_hours is not None:
        config["tick_hours"] = tick_hours
    return config


def test_the_long_run_probe_is_built_at_the_runs_tick_length():
    from lib.world.tick_time import LIBRARY_TICK_HOURS
    three, six = build_inference_env(_eco(3), 1), build_inference_env(_eco(), 1)
    assert three.tick_hours == 3 and six.tick_hours == LIBRARY_TICK_HOURS
    # A per-tick library rate is converted, as for the training world.
    assert three.fgs["zooplankton"].growth_rate == pytest.approx(
        six.fgs["zooplankton"].growth_rate / 2, rel=0.2)
    series = run_probe(YearTraceAt(3), 2 * 2920, 0.3, 3.0)
    assert series["trajectory"]["ticks_per_year"] == 2920


class YearTraceAt(YearTrace):
    def __init__(self, tick_hours):
        super().__init__()
        self.tick_hours = tick_hours


def test_the_default_probe_counts_three_years_of_the_runs_ticks():
    import argparse
    from lib.runners.training_progress import add_progress_arguments, validate_progress_arguments
    parser = argparse.ArgumentParser()
    add_progress_arguments(parser)
    for hours, ticks in ((6, 4380), (3, 8760)):
        args = parser.parse_args([])
        args.tick_length = hours
        validate_progress_arguments(parser, args)
        assert args.eval_ticks == ticks


def test_a_history_at_another_tick_length_is_not_comparable():
    from lib.runners.training_progress import comparable_config
    old = comparable_config(dict(_eco()))  # written before the key existed: library ticks
    assert old == comparable_config(_eco(6))
    assert old != comparable_config(_eco(3))


def test_the_viewer_probe_gets_the_runs_tick_length():
    import inspect
    from lib.gpu import visual
    source = inspect.getsource(visual.GPUTrainingVisualizer.__init__)
    start = source.index("_ProbeEnvBuilder(")
    assert "tick_hours=" in source[start:source.index(")\n", source.index("mass_balance=", start))]


# ---- The long-run probe follows the viewer's start overrides --------------

_SPAWN = {"porpoises": {"mode": "uniform", "template": "Uniform"},
          "seals": {"mode": "uniform", "template": "Uniform"}}
_B0 = {"porpoises": 2.5, "planktivorous_fish": 40.0}


def _worker_env(monkeypatch, overrides, ticks=10):
    """The env (and tick count) the probe worker runs, on a small mareld2 grid."""
    import lib.runners.training_progress as tp
    seen = {}
    real = tp.build_inference_env

    def build(config, seed):
        env = real(config, seed)
        env.rebuild_batched_weights = lambda: None
        return env

    def probe(env, ticks, lower, upper):
        seen["env"], seen["ticks"] = env, ticks
        return "probed"

    monkeypatch.setattr(tp, "build_inference_env", build)
    monkeypatch.setattr(tp, "run_probe", probe)
    threads = torch.get_num_threads()
    try:
        tp._probe_in_process(_eco(), 3, 1.0, ticks, 0.3, 3.0, tp._pack_policies(_policy_nets()),
                             None, None, threads, overrides)
    finally:
        torch.set_num_threads(threads)
    return seen["env"]


def _viewer_probe_env(overrides):
    from train import _ProbeEnvBuilder
    builder = _ProbeEnvBuilder(project_path="mareld2.yaml", grid_size=(6, 7),
                               apply_natural_mortality=True, migration=True, mass_balance=True)
    builder.PROBE_SEED = 3
    builder.b0_overrides = overrides.get("b0_overrides", {})
    builder.spawn_overrides = overrides.get("spawn_overrides", {})
    return builder()


def test_the_worker_respawns_the_viewers_overrides_as_the_viewer_probe_does(monkeypatch):
    plain = _worker_env(monkeypatch, None)
    spawned = _worker_env(monkeypatch, {"spawn_overrides": _SPAWN})
    for fid in _SPAWN:
        before, after = plain.fgs[fid].biomass, spawned.fgs[fid].biomass
        assert after.sum() == pytest.approx(before.sum(), rel=1e-5)
        assert not np.allclose(after, before)
    # Groups without an override keep the project's spawn.
    assert np.array_equal(plain.fgs["planktivorous_fish"].biomass,
                          spawned.fgs["planktivorous_fish"].biomass)
    # The layout is the viewer probe's (same template call, same seed).
    viewer = _viewer_probe_env({"spawn_overrides": _SPAWN})
    for fid in _SPAWN:
        share = spawned.fgs[fid].biomass / spawned.fgs[fid].biomass.sum()
        expected = viewer.fgs[fid].biomass / viewer.fgs[fid].biomass.sum()
        assert np.allclose(share, expected, atol=1e-6)


def test_the_worker_takes_the_viewers_start_biomass_before_its_spawn(monkeypatch):
    plain = _worker_env(monkeypatch, None)
    both = {"b0_overrides": _B0, "spawn_overrides": _SPAWN}
    env = _worker_env(monkeypatch, both)
    for fid, tonnes in _B0.items():
        assert env.fgs[fid].biomass.sum() == pytest.approx(tonnes, rel=1e-5)
    # A b0-only group keeps its layout; seals keep their total.
    fish = env.fgs["planktivorous_fish"].biomass
    assert np.allclose(fish / fish.sum(), plain.fgs["planktivorous_fish"].biomass
                       / plain.fgs["planktivorous_fish"].biomass.sum(), atol=1e-6)
    assert env.fgs["seals"].biomass.sum() == pytest.approx(
        plain.fgs["seals"].biomass.sum(), rel=1e-5)
    viewer = _viewer_probe_env(both)
    for fid in ("porpoises", "seals", "planktivorous_fish"):
        assert np.allclose(env.fgs[fid].biomass, viewer.fgs[fid].biomass, rtol=1e-5, atol=1e-6)


class _Pool:
    def __init__(self):
        self.sent = {}

    def submit(self, fn, *args):
        self.sent["args"] = args
        return SimpleNamespace(done=lambda: True, result=lambda: {"ticks_run": args[3]})


def _live(monkeypatch, tmp_path, viz):
    import lib.runners.training_progress as tp
    monkeypatch.setattr(tp, "install_current_policies",
                        lambda env, trainer, backend: setattr(env, "policies", _policy_nets()))
    viz.set_training_progress = lambda *a: None
    progress = tp.LiveTrainingProgress("cpu", 1, 4380, 0.3, 3.0, 0, 1.0, visualizer=viz)
    progress.template, progress._pool, progress.config = SimpleNamespace(), _Pool(), {}
    progress.history = tmp_path / "probe.jsonl"
    progress.latest_path = tmp_path / "probe_latest.json"
    return progress


def test_the_viewers_overrides_reach_the_worker_and_the_record(monkeypatch, tmp_path):
    viz = SimpleNamespace(get_spawn_overrides=lambda: copy.deepcopy(_SPAWN),
                          get_b0_overrides=lambda: {"porpoises": 2.5, "seals": None},
                          get_ticks_override=lambda: 1460)
    progress = _live(monkeypatch, tmp_path, viz)
    progress._submit(None, 20)
    args = progress._pool.sent["args"]
    expected = {"b0_overrides": {"porpoises": 2.5}, "spawn_overrides": _SPAWN}
    # The "Probe ticks" slider does not shorten the long run: always the cap.
    assert args[3] == 4380 and args[-1] == expected
    progress._collect()
    stored = json.loads(progress.history.read_text())
    assert stored["step"] == 20 and stored["ticks_run"] == 4380
    assert "ticks_override" not in stored
    assert {k: stored[k] for k in expected} == expected
    # Without overrides: the run's cap and no override keys.
    viz.get_spawn_overrides = lambda: {}
    viz.get_b0_overrides = lambda: {}
    progress._submit(None, 30)
    args = progress._pool.sent["args"]
    assert args[3] == 4380 and args[-1] == {}
    progress._collect()
    last = json.loads(progress.history.read_text().splitlines()[-1])
    assert last["step"] == 30 and not set(expected) & set(last)


def test_a_viewer_without_override_getters_changes_nothing(monkeypatch, tmp_path):
    progress = _live(monkeypatch, tmp_path, SimpleNamespace())
    assert progress.viewer_overrides() == {} and progress.ticks == 4380


def test_the_asynchronous_probe_worker_gets_the_runs_warm_up(monkeypatch):
    """Section 302: the worker settles with config["warmup_ticks"]; the live
    viewer's config_ecology() used to drop it, so every asynchronous probe
    scored the un-warmed start."""
    import lib.runners.training_progress as tp
    progress = tp.LiveTrainingProgress("cpu", 1, 10, 0.3, 3.0, 0, 1.0)
    progress.config = {"project": "p.yaml", "library": "l.yaml", "grid": [4, 4],
                       "mortality": True, "migration": True,
                       "mortality_multiplier": 1.0, "mass_balance": True,
                       "currents": None, "tick_hours": 6, "warmup_ticks": 240,
                       "warmup_reanchor": ["seals"], "baseline_maps": {}}
    eco = progress.config_ecology()
    assert eco["warmup_ticks"] == 240
    assert eco["warmup_reanchor"] == ["seals"]

    seen = {}
    monkeypatch.setattr(tp, "build_inference_env", lambda config, seed: object())
    monkeypatch.setattr(tp, "apply_viewer_overrides", lambda *a, **k: None)
    monkeypatch.setattr(tp, "_unpack_policies", lambda p: p)

    class _Env:
        def rebuild_batched_weights(self):
            pass
    monkeypatch.setattr(tp, "build_inference_env", lambda config, seed: _Env())
    monkeypatch.setattr(tp, "settle",
                        lambda env, ticks, seed=None: seen.setdefault("ticks", ticks))
    monkeypatch.setattr(tp, "run_probe", lambda env, *a: "done")
    assert tp._probe_in_process(eco, 0, 1.0, 10, 0.3, 3.0, {}, None, None,
                                1) == "done"
    assert seen["ticks"] == 240
