"""Section 370: the growth, recruit and other budget books close every
group's budget per tick on both engines:

    dB = growth + import + layer_in - sum(loss causes) - layer_out

on the project world with every mechanism the manifest turns on (stages,
open pools, refuge, nutrients and layers, migration, currents, unit draws),
and the "of which" books stay inside their parents."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import inference  # noqa: E402
from lib.environments.ecosystem_env.currents import CurrentConfig  # noqa: E402
from lib.environments.ecosystem_env.loss_accounting import (  # noqa: E402
    FLOW_BOOKS, LOSS_CAUSES, closure)
from lib.gpu.inference import GpuStepper  # noqa: E402
from lib.runners import warmup  # noqa: E402
from test_gpu_ecosystem import DEVICES  # noqa: E402
from test_inference_gpu_engine import _policies  # noqa: E402

TICKS = 12
# Relative to the group's biomass: the state is float32, a tick's flows
# are ~1e-4 of B, so a tolerance on the flow would be float noise. Both
# engines close at <= 1.2e-7 of B per tick (2026-12-08); 5e-7 still
# catches an error of ~0.3 % of the slowest stock's flow (infauna).
RTOL_B = 5e-7


# The pinned inference start (mid June: recruits arrive, the layers stand
# still; conftest.PINNED_INFERENCE_START_DAY) and early January (the winter
# pycnocline exchange moves algae between the two phytoplankton layers).
WINTER = 10

pytestmark = pytest.mark.usefixtures("pinned_inference_start")


def _world(light_start=None):
    env = inference.build_env(str(ROOT / "mareld2.yaml"), (6, 7), seed=3, verbose=False,
                              apply_natural_mortality=True, migration=True,
                              currents=CurrentConfig(0.1, 20, 0, 12.0),
                              mass_balance=True)
    if light_start is not None:
        env.light_start = light_start
    return env


def _install(env, policies, mean, var):
    env.policies = dict(policies)
    env.obs_mean, env.obs_var = mean, var
    env.rebuild_batched_weights()


def _totals(env):
    return {fid: float(fg.biomass.astype(np.float64).sum()) for fid, fg in env.fgs.items()}


def _check_tick(env, before, books_before):
    after = _totals(env)
    for fid in env.fgs:
        inflow, outflow = closure(env, fid)
        expected = (inflow - books_before[fid][0]) - (outflow - books_before[fid][1])
        scale = max(before[fid], after[fid], 1e-9)
        assert abs((after[fid] - before[fid]) - expected) <= RTOL_B * scale, (
            fid, after[fid] - before[fid], expected)
    return after


def _check_sub_books(env):
    tol = lambda parent: 1e-6 * max(abs(parent), 1.0)
    for fid in env.fgs:
        imported = env.gain_exchange[fid]
        assert env.gain_recruit[fid] + env.gain_adult_import[fid] <= imported + tol(imported)
        assert env.loss_emigration[fid] <= env.loss_exchange[fid] + tol(env.loss_exchange[fid])
        assert env.loss_swept[fid] <= env.loss_starvation[fid] + tol(env.loss_starvation[fid])
        assert env.gain_growth_juvenile[fid] <= env.gain_growth[fid] + tol(env.gain_growth[fid])
        for _name, attr in FLOW_BOOKS:
            assert getattr(env, attr)[fid] >= -1e-9, (attr, fid)


@pytest.mark.parametrize("light_start", [None, WINTER])
def test_cpu_budget_closes_every_tick(light_start):
    env = _world(light_start)
    _install(env, *_policies(env))
    before = _totals(env)
    for _ in range(TICKS):
        books = {fid: closure(env, fid) for fid in env.fgs}
        env.step(env.policy_controller.forward(env.get_observation()))
        before = _check_tick(env, before, books)
    _check_sub_books(env)
    # The world exercises the books, not only zeros.
    assert sum(env.gain_growth.values()) > 0.0
    assert sum(env.loss_emigration.values()) > 0.0
    if light_start is None:
        assert sum(env.gain_recruit.values()) > 0.0
    else:
        assert sum(env.gain_layer.values()) > 0.0
        assert sum(env.loss_layer.values()) > 0.0


@pytest.mark.parametrize("light_start", [None, WINTER])
@pytest.mark.parametrize("device", DEVICES)
def test_gpu_budget_closes_every_tick_and_mirrors_the_cpu_books(device, light_start):
    cpu, gpu = _world(light_start), _world(light_start)
    policies, mean, var = _policies(cpu)
    _install(cpu, policies, mean, var)
    stepper = GpuStepper([gpu], policies, mean, var, device=device)
    try:
        before = _totals(gpu)
        for _ in range(TICKS):
            books = {fid: closure(gpu, fid) for fid in gpu.fgs}
            cpu.step(cpu.policy_controller.forward(cpu.get_observation()))
            stepper.step()
            before = _check_tick(gpu, before, books)
    finally:
        stepper.close()
    _check_sub_books(gpu)
    # The engines' float32 states drift apart by ~1e-6 of B per tick in a
    # large slow stock (infauna: 3930 t, 0.34 t growth per tick; the state
    # differs by 0.0017 t after one tick), so the books are compared
    # relative to B, as the loss books are in test_inference_gpu_engine.
    for fid, fg in cpu.fgs.items():
        scale = float(fg.biomass.sum())
        for _name, attr in FLOW_BOOKS:
            got, ref = getattr(gpu, attr)[fid], getattr(cpu, attr)[fid]
            assert abs(got - ref) <= 1e-4 * abs(ref) + 1e-6 * TICKS * scale, (
                attr, fid, got, ref)


def test_warm_up_zeroes_the_flow_books():
    env = _world()
    _install(env, *_policies(env))
    for _ in range(3):
        env.step(env.policy_controller.forward(env.get_observation()))
    assert sum(env.gain_growth.values()) > 0.0
    warmup._reset_books(env)
    for _name, attr in FLOW_BOOKS + LOSS_CAUSES:
        assert all(v == 0.0 for v in getattr(env, attr).values()), attr
