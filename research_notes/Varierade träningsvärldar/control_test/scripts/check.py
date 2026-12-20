"""Identity checks of climate_reward.py. `check.py CASE` with CASE one of

  plain   today, no warm-up: equals lib.gpu.inference.run_gpu_inference
  warm    warm-up + re-anchoring: equals warmup.settle(gpu) + run_gpu_inference
  shift   +3 C in a batch: equals an env at set_temperature_shift(3)
  scale   planktivores x 2 in a batch: equals an env at that scale and start
  reward  the reward: recomputed on the CPU engine with EnergyLedger
Small box (--grid) on the CPU, so a running training is not disturbed."""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import climate_reward as CR  # noqa: E402
from lib.gpu.inference import run_gpu_inference  # noqa: E402
from lib.runners.energy_ledger import EnergyLedger  # noqa: E402
from lib.runners.warmup import settle  # noqa: E402

torch.set_num_threads(4)
SET = os.path.join(CR.HERE, "..", "..", "temperature_test", "data", "fix132_u550")
GRID, N, WARM = (20, 20), 60, 24
case = sys.argv[1]
K = 2.0


def world(day=306, shift=0.0, scales=None):
    with tempfile.TemporaryDirectory() as tmp:
        slot, pol, mean, var = CR.load_set(tmp, SET, grid=GRID)
        env = CR.build_env(tmp, day, CR.SEED0 + CR.DAYS.index(day), slot, GRID)
    for g, k in (scales or {}).items():
        fg = env.fgs[g]
        old = np.array(fg.biomass, dtype=np.float64)
        juv = np.array(fg.juvenile, dtype=np.float64) if getattr(fg, "juvenile", None) is not None else 0.0
        new = juv + k * (old - juv)
        fg.energy_reserve[...] = fg.energy_reserve * np.where(old > 0, new / np.maximum(old, 1e-30), 1)
        fg.biomass[...] = new
        CR.INF.apply_outside_scales(env, {g: k})
    CR.INF.apply_temperature_shift(env, shift)
    return env, pol, mean, var


def compare(daily_end, ref, ids, what):
    worst = max((abs(daily_end[i] / ref[g] - 1.0), g) for i, g in enumerate(ids) if ref[g] > 0)
    print(f"{what}: largest relative difference in any group's total {worst[0]:.2e} ({worst[1]})")
    return worst[0]


conds = {"today": CR.CONDITIONS["today"], "T+3": CR.CONDITIONS["T+3"],
         "plankt x2": CR.CONDITIONS["plankt x2"]}
pick = {"plain": ("today", 306), "warm": ("today", 32), "shift": ("T+3", 306),
        "scale": ("plankt x2", 306), "reward": ("plankt x2", 306)}[case]
warm = WARM if case in ("warm", "shift", "scale") else 0
res = CR.run_set(SET, conds, [306, 32], N, warm, batch=6, device="cpu", grid=GRID, verbose=False)
c, w = list(res["conditions"]).index(pick[0]), list(res["days"]).index(pick[1])
env, pol, mean, var = world(pick[1], *{"T+3": (3.0, None), "plankt x2": (0.0, {"planktivorous_fish": K})}
                            .get(pick[0], (0.0, None)))
if case != "reward":
    if warm:
        settle(env, warm, policies=pol, obs=(mean, var), engine="gpu", device="cpu")
    hist = run_gpu_inference(env, pol, mean, var, N, verbose=False, device="cpu")
    d = compare(res["end"][c, w], {g: h[-1] for g, h in hist.items()}, res["ids"], case)
    other = [x for x in range(len(conds)) if x != c][0]
    ref = {g: h[-1] for g, h in hist.items()}
    compare(res["end"][other, w], ref, res["ids"], f"  (for scale: against '{res['conditions'][other]}')")
    sys.exit(0 if d < 1e-4 else 1)
env.policies = pol
env.obs_mean, env.obs_var = mean, var
env.rebuild_batched_weights()
dms = list(res["dm_ids"])


def see(g):
    fg = env.fgs[g]
    b, r = float(np.sum(fg.biomass, dtype=np.float64)), float(np.sum(fg.energy_reserve, dtype=np.float64))
    return b, r, b * float(fg.params["energy_content"]) + r


start = {g: see(g) for g in dms}
ledger = EnergyLedger(env, start)
total = {g: 0.0 for g in dms}
raw = {g: 0.0 for g in dms}
for _ in range(N):
    env.step(env.policy_controller.forward(env.get_observation()))
    for g in dms:
        now = see(g)
        e = ledger.update(g, *now)[2]
        eps = max(1e-6 * start[g][2], 1e-9)
        total[g] += np.log((e + eps) / (start[g][2] + eps))
        raw[g] += np.log((now[2] + eps) / (start[g][2] + eps))
bad = 0
for d, g in enumerate(dms):
    mine, ref = res["reward"][c, w, d], total[g] / N
    print(f"  {g:20} batch {mine:+.6f}  CPU ledger {ref:+.6f}  without the ledger {raw[g] / N:+.6f}")
    bad = max(bad, abs(mine - ref))
print(f"reward: largest absolute difference {bad:.1e}")
sys.exit(0 if bad < 1e-3 else 1)
