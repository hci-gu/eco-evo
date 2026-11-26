"""A17 check of the threshold response (section 309 step 3), scratch only.

Runs tools/probes/a17_score.py on the CPU engine with
interactions.multi_prey_rate replaced by a version where chosen
zooplankton pairs take

    lambda = a s B * (s B) / (s B + B0)        (s = M_ref / M(t), or / H(t))

i.e. a Type II pair (library copy: functional_response 2, a = the Type II
clearance 0.05) times the threshold factor on CONCENTRATION: B0 is in
t/km2 at the 10 m reference (1 t/km2 = 10 ug C/l), s is recovered from
the per-tick a (a_tick / a_lib; these pairs have no light, depth or
encounter multiplier). Also logs every group's yearly mean biomass.

Usage: python3 a17_threshold.py OUT.json CKPT LIBRARY 'pred:prey=B0,...'|none [a17 args]
"""
import json
import os
import sys

import numpy as np

ROOT = "/home/simon/eco-evo"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "probes"))
os.chdir(ROOT)

out, ckpt, library, spec = sys.argv[1:5]
extra = sys.argv[5:]
A_LIB = 0.05
PAIRS = {}
if spec != "none":
    for item in spec.split(","):
        key, b0 = item.split("=")
        pred, prey = key.split(":")
        PAIRS[(pred, prey)] = float(b0)

import inference
from lib.environments.ecosystem_env import interactions
import a17_score

STATE = {"idx": [], "env": None, "years": [], "acc": None, "n": 0}
_build = inference.build_env


def build_env(*args, **kw):
    env = _build(*args, **kw)
    STATE["env"] = env
    for (pred, prey), b0 in PAIRS.items():
        i = list(env.dm_ids).index(pred)
        j = list(env.global_fg_order).index(prey)
        assert env._type3_pred_mask[i, j].max() == 0.0, (pred, prey, "must be Type II in the copy")
        STATE["idx"].append((i, j, b0))
    tpy = int(round(365 * 24 / float(env.daylight["tick_hours"])))
    step = env.step

    def logged_step(actions):
        r = step(actions)
        tot = np.array([float(env.fgs[f].biomass.sum()) for f in env.global_fg_order])
        STATE["acc"] = tot if STATE["acc"] is None else STATE["acc"] + tot
        STATE["n"] += 1
        if STATE["n"] == tpy:
            STATE["years"].append(dict(zip(env.global_fg_order, (STATE["acc"] / tpy).tolist())))
            STATE["acc"], STATE["n"] = None, 0
        return r

    env.step = logged_step
    return env


inference.build_env = build_env
_orig = interactions.multi_prey_rate


def multi_prey_rate(a, h, Bp, m3, attack, interference=0.0):
    if not STATE["idx"]:
        return _orig(a, h, Bp, m3, attack, interference)
    lam = m3 * (a * Bp * Bp) + (1.0 - m3) * (a * Bp)
    lam = np.array(np.broadcast_to(lam, np.broadcast_shapes(lam.shape, np.shape(attack))), copy=True)
    for i, j, b0 in STATE["idx"]:
        ai = a[min(i, a.shape[0] - 1), j]
        bi = Bp[min(i, Bp.shape[0] - 1), j]
        c = (ai / A_LIB) * bi
        lam[i, j] = lam[i, j] * (c / (c + b0))
    busy = (attack * h * lam).sum(axis=1, keepdims=True)
    return (lam / (1.0 + busy + interference)).astype(lam.dtype, copy=False)


interactions.multi_prey_rate = multi_prey_rate
args = ["run", ckpt, "--library", library, "--out", out] + extra
a17_score.main(args)
run = json.load(open(out))
run["yearly_biomass"] = STATE["years"]
run["threshold_pairs"] = {f"{p}:{q}": b for (p, q), b in PAIRS.items()}
json.dump(run, open(out, "w"))
print("yearly biomass (t):")
for y, row in enumerate(STATE["years"]):
    print(y, {k: round(v) for k, v in row.items()})
