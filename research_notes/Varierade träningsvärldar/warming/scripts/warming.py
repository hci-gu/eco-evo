"""Warming scenarios: one frozen policy set, 10 years from the inference start
(day 306, 60 d warm-up), the water shifted by 0..+5 C, with today's fishing and
unfished, all worlds in one tensor-engine batch.

    warming.py NAME POLICY_DIR OUT_DIR [--years 10] [--ticks N]

Built on ../control_test/scripts/climate_reward.py (run_set): each world is a
(shift, fishing) pair; the fishing is the env's own impact maps x 0 or x 1.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "control_test", "scripts"))
import climate_reward as CR  # noqa: E402

DAY = 306
SHIFTS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
FISHING = (1.0, 0.0)                     # today's fishing, unfished
CONDITIONS = {f"T+{s:g}": (s, {}) for s in SHIFTS}

_plain = CR.build_env


def build_env(folder, day, seed, slot, grid=(60, 60), fishing=0.0):
    """run_set builds one env per entry of its day list; here the list is
    DAY once per fishing level, so the n-th call takes the n-th level."""
    if isinstance(fishing, list):
        return _plain(folder, day, seed, slot, grid, fishing.pop(0))
    return _plain(folder, day, seed, slot, grid, fishing)


CR.build_env = build_env


def run(policies, years=10, ticks=None, batch=None, verbose=True):
    levels = list(FISHING)
    n = len(SHIFTS) * len(FISHING)
    res = CR.run_set(policies, CONDITIONS, [DAY] * len(FISHING), ticks or years * CR.YEAR,
                     240 if ticks is None else min(240, ticks), (), batch or n, "auto",
                     fishing=levels, verbose=verbose)
    assert not levels, "every fishing level must have built its env"
    res["fishing"] = np.array(FISHING)
    res["days"] = np.array([DAY])
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("policies")
    p.add_argument("out")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--ticks", type=int, default=None, help="shorter run, for a check")
    a = p.parse_args()
    res = run(a.policies, a.years, a.ticks)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}_{a.years}y.npz")
    np.savez_compressed(path, **res)
    print(path)


if __name__ == "__main__":
    main()
