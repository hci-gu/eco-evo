"""The training reward of one frozen policy set at shifted climates (CRITERION.md).

    climate_reward.py NAME POLICY_DIR OUT_DIR [--years 1] [--days 306 32 123 214]
                      [--swap GROUP=POLICY_DIR ...] [--batch 8] [--device auto]

Every (condition, start day) is one world of a single tensor-engine batch:
warm-up with the set's own policies under the condition, re-anchoring, then the
scored rollout, as `GPUARSTrainer._warm_up` and `train_step` do it. Writes
OUT_DIR/NAME_<years>y.npz with the reward per decision maker, the starting and
mean energy, yearly totals and the loss, intake and action books.
`--swap` takes a group's network AND its observation statistics from another set.
"""
import argparse
import os
import re
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, REPO)

import torch  # noqa: E402

import inference as INF  # noqa: E402
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options  # noqa: E402
from lib.gpu.device import default_execution  # noqa: E402
from lib.gpu.ecosystem import TensorEcosystem  # noqa: E402
from lib.gpu.inference import _architecture, impact_state  # noqa: E402
from lib.gpu.orientation import policy_frames  # noqa: E402
from lib.gpu.policy import PolicyBank  # noqa: E402
from lib.gpu.rollout import RolloutRunner  # noqa: E402
from lib.gpu.trainer import reanchor_worlds  # noqa: E402

YEAR = 1460
DAYS, SEED0 = (306, 32, 123, 214), 12
# name: (temperature shift, {group: outside scale})
CONDITIONS = {
    "today": (0.0, {}),
    "T-3": (-3.0, {}), "T+3": (3.0, {}), "T+5": (5.0, {}),
    "plankt x0.5": (0.0, {"planktivorous_fish": 0.5}),
    "plankt x2": (0.0, {"planktivorous_fish": 2.0}),
    "mackerel x0.5": (0.0, {"mackerel": 0.5}),
    "mackerel x2": (0.0, {"mackerel": 2.0}),
}


def manifest(folder, day, slot):
    """A copy of mareld2.yaml with absolute map paths, start day ``day`` and the
    temperature observation on or off; the project file is never touched."""
    text = open(os.path.join(REPO, "mareld2.yaml")).read()
    text = re.sub(r"^(\s+\w+: )((?:maps/)?\w+\.npz)$", rf"\g<1>{REPO}/\g<2>", text, flags=re.M)
    text, n = re.subn(r"(inference_start_day_of_year: )\d+", rf"\g<1>{int(day)}", text)
    text, k = re.subn(r"(temperature_observation:\s*\n\s+enabled: )\w+",
                      rf"\g<1>{'true' if slot else 'false'}", text)
    assert n == 1 and k == 1, "mareld2.yaml changed layout"
    path = os.path.join(folder, f"day{day}_{'on' if slot else 'off'}.yaml")
    open(path, "w").write(text)
    return path


def build_env(folder, day, seed, slot, grid=(60, 60), fishing=0.0):
    """The inference world of `inference.py`, its impact maps x ``fishing`` and
    the currents on, as both trainings had them (inference defaults to off)."""
    path = manifest(folder, day, slot)
    p = argparse.ArgumentParser()
    add_current_arguments(p)
    env = INF.build_env(path, grid, seed=seed, verbose=False, apply_natural_mortality=True,
                        mass_balance=True, migration=True,
                        currents=current_options(p.parse_args(["--currents", "on"])),
                        library_path=os.path.join(REPO, "fgconfig", "fg_library.yaml"))
    if fishing != 1.0:
        base = {i: np.array(env.grid.get_map(i), copy=True)
                for i in INF._load_inference_map_paths(path) if env.grid.get_map(i) is not None}
        INF.apply_impact_scales(env, base, {i: fishing for i in base})
    return env


def load_set(folder, directory, swaps=(), grid=(60, 60)):
    """(slot, policies, obs mean, obs var) of a set, with ``swaps`` applied."""
    for slot in (True, False):
        env = build_env(folder, DAYS[0], SEED0, slot, grid)
        try:
            policies, mean, var = INF.load_policies_and_stats(env, directory, verbose=False)
            break
        except INF.PolicyCheckpointMismatchError as e:
            if not slot:
                raise SystemExit(f"{directory}: {e}")
    policies = dict(policies)
    for group, other in swaps:
        p2, m2, v2 = INF.load_policies_and_stats(env, other, verbose=False)
        i = list(env.dm_ids).index(group)
        policies[group], mean[i], var[i] = p2[group], m2[i], v2[i]
    return slot, policies, mean, var


class ScoredRunner(RolloutRunner):
    """Keeps every tick's totals [tick, world, group]."""

    def __init__(self, model, bank, worlds, max_ticks, **options):
        super().__init__(model, bank, 1, worlds, **options)
        self.history = torch.zeros((max_ticks, self.E, model.G), dtype=model.wide,
                                   device=model.device)
        self.state_buffers.append(self.history)

    def _tick(self):
        super()._tick()
        row = (self.tick - 1).clamp(0, self.history.shape[0] - 1).reshape(1)
        self.history.index_copy_(0, row, self.biomass.sum(-1).to(self.history.dtype)[None])


def run_set(directory, conditions, days, ticks, warm, swaps=(), batch=8, device="auto",
            grid=(60, 60), fishing=0.0, verbose=True):
    """Roll every condition x day; returns a dict of arrays (C = conditions,
    W = days, D / G = decision makers / groups in engine order)."""
    with tempfile.TemporaryDirectory() as folder:
        slot, policies, mean, var = load_set(folder, directory, swaps, grid)
        envs = [build_env(folder, d, SEED0 + DAYS.index(d), slot, grid, fishing) for d in days]
    m = TensorEcosystem(envs[0], device)
    shapes = {_architecture(policies[f]) for f in m.dm_ids}
    assert len(shapes) == 1, shapes
    hidden_dim, layers, activation = shapes.pop()
    bank = PolicyBank(m, hidden_dim=hidden_dim, hidden_layers=layers, activation=activation)
    bank.install([torch.cat([p.detach().reshape(-1) for p in policies[f].parameters()]).to(m.device)
                  for f in m.dm_ids])
    order = [list(envs[0].dm_ids).index(f) for f in m.dm_ids]
    mean, var = (m.tensor(np.asarray(a, dtype=np.float32)[order]) for a in (mean, var))

    names = list(conditions)
    worlds = [(c, w) for c in names for w in range(len(days))]
    batch = min(int(batch), len(worlds))
    runner = ScoredRunner(m, bank, batch, max(int(ticks), int(warm), 1), obs_normalize=True,
                          execution=default_execution(m.device), diagnostics=True,
                          frame_average=policy_frames(policies, m.dm_ids))
    n_years = max(1, int(np.ceil(ticks / YEAR)))
    out = {k: [] for k in ("reward", "e0", "energy", "start", "totals", "end", "daily",
                           "loss", "intake", "actions")}
    temperature = torch.tensor(float(getattr(envs[0], "softmax_temperature", 1.0) or 1.0),
                               device=m.device)
    t0 = time.time()
    with torch.no_grad():
        for lo in range(0, len(worlds), batch):
            part = worlds[lo:lo + batch]
            rows = part + [part[-1]] * (batch - len(part))      # fixed batch shape
            es = [envs[w] for _, w in rows]
            b, r, h = m.import_state(es)
            light = m.light_starts(es)
            j = m.import_juvenile(es) if m.stages_on else torch.zeros_like(b)
            shift = torch.tensor([conditions[c][0] for c, _ in rows], dtype=torch.float32,
                                 device=m.device)
            scale = torch.ones((batch, m.G), device=m.device)
            for e, (c, _) in enumerate(rows):
                for group, k in conditions[c][1].items():
                    scale[e, m.ids.index(group)] = k
            # The trainer's rule (403): the adults start x k, the juveniles
            # stay; each cell keeps its fill (reserves are drawn per tonne there).
            f = scale[:, :, None]
            b2 = torch.where(f != 1.0, j + f * (b - j), b)
            r = torch.where(f != 1.0, r * b2 / b.clamp_min(1e-30), r)
            b = b2
            keys = torch.tensor([int(e.current_world_seed) for e in es], dtype=torch.int64,
                                device=m.device)
            extra = impact_state(m, es)
            climate = (shift, scale)
            hidden, jj = h, (j if m.stages_on else None)
            if warm:
                runner.reset(b, r, keys, warm, mean, var, temperature, light_start=light,
                             hidden=h, juvenile=jj, climate=climate, **extra)
                runner.run(warm)
                wb, wr, wj = reanchor_worlds(
                    b.to(m.wide).sum(-1), runner.biomass, runner.reserve,
                    runner.juvenile if m.stages_on else None, (b, r, jj),
                    m.reanchor_mask, m.reanchor_tissue)
                b, r, hidden = wb.clone(), wr.clone(), runner.hidden.clone()
                jj = wj.clone() if m.stages_on else None
                light = torch.remainder(light + warm, m.light_period)
            runner.reset(b, r, keys, ticks, mean, var, temperature, light_start=light,
                         hidden=hidden, juvenile=jj, climate=climate, **extra)
            runner.run(ticks)
            reward, actions = runner.results(ticks)
            n = len(part)
            hist = runner.history[:ticks, :n].cpu().numpy()     # [T, E, G]
            assert np.isfinite(hist).all() and bool(torch.isfinite(reward[:n]).all())
            energy = (runner.biomass_sum[:, m.dm_index] * m.energy_content[:, m.dm_index].to(m.wide)
                      + runner.reserve_sum[:, m.dm_index]) / ticks
            for key, value in (
                    ("reward", reward), ("e0", runner.e0), ("energy", energy),
                    ("start", b.to(m.wide).sum(-1)), ("loss", runner.loss_book),
                    ("intake", runner.diet_book), ("actions", actions)):
                out[key].append(value[:n].cpu().numpy().astype(np.float64))
            out["totals"].append(np.stack([hist[y * YEAR:(y + 1) * YEAR].mean(0)
                                           for y in range(n_years)], 1))
            out["end"].append(hist[-1])
            out["daily"].append(hist[3::4].transpose(1, 0, 2).astype(np.float32))
            if verbose:
                print(f"  {min(lo + batch, len(worlds))}/{len(worlds)} worlds, "
                      f"{time.time() - t0:.0f} s", flush=True)
    runner.close()
    res = {k: np.concatenate(v).reshape(len(names), len(days), *v[0].shape[1:])
           for k, v in out.items()}
    res.update(conditions=np.array(names), days=np.array(days), dm_ids=np.array(m.dm_ids),
               ids=np.array(m.ids), loss_order=np.array(runner.LOSS_ORDER), ticks=ticks,
               warm=warm, slot=slot, directory=os.path.relpath(os.path.abspath(directory), REPO),
               fishing=fishing, grid=np.array(grid),
               swaps=np.array([f"{g}={os.path.relpath(os.path.abspath(d), REPO)}" for g, d in swaps]))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("policies")
    p.add_argument("out")
    p.add_argument("--years", type=int, default=1)
    p.add_argument("--days", type=int, nargs="+", default=list(DAYS), choices=DAYS)
    p.add_argument("--swap", action="append", default=[], metavar="GROUP=POLICY_DIR")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ticks", type=int, default=None, help="shorter run, for a check")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    swaps = [tuple(s.split("=", 1)) for s in a.swap]
    res = run_set(a.policies, {c: CONDITIONS[c] for c in a.conditions}, a.days, a.ticks or a.years * YEAR,
                  240 if a.ticks is None else min(240, a.ticks), swaps, a.batch, a.device)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}_{a.years}y.npz")
    np.savez_compressed(path, **res)
    print(path)
    if torch.cuda.is_available() and torch.cuda.max_memory_reserved():
        print(f"GPU memory, peak: {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
