"""Pad a run's policies with the bed-depth inputs (section 311).

``simulation_settings.depth_observation`` adds five inputs at the end of
each observing decision maker's layout (own cell, N, E, S, W). Checkpoints
trained without them are refused. This tool writes a copy of a run's
``policy_<fg>.pth`` files with five ZERO first-layer columns appended, so the
padded policies act exactly as before until training gives the depth a
weight. The new features' observation statistics are the depth field's own
(mean and variance over the training grid, the neighbour slots with their
zeros off the grid). Start a run from them with
``train_gpu.py --init-from <DST>``; this is a choice of starting point, not of
model.

    python3 tools/pad_depth_inputs.py results/<run> results/<run>_depth \\
        [--project mareld2.yaml] [--grid 30*30]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def depth_feature_stats(project_path, grid):
    """(mean [5], var [5]) of the depth inputs on ``grid``: own, N, E, S, W."""
    from lib.config.config_loader import load_config
    from lib.environments.ecosystem_env.constants import DIRECTIONS
    from lib.environments.ecosystem_env.observations import shift_field
    from lib.world import depth_observation
    from lib.world.habitat import load_depth_map
    depth = load_depth_map(load_config(project_path), project_path, grid)
    if depth is None:
        raise SystemExit("the project has no simulation_settings.depth_map")
    field = depth_observation.observation_field(depth)
    layers = [field] + [shift_field(field, d) for d in DIRECTIONS]
    mean = np.array([float(x.mean()) for x in layers])
    var = np.array([float(x.var()) for x in layers])
    return mean, np.maximum(var, 1e-6)


def observers(project_path, ids):
    from lib.config.config_loader import load_config
    from lib.world import depth_observation
    settings = depth_observation.parse_settings(load_config(project_path))
    if settings is None:
        return list(ids)
    return [f for f in ids if depth_observation.observes(settings, f)]


def pad_payload(payload, mean5, var5, width=None):
    import torch
    state = dict(payload.get("state_dict", payload))
    keys = [k for k in state if k.endswith(".weight")]
    first = keys[0]
    w = state[first]
    state[first] = torch.cat((w, torch.zeros((w.shape[0], 5), dtype=w.dtype)), dim=1)
    n = int(w.shape[1])
    out = dict(payload) if "state_dict" in payload else {}
    out["state_dict"] = state
    stats = payload.get("obs_stats") if isinstance(payload, dict) else None
    if stats is not None:
        mean = np.asarray(stats["mean"], dtype=np.float64).reshape(-1)[:n]
        var = np.asarray(stats["var"], dtype=np.float64).reshape(-1)[:n]
        mean, var = np.concatenate((mean, mean5)), np.concatenate((var, var5))
        if width is not None and width > mean.size:
            # The loaders store the statistics at the widest layout (F):
            # the slots past this DM's own inputs read mean 0, var 1.
            mean = np.concatenate((mean, np.zeros(width - mean.size)))
            var = np.concatenate((var, np.ones(width - var.size)))
        out["obs_stats"] = dict(stats, mean=mean.astype(np.float32), var=var.astype(np.float32))
    return out, n


def pad_width(payload, width):
    """A copied (unpadded) payload's statistics at the new layout width."""
    stats = payload.get("obs_stats") if isinstance(payload, dict) else None
    if stats is None:
        return payload
    state = payload.get("state_dict", payload)
    n = int(state[[k for k in state if k.endswith(".weight")][0]].shape[1])
    mean = np.asarray(stats["mean"], dtype=np.float64).reshape(-1)[:n]
    var = np.asarray(stats["var"], dtype=np.float64).reshape(-1)[:n]
    mean = np.concatenate((mean, np.zeros(max(0, width - n))))
    var = np.concatenate((var, np.ones(max(0, width - n))))
    return dict(payload, obs_stats=dict(stats, mean=mean.astype(np.float32), var=var.astype(np.float32)))


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--project", default="mareld2.yaml")
    ap.add_argument("--grid", default="30*30", help="grid of the depth statistics (training grid)")
    args = ap.parse_args(argv)
    H, W = (int(x) for x in args.grid.lower().replace("x", "*").split("*"))
    files = sorted(args.source.glob("policy_*.pth"))
    if not files:
        raise SystemExit(f"no policy_*.pth in {args.source}")
    if args.destination.exists() and any(args.destination.glob("policy_*.pth")):
        raise SystemExit(f"{args.destination} already holds policies")
    args.destination.mkdir(parents=True, exist_ok=True)
    ids = [f.stem[len("policy_"):] for f in files]
    padded = set(observers(args.project, ids))
    mean5, var5 = depth_feature_stats(args.project, (H, W))
    payloads = {fid: torch.load(path, map_location="cpu", weights_only=False)
                for path, fid in zip(files, ids)}

    def inputs(payload):
        state = payload.get("state_dict", payload)
        return int(state[[k for k in state if k.endswith(".weight")][0]].shape[1])

    width = max(inputs(p) + (5 if fid in padded else 0) for fid, p in payloads.items())
    for path, fid in zip(files, ids):
        target = args.destination / path.name
        payload = payloads[fid]
        if fid not in padded:
            torch.save(pad_width(payload, width), target)
            print(f"  {fid}: inputs kept (not a depth observer)")
            continue
        out, n = pad_payload(payload, mean5, var5, width)
        torch.save(out, target)
        print(f"  {fid}: {n} -> {n + 5} inputs (five zero columns)")
    print(f"depth input statistics (own, N, E, S, W): mean {np.round(mean5, 3).tolist()}, "
          f"var {np.round(var5, 3).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
