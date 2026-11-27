"""Orientation probe: does a frozen checkpoint behave the same in every D4 frame?

Section 311. Every decision maker's policy is put in one of the square's
eight symmetry frames (lib/gpu/orientation.py: its neighbour inputs and move
actions rotated or mirrored, carried in the weights by
``transform_policies``), which is the same as the original policies in a
rotated or mirrored world. A policy that follows its observations behaves
the same in every frame; one that has learned compass directions (section
310.9-310.10: fix110's west drift, deep placement and the seals' prey finding)
does not. Each frame runs the inference world (``inference.build_env``, the
run's warm-up in the frame, the tensor engine) for ``--years``, and the probe
reports per frame and group: the year-end totals against the start, the
demersal groups' bed-class shares (< 100 / 100-150 / 150-250 / >= 250 m),
Lloyd's crowding, the outer-ring share against its area, the bottom-trawl
effort under the group against the box mean, and the centre of mass's
travel; then the spread over the frames. A diagnostic of what training
learned. For a frame-averaged checkpoint (``train_gpu.py --frame-average``,
section 312) the policy is the same in every frame, so the spread measures
only the engine's own non-equivariant parts (an exactness check).

    python3 tools/probes/orientation_probe.py results/<run> [--years 3] [--frames id r90 ...]
        [--impact-scale bottom_trawling=0 --impact-scale pelagic_trawling=0] [--save out.npz]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.probes.wall_probe import parse_scales  # noqa: E402

GROUPS = ("benthivorous_fish", "whiting", "predatory_fish", "planktivorous_fish", "mackerel",
          "porpoises", "seals")
PLACED = ("benthivorous_fish", "whiting", "predatory_fish")
FIELD = {"benthivorous_fish": (0.31, 0.44, 0.19, 0.06), "whiting": (0.77, 0.20, 0.03, 0.00),
         "predatory_fish": (0.04, 0.13, 0.78, 0.05)}


def run_frame(env0, index, policies, mean, var, args, tick_hours, warm_days):
    import copy
    from lib.gpu.ecosystem import TensorEcosystem
    from lib.gpu.inference import build_runner
    from lib.gpu import orientation
    from lib.runners.warmup import settle, warmup_ticks
    env = copy.deepcopy(env0)
    probe = TensorEcosystem(env, args.device)
    pol, m, v = orientation.transform_policies(policies, mean, var, probe, index)
    del probe
    settle(env, warmup_ticks(warm_days, tick_hours), seed=args.seed, policies=pol,
           obs=(m, v), engine="gpu", device=args.device)
    per_day = int(round(24 / tick_hours))
    n_ticks = int(round(args.years * 365 * per_day))
    model, runner = build_runner(env, pol, m, v, n_ticks, device=args.device)
    shape = (runner.E, model.G, model.H, model.W)
    step = args.every_days * per_day
    frames = [runner.biomass.reshape(shape)[0].cpu().numpy().astype(np.float32)]
    done = 0
    try:
        while done < n_ticks:
            k = min(step, n_ticks - done)
            runner.run(k)
            done += k
            frames.append(runner.biomass.reshape(shape)[0].cpu().numpy().astype(np.float32))
    finally:
        runner.close()
    return list(model.ids), np.stack(frames)


def summarise(ids, maps, depth_class, trawl):
    out = {}
    H, W = maps.shape[2:]
    ring = np.zeros((H, W), dtype=bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    rr, cc = np.mgrid[0:H, 0:W]
    for g in GROUPS:
        if g not in ids:
            continue
        B = maps[:, ids.index(g)].astype(np.float64)
        tot = B.sum((1, 2))
        ok = tot > 0
        later = B[1:][ok[1:]]
        tl = tot[1:][ok[1:]]
        row = {"end": float(tot[-1] / tot[0]) if tot[0] > 0 else np.nan}
        if later.size:
            row["lloyd"] = float((later.size // len(tl)) * np.mean(np.square(later).sum((1, 2)) / tl ** 2))
            row["ring"] = float(np.mean(later[:, ring].sum(1) / tl / ring.mean()))
            row["classes"] = [float(np.mean(later[:, depth_class == k].sum(1) / tl)) for k in range(4)]
            if trawl is not None:
                row["trawl"] = float(np.mean((later * trawl).sum((1, 2)) / tl / trawl.mean()))
            com = lambda b: ((rr * b).sum() / b.sum(), (cc * b).sum() / b.sum())
            r0, c0 = com(B[0]) if tot[0] > 0 else (np.nan, np.nan)
            r1, c1 = com(B[-1]) if tot[-1] > 0 else (np.nan, np.nan)
            row["travel"] = (float(r1 - r0), float(c1 - c0))
        out[g] = row
    return out


def main(argv=None):
    from lib.gpu import orientation
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoints", help="results/<run> (policy_*.pth, gpu_run.json)")
    ap.add_argument("--project", default="mareld2.yaml")
    ap.add_argument("--grid", default="60*60")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--frames", nargs="*", default=list(orientation.NAMES), choices=orientation.NAMES)
    ap.add_argument("--every-days", type=int, default=5)
    ap.add_argument("--impact-scale", action="append", default=[],
                    help="ID=FACTOR on an inference impact map (e.g. bottom_trawling=0)")
    ap.add_argument("--warmup-days", type=float, default=None,
                    help="default: the run's (gpu_run.json)")
    ap.add_argument("--save", default=None, help="write every frame's maps to this .npz")
    ap.add_argument("--device", default="auto")
    from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
    add_current_arguments(ap)
    args = ap.parse_args(argv)

    import inference
    from lib.diagnostics.field_diet import bed_class
    from lib.world.habitat import load_depth_map
    from lib.world.tick_time import LIBRARY_TICK_HOURS
    from lib.config.config_loader import load_config

    H, W = (int(x) for x in args.grid.lower().replace("x", "*").split("*"))
    tick_hours = LIBRARY_TICK_HOURS
    env = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False,
                              apply_natural_mortality=True, migration=True,
                              mass_balance=True, tick_hours=tick_hours,
                              currents=current_options(args))
    policies, mean, var = inference.load_policies_and_stats(env, args.checkpoints, verbose=False)
    base_maps = {iid: np.array(env.grid.get_map(iid), copy=True)
                 for iid in inference._load_inference_map_paths(args.project)
                 if env.grid.get_map(iid) is not None}
    scales = parse_scales(args.impact_scale)
    unknown = sorted(set(scales) - set(base_maps))
    if unknown:
        raise SystemExit(f"--impact-scale: no inference map for {unknown}; maps: {sorted(base_maps)}")
    inference.apply_impact_scales(env, base_maps, scales)
    warm = (inference.run_warmup_days(args.checkpoints) if args.warmup_days is None
            else args.warmup_days)
    depth = load_depth_map(load_config(args.project), args.project, (H, W))
    classes = bed_class(depth) if depth is not None else None
    trawl = env.grid.get_map("bottom_trawling")
    trawl = None if trawl is None or float(np.asarray(trawl).mean()) <= 0 else np.asarray(trawl, float)

    print(f"orientation probe: {args.checkpoints}, {H}x{W}, seed {args.seed}, {args.years:g} years, "
          f"warm-up {warm:g} d, impact scales {scales or 'none'}")
    results, saved = {}, {}
    for name in args.frames:
        index = orientation.NAMES.index(name)
        ids, maps = run_frame(env, index, policies, mean, var, args, tick_hours, warm)
        results[name] = summarise(ids, maps, classes, trawl)
        if args.save:
            saved[name] = maps
            saved["ids"] = np.array(ids)
        print(f"  frame {name} done", flush=True)

    print("\nend / start of the total per frame")
    print(f"  {'frame':10s}" + "".join(f"{g[:12]:>13s}" for g in GROUPS))
    for name, res in results.items():
        print(f"  {name:10s}" + "".join(f"{res.get(g, {}).get('end', np.nan):13.2f}" for g in GROUPS))
    for g in PLACED:
        print(f"\n{g}: bed classes < 100 / 100-150 / 150-250 / >= 250 m, Lloyd, ring, trawl x mean, "
              f"centre-of-mass travel (rows S+, cols E+); field {FIELD[g]}")
        for name, res in results.items():
            r = res.get(g)
            if not r or "classes" not in r:
                continue
            tr = r.get("trawl", np.nan)
            print(f"  {name:10s} " + " ".join(f"{v:.2f}" for v in r["classes"]) +
                  f" | {r['lloyd']:6.1f} | {r['ring']:5.2f} | {tr:5.2f} | "
                  f"{r['travel'][0]:+6.1f} {r['travel'][1]:+6.1f}")
    print("\nspread over the frames (max - min)")
    for g in GROUPS:
        ends = [res[g]["end"] for res in results.values() if g in res]
        line = f"  {g[:20]:20s} total {np.nanmax(ends) - np.nanmin(ends):5.2f}"
        cls = [res[g]["classes"] for res in results.values() if g in res and "classes" in res[g]]
        if cls and g in PLACED:
            c = np.array(cls)
            line += "  classes " + " ".join(f"{v:.2f}" for v in c.max(0) - c.min(0))
        print(line)
    if args.save:
        np.savez_compressed(args.save, depth=depth, **saved)
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
