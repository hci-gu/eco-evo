"""GPU ecosystem training with an optional live viewer. See GPU_TRAINING.md."""

import argparse
import itertools
import json
import math
import signal
import time
from pathlib import Path

import torch

from lib.gpu.cli import (add_common_arguments, builder_from_args, positive_int,
                         targets_from_args, trainer_options)
from lib.config.config_loader import load_config
from lib.gpu.config import ProjectSpec
from lib.world.window import reference_box
from lib.gpu.device import default_execution, resolve_device
from lib.runners.stop_request import StopRequested, set_stop_check
from lib.gpu.trainer import TensorARSTrainer
from lib.training_profiles import add_profile_argument, parse_training_args
from lib.runners.rnd_baseline import add_rnd_baseline_argument
from lib.viz import add_heatmap_norm_argument
from lib.runners.training_progress import add_progress_arguments, validate_progress_arguments


def world_schedule(value):
    if not value:
        return []
    schedule = []
    for part in value.split(","):
        count, generation = map(int, part.split("@"))
        if count < 1 or generation < 0:
            raise ValueError("World schedule must use positive counts and nonnegative generations")
        schedule.append((generation, count))
    if len({g for g, _ in schedule}) != len(schedule):
        raise ValueError("World schedule contains duplicate generations")
    return sorted(schedule)


def finite_record(record, names=()):
    """A JSON-safe copy of a log record: every non-finite float becomes
    null. Returns (copy, labels of the replaced values). ``names`` maps a
    top-level list's first index to a group id (decision makers or all
    groups, whichever matches its length)."""
    bad = []

    def clean(value, label):
        if isinstance(value, float) and not math.isfinite(value):
            bad.append(label)
            return None
        if isinstance(value, dict):
            return {k: clean(v, f"{label}.{k}" if label else str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            ids = next((n for n in names if len(n) == len(value)), None) if "." not in label and "[" not in label else None
            return [clean(v, f"{label}[{ids[i] if ids else i}]") for i, v in enumerate(value)]
        return value

    return clean(record, ""), bad


def save_checkpoint(trainer, directory, generation, iteration_in_generation, options):
    payload = dict(trainer=trainer.state_dict(), generation=generation,
                   iteration_in_generation=iteration_in_generation, options=options)
    temporary = directory / "trainer.pth.tmp"
    torch.save(payload, temporary)
    temporary.replace(directory / "trainer.pth")
    trainer.export_policies(directory)
    regenerate_plots(trainer, directory, options)


def regenerate_plots(trainer, directory, options):
    """Rewrite <run>/plots.html from the --visual probe log, as train.py does."""
    if not (Path(directory) / "biomass.jsonl").is_file():
        return
    # train.py sets a module-level no-grad default on import; keep it local.
    with torch.no_grad():
        from train import _regenerate_biomass_html
    m = trainer.model
    meta = dict(options, dm_ids=list(m.dm_ids), ndm_ids=[f for f in m.ids if f not in m.dm_ids])
    _regenerate_biomass_html(str(directory), fallback_meta=meta)


def resolve_init_from(path):
    """``--init-from`` directory: a bare run name (one relative path part)
    is looked up as ``results/<name>`` first, then as given; any other path
    is used as given. Raises if the directory does not exist."""
    path = Path(path)
    candidates = [path]
    if not path.is_absolute() and len(path.parts) == 1:
        candidates.insert(0, Path("results") / path)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise ValueError("--init-from: no directory " + " or ".join(str(c) for c in candidates))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--device", default="auto",
                        help="auto (cuda, else mps, else cpu), cuda, cuda:1, mps, or cpu for validation")
    parser.add_argument("--generations", default="inf", help="Additional generations to run, or inf")
    parser.add_argument("--iter-per-gen", "--iter_per_gen", dest="iter_per_gen", type=positive_int, default=20)
    parser.add_argument("--run-name", "--run_name", dest="run_name", default="gpu")
    parser.add_argument("--output", type=Path, help="Override results/<run-name>")
    parser.add_argument("--resume", action="store_true", help="Resume the complete GPU trainer checkpoint")
    parser.add_argument("--init-from", type=Path,
                        help="Warm-start from existing policy_<species>.pth files: a directory, "
                             "or a run name looked up as results/<name> first")
    parser.add_argument("--log-every", type=positive_int, default=1)
    parser.add_argument("--checkpoint-every", type=positive_int, default=1, help="Save every N generations")
    parser.add_argument("--snapshot-every", type=int, default=0, help="Save one ecosystem snapshot every N generations; 0 disables")
    parser.add_argument("--worlds-refresh", "--worlds_refresh", dest="worlds_refresh", choices=("iteration", "generation"), default="iteration")
    parser.add_argument("--worlds-schedule", "--rollouts_per_delta_schedule", dest="worlds_schedule")
    parser.add_argument("--temp-start", "--temp_start", dest="temp_start", type=float, default=1.0)
    parser.add_argument("--temp-end", "--temp_end", dest="temp_end", type=float, default=1.0)
    parser.add_argument("--temp-anneal-gens", "--temp_anneal_gens", dest="temp_anneal_gens", type=positive_int, default=10)
    parser.add_argument("--visual", action="store_true",
                        help="Open the live pygame viewer with CPU inference probes between GPU updates")
    add_heatmap_norm_argument(parser)
    add_rnd_baseline_argument(
        parser, extra_help=" Runs inside the CPU probe of --visual (which it "
                           "requires) and never touches the GPU update.")
    add_profile_argument(parser)
    add_progress_arguments(parser)
    return parser


def main(argv=None, *, on_step=None):
    parser = build_parser()
    args = parse_training_args(parser, argv, destinations={
        "n_eval_ticks": "ticks", "rollouts_per_delta": "worlds",
    })
    validate_progress_arguments(parser, args)
    try:
        generations = None if args.generations.lower() == "inf" else positive_int(args.generations)
        schedule = world_schedule(args.worlds_schedule)
        options = trainer_options(args)
        if args.resume and args.init_from:
            raise ValueError("Use either --resume or --init-from")
        if args.snapshot_every < 0:
            raise ValueError("--snapshot-every cannot be negative")
        device = resolve_device(args.device)
        if args.execution is None:
            args.execution = default_execution(device)
        if device.type != "cuda" and "graph" in args.execution:
            raise ValueError(f"Use --execution eager or compile with --device {device.type}")
        args.device = str(device)
        if args.rnd_baseline != "none" and not args.visual:
            raise ValueError("--rnd_baseline only affects the --visual probe; add --visual")
        torch.set_num_threads(1)
        # Full FP32 policy math is the reproducibility baseline. Allow later
        # precision experiments only after reference comparisons on the target.
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        builder = builder_from_args(args)
        if args.crop is not None:
            # Section 354: blocks of the box at 1 km; the box is the project's
            # reference grid, and --grid (the probes' grid) must be it.
            if not args.project:
                raise ValueError("--crop needs --project")
            box = reference_box(load_config(args.project))
            if tuple(args.grid) != box:
                raise ValueError(f"--crop cuts the project's reference grid {box[0]}x{box[1]}; "
                                 f"set --grid {box[0]}x{box[1]}")
            if args.crop[0] > box[0] or args.crop[1] > box[1]:
                raise ValueError("--crop is larger than the box")
        spec = ProjectSpec(builder, seed=args.seed)
        targets = targets_from_args(args, spec.env.dm_ids)
        trainer = TensorARSTrainer(spec, device=args.device, **options)
        trainer.set_temperature(args.temp_start)
        if args.temp_end <= 0 or not math.isfinite(args.temp_end):
            raise ValueError("--temp-end must be positive")
        directory = args.output or Path("results") / args.run_name
        if (directory / "trainer.pth").exists() and not args.resume:
            raise ValueError("A trainer checkpoint already exists here; use --resume or a different output directory")
        if not args.resume and any(directory.glob("policy_*.pth")):
            raise ValueError("Policy files already exist here; use a new output directory and --init-from")
        generation, within = 0, 0
        if args.resume:
            payload = torch.load(directory / "trainer.pth", map_location="cpu", weights_only=False)
            trainer.load_state_dict(payload["trainer"])
            generation, within = int(payload["generation"]), int(payload["iteration_in_generation"])
            if within >= args.iter_per_gen:
                generation, within = generation + 1, 0
        elif args.init_from:
            source = resolve_init_from(args.init_from)
            print("Loaded policies from", str(source) + ":",
                  ", ".join(trainer.import_policies(source)), flush=True)
        directory.mkdir(parents=True, exist_ok=True)
    except (ValueError, RuntimeError, OSError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # The library actually read: a manifest's library key replaces the default.
    metadata["library"] = builder.library_path
    # Section 308.9: the share and set in force (the flag or the project's).
    metadata.update(spawn_mix_share=trainer.spawn_mix,
                    spawn_mix_random_groups=list(trainer.spawn_random_groups))
    metadata.update(groups=trainer.model.ids, decision_makers=trainer.model.dm_ids,
                    torch_version=torch.__version__, cuda_version=torch.version.cuda)
    (directory / "gpu_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Device: {trainer.model.device}; {args.n_deltas} delta pairs, {args.worlds} worlds, "
          f"{args.ticks} ticks; execution={args.execution}", flush=True)
    if trainer.warmup_ticks:
        print(f"World warm-up: {args.warmup_days:g} days = {trainer.warmup_ticks} ticks with the "
              "unperturbed policies before each scored rollout (section 200)", flush=True)
    if trainer.edge_starts > 0.0:
        groups = ", ".join(trainer.model.ids[g] for g in trainer.edge_rows) or "none"
        print(f"Edge starts: {trainer.edge_starts:g} of the worlds; closed-edge groups: {groups} "
              f"(sections 308.6, 308.8); dense with probability {trainer.edge_dense:g} (308.17)", flush=True)
    if trainer.frame_average > 1:
        print(f"Frame average: {trainer.frame_average} frames - each decision is the mean of the "
              f"policy's rotated{' and mirrored' if trainer.frame_average == 8 else ''} copies, "
              f"so no compass preference can exist (section 312)", flush=True)
    if trainer.depleted_beds > 0.0:
        print(f"Depleted beds: {trainer.depleted_beds:g} of the worlds start with the benthic prey "
              "at 0.4-0.8 over the whole box (section 308.11)", flush=True)
    if trainer.climate_share > 0.0:
        lo, hi = trainer.climate_range
        print(f"Climate: {trainer.climate_share:g} of the worlds at a water-temperature shift "
              f"uniform in [{lo:g}, {hi:g}] C (section 403)", flush=True)
    if trainer.outside_share > 0.0:
        lo, hi = trainer.outside_range
        print(f"Outside densities: {trainer.outside_share:g} of the worlds, each of "
              f"{', '.join(trainer.outside_ids)} at a scale log-uniform in [{lo:g}, {hi:g}] "
              "(section 403)", flush=True)
    if trainer.spawn_mix > 0.0:
        groups = ", ".join(trainer.spawn_random_groups) or "none"
        names = ", ".join(n for n, _c in trainer.spawn_menu) or "none"
        print(f"Spawn mix: {trainer.spawn_mix:g} of the worlds; random groups: {groups}; "
              f"templates: {names} (section 308.9)", flush=True)
    print(f"Output: {directory}. First iteration includes warmup/compilation/capture.", flush=True)
    if args.currents == "on":
        print(f"Currents: on; max drift={args.current_strength:g}/tick, "
              f"scroll={1 / args.current_period:g} cells/tick per axis, "
              f"scale={args.current_scale:g} cells, seed={args.current_seed}", flush=True)
    if args.mortality_multiplier != 1.0:
        print(f"Mortality multiplier: every natural_mortality scaled by "
              f"{args.mortality_multiplier:g} (mortality={args.mortality}).",
              flush=True)
    if args.population_stability:
        print(f"Population stability: biomass bounds [{args.population_min:g}, {args.population_max:g}) "
              "× start; warnings, capped energy reward, failure tail −5/tick.", flush=True)
    if args.local_reward:
        expression = "log(B/A)" if args.local_reward_metric == "log" else "B/A"
        print(f"Local reward: per-cell {expression} with B(c,t+1) source-tracked "
              f"through {{c,N,E,S,W}}; {args.local_reward_norm} over cells, "
              f"theta={args.local_reward_theta:g}, "
              f"clip=[{args.local_reward_clip[0]:g}, {args.local_reward_clip[1]:g}], "
              f"min energy factor={args.local_reward_min_energy_factor:g}.", flush=True)
    stop = None if generations is None else generation + generations
    next_generation, next_within = generation, within
    started = time.perf_counter()
    last_log_time, last_log_update = started, trainer.iterations_completed
    stop_requested = False
    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    # Section 307: the rollouts (training, warm-up, the viewer's GPU probe)
    # read the flag between tick blocks and raise StopRequested, so a stop
    # discards the running update instead of waiting for it. Nothing
    # persistent changes before train_step's last lines, so the save below
    # still holds exactly the last completed update.
    # The checkpoint counts whole iterations, and without co-evolution one
    # iteration trains the groups one batch at a time: a stop may cut the
    # first batch's update or anything after the last one (the viewer
    # probe), never a batch in between.
    stoppable = True
    set_stop_check(lambda: stop_requested and stoppable)
    save_final = finished = False
    visual = None
    try:
        if args.visual:
            from lib.gpu.visual import GPUTrainingVisualizer
            visual = GPUTrainingVisualizer(trainer, args, directory)
            visual.update_progress(trainer, args)
        if on_step is not None:
            on_step(trainer, trainer.iterations_completed, directory, args)
        with (directory / "training.jsonl").open("a") as log:
            for gen in itertools.count(generation):
                if stop is not None and gen >= stop:
                    break
                count = args.worlds
                for boundary, value in schedule:
                    if gen >= boundary:
                        count = value
                trainer.set_world_count(count)
                fraction = min(1.0, gen / max(1, args.temp_anneal_gens - 1))
                trainer.set_temperature(args.temp_start + fraction * (args.temp_end - args.temp_start))
                for iteration in range(within if gen == generation else 0, args.iter_per_gen):
                    epoch = gen if args.worlds_refresh == "generation" else None
                    ticks = args.ticks if visual is None else visual.training_ticks(args.ticks)
                    # The viewer's spawn dropdowns reach the training worlds.
                    spawn = {} if visual is None else visual.training_spawn(trainer)
                    batches = [targets] if args.coevolution else [[species] for species in targets]
                    for index, batch in enumerate(batches):
                        stoppable = index == 0
                        if visual is None:
                            trainer.train_step(batch, ticks, epoch)
                        else:
                            visual.train_step(trainer, batch, ticks, epoch)
                        if index == len(batches) - 1:
                            # The iteration is complete; a stop now keeps it,
                            # so its log line is written before the viewer
                            # probe, which a stop may cut (section 307.8).
                            next_generation, next_within = gen, iteration + 1
                            stoppable = True
                            if trainer.iterations_completed % args.log_every == 0:
                                metrics = trainer.metrics()  # intentional compact readback
                                now = time.perf_counter()
                                record = dict(generation=gen, iteration=iteration,
                                              updates=trainer.iterations_completed,
                                              elapsed_seconds=now - started,
                                              seconds_per_update=(now - last_log_time) / (trainer.iterations_completed - last_log_update),
                                              worlds=count, **metrics)
                                if trainer.crop is not None:
                                    record["window"] = trainer.window.as_dict()
                                if trainer.climate_varied:
                                    # Section 403: each world's shift (deg C) and
                                    # outside scale per group.
                                    shifts = record.pop("climate_shift", None)
                                    scales = record.pop("outside_scale", None)
                                    record["climate"] = dict(
                                        shift=shifts,
                                        outside=(None if scales is None else {
                                            f: [row[k] for row in scales]
                                            for k, f in enumerate(trainer.outside_ids)}))
                                if spawn:
                                    # Absent = the project's spawn.
                                    record["spawn_overrides"] = spawn
                                choice = trainer.spawn_choice_record()
                                if choice:
                                    # Section 308.9: per group, each world's drawn
                                    # template (None = its own spawn kept).
                                    record["spawn_choices"] = choice
                                last_log_time, last_log_update = now, trainer.iterations_completed
                                # A non-finite metric (one broken rollout) is logged
                                # as null with a warning instead of ending the run;
                                # ars_update leaves such delta pairs out.
                                record, bad = finite_record(record, (trainer.model.dm_ids, trainer.model.ids))
                                if bad:
                                    print(f"WARNING: update {record['updates']}: non-finite "
                                          f"{', '.join(bad)} logged as null", flush=True)
                                log.write(json.dumps(record, allow_nan=False) + "\n")
                                log.flush()
                                rewards = ", ".join(f"{f}={r:+.5f}" for f, r in zip(trainer.model.dm_ids, metrics["reward_mean"]))
                                print(f"gen={gen} iter={iteration + 1}/{args.iter_per_gen} "
                                      f"seconds/update={record['seconds_per_update']:.3f} {rewards}", flush=True)
                        else:
                            stoppable = False
                        if visual is not None:
                            visual.update(trainer, batch, gen, iteration, args.ticks)
                            visual.update_progress(trainer, args)
                        if on_step is not None:
                            on_step(trainer, trainer.iterations_completed, directory, args)
                    if stop_requested:
                        raise KeyboardInterrupt
                next_generation, next_within = gen + 1, 0
                if (gen + 1) % args.checkpoint_every == 0:
                    save_checkpoint(trainer, directory, next_generation, next_within, metadata)
                if args.snapshot_every and (gen + 1) % args.snapshot_every == 0:
                    import numpy as np
                    np.savez_compressed(directory / f"snapshot_{gen + 1:06d}.npz",
                                        group_ids=np.asarray(trainer.model.ids), **trainer.runner.snapshot())
            save_final = finished = True
    except (KeyboardInterrupt, StopRequested):
        print("Interrupted; the running update is discarded, saving the last completed one.", flush=True)
        save_final = True
    finally:
        set_stop_check(None)
        if visual is not None:
            # The last probe is recorded after a finished run; an
            # interrupt (now or while waiting for it) stops it instead.
            visual.close(cancel=lambda: stop_requested or not finished)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if save_final:
            save_checkpoint(trainer, directory, next_generation, next_within, metadata)
        trainer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
