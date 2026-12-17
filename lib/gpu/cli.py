"""Shared, validated options for headless training and comparative benchmarks."""

import argparse
import math
import re

from lib.gpu.config import DEFAULT_LIBRARY, EnvironmentBuilder
from lib.runners.population_stability import add_population_arguments, population_options
from lib.runners.warmup import add_warmup_argument, warmup_ticks
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
from lib.environments.ecosystem_env.population_change import (
    DEFAULT_MASS_BALANCE, add_mass_balance_argument,
    add_mortality_multiplier_argument)
from lib.environments.ecosystem_env.source_tracking import (add_local_reward_arguments,
                                                            local_reward_options)
from lib.training_profiles import parse_training_args as _parse_training_args
from lib.world.tick_time import add_tick_length_argument


def grid_size(value):
    match = re.fullmatch(r"\s*(\d+)\s*[*xX]\s*(\d+)\s*", value)
    if not match or min(map(int, match.groups())) < 3:
        raise argparse.ArgumentTypeError("Grid must be HxW with both dimensions at least 3")
    return tuple(map(int, match.groups()))


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Value must be positive")
    return value


def add_common_arguments(parser):
    add_current_arguments(parser)
    add_tick_length_argument(parser)
    add_population_arguments(parser)
    add_local_reward_arguments(parser)
    parser.add_argument("--project", default=None, help="Project YAML; omitted means all library groups")
    parser.add_argument("--library", default=DEFAULT_LIBRARY)
    parser.add_argument("--grid", type=grid_size, default=(60, 60))
    parser.add_argument(
        "--crop", type=grid_size, default=None, metavar="HxW",
        help=("Train on blocks of this size cut out of the box (--grid, which "
              "must be the project's reference grid) at an offset drawn per "
              "world epoch: same 1 km cells, every map normalised on the box, "
              "each group's start total the block's share; the block's edge is "
              "a closed wall. The long-run and viewer probes stay on --grid. "
              "Default: train on the whole grid. Section 354."))
    parser.add_argument("--n-deltas", "--n_deltas", dest="n_deltas", type=positive_int, default=10)
    parser.add_argument("--top-deltas", "--top_deltas", dest="top_deltas", type=positive_int)
    parser.add_argument("--worlds", "--rollouts_per_delta", dest="worlds", type=positive_int, default=1)
    parser.add_argument("--ticks", "--n_eval_ticks", dest="ticks", type=positive_int, default=15)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--species", nargs="+", default=["all"])
    parser.add_argument("--no-coevolution", "--no_coevolution", dest="coevolution", action="store_false", default=True)
    parser.add_argument("--coevolution", dest="coevolution", action="store_true")
    parser.add_argument("--policynetwork", nargs="+", default=["2", "24", "tanh"], metavar="ARCH")
    parser.add_argument("--uniform-bias-init", "--uniform_bias_init", dest="uniform_bias_init", action="store_true")
    parser.add_argument("--no-obs-normalize", "--no_obs_normalize", dest="obs_normalize", action="store_false", default=True)
    parser.add_argument("--no-integral-reward", "--no_integral_reward", dest="integral_reward", action="store_false", default=True)
    parser.add_argument("--legacy-reward", "--legacy_reward", "--legacyreward", dest="legacy_reward", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--cappa", type=float, default=1.0)
    parser.add_argument("--survival-threshold", "--survival_threshold", dest="survival_threshold", type=float, default=0.01)
    parser.add_argument("--entropy-coef", "--entropy_coef", dest="entropy_coef", type=float, default=0.0)
    parser.add_argument("--argmax-penalty", "--argmax_penalty", dest="argmax_penalty", type=float, default=0.0)
    parser.add_argument("--mortality", choices=("on", "off"), default="on")
    add_mortality_multiplier_argument(parser)
    add_mass_balance_argument(parser)
    parser.add_argument("--migration", choices=("on", "off"), default="on")
    parser.add_argument("--execution", choices=("eager", "compile", "cuda-graph", "compile-graph"), default=None,
                        help="Default: cuda-graph on CUDA, eager on MPS and CPU")
    parser.add_argument("--graph-ticks", type=positive_int, default=32)
    parser.add_argument("--pairs-per-batch", type=positive_int, help="Limit simultaneous perturbation pairs to fit VRAM")
    add_warmup_argument(parser)
    parser.add_argument(
        "--depleted-patches", "--depleted_patches", dest="depleted_patches",
        type=float, default=0.5,
        help=("Share of the training worlds that start with depleted benthic "
              "patches (infauna and epifauna emptied to 1-32 %% over 5-30 %% of "
              "the cells), so the fish meet emptied beds and can learn to "
              "leave them (default 0.5; 0 = off). Section 223.12."))
    parser.add_argument(
        "--depleted-beds", "--depleted_beds", dest="depleted_beds",
        type=float, default=0.0,
        help=("Share of the training worlds whose benthic prey (infauna, "
              "epifauna, Nephrops) start drawn down over the whole box, one "
              "level per world log-uniform 0.4-0.8 of the drawn start, so the "
              "benthivores meet a dense group on eaten beds - the state in which "
              "they drift to the grid wall - and can learn what it costs "
              "(default 0 = off; 0.25 suggested). Section 308.11."))
    parser.add_argument(
        "--edge-starts", "--edge_starts", dest="edge_starts",
        type=float, default=0.0,
        help=("Share of the training worlds in which each decision maker with "
              "closed grid edges (the fish groups) starts, with probability 0.5, "
              "in a patch at a point on the grid edge (a corner or a drawn point "
              "along a side; decay length log-uniform 0.7-2 cells, share moved 0.75-1), half of those "
              "worlds with the benthic prey drawn down under the patch, so the "
              "policies meet the wall and can learn to leave it (default 0 = off; "
              "0.25 suggested). Sections 308.6, 308.8."))
    parser.add_argument(
        "--edge-dense", "--edge_dense", dest="edge_dense",
        type=float, default=0.5,
        help=("Probability that a group moved by --edge-starts also starts "
              "dense: its total raised to at least a log-uniform draw in the "
              "upper half of its start range (1-2x the centre), the state in "
              "which fix110's benthivores drift to the wall (default 0.5; "
              "0 = the drawn total kept). Section 308.17."))
    parser.add_argument(
        "--climate-share", "--climate_share", dest="climate_share",
        type=float, default=0.0,
        help=("Share of the training worlds run at a drawn water-temperature "
              "shift, uniform over --climate-range, the same for every layer "
              "(the Q10 rates; anchored normalisers as --temperature-shift); "
              "the rest at today's temperatures. A pure function of the world's "
              "key, shared by every candidate on it. Training-world design (a "
              "scenario envelope), checkpoints stay valid (default 0 = off; 0.5 "
              "suggested). Section 403."))
    parser.add_argument(
        "--climate-range", "--climate_range", dest="climate_range",
        type=float, nargs=2, default=(-5.0, 5.0), metavar=("LO", "HI"),
        help="The drawn shift's range in deg C, within +-5 (default -5 5). Section 403.")
    parser.add_argument(
        "--outside-share", "--outside_share", dest="outside_share",
        type=float, default=0.0,
        help=("Share of the training worlds in which every group with an "
              "outside density (planktivore adults, water column, mackerel, "
              "porpoises, krill) draws its own scale of it, log-uniform over "
              "--outside-range and independent of the others (season, arrival "
              "fill and exchange rate unchanged; start biomass x the scale, a "
              "staged group's adults only); the rest at today's densities "
              "(default 0 = off; 0.5 suggested). Section 403."))
    parser.add_argument(
        "--outside-range", "--outside_range", dest="outside_range",
        type=float, nargs=2, default=(0.25, 4.0), metavar=("LO", "HI"),
        help="The drawn outside scale's range (default 0.25 4). Section 403.")
    parser.add_argument(
        "--frame-average", dest="frame_average",
        choices=("none", "8", "4"), default="none",
        help=("Each tick a decision maker's action distribution is the mean of "
              "its policy's masked softmax with its neighbour inputs and moves "
              "rotated and mirrored over the square's eight symmetries (8) or "
              "its four rotations (4): exactly equivariant, so no fixed compass "
              "preference can exist, while a response to what the policy "
              "observes keeps its direction. Part of the policy: it is stored in "
              "the checkpoints and every engine, probe and inference runs the "
              "policy averaged. Needs symmetric observation statistics (pooled "
              "automatically). ~2x the tick cost at 8. Default none. Section 312."))
    parser.add_argument(
        "--spawn-mix", "--spawn_mix", dest="spawn_mix",
        type=float, default=None,
        help=("Share of the training worlds in which each group of the random "
              "set draws its start pattern uniformly from its own spawn and the "
              "project's spawn_templates (uniform, perlin and colony modes), so "
              "the policies meet even, patchy and clumped starts (0 = off). "
              "Given, it overrides the project's simulation_settings.spawn_mix "
              "share (FG editor, Project Info); absent, the project's share "
              "holds. The set is the project's 'Random choice' groups, "
              "--spawn-mix-groups, or the viewer's boxes. Section 308.9."))
    parser.add_argument(
        "--spawn-mix-groups", "--spawn_mix_groups", dest="spawn_mix_groups",
        nargs="*", default=None,
        help=("Groups (ids) of --spawn-mix's random set (default: the project's "
              "simulation_settings.spawn_mix groups, the FG editor's 'Random "
              "choice' boxes)."))


def parse_training_args(parser, argv=None):
    """Parse GPU training options using the shared CPU/GPU profile handler."""
    return _parse_training_args(parser, argv, destinations={
        "n_eval_ticks": "ticks", "rollouts_per_delta": "worlds",
    })


def builder_from_args(args):
    return EnvironmentBuilder(args.project, args.library, args.grid,
                              args.migration == "on", args.mortality == "on",
                              currents=current_options(args),
                              mortality_multiplier=float(
                                  getattr(args, "mortality_multiplier", 1.0)),
                              mass_balance=bool(
                                  getattr(args, "mass_balance",
                                          DEFAULT_MASS_BALANCE)),
                              tick_hours=int(getattr(args, "tick_length", 6)),
                              crop=getattr(args, "crop", None))


def trainer_options(args):
    if len(args.policynetwork) not in (2, 3):
        raise ValueError("--policynetwork expects LAYERS NODES [sig|relu|tanh]")
    hidden_layers, hidden_dim = map(int, args.policynetwork[:2])
    activation = args.policynetwork[2] if len(args.policynetwork) == 3 else "tanh"
    if min(hidden_layers, hidden_dim) < 1 or activation not in ("sig", "sigmoid", "relu", "tanh"):
        raise ValueError("Policy dimensions must be positive and activation must be sig, relu, or tanh")
    if args.sigma <= 0 or args.lr < 0 or not math.isfinite(args.sigma) or not math.isfinite(args.lr):
        raise ValueError("sigma must be positive and lr nonnegative, both finite")
    if args.top_deltas is not None and args.top_deltas > args.n_deltas:
        raise ValueError("top_deltas cannot exceed n_deltas")
    return dict(n_deltas=args.n_deltas, worlds=args.worlds, top_deltas=args.top_deltas,
                sigma=args.sigma, lr=args.lr, seed=args.seed, hidden_dim=hidden_dim,
                hidden_layers=hidden_layers, activation=activation,
                uniform_bias_init=args.uniform_bias_init, obs_normalize=args.obs_normalize,
                integral_reward=args.integral_reward, legacy_reward=args.legacy_reward,
                alpha=args.alpha, beta=args.beta, survival_bonus=args.cappa,
                survival_threshold=args.survival_threshold,
                population_stability=population_options(args),
                local_reward=local_reward_options(args),
                entropy_coef=args.entropy_coef, argmax_penalty=args.argmax_penalty,
                execution=args.execution, graph_ticks=args.graph_ticks,
                pairs_per_batch=args.pairs_per_batch,
                warmup_ticks=warmup_ticks(getattr(args, "warmup_days", 0.0),
                                          int(getattr(args, "tick_length", 6))),
                depleted_patches=float(getattr(args, "depleted_patches", 0.0)),
                edge_starts=float(getattr(args, "edge_starts", 0.0)),
                depleted_beds=float(getattr(args, "depleted_beds", 0.0)),
                edge_dense=float(getattr(args, "edge_dense", 0.0)),
                frame_average=getattr(args, "frame_average", "none") or "none",
                climate_share=float(getattr(args, "climate_share", 0.0)),
                climate_range=tuple(getattr(args, "climate_range", (-5.0, 5.0))),
                outside_share=float(getattr(args, "outside_share", 0.0)),
                outside_range=tuple(getattr(args, "outside_range", (0.25, 4.0))),
                spawn_mix=(None if getattr(args, "spawn_mix", None) is None
                           else float(args.spawn_mix)),
                spawn_mix_groups=getattr(args, "spawn_mix_groups", None))


def targets_from_args(args, dm_ids):
    targets = tuple(dm_ids) if args.species == ["all"] else tuple(args.species)
    if not targets or len(set(targets)) != len(targets) or any(f not in dm_ids for f in targets):
        raise ValueError("--species must name active decision makers: " + ", ".join(dm_ids))
    return targets
