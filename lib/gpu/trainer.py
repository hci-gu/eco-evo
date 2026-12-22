"""ARS co-evolution with GPU world generation, rollouts, and weight updates."""

import math
import zlib
from pathlib import Path

import torch

from lib.gpu.device import default_execution, resolve_device, wide_dtype
from lib.gpu.ecosystem import TensorEcosystem
from lib.gpu import orientation as orientation_module
from lib.gpu.policy import PolicyBank
from lib.gpu.random import fold_in, normal, uniform
from lib.gpu.rollout import RolloutRunner
from lib.config.config_loader import load_config, spawn_mix_settings
from lib.gpu.spawn import (WorldSpawner, closed_edge_rows, load_spawn_templates,
                            random_spawn_menu)
from lib.world.impact_maps import sample_impact_maps
from lib.world import window as window_module
from lib.gpu import window_swap


def ars_update(weights, deltas, positive, negative, lr, top_deltas):
    """One species' reference ARS-V2 update; all arguments stay on device.

    A delta pair with a non-finite reward on either sign is left out of the
    ranking, the reward spread and the step, so one broken rollout cannot
    turn the policy into NaN (fix105 update 562: a NaN log-energy reward
    from a near-empty whiting world). With every reward finite this is the
    plain update; with none, the weights are returned unchanged.
    """
    valid = torch.isfinite(positive) & torch.isfinite(negative)
    positive = torch.where(valid, positive, 0.0)
    negative = torch.where(valid, negative, 0.0)
    if top_deltas == deltas.shape[0]:
        index = torch.arange(top_deltas, device=weights.device)
    else:
        score = torch.where(valid, torch.maximum(positive, negative), -math.inf)
        index = score.argsort(dim=0, descending=True, stable=True)[:top_deltas]
    keep = valid[index]
    count = keep.sum()
    selected = torch.cat((positive[index], negative[index]))
    mask = torch.cat((keep, keep)).to(selected.dtype)
    n = (2 * count).clamp_min(1).to(selected.dtype)
    mean = (selected * mask).sum() / n
    sigma_f = (((selected - mean) ** 2 * mask).sum() / n).sqrt() + 1e-8
    difference = torch.where(keep, positive[index] - negative[index], 0.0).to(deltas.dtype)
    step = (difference[:, None] * deltas[index]).sum(0)
    updated = weights + ((lr / (count.clamp_min(1) * sigma_f)) * step).to(weights.dtype)
    return updated, sigma_f


def reanchor_worlds(target, biomass, reserve, juvenile, start, mask, tissue):
    """Section 274, the tensor mirror of ``lib.runners.warmup.reanchor``.

    ``target`` [W, G] the start totals, ``biomass`` / ``reserve`` /
    ``juvenile`` [W, G, C] the warmed state (``juvenile`` may be None),
    ``start`` = (biomass, reserve, juvenile) at the warm-up's start (for a
    group that died out), ``mask`` / ``tissue`` [G] bool. Each masked group
    with a positive target takes target / current on its tonnes, its
    juveniles and (``tissue``) its reserve; a dead one gets its start
    fields back. Returns (biomass, reserve, juvenile).
    """
    wide = wide_dtype(biomass.device)
    current = biomass.to(wide).sum(-1)
    target = target.to(wide)
    on = mask[None, :] & (target > 0)
    dead = (on & (current <= 0))[..., None]
    k = torch.where(on & (current > 0), target / current.clamp_min(1e-30),
                    torch.ones_like(current))[..., None]
    b = torch.where(dead, start[0].to(biomass.dtype), (biomass.to(wide) * k).to(biomass.dtype))
    scaled_r = torch.where(tissue[None, :, None], reserve.to(wide) * k, reserve.to(wide))
    r = torch.where(dead, start[1].to(reserve.dtype), scaled_r.to(reserve.dtype))
    j = None
    if juvenile is not None:
        j = (juvenile.to(wide) * k).to(juvenile.dtype)
        if start[2] is not None:
            j = torch.where(dead, start[2].to(juvenile.dtype), j)
    return b, r, j


class TensorARSTrainer:
    def __init__(self, spec, device="auto", *, n_deltas=10, worlds=1,
                 top_deltas=None, sigma=0.1, lr=0.03, seed=0,
                 hidden_dim=30, hidden_layers=2, activation="sig",
                 uniform_bias_init=False, obs_normalize=True,
                 integral_reward=True, legacy_reward=False, alpha=1.0, beta=1.0,
                 survival_bonus=0.0, survival_threshold=0.01,
                 entropy_coef=0.0, argmax_penalty=0.0,
                 execution=None, graph_ticks=32, pairs_per_batch=None,
                 population_stability=None, local_reward=None, warmup_ticks=0,
                 depleted_patches=0.0, edge_starts=0.0, spawn_mix=0.0, spawn_mix_groups=None,
                 depleted_beds=0.0, edge_dense=0.0, frame_average=1,
                 climate_share=0.0, climate_range=(-5.0, 5.0),
                 outside_share=0.0, outside_range=(0.25, 4.0)):
        if n_deltas < 1 or worlds < 1:
            raise ValueError("n_deltas and worlds must be positive")
        if sigma <= 0 or not math.isfinite(sigma) or lr < 0 or not math.isfinite(lr):
            raise ValueError("sigma must be positive and lr nonnegative, both finite")
        device = resolve_device(device)
        if execution is None:
            execution = default_execution(device)
        self.spec = spec
        self.model = TensorEcosystem(spec.env, device)
        self.bank = PolicyBank(self.model, hidden_dim, hidden_layers, activation,
                               uniform_bias_init, seed)
        self.theta = self.bank.flat_weights()
        self.spawner = WorldSpawner(spec, self.model)
        self.edge_rows = closed_edge_rows(spec.env, self.model.ids)
        # Section 354: with ``--crop`` the worlds are a block of the box at a
        # window drawn per world epoch from the seed (``set_window``).
        self.window = getattr(spec, "window", None)
        self.crop = (tuple(spec.builder.crop) if self.window is not None
                     and getattr(spec.builder, "crop", None) else None)
        self.n_deltas, self.worlds = int(n_deltas), int(worlds)
        self.top_deltas = max(1, n_deltas // 2) if top_deltas is None else int(top_deltas)
        if not 1 <= self.top_deltas <= n_deltas:
            raise ValueError("top_deltas must lie between 1 and n_deltas")
        self.pairs_per_batch = n_deltas if pairs_per_batch is None else int(pairs_per_batch)
        if self.pairs_per_batch < 1:
            raise ValueError("pairs_per_batch must be positive")
        self.pairs_per_batch = min(self.pairs_per_batch, n_deltas)
        self.sigma, self.lr = float(sigma), float(lr)
        # Section 200: ticks each world runs with the unperturbed theta
        # before the scored rollout (0 = off).
        self.warmup_ticks = int(warmup_ticks)
        if self.warmup_ticks < 0:
            raise ValueError("warmup_ticks must be >= 0")
        # Section 223.12: share of the training worlds that start with
        # depleted benthic patches (0 = off).
        self.depleted_patches = float(depleted_patches)
        if not 0.0 <= self.depleted_patches <= 1.0:
            raise ValueError("depleted_patches must be in [0, 1]")
        # Section 308.11: share of the training worlds whose benthic prey
        # start drawn down over the whole box (0 = off).
        self.depleted_beds = float(depleted_beds)
        if not 0.0 <= self.depleted_beds <= 1.0:
            raise ValueError("depleted_beds must be in [0, 1]")
        # Section 308.6: share of the training worlds whose closed-edge
        # groups start in bands along a side or corner (0 = off).
        self.edge_starts = float(edge_starts)
        if not 0.0 <= self.edge_starts <= 1.0:
            raise ValueError("edge_starts must be in [0, 1]")
        # Section 308.17: probability that a group moved to the edge also
        # starts dense (its total in the upper half of its range).
        self.edge_dense = float(edge_dense)
        if not 0.0 <= self.edge_dense <= 1.0:
            raise ValueError("edge_dense must be in [0, 1]")
        # Section 403: share of the training worlds at a drawn water
        # temperature shift (uniform over ``climate_range`` deg C), and share
        # in which each group with an outside density draws its own scale
        # (log-uniform over ``outside_range``); 0 = off, the worlds as
        # before. Training-world design (a scenario envelope), not biology.
        self.climate_share = float(climate_share)
        if not 0.0 <= self.climate_share <= 1.0:
            raise ValueError("climate_share must be in [0, 1]")
        self.climate_range = tuple(float(v) for v in climate_range)
        from lib.world.temperature import SHIFT_LIMIT
        if (len(self.climate_range) != 2 or not self.climate_range[0] <= self.climate_range[1]
                or max(abs(v) for v in self.climate_range) > SHIFT_LIMIT + 1e-9):
            raise ValueError(f"climate_range must be lo <= hi within +-{SHIFT_LIMIT:g} C")
        self.outside_share = float(outside_share)
        if not 0.0 <= self.outside_share <= 1.0:
            raise ValueError("outside_share must be in [0, 1]")
        self.outside_range = tuple(float(v) for v in outside_range)
        if (len(self.outside_range) != 2
                or not 0.0 < self.outside_range[0] <= self.outside_range[1]):
            raise ValueError("outside_range must satisfy 0 < lo <= hi")
        from lib.environments.ecosystem_env.open_pool import outside_groups
        self.outside_ids = tuple(outside_groups(spec.env))
        if self.climate_share > 0.0 and not (self.model.temp_obs
                                             or self.model.climate_temperature_on):
            raise ValueError("--climate-share needs the water temperature (section 403)")
        if self.outside_share > 0.0 and not self.outside_ids:
            raise ValueError("--outside-share needs a group with an outside density (section 403)")
        # Section 308.9: share of the training worlds in which each group
        # of the random set draws its start pattern from the project's
        # spawn templates (0 = off). None = the project's
        # simulation_settings.spawn_mix share; the set defaults to the
        # project's list (muted groups left out).
        project_path = getattr(getattr(spec, "builder", None), "project_path", None)
        project_share, project_groups = spawn_mix_settings(
            load_config(project_path) if project_path else {})
        self.spawn_mix = project_share if spawn_mix is None else float(spawn_mix)
        if not 0.0 <= self.spawn_mix <= 1.0:
            raise ValueError("spawn_mix must be in [0, 1]")
        self.spawn_menu = random_spawn_menu(load_spawn_templates(project_path))
        if spawn_mix_groups is None:
            spawn_mix_groups = [f for f in project_groups if f in self.model.ids]
        self.set_spawn_random(spawn_mix_groups)
        self.entropy_coef, self.argmax_penalty = float(entropy_coef), float(argmax_penalty)
        self.obs_normalize = bool(obs_normalize)
        self.seed = self.model.tensor(seed, torch.int64)
        # Host copy for the impact fields' seeds: sampling them must never
        # read the device seed back inside the training loop.
        self.seed_value = int(seed)
        self.iteration = self.model.tensor(0, torch.int64)
        self.temperature = self.model.tensor(1.0)
        self.iterations_completed = 0
        self.last_world_epoch = None
        self.obs_mean = torch.zeros((self.model.D, self.model.F), dtype=self.model.wide, device=device)
        self.obs_var = torch.ones_like(self.obs_mean)
        self.obs_count = torch.zeros(self.model.D, dtype=torch.int64, device=device)
        # Section 312: frame averaging (lib/gpu/orientation.py); 1 = none,
        # the engine unchanged. The value is part of the policy: it rides on
        # the networks (``frame_average``) and in every checkpoint.
        self.frame_average = orientation_module.frame_count(frame_average)
        for policy in self.bank.policies.values():
            policy.frame_average = self.frame_average
        if self.frame_average > 1:
            quads = [[list(q) for q in chans.values()]
                     for chans in orientation_module.neighbour_slots(self.model)]
            self.frame_quads = quads
            self.obs_pool = torch.as_tensor(orientation_module.pool_matrix(quads, self.model.F),
                                            dtype=self.model.wide, device=device)
        self.runner_options = dict(obs_normalize=obs_normalize, integral_reward=integral_reward,
                                   legacy_reward=legacy_reward, alpha=alpha, beta=beta,
                                   survival_bonus=survival_bonus, survival_threshold=survival_threshold,
                                   population_stability=population_stability,
                                   local_reward=local_reward,
                                   execution=execution, graph_ticks=graph_ticks,
                                   frame_average=self.frame_average)
        self.architecture = dict(hidden_dim=hidden_dim, hidden_layers=hidden_layers,
                                 activation=self.bank.activation)
        self.rewards = torch.zeros((2, n_deltas, self.model.D), dtype=self.model.wide, device=device)
        self.actions = torch.zeros((*self.rewards.shape, 4), dtype=self.model.wide, device=device)
        self.last_metrics = {}
        self._allocate_worlds()

    def _allocate_worlds(self):
        if hasattr(self, "runner"):
            self.runner.close()
            del self.runner
        m = self.model
        self.world_index = torch.arange(self.worlds, device=m.device, dtype=torch.int64)
        self.world_biomass = torch.zeros((self.worlds, m.G, m.C), device=m.device)
        self.world_light_start = torch.zeros(self.worlds, device=m.device, dtype=torch.int64)
        self.world_depletion = torch.ones((self.worlds, 1, m.C), device=m.device)
        self.bed_levels = torch.ones(self.worlds, device=m.device)
        self.world_edge = torch.full((self.worlds, len(self.edge_rows)), -1, dtype=torch.long,
                                     device=m.device)
        self.world_edge_dense = torch.zeros((self.worlds, len(self.edge_rows)), dtype=torch.bool,
                                            device=m.device)
        # Section 403: each world's temperature shift and outside scales.
        self.world_shift = torch.zeros(self.worlds, device=m.device)
        self.world_outside = torch.ones((self.worlds, m.G), device=m.device)
        self.world_start_juvenile = (torch.zeros((self.worlds, m.G, m.C), device=m.device)
                                     if m.stages_on else None)
        if m.has_impacts:
            self.world_impact_loss = torch.zeros((self.worlds, m.impact_rows, m.C), device=m.device)
            self.world_impact_cost = torch.zeros((self.worlds, m.D, m.C), device=m.device)
        if m.n_obs_imp:
            self.world_impact_obs = torch.zeros((self.worlds, m.n_obs_imp, m.C), device=m.device)
        if m.has_impacts and not m.n_obs_imp:
            # Baseline maps only: the same fields in every world and epoch.
            self._refresh_impacts(None)
        self.pair_index = torch.arange(self.n_deltas, device=m.device, dtype=torch.int64)
        self.runner = RolloutRunner(m, self.bank, 2 * self.pairs_per_batch, self.worlds, **self.runner_options)
        if hasattr(self, "warm_runner"):
            self.warm_runner.close()
            del self.warm_runner
        if self.warmup_ticks > 0:
            # One weight set (theta) over the worlds; its rewards are never
            # read, so no reward variant is needed.
            options = dict(self.runner_options, population_stability=None, local_reward=None,
                           integral_reward=True, legacy_reward=False)
            self.warm_runner = RolloutRunner(m, self.bank, 1, self.worlds, **options)
            self.world_warm_biomass = torch.zeros((self.worlds, m.G, m.C), device=m.device)
            self.world_warm_reserve = torch.zeros_like(self.world_warm_biomass)
            self.world_warm_hidden = torch.zeros_like(self.world_warm_biomass)
            if m.stages_on:
                self.world_warm_juvenile = torch.zeros_like(self.world_warm_biomass)
            self.world_scored_light = torch.zeros(self.worlds, device=m.device, dtype=torch.int64)
        self.chunks = []
        for start in range(0, self.n_deltas, self.pairs_per_batch):
            count = min(self.pairs_per_batch, self.n_deltas - start)
            pairs = torch.arange(start, start + self.pairs_per_batch, device=m.device).clamp_max(self.n_deltas - 1)
            candidates = torch.cat((pairs, pairs + self.n_deltas))
            self.chunks.append((start, count, pairs, candidates))
        self.last_world_epoch = None

    def set_world_count(self, worlds):
        if worlds < 1:
            raise ValueError("worlds must be positive")
        if worlds != self.worlds:
            self.worlds = int(worlds)
            self._allocate_worlds()

    def set_spawn_overrides(self, configs):
        """Spawn the training worlds with the viewer's spawn blocks
        (``WorldSpawner.set_overrides``). A change re-draws the worlds at
        the next update, also within a ``--worlds_refresh generation``
        epoch. Returns True when anything changed."""
        changed = self.spawner.set_overrides(configs)
        if changed:
            self.last_world_epoch = None
        return changed

    def set_spawn_random(self, groups):
        """The groups (ids) whose start pattern is drawn per world from the
        spawn templates (section 308.9; ``WorldSpawner.set_random``). A
        change re-draws the worlds at the next update. Returns True when
        anything changed."""
        unknown = sorted(set(groups or ()) - set(self.model.ids))
        if unknown:
            raise ValueError(f"spawn_mix_groups: unknown groups {unknown}")
        changed = self.spawner.set_random(self.spawn_mix, groups, self.spawn_menu)
        if changed:
            self.last_world_epoch = None
        return changed

    @property
    def spawn_random_groups(self):
        return tuple(self.spawner.random_groups) if self.spawn_mix > 0.0 else ()

    def spawn_choice_record(self):
        """{fid: [option name per world, None = own spawn kept]} of the
        last world draw (section 308.9); {} with the choice off."""
        choices = self.spawner.last_choices or {}
        out = {}
        for fid, pick in choices.items():
            names = [n for n, _cfg in self.spawner.random_options(fid)]
            out[fid] = [names[i] if i >= 0 else None for i in pick.tolist()]
        return out

    def set_temperature(self, temperature):
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("Temperature must be positive and finite")
        self.temperature.fill_(temperature)

    def window_for(self, epoch_key):
        """Section 354: the crop window of a world epoch, a pure function of
        the seed and the epoch (a resume draws the same windows)."""
        key = zlib.adler32(f"{self.seed_value}:window:{int(epoch_key)}".encode())
        return window_module.draw(self.crop, self.window.box, key)

    def set_window(self, window):
        """Move the training worlds to ``window`` (section 354): the
        window's model is built on the host and its static tensors copied
        into the live model in place (the captured graphs keep their
        storage); anything else that differs is refused. Returns True when
        the window changed."""
        if self.crop is None:
            raise ValueError("set_window needs a trainer built with a crop")
        if window == self.window:
            return False
        spec = type(self.spec)(self.spec.builder, seed=self.seed_value, window=window)
        window_swap.adopt(self.model, TensorEcosystem(spec.env, self.model.device))
        self.spawner.adopt(spec)
        self.spec, self.window = spec, window
        return True

    def refresh_worlds(self, epoch=None):
        if epoch is not None and epoch == self.last_world_epoch:
            return
        if self.crop is not None:
            self.set_window(self.window_for(
                self.iterations_completed if epoch is None else epoch))
        keys = self._world_keys(self.iteration if epoch is None else epoch)
        self.world_biomass.copy_(self.spawner.biomass(keys))
        # The calendar start belongs to the world, like its fields: every
        # delta pair evaluated on a world sees the same season. Drawn per
        # pair it made the pairs' reward levels differ by season (98-99 %
        # of the between-pair variance), which randomised the top-b
        # selection and inflated sigma_f (section 150).
        self.world_light_start.copy_(self.spawner.light_starts(keys))
        # The benthic prey factor: the product of the depleted patches
        # (223.12), the box-wide drawdown (308.11) and the prey under the
        # edge bands (308.6).
        if self.depletes:
            self.world_depletion.fill_(1.0)
        if self.depleted_patches > 0.0:
            self.world_depletion.copy_(self.spawner.depletion(keys, self.depleted_patches))
        if self.depleted_beds > 0.0:
            beds = self.spawner.bed_drawdown(keys, self.depleted_beds)
            self.bed_levels.copy_(beds[:, 0, 0])
            self.world_depletion.mul_(beds)
        if self.edge_starts > 0.0 and self.edge_rows:
            b, prey, places = self.spawner.edge_starts(self.world_biomass, keys, self.edge_starts,
                                                       self.edge_rows, dense_share=self.edge_dense)
            self.world_biomass.copy_(b)
            self.world_edge_dense.copy_(self.spawner.last_edge_dense)
            self.world_depletion.mul_(prey)
            self.world_edge.copy_(places)
        self._draw_climate(keys)
        if self.model.n_obs_imp:
            self._refresh_impacts(self.iterations_completed if epoch is None else epoch)
        self.last_world_epoch = epoch

    @property
    def climate_varied(self):
        return self.climate_share > 0.0 or self.outside_share > 0.0

    def _draw_climate(self, keys):
        """Section 403: each world's temperature shift and outside scales,
        a pure function of its key (shared by every candidate on the world,
        as the start day, section 150), and the start of the groups with an
        outside density x their scale (a staged group's adults only, its
        juveniles kept; the inference restart's rule, 366.2; its juveniles
        too when they exchange with the outside, section 409: their target
        scales with the adults'), so the world opens without the exchange's
        transient. Off: shift 0, scale 1."""
        m = self.model
        k = fold_in(keys, 95001)
        if self.climate_share > 0.0:
            on = uniform(k, (), 0, m.wide) < self.climate_share
            lo, hi = self.climate_range
            drawn = lo + uniform(k, (), 1, m.wide) * (hi - lo)
            self.world_shift.copy_(torch.where(on, drawn, torch.zeros_like(drawn)).float())
        else:
            self.world_shift.zero_()
        self.world_outside.fill_(1.0)
        if m.stages_on:
            self.world_start_juvenile.copy_(m.initial_juvenile(self.world_biomass,
                                                               self.world_light_start))
        if self.outside_share > 0.0 and self.outside_ids:
            on = uniform(k, (), 2, m.wide) < self.outside_share
            lo, hi = (math.log(v) for v in self.outside_range)
            u = uniform(k, (len(self.outside_ids),), 3, m.wide)
            drawn = torch.exp(lo + u * (hi - lo))
            scale = torch.where(on[:, None], drawn, torch.ones_like(drawn)).float()
            rows = torch.as_tensor([m.ids.index(f) for f in self.outside_ids],
                                   device=m.device, dtype=torch.long)
            self.world_outside[:, rows] = scale
            b = self.world_biomass
            j = self.world_start_juvenile if m.stages_on else torch.zeros_like(b)
            factor = self.world_outside[:, :, None]
            scaled = j + factor * (b - j)
            if m.stage_outside_on:
                both = m.stage_outside_mask
                scaled = torch.where(both, factor * b, scaled)
                self.world_start_juvenile.copy_(torch.where(both & (factor != 1.0), factor * j, j))
            self.world_biomass.copy_(torch.where(factor != 1.0, scaled, b))

    def _climate(self, expand=None):
        """The rollout's ``climate`` argument for the worlds (``expand``
        maps a [worlds, ...] field onto the runner's rows), or None."""
        if not self.climate_varied:
            return None
        e = (lambda f: f) if expand is None else expand
        return (e(self.world_shift) if self.climate_share > 0.0 else None,
                e(self.world_outside) if self.outside_share > 0.0 else None)

    def _refresh_impacts(self, epoch_key):
        """Sample the worlds' impact fields on the host (section 161).

        Same rule as the CPU trainer (``lib.world.impact_maps``): an
        impact with a baseline map gets that map, an observable impact a
        field from its value range and spawn strategy, any other impact
        is absent (a zero field, which still reads the tables at value 0).
        The per-world seeds come from the host seed, ``epoch_key`` and the
        world index, so nothing is read back from the device; only the
        observable fields change with the epoch.
        """
        m = self.model
        if not (m.has_impacts or m.n_obs_imp):
            return
        spec = self.spec
        impact_ids = sorted(set(m.impact_ids) | set(m.observed_impacts))
        seeds = [zlib.adler32(f"{self.seed_value}:{epoch_key}:{w}".encode()) & 0x7FFFFFFF
                 for w in range(self.worlds)]
        maps = [sample_impact_maps(
                    impact_ids, getattr(spec, "impact_ranges", {}),
                    (m.H, m.W), seed=seed,
                    impact_spawn_specs=getattr(spec, "impact_spawn_specs", {}),
                    observable_impact_vars=list(m.observed_impacts),
                    baseline_maps=getattr(spec, "baseline_maps", {}))
                for seed in seeds]
        if m.has_impacts:
            loss, cost = m.impact_fields(maps)
            self.world_impact_loss.copy_(loss)
            self.world_impact_cost.copy_(cost)
        if m.n_obs_imp:
            self.world_impact_obs.copy_(m.impact_observations(maps))

    @property
    def depletes(self):
        """Whether the worlds' benthic prey factor is applied: depleted
        patches (223.12), the box-wide drawdown (308.11) or the prey under
        the edge bands (308.6)."""
        return (self.depleted_patches > 0.0 or self.depleted_beds > 0.0
                or (self.edge_starts > 0.0 and bool(self.edge_rows)))

    def _world_keys(self, epoch_key):
        keys = fold_in(fold_in(self.seed.expand(self.worlds), 20001), self.world_index)
        return fold_in(keys, epoch_key)

    def make_deltas(self):
        keys = fold_in(fold_in(self.seed.expand(self.n_deltas), self.iteration), self.pair_index)
        return [normal(keys, (w.numel(),), 30001 + d) for d, w in enumerate(self.theta)]

    def close(self):
        self.runner.close()
        if hasattr(self, "warm_runner"):
            self.warm_runner.close()

    def _merge_observations(self, sums, squares, count):
        if self.frame_average > 1:
            # Section 312: each neighbour channel's four slots pool their
            # samples, so the statistics stay symmetric.
            sums = torch.matmul(sums[:, None], self.obs_pool)[:, 0]
            squares = torch.matmul(squares[:, None], self.obs_pool)[:, 0]
        old_count = self.obs_count[:, None]
        n = old_count + count
        batch_mean = sums / count
        batch_m2 = (squares - count * batch_mean.square()).clamp_min(0)
        delta = batch_mean - self.obs_mean
        mean = self.obs_mean + delta * (count / n)
        m2 = self.obs_var * old_count + batch_m2 + delta.square() * (old_count * count / n)
        self.obs_mean.copy_(mean)
        self.obs_var.copy_((m2 / n).clamp_min(1e-8))
        self.obs_count.add_(count)

    @torch.no_grad()
    def _warm_up(self):
        """Run every world ``warmup_ticks`` with the unperturbed theta.

        Section 200. The end state (biomass, reserve, hide fractions) is
        the start of every candidate's scored rollout on that world, and
        the calendar runs on, so the scored start is the world's sampled
        start day plus the warm-up. Keys are the world's, folded apart
        from the scored rollouts' pair keys.
        """
        m, runner = self.model, self.warm_runner
        keys = fold_in(fold_in(self.seed.expand(self.worlds), self.iteration), self.world_index + 70001)
        b = self.world_biomass
        r = m.initial_nutrients(self.spawner.reserves(b, keys, self.world_light_start),
                                self.world_light_start)
        if self.depletes:
            b, r = m.deplete(b, r, self.world_depletion)
        runner.set_weights(self.bank.pack([w[None] for w in self.theta]))
        impacts = (self.world_impact_loss, self.world_impact_cost) if m.has_impacts else None
        impact_obs = self.world_impact_obs if m.n_obs_imp else None
        runner.reset(b, r, keys, self.warmup_ticks, self.obs_mean, self.obs_var, self.temperature,
                     light_start=self.world_light_start, impacts=impacts, impact_obs=impact_obs,
                     juvenile=(self.world_start_juvenile
                               if (m.stages_on and self.outside_share > 0.0) else None),
                     climate=self._climate())
        reanchoring = bool(m.reanchor_mask.any())
        start_j = runner.juvenile.clone() if (reanchoring and m.stages_on) else None
        runner.run(self.warmup_ticks)
        warm_b, warm_r = runner.biomass, runner.reserve
        warm_j = runner.juvenile if m.stages_on else None
        if reanchoring:
            # Section 274: the listed groups start the scored rollout at the
            # world's drawn totals, on the settled layout.
            warm_b, warm_r, warm_j = reanchor_worlds(
                self.world_biomass.to(m.wide).sum(-1), warm_b, warm_r, warm_j,
                (b, r, start_j), m.reanchor_mask, m.reanchor_tissue)
        self.world_warm_biomass.copy_(warm_b)
        self.world_warm_reserve.copy_(warm_r)
        self.world_warm_hidden.copy_(runner.hidden)
        if m.stages_on:
            self.world_warm_juvenile.copy_(warm_j)
        if m.calendar:
            self.world_scored_light.copy_(torch.remainder(self.world_light_start + self.warmup_ticks,
                                                          m.light_period))
        else:
            self.world_scored_light.copy_(self.world_light_start)

    @torch.no_grad()
    def train_step(self, target_species=None, n_eval_ticks=15, world_epoch=None, deltas=None):
        if n_eval_ticks < 1:
            raise ValueError("n_eval_ticks must be positive")
        targets = self.model.dm_ids if target_species is None else tuple(target_species)
        if not targets or len(set(targets)) != len(targets) or any(f not in self.model.dm_ids for f in targets):
            raise ValueError("Targets must be unique active decision makers")
        selected = set(targets)
        self.refresh_worlds(world_epoch)
        if self.warmup_ticks > 0:
            self._warm_up()
        deltas = self.make_deltas() if deltas is None else deltas
        if len(deltas) != len(self.theta):
            raise ValueError("Provide one perturbation tensor per decision maker")
        candidates = []
        for fid, w, delta in zip(self.model.dm_ids, self.theta, deltas):
            if delta.shape != (self.n_deltas, w.numel()):
                raise ValueError("Perturbation shape does not match policy")
            if fid in selected:
                candidates.append(torch.cat((w + self.sigma * delta, w - self.sigma * delta)))
            else:
                candidates.append(w[None].expand(2 * self.n_deltas, -1))
        sums, squares = torch.zeros_like(self.obs_mean), torch.zeros_like(self.obs_mean)
        runner, m = self.runner, self.model
        biomass_mean = torch.zeros(m.G, device=m.device, dtype=m.wide)
        observation_count = torch.zeros((), device=m.device, dtype=torch.int64)
        failure_count = torch.zeros((), device=m.device, dtype=m.wide)
        valid_tick_count = torch.zeros((), device=m.device, dtype=m.wide)
        # ``--local_reward`` diagnostic: the mean number of cells that took
        # part per tick. The raw sum normalisation grows with it, so this is
        # the quantity that reveals a spreading gradient.
        occupancy = torch.zeros(m.D, device=m.device, dtype=m.wide)
        for start, count, pairs, indices in self.chunks:
            runner.set_weights(self.bank.pack([w[indices] for w in candidates]))
            # Both signs see exactly the same initial fields and future noise.
            keys = fold_in(fold_in(self.seed.expand(pairs.numel()), self.iteration), pairs)
            keys = fold_in(keys[:, None], self.world_index[None] + 40001)
            keys = torch.cat((keys, keys), 0).flatten()
            per_pair = lambda field: field[None].expand(
                2 * self.pairs_per_batch, *field.shape).reshape(runner.E, *field.shape[1:])
            hidden = juvenile = None
            if self.warmup_ticks > 0:
                # Section 200: every candidate starts from its world's
                # warmed-up state.
                b = per_pair(self.world_warm_biomass)
                r = per_pair(self.world_warm_reserve)
                hidden = per_pair(self.world_warm_hidden)
                if m.stages_on:
                    juvenile = per_pair(self.world_warm_juvenile)
                light = per_pair(self.world_scored_light)
            else:
                b = self.world_biomass[None].expand(2 * self.pairs_per_batch, -1, -1, -1).reshape(runner.E, m.G, m.C)
                light = self.world_light_start[None].expand(2 * self.pairs_per_batch, -1).reshape(runner.E)
                r = self.spawner.reserves(b, keys, light)
                r = m.initial_nutrients(r, light)
                if self.depletes:
                    b, r = m.deplete(b, r, per_pair(self.world_depletion))
                if m.stages_on and self.outside_share > 0.0:
                    # Section 403: the scaled start keeps its juveniles.
                    juvenile = per_pair(self.world_start_juvenile)
            impacts = impact_obs = None
            if m.has_impacts:
                impacts = (per_pair(self.world_impact_loss), per_pair(self.world_impact_cost))
            if m.n_obs_imp:
                impact_obs = per_pair(self.world_impact_obs)
            runner.reset(b, r, keys, n_eval_ticks, self.obs_mean, self.obs_var, self.temperature,
                         light_start=light, impacts=impacts, impact_obs=impact_obs, hidden=hidden,
                         juvenile=juvenile, climate=self._climate(per_pair))
            runner.run(n_eval_ticks)
            rewards, actions = runner.results(n_eval_ticks)
            self.rewards[:, start:start + count].copy_(rewards.reshape(2, self.pairs_per_batch, self.worlds, m.D)[:, :count].mean(2))
            self.actions[:, start:start + count].copy_(actions.reshape(2, self.pairs_per_batch, self.worlds, m.D, 4)[:, :count].mean(2))
            if self.obs_normalize:
                sums.add_(runner.obs_sum.reshape(2, self.pairs_per_batch, self.worlds, m.D, m.F)[:, :count].sum((0, 1, 2)))
                squares.add_(runner.obs_sumsq.reshape(2, self.pairs_per_batch, self.worlds, m.D, m.F)[:, :count].sum((0, 1, 2)))
                if runner.population_stability is not None:
                    observation_count.add_(runner.observed_ticks.reshape(2, self.pairs_per_batch, self.worlds)[:, :count].sum() * m.C)
            if runner.population_stability is not None:
                failure_count.add_(runner.failed.reshape(2, self.pairs_per_batch, self.worlds)[:, :count].sum())
                valid_tick_count.add_(runner.valid_ticks.reshape(2, self.pairs_per_batch, self.worlds)[:, :count].sum())
            if runner.local_reward is not None:
                occupancy.add_(runner.occupancy.reshape(2, self.pairs_per_batch, self.worlds, m.D)[:, :count].sum((0, 1, 2)))
            biomass_mean.add_(runner.biomass_sum.reshape(2, self.pairs_per_batch, self.worlds, m.G)[:, :count].sum((0, 1, 2)))
        if self.obs_normalize:
            if runner.population_stability is None:
                observation_count = 2 * self.n_deltas * self.worlds * m.C * n_eval_ticks
            self._merge_observations(sums, squares, observation_count)
        reward = self.rewards
        if self.entropy_coef != 0 or self.argmax_penalty != 0:
            reward = (reward - reward.mean((0, 1), keepdim=True)) / (reward.std((0, 1), correction=0, keepdim=True) + 1e-8)
            reward = reward + self.entropy_coef * self.actions[..., 0] / math.log(m.A)
            reward = reward - self.argmax_penalty * self.actions[..., 1:].amax(-1)
        sigma_f = torch.zeros(m.D, dtype=m.wide, device=m.device)
        for d, fid in enumerate(m.dm_ids):
            if fid in selected:
                updated, sd = ars_update(self.theta[d], deltas[d], reward[0, :, d], reward[1, :, d], self.lr, self.top_deltas)
                self.theta[d].copy_(updated)
                sigma_f[d].copy_(sd)
        self.last_metrics = {
            "reward_mean": reward.mean((0, 1)), "reward_std": reward.std((0, 1), correction=0),
            "ecological_reward_mean": self.rewards.mean((0, 1)),
            "actions": self.actions.mean((0, 1)), "sigma_f": sigma_f,
            "mean_biomass": biomass_mean / (2 * self.n_deltas * self.worlds * n_eval_ticks),
        }
        if runner.population_stability is not None:
            worlds_evaluated = 2 * self.n_deltas * self.worlds
            self.last_metrics.update(population_failure_fraction=failure_count / worlds_evaluated,
                                     population_valid_fraction=valid_tick_count / (worlds_evaluated * n_eval_ticks))
        if runner.local_reward is not None:
            self.last_metrics.update(
                local_occupancy=occupancy / (2 * self.n_deltas * self.worlds))
        if self.depleted_beds > 0.0:
            # Section 308.11: each world's box-wide prey level (1 = none).
            self.last_metrics.update(bed_levels=self.bed_levels.to(m.wide))
        if self.edge_starts > 0.0 and self.edge_rows:
            # Section 308.6: each world's place per closed-edge group
            # (index into WorldSpawner.EDGE_PLACES, -1 = none).
            self.last_metrics.update(edge_start_places=self.world_edge.to(m.wide))
            if self.edge_dense > 0.0:
                # Section 308.17: 1 = that group's edge start was dense.
                self.last_metrics.update(edge_start_dense=self.world_edge_dense.to(m.wide))
        if self.climate_share > 0.0:
            # Section 403: each world's temperature shift (deg C; 0 = today).
            self.last_metrics.update(climate_shift=self.world_shift.to(m.wide))
        if self.outside_share > 0.0:
            # Section 403: each world's outside scale per group (outside_ids order).
            rows = [m.ids.index(f) for f in self.outside_ids]
            self.last_metrics.update(outside_scale=self.world_outside[:, rows].to(m.wide))
        self.iteration.add_(1)
        self.iterations_completed += 1
        return self.last_metrics

    def metrics(self):
        """One compact readback at a requested logging boundary."""
        names = tuple(self.last_metrics)
        sizes = [self.last_metrics[k].numel() for k in names]
        values = torch.cat([self.last_metrics[k].flatten() for k in names]).cpu()
        output, offset = {}, 0
        for name, size in zip(names, sizes):
            output[name] = values[offset:offset + size].reshape(self.last_metrics[name].shape).tolist()
            offset += size
        return output

    def state_dict(self):
        """Explicit checkpoint boundary. Returned tensors own their CPU data."""
        cpu = lambda t: t.detach().cpu().clone()
        return dict(format_version=1, ids=self.model.ids, dm_ids=self.model.dm_ids,
                    grid=(self.model.H, self.model.W), in_dims=self.model.in_dims,
                    architecture=self.architecture, theta=[cpu(w) for w in self.theta],
                    obs_mean=cpu(self.obs_mean), obs_var=cpu(self.obs_var), obs_count=cpu(self.obs_count),
                    seed=cpu(self.seed), iteration=cpu(self.iteration),
                    iterations_completed=self.iterations_completed, temperature=cpu(self.temperature),
                    worlds=self.worlds, last_world_epoch=self.last_world_epoch,
                    frame_average=self.frame_average,
                    climate=self.climate_settings(),
                    window=(None if self.window is None else self.window.as_dict()),
                    world_biomass=cpu(self.world_biomass),
                    world_light_start=cpu(self.world_light_start),
                    # Section 403: the locked worlds' climate (their biomass
                    # above is already scaled).
                    world_shift=cpu(self.world_shift), world_outside=cpu(self.world_outside),
                    world_start_juvenile=(None if self.world_start_juvenile is None
                                          else cpu(self.world_start_juvenile)))

    def climate_settings(self, off=False):
        """Section 403: the run's world-climate flags (``off``: the values
        of a run without them)."""
        if off:
            return dict(climate_share=0.0, climate_range=[-5.0, 5.0],
                        outside_share=0.0, outside_range=[0.25, 4.0])
        off_values = self.climate_settings(off=True)
        return dict(climate_share=self.climate_share,
                    climate_range=(list(self.climate_range) if self.climate_share > 0.0
                                   else off_values["climate_range"]),
                    outside_share=self.outside_share,
                    outside_range=(list(self.outside_range) if self.outside_share > 0.0
                                   else off_values["outside_range"]))

    def load_state_dict(self, state):
        for name, expected in (("ids", self.model.ids), ("dm_ids", self.model.dm_ids),
                               ("grid", (self.model.H, self.model.W)), ("in_dims", self.model.in_dims)):
            if tuple(state[name]) != tuple(expected):
                raise ValueError("Checkpoint has incompatible " + name)
        if state["architecture"] != self.architecture or state.get("format_version") != 1:
            raise ValueError("Checkpoint format or architecture is incompatible")
        saved = orientation_module.frame_count(state.get("frame_average"))
        if saved != self.frame_average:
            # Section 312: another frame average is another policy.
            raise ValueError(f"the checkpoint was trained with --frame-average "
                             f"{'none' if saved == 1 else saved}, this run asks for "
                             f"{'none' if self.frame_average == 1 else self.frame_average}; "
                             "start a new run with --init-from instead of --resume")
        saved_climate = state.get("climate") or self.climate_settings(off=True)
        if saved_climate != self.climate_settings():
            # Section 403: the training worlds' envelope is part of the run.
            raise ValueError(f"the checkpoint was trained with the world climate {saved_climate}, "
                             f"this run asks for {self.climate_settings()}; start a new run "
                             "with --init-from instead of --resume")
        if len(state["theta"]) != len(self.theta):
            raise ValueError("Checkpoint policy count is incompatible")
        for target, source in zip(self.theta, state["theta"]):
            if target.shape != source.shape:
                raise ValueError("Checkpoint policy shape is incompatible")
            target.copy_(source)
        for name in ("obs_mean", "obs_var", "obs_count", "seed", "iteration", "temperature"):
            destination = getattr(self, name)
            if destination.shape != state[name].shape:
                raise ValueError("Checkpoint has incompatible " + name)
            destination.copy_(state[name])
        self.seed_value = int(state["seed"])
        self.iterations_completed = int(state["iterations_completed"])
        if self.crop is not None and state.get("window"):
            # Section 354: the locked worlds live in the saved window.
            w = state["window"]
            self.set_window(window_module.make(w["row"], w["col"], self.crop, self.window.box))
        if state["worlds"] == self.worlds:
            self.world_biomass.copy_(state["world_biomass"])
            self.last_world_epoch = state["last_world_epoch"]
            if "world_light_start" in state:
                self.world_light_start.copy_(state["world_light_start"])
            elif self.last_world_epoch is not None:
                # Checkpoints before section 150: the locked worlds' start
                # is a pure function of their keys.
                self.world_light_start.copy_(self.spawner.light_starts(
                    self._world_keys(self.last_world_epoch)))
            if state.get("world_shift") is not None:
                self.world_shift.copy_(state["world_shift"])
                self.world_outside.copy_(state["world_outside"])
                if self.world_start_juvenile is not None and state.get("world_start_juvenile") is not None:
                    self.world_start_juvenile.copy_(state["world_start_juvenile"])
            if self.last_world_epoch is not None and self.model.n_obs_imp:
                # The locked worlds' observable fields are a pure function
                # of the seed and the epoch, so they are not stored.
                self._refresh_impacts(self.last_world_epoch)
        else:
            self.last_world_epoch = None

    @torch.no_grad()
    def export_policies(self, directory):
        """Export policy_<species>.pth files consumed by inference.py/train.py."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.bank.install(self.theta)
        for d, fid in enumerate(self.model.dm_ids):
            payload = {"state_dict": {k: v.detach().cpu() for k, v in self.bank.policies[fid].state_dict().items()},
                       "architecture": self.architecture,
                       # Section 312: the frame average is part of the policy.
                       "frame_average": self.frame_average}
            if self.obs_normalize:
                payload["obs_stats"] = dict(mean=self.obs_mean[d].float().cpu().numpy(),
                                             var=self.obs_var[d].float().cpu().numpy(),
                                             count=int(self.obs_count[d].cpu()))
            path = directory / ("policy_" + fid + ".pth")
            temporary = path.with_suffix(".pth.tmp")
            torch.save(payload, temporary)
            temporary.replace(path)

    @torch.no_grad()
    def import_policies(self, directory):
        """Warm-start from existing CPU policies, with their normalization."""
        loaded = []
        for d, fid in enumerate(self.model.dm_ids):
            path = Path(directory) / ("policy_" + fid + ".pth")
            if not path.exists():
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state = payload.get("state_dict", payload)
            self.bank.policies[fid].load_state_dict(state)
            stats = payload.get("obs_stats")
            if stats is not None:
                mean = self.model.tensor(stats["mean"], self.model.wide)
                var = self.model.tensor(stats["var"], self.model.wide)
                if mean.numel() not in (self.model.in_dims[d], self.model.F) or var.shape != mean.shape:
                    raise ValueError("Observation statistics have incompatible width for " + fid)
                self.obs_mean[d].zero_()
                self.obs_var[d].fill_(1)
                self.obs_mean[d, :mean.numel()].copy_(mean)
                self.obs_var[d, :var.numel()].copy_(var)
                self.obs_count[d].fill_(int(stats["count"]))
            loaded.append(fid)
        for policy in self.bank.policies.values():
            policy.frame_average = self.frame_average
        if self.frame_average > 1:
            # Section 312: a warm start from policies trained without frame
            # averaging (or with other statistics) takes the pooled statistics.
            mean, var = orientation_module.pool_stats(self.obs_mean.cpu().numpy(),
                                                      self.obs_var.cpu().numpy(), self.frame_quads)
            self.obs_mean.copy_(torch.as_tensor(mean, dtype=self.obs_mean.dtype))
            self.obs_var.copy_(torch.as_tensor(var, dtype=self.obs_var.dtype))
        for target, source in zip(self.theta, self.bank.flat_weights()):
            target.copy_(source)
        if not loaded:
            raise ValueError("No compatible policy files found in " + str(directory))
        return loaded
