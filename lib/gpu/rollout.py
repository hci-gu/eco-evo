"""Persistent rollout buffers and optional compiled/CUDA-graph execution."""

import torch

from lib.environments.ecosystem_env.loss_accounting import FLOW_BOOKS
from lib.environments.ecosystem_env.source_tracking import LocalRewardConfig
from lib.gpu.random import fold_in, uniform
from lib.gpu import orientation as orientation_module
from lib.runners.population_stability import validate_reward
from lib.runners.stop_request import StopRequested, stop_check


def _block_event(device):
    """An event to wait on one tick block, or None where ops are synchronous."""
    if device.type == "cpu":
        return None
    try:
        event = torch.Event(device=device)
        event.record()
        return event
    except (RuntimeError, TypeError, AttributeError):
        return None


class RolloutRunner:
    # Row order of ``loss_book``; the names of loss_accounting.LOSS_CAUSES.
    LOSS_ORDER = ("starvation", "predation", "impact", "natural", "exchange")

    def __init__(self, model, bank, candidates, worlds, *, obs_normalize=True,
                 integral_reward=True, legacy_reward=False, alpha=1.0, beta=1.0,
                 survival_bonus=0.0, survival_threshold=0.01,
                 execution="cuda-graph", graph_ticks=32, population_stability=None,
                 local_reward=None, diagnostics=False, frame_average=1):
        # ``--local_reward``: the per-cell source-tracked reward, mirrored
        # from the reference implementation in
        # lib/environments/ecosystem_env/source_tracking.py. Every setting
        # is static for the lifetime of the runner, so the tick stays a
        # single fixed-shape graph.
        self.local_reward = LocalRewardConfig.from_dict(local_reward)
        validate_reward(population_stability, integral_reward, legacy_reward,
                        self.local_reward)
        self.population_stability = population_stability
        if getattr(model, "ledger_on", False) and self.local_reward is not None:
            # Section 246: the per-cell source tracking has no cell for the
            # outside a migrating group exchanges with.
            raise ValueError("a decision maker exchanging with the outside (outside_density or an "
                             "open population): --local_reward "
                             "is not supported (section 246)")
        if execution not in ("eager", "compile", "cuda-graph", "compile-graph"):
            raise ValueError("Unknown execution mode: " + execution)
        if "graph" in execution and model.device.type != "cuda":
            raise ValueError("CUDA Graph execution requires a CUDA device; use eager on CPU or MPS")
        if graph_ticks < 1:
            raise ValueError("graph_ticks must be positive")
        self.model, self.bank = model, bank
        self.wide = model.wide
        self.candidates, self.worlds = candidates, worlds
        self.E = candidates * worlds
        self.normalize = obs_normalize
        self.integral_reward, self.legacy_reward = integral_reward, legacy_reward
        self.alpha, self.beta = alpha, beta
        self.survival_bonus, self.survival_threshold = survival_bonus, survival_threshold
        self.execution, self.graph_ticks = execution, graph_ticks
        self.graphs = {}
        self.prepared = False
        self.state_buffers = []
        def buffer(name, shape, dtype=torch.float32):
            value = torch.zeros(shape, dtype=dtype, device=model.device)
            setattr(self, name, value)
            self.state_buffers.append(value)
            return value
        for name in ("biomass", "reserve", "hidden"):
            buffer(name, (self.E, model.G, model.C))
        if model.stages_on:
            # Juvenile compartments (stages.py): J inside B, per group.
            buffer("juvenile", (self.E, model.G, model.C))
        buffer("keys", (self.E,), torch.int64)
        # Year tick each world starts at (daylight calendar, section 137).
        buffer("light_start", (self.E,), torch.int64)
        buffer("tick", (), torch.int64)
        buffer("horizon", (), torch.int64)
        buffer("temperature", ())
        buffer("obs_mean", (model.D, model.F))
        buffer("obs_var", (model.D, model.F))
        self.obs_var.fill_(1)
        for name in ("b0", "r0", "e0", "epsilon", "log_energy", "survived"):
            buffer(name, (self.E, model.D), model.wide)
        # Section 246: the reward ledger of a migrating DM (energy_ledger.py),
        # local indices Q*_{t+1} = Q*_t (Q_{t+1} - X_t) / Q_t of its biomass,
        # reserve and energy, X_t the tick's net exchange; Q* = Q otherwise.
        if getattr(model, "ledger_on", False):
            buffer("ledger_prev", (3, self.E, model.D), model.wide)
            buffer("ledger_index", (3, self.E, model.D), model.wide)
        for name in ("biomass_sum", "reserve_sum"):
            buffer(name, (self.E, model.G), model.wide)
        for name in ("obs_sum", "obs_sumsq"):
            buffer(name, (self.E, model.D, model.F), model.wide)
        buffer("action_sum", (self.E, model.D, 4), model.wide)
        buffer("active_ticks", (self.E, model.D), model.wide)
        buffer("failed", (self.E,), torch.bool)
        buffer("valid_ticks", (self.E,), torch.int64)
        buffer("stability_sum", (self.E, model.D), model.wide)
        # Section 312: frame averaging (orientation.py). The frames' inverse
        # feature permutations [n, D, F], the world move gather [n, 4], and
        # the folded first layer [candidates, D, F, n * H] (``_fold``).
        self.n_frames = orientation_module.frame_count(frame_average)
        if self.n_frames > 1:
            frames = list(orientation_module.FRAME_SETS[self.n_frames])
            tables = orientation_module.feature_tables(model).cpu().numpy()[frames]
            self.frame_fold = torch.as_tensor(orientation_module.fold_tables(tables),
                                              dtype=torch.long, device=model.device)
            self.frame_moves = orientation_module.move_tables(model.device)[frames]
            self.frame_quads = [[list(q) for q in chans.values()]
                                for chans in orientation_module.neighbour_slots(model)]
        buffer("local_sum", (self.E, model.D), model.wide)
        buffer("local_occupied", (self.E, model.D), model.wide)
        # Impact loss rate and cost surcharge per world (section 161),
        # only with impact tables so a project without them keeps the
        # exact same graph.
        if model.has_impacts:
            # One extra row per staged group: the juveniles' loss rate.
            buffer("impact_loss", (self.E, model.impact_rows, model.C))
            buffer("impact_cost", (self.E, model.D, model.C))
        if model.n_obs_imp:
            buffer("impact_obs", (self.E, model.n_obs_imp, model.C))
        # Section 403: each world's own temperature shift (deg C) and
        # outside-density scale per group, on top of the model's climate
        # (``TensorEcosystem.climate_factors``); 0 and 1 unless ``reset``
        # gets them (training worlds with --climate-share / --outside-share).
        self.climate_shift_on = bool(model.temp_obs or model.climate_temperature_on)
        self.outside_scale_on = bool(model.open_on or model.open_dm_on)
        if self.climate_shift_on:
            buffer("climate_shift", (self.E,))
        if self.outside_scale_on:
            buffer("outside_scale", (self.E, model.G))
            self.outside_scale.fill_(1.0)
        # ``diagnostics`` (the inference viewer, section 234): cumulative
        # tonnes per world, as the reference env's accumulators -
        # ``loss_book`` [E, 5, G] by cause (LOSS_ORDER) and ``diet_book``
        # [E, G, G] (predator, prey) over every group that eats, the NDM
        # grazers included. Training never sets it, so its graph is the
        # one it always was.
        self.diagnostics = bool(diagnostics)
        if self.diagnostics:
            buffer("loss_book", (self.E, len(self.LOSS_ORDER), model.G), model.wide)
            # Section 245: an open pool's import (the export is a loss row).
            buffer("import_book", (self.E, model.G), model.wide)
            buffer("diet_book", (self.E, model.G, model.G), model.wide)
            # Section 279: gamete energy shed per world and DM (MJ).
            buffer("gamete_book", (self.E, model.D), model.wide)
            # Section 370: growth, recruits and the rest of the budget
            # (loss_accounting.FLOW_BOOKS, one row each).
            buffer("flow_book", (self.E, len(FLOW_BOOKS), model.G), model.wide)
        self.local_min_energy = (
            model.local_min_energy(self.local_reward.min_energy_factor)
            if self.local_reward is not None else None)
        self.weights, self.biases = bank.pack([
            w[None].expand(candidates, -1).clone() for w in bank.flat_weights()])
        if self.n_frames > 1:
            first = self.weights[0]
            self.folded = torch.zeros((*first.shape[:3], self.n_frames * first.shape[3]),
                                      dtype=first.dtype, device=first.device)
            self._fold()
        self._execute_tick = self._tick
        if execution.startswith("compile"):
            # Graph ownership is explicit here. Avoid nesting Inductor's
            # automatic graph pools inside the manual CUDA captures below.
            self._execute_tick = torch.compile(self._tick, fullgraph=True, dynamic=False,
                                               options={"triton.cudagraphs": False})

    def set_weights(self, packed):
        for destination, source in zip(self.weights + self.biases, packed[0] + packed[1]):
            destination.copy_(source)
        if self.n_frames > 1:
            self._fold()

    def frame_probabilities(self, grouped, biomass, temperature):
        """Section 312: the frame-averaged action distribution [E, D, A, C].

        ``grouped`` [candidates, D, worlds*cells, F] are the normalised
        world-frame observations. Every frame's logits (one folded first
        layer), the moves back in the world frame (world move w takes the
        frame's logit g^-1(w)), the masked softmax per frame and its mean."""
        m, n = self.model, self.n_frames
        frames = self.bank.forward_frames(grouped, self.folded, self.weights, self.biases, n)
        frames = frames.reshape(self.candidates, m.D, n, self.worlds, m.C, m.A)
        frames = frames.permute(2, 0, 3, 1, 4, 5).reshape(n, self.E, m.D, m.C, m.A)
        moves = torch.gather(frames[..., :4], 4,
                             self.frame_moves[:, None, None, None, :].expand(n, self.E, m.D, m.C, 4))
        frames = torch.cat((moves, frames[..., 4:]), dim=4)
        return m.masked_probabilities(frames, biomass, temperature).mean(0)

    def _fold(self):
        """Section 312: refresh the folded first layer (in place, so a
        captured graph keeps reading it) after the weights change."""
        self.bank.fold_first_layer(self.weights[0], self.frame_fold, out=self.folded)

    def reset(self, biomass, reserve, keys, ticks, mean, var, temperature,
              light_start=None, impacts=None, impact_obs=None, hidden=None,
              juvenile=None, climate=None):
        """Load a batch of worlds; ``impacts`` is ``(loss_rate, cost)``
        ([E, G, C], [E, D, C]) from ``TensorEcosystem.impact_fields`` and ``impact_obs``
        [E, n_obs_imp, C] from ``impact_observations`` (zero if None).
        ``hidden`` [E, G, C] carries the last tick's hide fractions over
        from a warm-up (section 200); None starts with nothing hidden.
        ``juvenile`` [E, G, C] is the juvenile state of a warmed-up world;
        None starts every staged group at its start share (stages.py).
        ``climate`` (section 403) is ``(shift [E], outside [E, G])``, either
        None; None = shift 0 and scale 1 (the model's climate)."""
        if ticks < 1:
            raise ValueError("Rollouts must contain at least one tick")
        if self.model.has_impacts:
            if impacts is None:
                self.impact_loss.zero_()
                self.impact_cost.zero_()
            else:
                self.impact_loss.copy_(impacts[0])
                self.impact_cost.copy_(impacts[1])
        elif impacts is not None:
            raise ValueError("impacts given but no DM has an impact table")
        if self.model.n_obs_imp:
            if impact_obs is None:
                self.impact_obs.zero_()
            else:
                self.impact_obs.copy_(impact_obs)
        elif impact_obs is not None:
            raise ValueError("impact_obs given but no impact is observable")
        shift, outside = climate if climate is not None else (None, None)
        if self.climate_shift_on:
            if shift is None:
                self.climate_shift.zero_()
            else:
                self.climate_shift.copy_(shift)
        elif shift is not None and bool((shift != 0).any()):
            raise ValueError("a temperature shift given but nothing in the model depends on it")
        if self.outside_scale_on:
            if outside is None:
                self.outside_scale.fill_(1.0)
            else:
                self.outside_scale.copy_(outside)
        elif outside is not None:
            raise ValueError("an outside scale given but no group has an outside density")
        if light_start is None:
            self.light_start.fill_(self.model.light_fixed_start)
        else:
            self.light_start.copy_(light_start)
        self.biomass.copy_(biomass)
        self.reserve.copy_(reserve)
        if self.model.stages_on:
            self.juvenile.copy_(juvenile if juvenile is not None
                                else self.model.initial_juvenile(biomass, self.light_start))
        elif juvenile is not None:
            raise ValueError("juvenile given but no group has a juvenile_stage")
        self.keys.copy_(keys)
        self.tick.zero_()
        self.horizon.fill_(ticks)
        self.temperature.copy_(temperature)
        if self.n_frames > 1 and mean is not None:
            # Section 312: the averaged policy is exact only with symmetric
            # statistics; pooling is a no-op on statistics already pooled.
            pooled = orientation_module.pool_stats(mean.detach().cpu().double().numpy(),
                                                   var.detach().cpu().double().numpy(),
                                                   self.frame_quads)
            mean = torch.as_tensor(pooled[0], dtype=self.obs_mean.dtype, device=self.obs_mean.device)
            var = torch.as_tensor(pooled[1], dtype=self.obs_var.dtype, device=self.obs_var.device)
        self.obs_mean.copy_(mean)
        self.obs_var.copy_(var)
        for value in (self.hidden, self.log_energy, self.biomass_sum, self.reserve_sum,
                      self.obs_sum, self.obs_sumsq, self.action_sum, self.active_ticks):
            value.zero_()
        if self.diagnostics:
            self.loss_book.zero_()
            self.import_book.zero_()
            self.diet_book.zero_()
            self.gamete_book.zero_()
            self.flow_book.zero_()
        if hidden is not None:
            self.hidden.copy_(hidden)
        self.b0.copy_(biomass[:, self.model.dm_index].sum(-1).to(self.wide))
        self.r0.copy_(reserve[:, self.model.dm_index].sum(-1).to(self.wide))
        self.e0.copy_(self.b0 * self.model.energy_content[:, self.model.dm_index].to(self.wide) + self.r0)
        self.epsilon.copy_((1e-6 * self.e0).clamp_min(1e-9))
        if getattr(self.model, "ledger_on", False):
            start = torch.stack((self.b0, self.r0, self.e0))
            self.ledger_prev.copy_(start)
            self.ledger_index.copy_(start)
        self.survived.fill_(ticks)
        for value in (self.failed, self.valid_ticks, self.stability_sum,
                      self.local_sum, self.local_occupied):
            value.zero_()

    @property
    def occupancy(self):
        """Mean participating cells per tick, per world and DM (diagnostic)."""
        return self.local_occupied / self.horizon.clamp_min(1)

    @property
    def observed_ticks(self):
        """Ticks each world contributed observations for.

        Derived rather than accumulated: a world is alive at the start of a
        tick until it breaches, so it observes its valid ticks plus the single
        failing tick. Counting it inside ``_tick`` would have to read
        ``failed`` in the same traced graph that updates it, and a compiled
        graph then reads the already updated flag and loses the failing tick.
        """
        if self.population_stability is None:
            return self.horizon.reshape(1).expand(self.E)
        return self.valid_ticks + self.failed.long()

    def _tick(self):
        m = self.model
        if self.population_stability is not None:
            alive = ~self.failed
        # Observation and predation read the same year tick: the tick
        # counter only advances at the end of ``_tick``.
        light = m.light_index(self.light_start, self.tick)
        obs = m.observations(self.biomass, self.reserve, self.hidden, light,
                             self.impact_obs if m.n_obs_imp else None,
                             self.juvenile if m.stages_on else None,
                             tick=self.tick, keys=self.keys,
                             climate_shift=self.climate_shift if self.climate_shift_on else None)
        if self.normalize:
            raw = obs.to(self.wide)
            if self.population_stability is not None:
                raw = torch.where(alive[:, None, None, None], raw, 0.0)
            self.obs_sum.add_(raw.sum(2))
            self.obs_sumsq.add_((raw * raw).sum(2))
            obs = ((obs - self.obs_mean[None, :, None]) /
                   self.obs_var.clamp_min(1e-2).sqrt()[None, :, None]).clamp(-10, 10)
        grouped = obs.reshape(self.candidates, self.worlds, m.D, m.C, m.F)
        grouped = grouped.permute(0, 2, 1, 3, 4).reshape(self.candidates, m.D, self.worlds * m.C, m.F)
        if self.n_frames > 1:
            probs = self.frame_probabilities(grouped, self.biomass, self.temperature)
            actions, forage = m.action_probabilities(None, self.biomass, self.temperature,
                                                     forage=True, probs=probs,
                                                     keys=self.keys, tick=self.tick)
        else:
            logits = self.bank.forward(grouped, self.weights, self.biases)
            logits = logits.reshape(self.candidates, m.D, self.worlds, m.C, m.A)
            logits = logits.permute(0, 2, 1, 3, 4).reshape(self.E, m.D, m.C, m.A)
            actions, forage = m.action_probabilities(logits, self.biomass, self.temperature,
                                                     forage=True, keys=self.keys, tick=self.tick)
        statistics, active = m.action_statistics(self.biomass, actions)
        if self.population_stability is not None:
            statistics = torch.where(alive[:, None, None], statistics, 0.0)
            active = torch.where(alive[:, None], active, 0)
        self.action_sum.add_(statistics)
        self.active_ticks.add_(active)
        if m.has_seeding:
            noise = uniform(fold_in(self.keys, self.tick), (m.G, m.C), 601)
            multiplier = torch.pow(10.0, 2.0 * noise - 1.0)
        else:
            multiplier = torch.zeros_like(self.biomass)
        current_args = {"current_keys": self.keys} if m.currents is not None else {}
        if light is not None:
            current_args["light_index"] = light
        if m.has_impacts:
            current_args["impacts"] = (self.impact_loss, self.impact_cost)
        if m.stages_on:
            current_args["juvenile"] = self.juvenile
        if forage is not None:
            # Section 276: the moving share's foraging shares.
            current_args["forage"] = forage
        if self.climate_shift_on or self.outside_scale_on:
            # Section 403: this world's own climate.
            current_args["climate"] = (self.climate_shift if self.climate_shift_on else None,
                                       self.outside_scale if self.outside_scale_on else None)
        record = {} if (self.diagnostics or m.ledger_on) else None
        if record is not None:
            current_args["record"] = record
        if self.local_reward is not None:
            out = m.step(self.biomass, self.reserve, actions, self.tick, multiplier,
                         track_source=True, **current_args)
            b, r, hidden, local = out[0], out[1], out[2], out[5]
            self._accumulate_local_reward(*local)
        else:
            out = m.step(self.biomass, self.reserve, actions,
                         self.tick, multiplier, **current_args)
            b, r, hidden = out[0], out[1], out[2]
        juvenile = out[-1] if m.stages_on else None
        if self.diagnostics:
            self._book_diagnostics(record)
        totals_b, totals_r = b.sum(-1).to(self.wide), r.sum(-1).to(self.wide)
        bd, rd = totals_b[:, m.dm_index], totals_r[:, m.dm_index]
        energy = bd * m.energy_content[:, m.dm_index].to(self.wide) + rd
        if m.ledger_on:
            # Section 246: take the migration out of what the reward sees
            # (multiplicative indices, so they stay positive).
            now = torch.stack((bd, rd, energy))
            exchange = torch.stack([record[k][:, m.dm_index].to(self.wide) for k in
                                    ("exchange_biomass", "exchange_reserve", "exchange_energy")])
            ratio = torch.where(self.ledger_prev > 0,
                                (now - exchange) / self.ledger_prev.clamp_min(1e-30), 1.0)
            index = torch.where(m.ledger_rows[None], self.ledger_index * ratio, now)
            self.ledger_prev.copy_(now)
            self.ledger_index.copy_(index)
            bd, rd, energy = index[0], index[1], index[2]
            totals_b = totals_b.index_copy(1, m.dm_index, bd)
            totals_r = totals_r.index_copy(1, m.dm_index, rd)
        if self.population_stability is not None:
            c = self.population_stability
            present = self.b0 > 0
            ratio = torch.where(present, bd / self.b0.clamp_min(1e-30), 1.0)
            breach = (present & ((ratio < c.lower) | (ratio >= c.upper))).any(-1)
            breach = breach | (~torch.isfinite(energy) | ~torch.isfinite(bd) | (energy < 0)).any(-1)
            valid = alive & ~breach
            low = ((c.warning_lower - ratio) / (c.warning_lower - c.lower)).clamp(0, 1)
            high = ((ratio - c.warning_upper) / (c.upper - c.warning_upper)).clamp(0, 1)
            warning = torch.where(present, torch.maximum(low, high), 0.0).amax(-1)
            base = torch.log((energy + self.epsilon) / (self.e0 + self.epsilon))
            tick_reward = base.clamp(c.energy_floor, c.energy_cap) - warning[:, None]
            self.stability_sum.add_(torch.where(valid[:, None], tick_reward, 0.0))
            self.valid_ticks.add_(valid)
            # Absorb failed worlds: no subsequent state, normalization, or
            # action-statistic changes. Fixed GPU graph shapes are retained.
            b = torch.where(alive[:, None, None], b, self.biomass)
            r = torch.where(alive[:, None, None], r, self.reserve)
            hidden = torch.where(alive[:, None, None], hidden, self.hidden)
            if juvenile is not None:
                juvenile = torch.where(alive[:, None, None], juvenile, self.juvenile)
            totals_b, totals_r = b.sum(-1).to(self.wide), r.sum(-1).to(self.wide)
            # Update the flag only after the last use of ``alive``: a compiled
            # graph may fuse ``~failed`` into a later kernel, which would then
            # read the already mutated buffer and drop the failing tick from
            # ``observed_ticks`` (the observation-normalisation sample count).
            self.failed.logical_or_(breach)
        self.log_energy.add_(torch.log((energy + self.epsilon) / (self.e0 + self.epsilon)))
        self.biomass_sum.add_(totals_b)
        self.reserve_sum.add_(totals_r)
        died = (self.survived == self.horizon) & (bd < self.survival_threshold * self.b0)
        self.survived.copy_(torch.where(died, self.tick, self.survived))
        self.biomass.copy_(b)
        self.reserve.copy_(r)
        self.hidden.copy_(hidden)
        if juvenile is not None:
            self.juvenile.copy_(juvenile)
        self.tick.add_(1)

    def _book_diagnostics(self, record):
        """Add one tick of ``TensorEcosystem.step``'s ``record`` to the books."""
        m = self.model
        intake = record["intake"].to(self.wide)                      # [E, D, G]
        diet = torch.zeros_like(self.diet_book)
        diet[:, m.dm_index] = intake
        for entry, total in zip(m.ndm_grazers, record.get("grazing") or ()):
            diet[:, entry["g"], entry["p"]] += total.to(self.wide)
        self.diet_book.add_(diet)
        rows = {"starvation": record["starvation"], "predation": diet.sum(1),
                "natural": record["natural"]}
        if "impact" in record:
            rows["impact"] = record["impact"]
        if "exchange" in record:
            rows["exchange"] = record["exchange"]
            self.import_book.add_(record["import"].to(self.wide))
        for k, name in enumerate(self.LOSS_ORDER):
            if name in rows:
                self.loss_book[:, k].add_(rows[name].to(self.wide))
        if "gamete" in record:
            self.gamete_book.add_(record["gamete"].to(self.wide))
        for k, (name, _attr) in enumerate(FLOW_BOOKS):
            if name in record:
                self.flow_book[:, k].add_(record[name].to(self.wide))

    def _accumulate_local_reward(self, start, tracked, frac_in):
        """Aggregate this tick's per-cell ratios into ``local_sum``.

        ``A`` is scaled by ``frac_in`` so outflow the tracker cannot
        follow (across the grid border) leaves the denominator instead of
        counting as a loss, and only cells that held a viable population
        at the start of the tick take part. Float64 throughout: the raw
        quotient of two float32 energies is the one place where the
        reference and this engine would otherwise disagree visibly.
        """
        config = self.local_reward
        a = start.to(self.wide)
        a_eff = a * frac_in.to(self.wide)
        active = (a >= self.local_min_energy) & (a_eff > 0.0)
        ratio = torch.where(active, tracked.to(self.wide) / a_eff.clamp_min(torch.finfo(a_eff.dtype).tiny), 1.0)
        ratio = ratio.clamp(config.clip_lo, config.clip_hi)
        term = ratio.log() if config.metric == "log" else ratio
        if config.theta == 0.0:
            weight = active.to(self.wide)
        else:
            weight = torch.where(active, a_eff.clamp_min(0.0).pow(config.theta), 0.0)
        weighted = (weight * term).sum(-1)
        if config.norm == "mean":
            total = weight.sum(-1)
            weighted = torch.where(total > 0.0, weighted / total.clamp_min(1e-300), 0.0)
        elif config.norm == "grid":
            # Constant denominator (the cell count), so the cell count is
            # orthogonal to the fitness instead of being a gradient in
            # either direction. Static python scalar: the tick still
            # traces as one fixed-shape graph.
            weighted = weighted / float(self.model.C)
        self.local_sum.add_(weighted)
        self.local_occupied.add_(active.to(self.wide).sum(-1))

    @torch.no_grad()
    def prepare(self):
        if self.prepared:
            return
        snapshot = [v.clone() for v in self.state_buffers]
        if self.model.device.type == "cuda":
            with torch.cuda.device(self.model.device):
                stream = torch.cuda.Stream(device=self.model.device)
                stream.wait_stream(torch.cuda.current_stream(self.model.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._execute_tick()
                torch.cuda.current_stream(self.model.device).wait_stream(stream)
                if "graph" in self.execution:
                    for length in sorted({1, self.graph_ticks}):
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            for _ in range(length):
                                self._execute_tick()
                        self.graphs[length] = graph
                torch.cuda.current_stream(self.model.device).wait_stream(stream)
        elif self.execution == "compile":
            self._execute_tick()
        for value, saved in zip(self.state_buffers, snapshot):
            value.copy_(saved)
        self.prepared = True

    @torch.no_grad()
    def run(self, ticks):
        self.prepare()
        check = stop_check()
        if check is not None:
            self._run_stoppable(ticks, check)
        elif self.graphs:
            blocks, remainder = divmod(ticks, self.graph_ticks)
            for _ in range(blocks):
                self.graphs[self.graph_ticks].replay()
            for _ in range(remainder):
                self.graphs[1].replay()
        else:
            for _ in range(ticks):
                self._execute_tick()

    def _run_stoppable(self, ticks, check):
        """``run`` with a stop check between blocks of ``graph_ticks`` ticks.

        The rollout is queued without host syncs, so a stop flag read only
        after it (or a signal handler waiting on a blocking readback)
        lands after the whole update. Here the host keeps one block in
        flight: it queues block i, waits for block i - 1 and then reads the
        check, so the GPU stays busy and a stop is seen within about two
        blocks. Raises ``StopRequested``; the runner's state is then
        mid-rollout and only fit to be discarded.
        """
        blocks, remainder = divmod(ticks, self.graph_ticks)
        sizes = [self.graph_ticks] * blocks + ([remainder] if remainder else [])
        pending = None
        for size in sizes:
            if self.graphs:
                if size == self.graph_ticks:
                    self.graphs[size].replay()
                else:
                    for _ in range(size):
                        self.graphs[1].replay()
            else:
                for _ in range(size):
                    self._execute_tick()
            event = _block_event(self.model.device)
            if pending is not None:
                pending.synchronize()
            pending = event
            if check():
                raise StopRequested

    def results(self, ticks):
        m = self.model
        if self.local_reward is not None:
            # Already a per-tick aggregate, so integral_reward does not
            # apply; the fitness is its mean over the rollout.
            reward = self.local_sum / ticks
            action = self.action_sum / self.active_ticks.clamp_min(1)[:, :, None]
            return reward, action
        if self.population_stability is not None:
            tail = (ticks - self.valid_ticks)[:, None]
            reward = (self.stability_sum + tail * self.population_stability.failure_reward) / ticks
            action = self.action_sum / self.active_ticks.clamp_min(1)[:, :, None]
            return reward, action
        if self.integral_reward:
            b = self.biomass_sum[:, m.dm_index] / ticks
            r = self.reserve_sum[:, m.dm_index] / ticks
            log_energy = self.log_energy / ticks
        else:
            b = self.biomass[:, m.dm_index].sum(-1).to(self.wide)
            r = self.reserve[:, m.dm_index].sum(-1).to(self.wide)
            energy = b * m.energy_content[:, m.dm_index].to(self.wide) + r
            if m.ledger_on:
                b = torch.where(m.ledger_rows, self.ledger_index[0], b)
                r = torch.where(m.ledger_rows, self.ledger_index[1], r)
                energy = torch.where(m.ledger_rows, self.ledger_index[2], energy)
            log_energy = torch.log((energy + self.epsilon) / (self.e0 + self.epsilon))
        if self.legacy_reward:
            eps_b, eps_r = (1e-6 * self.b0).clamp_min(1e-9), (1e-6 * self.r0).clamp_min(1e-9)
            reward = (self.alpha * torch.log((b + eps_b) / (self.b0 + eps_b)) +
                      self.beta * torch.log((r + eps_r) / (self.r0 + eps_r)) +
                      self.survival_bonus * self.survived / ticks)
        else:
            reward = log_energy
        action = self.action_sum / self.active_ticks.clamp_min(1)[:, :, None]
        return reward, action

    def snapshot(self, index=0):
        """Explicit, occasional host boundary; never called during training."""
        shape = (self.model.G, self.model.H, self.model.W)
        out = {"biomass": self.biomass[index].reshape(shape).cpu().numpy().copy(),
               "reserve": self.reserve[index].reshape(shape).cpu().numpy().copy()}
        if self.model.stages_on:
            out["juvenile"] = self.juvenile[index].reshape(shape).cpu().numpy().copy()
        return out

    def close(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        self.graphs.clear()
        # Break the bound-method/compiled-closure reference cycle so old graph
        # pools can be released before allocating a larger world batch.
        self._execute_tick = None
