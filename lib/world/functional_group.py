import numpy as np

from lib.world.energy_balance import appetite_form, growth_cost

# Attack choice of a decision maker under shared handling, per FG via
# ``attack_choice`` (section 265):
#   learned  p_j = eat_j / max_k eat_k from the policy's eat shares
#            (section 242; default).
#   fixed    p_j = 1 on every prey of its menu: it attacks every prey it
#            meets, and the eat shares set only the foraging time
#            T = sum_j eat_j. Field gadoid diets track what the fish meet
#            (research_notes/"Vitlingens uteblivna predation").
ATTACK_CHOICE_FORMS = ("learned", "fixed")


def attack_choice_form(species_def):
    """The FG's attack choice, ``learned`` (default) or ``fixed``."""
    raw = (species_def or {}).get("attack_choice")
    if raw in (None, ""):
        return "learned"
    form = str(raw).strip().lower()
    if form not in ATTACK_CHOICE_FORMS:
        raise ValueError(
            f"attack_choice must be one of {ATTACK_CHOICE_FORMS}, got {raw!r}")
    return form

class FunctionalGroup:
    def __init__(self, group_id, params):
        self.group_id = group_id
        self.params = params
        
        # State variables (matrices)
        self.biomass = None  # B_X(c)
        self.energy_reserve = None  # R_X(c) = B_X(c) * E_X(c)
        self.temp_energy_gains = None # Intermediate predation gains
        # Juvenile biomass J inside ``biomass`` for a group with a
        # ``juvenile_stage`` (ecosystem_env/stages.py); None otherwise.
        self.juvenile = None
        
        # Metadata from params
        self.is_decision_maker = params.get('is_decision_maker', False)
        # Share of the current field this group is carried by: 0 anchors
        # it completely, 1 lets it drift with the full flow, and the
        # values between scale flux and energy together. Any group can
        # respond, decision makers included - a swimmer that drifts is
        # advected on top of the move its policy chose. The DEFAULT
        # reproduces the rule that predated the per-group flag, where
        # only non decision makers were advected, so a library written
        # before this option behaves exactly as it did.
        response = params.get('current_response')
        if response is None:
            response = 0.0 if self.is_decision_maker else 1.0
        self.current_response = float(response)
        if not np.isfinite(self.current_response) or not 0 <= self.current_response <= 1:
            raise ValueError("current_response must be finite and between 0 and 1")
        self.max_energy_reserve = params.get('max_energy_reserve', 1000.0)  # ME_X
        self.resting_metabolism = params.get('resting_metabolism', 0.0)  # Rest_X
        self.growth_rate = params.get('growth_rate', 0.0)  # MG_X
        # Starvation catabolism rate when q_x < 0. Kept separate from
        # growth_rate because biomass gain and starvation loss can operate
        # on different time scales.
        self.starve_rate = float(params.get('starve_rate', 0.0) or 0.0)
        # Visibility floor for rest/hide: with floor=f, the effective visible
        # fraction is 1 - rest * (1 - f), so a fully resting FG still exposes
        # f of its biomass per tick.
        self.visibility_floor = float(params.get('visibility_floor', 0.0) or 0.0)
        if self.visibility_floor < 0.0:
            self.visibility_floor = 0.0
        elif self.visibility_floor > 1.0:
            self.visibility_floor = 1.0
        # Beddington-DeAngelis predator interference w_X [1/ton]. Adds
        # w_X * B_X(c) to the functional response denominator, so intake
        # per unit predator falls as the predator packs into a cell:
        #     f = a*B_prey / (1 + a*h*B_prey + w*B_pred)
        # 0 = no interference, i.e. exactly the Holling response.
        self.interference = float(params.get('interference', 0.0) or 0.0)
        if self.interference < 0.0:
            self.interference = 0.0
        # Density-independent natural mortality per tick.
        self.natural_mortality = float(params.get('natural_mortality', 0.0))
        # Recolonisation floor for non-decision makers: fraction of
        # max_carrying_capacity added per tick in every cell.
        self.seed_rate = float(params.get('seed_rate', 0.0))
        # u_X: maintenance level. The relative energy fill ratio s_X required
        # to break even (q_X = s_X - u_X = 0). Below u_X the population
        # shrinks; above it, it grows. Method.pdf §6.
        self.maintenance_level = float(params.get('maintenance_level', 0.0))
        # Appetite form (section 240): ``gate`` or ``reserve_room``.
        self.appetite = appetite_form(params)
        # Section 265: attack probabilities learned or fixed at 1.
        self.attack_choice = attack_choice_form(params)
        # Section 241: J dissipated per J deposited by the growth branch.
        self.growth_cost = growth_cost(params)
        self.speed = params.get('movement_speed', 0.0)  # V_X
        # Minimum biomass (per cell) required to split via movement actions.
        # YAML/GUI value is in kg; internal biomass units are tonnes, so
        # convert kg -> tonnes here at the input boundary.
        # 0 = continuous biomass (no threshold).
        self.min_split_biomass = float(params.get('min_split_biomass', 0.0)) / 1000.0
        # Spawn floor in units (section 272): every spawned cell holds at
        # least spawn_floor_units * min_split_biomass (zero-or-floor in the
        # allocator, both engines). Start/training geometry, not biology.
        self.spawn_floor_units = float(params.get('spawn_floor_units', 5.0) or 0.0)
        if self.spawn_floor_units < 0.0:
            raise ValueError(f"{group_id}: spawn_floor_units must be >= 0")
        # Per-cell extinction threshold: cells with biomass below
        # extinction_threshold_factor * min_split_biomass are cleared and
        # recorded in starvation diagnostics. A value of 0 disables the
        # threshold; no threshold applies when min_split_biomass is 0.
        self.extinction_threshold_factor = float(
            params.get('extinction_threshold_factor', 0.5) or 0.0)
        if self.extinction_threshold_factor < 0.0:
            self.extinction_threshold_factor = 0.0
        # Section 207: per-cell carrying capacity (t/km2, the shape of the
        # biomass) and today's equilibrium start pattern, set by the loader
        # from the depth habitat (lib/world/habitat.py). None = the scalar
        # max_carrying_capacity everywhere / no equilibrium spawn.
        self.capacity_map = None
        self.equilibrium_map = None
        # Section 223.12: benthic refuge with exchange (non decision makers
        # only; lib/environments/ecosystem_env/refuge.py). exposed_share phi
        # is the accessible part's equilibrium share of the biomass, held
        # in the energy_reserve slot; refuge_exchange_rate k per tick.
        share = params.get('exposed_share')
        self.exposed_share = None
        if share is not None and not self.is_decision_maker:
            share = float(share)
            if not 0.0 < share < 1.0:
                raise ValueError(f"{group_id}: exposed_share must be in (0, 1)")
            self.exposed_share = share
        self.refuge_exchange_rate = float(params.get('refuge_exchange_rate', 0.0) or 0.0)
        if self.refuge_exchange_rate < 0.0:
            raise ValueError(f"{group_id}: refuge_exchange_rate must be >= 0")
        # Section 245: an open pool (outside density, exchange rate k per
        # tick, monthly season; ecosystem_env/open_pool.py). The loader sets
        # outside_weight_map (the depth shape, equal-cell mean 1).
        from lib.environments.ecosystem_env import open_pool
        self.open_pool = open_pool.parse(params, group_id)
        if self.open_pool is not None and self.exposed_share is not None:
            raise ValueError(f"{group_id}: an open pool cannot also be a refuge")
        self.outside_weight_map = None
        # Section 349: a migrating DM's import shape by bed depth (equal-cell
        # mean 1) and its descend-only move mask (4, H, W); set by the loader.
        self.outside_entry_weight_map = None
        self.descend_move_mask = None
        # Section 295: the monthly layouts of ``outside_depth_season``
        # (12, H, W), set by the loader; None = the annual shape all year.
        self.outside_weight_months = None
        # Section 295: the prey's energy content by month (12 factors, mean
        # ~1) on the predators' gain and handling time; None = constant.
        from lib.environments.ecosystem_env import prey_energy
        self.energy_season = prey_energy.parse(params, group_id)
        # Section 270: a staged DM's recruit import shape by bed depth
        # (equal-cell mean 1), set by the loader; None = uniform.
        self.recruit_weight_map = None
        # Section 311: the bed depth this DM observes (in DEPTH_UNIT_M, set
        # by the loader from simulation_settings.depth_observation); None =
        # no depth slots in its layout.
        self.depth_obs_map = None
        # Section 247: the field reserve fill by month (12 values), the
        # centre of the start reserve; a migrating DM falls back to its
        # arrival fill (the box composite's fat by month).
        self.start_fill = parse_start_fill(params, group_id)
        # Section 274: re-anchored to its start total after a warm-up; set
        # by the loader from ``simulation_settings.warmup.reanchor``.
        self.warmup_reanchor = False
        if self.start_fill is None and self.open_pool is not None and self.open_pool.get("fill"):
            self.start_fill = [float(v) for v in self.open_pool["fill"]]

    def start_fill_centre(self, start_day=None):
        """The start fill on a 0-based day of the year (``start_fill``,
        interpolated between mid-months), its annual mean without a day,
        or None without a table (section 247)."""
        if self.start_fill is None:
            return None
        if start_day is None:
            return float(np.mean(self.start_fill))
        from lib.world import daylight
        return float(daylight.monthly_value(self.start_fill, float(start_day)))

    def initialize_state(self, shape, initial_biomass=None, initial_energy_ratio=0.7,
                         randomize_energy=False, rng=None, start_day=None):
        if initial_biomass is not None:
            self.biomass = initial_biomass.copy()
        else:
            self.biomass = np.zeros(shape)

        centre = self.start_fill_centre(start_day)
        if centre is not None:
            # Section 247: the field fill on the start day; training draws
            # s(0) ~ U[c - 0.3, c + 0.3] clipped (observation support),
            # inference starts at c. Same draw as the u-centred path.
            if randomize_energy:
                if rng is not None and hasattr(rng, "random"):
                    u = rng.random(shape)
                else:
                    u = np.random.rand(*shape)
                lo, hi = max(0.0, centre - 0.3), min(1.0, centre + 0.3)
                energy_per_ton = (lo + (hi - lo) * u) * self.max_energy_reserve
            else:
                energy_per_ton = np.full(shape, centre * self.max_energy_reserve)
        elif randomize_energy:
            # s_X(0) ~ Uniform[u_X - w, u_X + w] per cell, clippad till
            # [0, 1]. Centrerad på maintenance-nivån u_X så att
            # E[q_X(0)] = s_X(0) - u_X ≈ 0 (break-even) — det neutraliserar
            # ARS-bias från miljö-drift vid t=0 utan att smalna av
            # observationsstödet i s_X-dimensionen (som den gamla
            # *0.6-skalningen gjorde när u_X != 0.3). w = 0.3 ger ett
            # brett, symmetriskt stöd kring u_X. Per-FG: använder
            # self.maintenance_level så formeln auto-anpassar sig om
            # olika FGs får olika u_X.
            if rng is not None and hasattr(rng, "random"):
                u = rng.random(shape)
            else:
                u = np.random.rand(*shape)
            w = 0.3
            lo = max(0.0, float(self.maintenance_level) - w)
            hi = min(1.0, float(self.maintenance_level) + w)
            ratios = lo + (hi - lo) * u
            energy_per_ton = ratios * self.max_energy_reserve
        else:
            # E_X(c) = ratio * ME_X (uniform across the grid).
            energy_per_ton = np.full(shape, initial_energy_ratio * self.max_energy_reserve)
        self.energy_reserve = self.biomass * energy_per_ton
        if self.exposed_share is not None:
            # The accessible part starts at its equilibrium share.
            self.energy_reserve = self.biomass * self.exposed_share
        self.temp_energy_gains = np.zeros(shape)

    @property
    def energy_level(self):
        """s_X(c) = E_X(c) / ME_X"""
        if self.biomass is None or self.max_energy_reserve == 0: 
            return np.zeros_like(self.biomass) if self.biomass is not None else None
        # Use np.divide with where to avoid warnings
        e_x = np.divide(self.energy_reserve, self.biomass, out=np.zeros_like(self.biomass), where=self.biomass > 1e-9)
        return e_x / self.max_energy_reserve

    def get_hunger(self):
        """h_X = min(1, max(0, (1 - s_X) / (1 - u_X))) (section 133), or 1
        with the ``reserve_room`` appetite (section 240).

        Full appetite up to the maintenance level, linear to zero at a
        full reserve. Same formula as ``lib.world.energy_balance.hunger_at``,
        so the GUI sanity gate and tests/test_energy_balance_gate.py
        evaluate the realized intake exactly as the runtime does.
        """
        s_x = self.energy_level
        if self.appetite == "reserve_room":
            # Section 240: full appetite; predation caps the intake at the
            # room left in the reserve.
            return np.ones_like(s_x)
        u = float(self.maintenance_level or 0.0)
        if u >= 1.0:
            return np.zeros_like(s_x)
        return np.clip((1.0 - s_x) / (1.0 - u), 0.0, 1.0)


START_FILL_KEY = "start_fill"


def parse_start_fill(params, group_id=""):
    """``start_fill``: 12 monthly reserve fills in [0, 1] of a decision
    maker (section 247), or None."""
    value = params.get(START_FILL_KEY)
    if value is None:
        return None
    if not params.get("is_decision_maker", False):
        raise ValueError(f"{group_id}: {START_FILL_KEY} is for decision makers only (section 247)")
    try:
        fills = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError(f"{group_id}: {START_FILL_KEY} must be 12 numbers") from None
    if len(fills) != 12 or not all(0.0 <= v <= 1.0 for v in fills):
        raise ValueError(f"{group_id}: {START_FILL_KEY} must be 12 fills in [0, 1] (section 247)")
    return fills
