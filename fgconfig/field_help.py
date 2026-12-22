"""Hover help for the FG editor's input fields.

``FIELD_HELP`` maps a field key to a text that explains what the value
does in the simulated ecosystem: the mechanism (formula where there is
one), its units and what 0 / empty mean, the ecological reading, and
what else it switches or invalidates. ``Tooltip`` shows such a text in
a small borderless window while the pointer rests on a widget.

Keys are the library/manifest parameter names where one exists
(``max_energy_reserve``, matrix ``data_key``s, spawn parameter keys);
fields that have no single parameter name get a descriptive key
(``ref_grid``, ``impact_observable``, ...). A key that differs in
meaning between decision makers and non decision makers has an
``ndm:`` variant.
"""

import tkinter as tk


class Tooltip:
    """A delayed hover tooltip bound to one widget.

    Only one tooltip is visible at a time (``_active``). The tip hides on
    leave, on any click and - via ``hide_active`` - when the surrounding
    canvas scrolls, so it never floats over content that moved.
    """

    DELAY_MS = 500
    WRAP_PX = 460
    _active = None

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text  # str, or a zero-argument callable returning str
        self._after_id = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._cancel, add="+")
        widget.bind("<ButtonPress>", self._cancel, add="+")
        widget.bind("<Destroy>", self._cancel, add="+")

    @classmethod
    def hide_active(cls, *_args):
        if cls._active is not None:
            cls._active._cancel()

    def _resolve_text(self):
        text = self.text() if callable(self.text) else self.text
        return (text or "").strip()

    def _schedule(self, _event=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(self.DELAY_MS, self._show)
        except tk.TclError:
            self._after_id = None

    def _cancel(self, _event=None):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None
        if Tooltip._active is self:
            Tooltip._active = None

    def _show(self):
        self._after_id = None
        text = self._resolve_text()
        if not text:
            return
        try:
            if not self.widget.winfo_exists():
                return
        except tk.TclError:
            return
        Tooltip.hide_active()
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        try:
            tip.wm_attributes("-topmost", True)
        except tk.TclError:
            pass
        tk.Label(tip, text=text, justify="left", wraplength=self.WRAP_PX,
                 background="#ffffe8", foreground="#202020",
                 relief="solid", borderwidth=1, padx=8, pady=6).pack()
        tip.update_idletasks()
        # Below-right of the pointer, kept on screen.
        x = self.widget.winfo_pointerx() + 16
        y = self.widget.winfo_pointery() + 18
        w, h = tip.winfo_reqwidth(), tip.winfo_reqheight()
        sw, sh = tip.winfo_screenwidth(), tip.winfo_screenheight()
        if x + w > sw - 4:
            x = max(4, sw - w - 4)
        if y + h > sh - 4:
            y = max(4, self.widget.winfo_pointery() - h - 12)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip
        Tooltip._active = self


def help_text(key):
    """The help text for ``key`` (empty if the key has none)."""
    return FIELD_HELP.get(key, "")


def attach_help(widgets, key=None, *, text=None, prefix=None):
    """Bind the help for ``key`` (or an explicit ``text``) to ``widgets``.

    ``widgets`` is one widget or an iterable of them. ``prefix`` may be a
    string or a zero-argument callable whose result is put above the
    help text (e.g. the predator -> prey pair of a matrix cell). Labels
    get the question-arrow cursor so the user can see help is there.
    """
    body = text if text is not None else help_text(key)
    if not body:
        return
    if prefix is None:
        content = body
    else:
        def content(prefix=prefix, body=body):
            head = prefix() if callable(prefix) else prefix
            return f"{head}\n\n{body}" if head else body
    if isinstance(widgets, (list, tuple)):
        items = widgets
    else:
        items = [widgets]
    for w in items:
        if w is None:
            continue
        Tooltip(w, content)
        if w.winfo_class() in ("TLabel", "Label"):
            try:
                w.configure(cursor="question_arrow")
            except tk.TclError:
                pass


# Abbreviations used below: B = biomass (t/cell), R = energy reserve
# (MJ/cell), ME = Max Energy Reserve, s = R/(B*ME) the reserve fill,
# u = Maintenance Level, DM / NDM = (non) decision maker. "Per tick"
# values are calibrated for the library tick of 6 h; a run with another
# --tick-length converts them in memory.
FIELD_HELP = {
    # ------------------------------------------------------------------
    # Project info
    # ------------------------------------------------------------------
    "project_name": (
        "Name of the project, stored as project_metadata.name in the "
        "project file. Used for display only; it has no effect on the "
        "simulation. The --run-name of train.py, not this name, decides "
        "where results are written."
    ),
    "ref_grid": (
        "Reference grid (cells, X x Y; 1 cell = 1 km2).\n\n"
        "Every biomass total entered in this editor (Initial Total "
        "Biomass Range and the Inference tab's Initial Biomass) and the "
        "Colony spawn's N colonies are meant for a grid of exactly this "
        "size. When a run uses a different grid they are scaled by "
        "(actual cells / reference cells), with a floor of 1 t on the "
        "scaled lower bound, so the biomass DENSITY stays the same.\n\n"
        "Not scaled: carrying capacity (already per cell), Perlin scale "
        "and colony sigma (in cells). Minimum 3 x 3; default 60 x 60."
    ),
    "daylight_enabled": (
        "Daylight calendar (simulation_settings.daylight).\n\n"
        "When on, every tick has a date and a sun elevation computed "
        "from the latitude, and:\n"
        "- predator-prey pairs with a Dark Ratio < 1 hunt with an "
        "attack rate that follows the light (annual mean = the library "
        "value);\n"
        "- producers with a Light Saturation grow with the light in the "
        "mixed layer (needs the Light climate below);\n"
        "- the visual part of exposure-weighted M1 follows the light;\n"
        "- Water temperature becomes possible.\n\n"
        "It also adds one input (the light level) to every decision "
        "maker's policy, so checkpoints trained with the other setting "
        "no longer load: retraining is required."
    ),
    "daylight_latitude": (
        "Latitude of the site in degrees (-90..90, north positive). "
        "Required when the Daylight calendar is on. Sets day length and "
        "sun elevation through the year, and with them the light-"
        "dependent attack rates and producer growth. High latitude = "
        "long summer days and long winter nights."
    ),
    "daylight_start_day": (
        "Day of year (1-365) at which every rollout starts, or "
        "'random'.\n\n"
        "A number starts at that day's midnight. 'random' draws the "
        "start uniformly over the year from the spawn seed, so all "
        "rollouts of one generation share the season while successive "
        "generations see different seasons - the policies then learn "
        "behaviour for the whole year rather than one season."
    ),
    "daylight_inference_start_day": (
        "Day of year (1-365) at which inference worlds and the training "
        "tool's long-run probe start. Empty = the Start day field.\n\n"
        "Training worlds keep the Start day field, so the policies can "
        "still learn the whole year while inference always starts on "
        "the same day. The recorded run begins after the warm-up "
        "(--warmup-days), i.e. on this day plus the warm-up."
    ),
    "light_climate": (
        "The site's underwater light climate, used only by light-limited "
        "producers (an NDM with Light Saturation > 0) when the Daylight "
        "calendar is on. Kd(PAR), the monthly mixed-layer depths and the "
        "monthly cloud transmission must be given together (all three "
        "or none)."
    ),
    "daylight_kd": (
        "Diffuse attenuation coefficient of photosynthetically active "
        "light, Kd(PAR), in 1/m (> 0).\n\n"
        "Light at depth z is I(z) = I0 * exp(-Kd * z); mareld2.yaml "
        "uses 0.29. A higher Kd darkens the "
        "mixed layer and lowers producer growth. Part of the Light "
        "climate (all three fields or none)."
    ),
    "daylight_mixed_layer": (
        "Mixed-layer depth in metres for each month, 12 comma-separated "
        "values Jan..Dec (> 0; mid-month values, interpolated "
        "circularly).\n\n"
        "Phytoplankton are mixed through this layer, so their light-"
        "limited growth is the photosynthesis averaged over 0..z_mix. A "
        "deep winter mixed layer keeps growth low even on bright days; "
        "spring shoaling is what lets the bloom start."
    ),
    "daylight_cloud": (
        "Fraction of clear-sky light that reaches the sea surface, for "
        "each month: 12 comma-separated values Jan..Dec in (0, 1]. "
        "Multiplies the clear-sky PAR from the sun's elevation. Lower "
        "values = cloudier months = less light for producer growth."
    ),
    "temperature_enabled": (
        "Water temperature (simulation_settings.temperature). Needs the "
        "Daylight calendar on, which supplies the date.\n\n"
        "When on, the Resting Metabolism of every decision maker with a "
        "Metabolism Q10 becomes temperature dependent:\n"
        "  RM(t) = RM * Q10 ^ ((T(t) - t_ref) / 10)\n"
        "with T taken from the group's layer (see Layers and Group "
        "layers). This scales all action costs (rest, eat, move), so "
        "cold water makes ectotherms cheaper to run. Intake is "
        "temperature-scaled only with Ingestion Q10. Adds no policy input: checkpoints stay "
        "valid."
    ),
    "temperature_group_layers": (
        "Which temperature layer each group lives in, as "
        "group=layer pairs separated by commas, e.g. "
        "'planktivorous_fish=surface, benthivorous_fish=bottom'. The layer names must "
        "exist under Layers. Every decision maker with a Metabolism Q10 "
        "must be listed, otherwise loading the project fails."
    ),
    "temperature_layers": (
        "Temperature layers, one per line: 'name: 12 values' in deg C "
        "for Jan..Dec (each in -5..40), e.g.\n"
        "  surface: 4, 3, 3, 5, 9, 14, 17, 17, 14, 11, 8, 6\n"
        "Values are mid-month and interpolated circularly through the "
        "year. Groups are assigned to a layer under Group layers."
    ),

    # ------------------------------------------------------------------
    # Decision-maker FG editor
    # ------------------------------------------------------------------
    "max_energy_reserve": (
        "Max Energy Reserve ME (MJ per tonne of the group).\n\n"
        "The size of the energy store (fat/lipid) per tonne. The "
        "reserve fill s = R / (B * ME) drives the whole energy budget:\n"
        "- appetite h = min(1, max(0, (1 - s) / (1 - u))): full hunger "
        "up to the Maintenance Level u, zero when the store is full;\n"
        "- growth when s > u, starvation when s < u;\n"
        "- s is the 'own energy' input the policy observes.\n"
        "Energy eaten above B * ME is lost. Together with Energy "
        "Content it caps how fast mass can be built (ME / energy "
        "content tonnes per tonne). 0 = no store: permanent hunger and "
        "starvation."
    ),
    "energy_content": (
        "Energy Content (MJ per tonne of the group's own body).\n\n"
        "Two roles:\n"
        "- As prey: a predator gains energy content x assimilation "
        "factor per tonne it eats.\n"
        "- As the price of growth (mass balance, default on): building "
        "one new tonne costs this much from the reserve, and growth "
        "stops when the reserve would fall below u * ME * B. An "
        "income-funded group (Income growth kappa > 0) pays it out of "
        "this tick's intake instead, never out of the reserve; a "
        "material-capped group (Material growth share > 0) pays it from "
        "the reserve, but builds at most kappa_m x intake / Energy "
        "Content new tonnes a tick.\n"
        "0 = worthless as food and growth paid by nothing (avoid). "
        "Library: zooplankton 4500, herring 4000 (lean; reserve on "
        "top), benthivorous fish 4500, predatory fish 4100 (lean; "
        "reserve on top), porpoises 8500."
    ),
    "resting_metabolism": (
        "Resting Metabolism RM (MJ per tonne per tick).\n\n"
        "The base metabolic cost. Every action pays a multiple of it, "
        "each tick, for the share of the biomass that chose it:\n"
        "  cost = B * share * RM * action cost * (1 + sum energy "
        "factors) * Q10 term\n"
        "with action cost 1 for Rest, Eat cost for eating and Move cost "
        "for moving. The cost is taken from the energy reserve (never "
        "below 0). A higher RM empties the reserve faster, so the group "
        "must eat more to stay above the Maintenance Level."
    ),
    "metabolism_q10": (
        "Metabolism Q10 (dimensionless; 0 or 1 = off). Only used when "
        "the project's Water temperature is on.\n\n"
        "Factor by which Resting Metabolism (and so every action cost) "
        "rises per 10 deg C warming:\n"
        "  RM(t) = RM * Q10 ^ ((T(t) - t_ref) / 10)\n"
        "Library: zooplankton 2.0, planktivores 1.5, benthivores 2.25, "
        "whiting and water column 2.3, mackerel 2.0; leave 0 for "
        "endotherms (porpoises, seals, birds). The group must also be listed under Group "
        "layers. Decision makers only."
    ),
    "metabolism_t_ref": (
        "Metabolism reference temperature t_ref (deg C), the water "
        "temperature at which the Resting Metabolism above applies "
        "unchanged.\n\n"
        "Empty = 'annual_mean': the Q10 factor is normalised to a "
        "yearly mean of exactly 1, so the library RM stays the annual "
        "average cost. Give a temperature when RM was measured at a "
        "known temperature (e.g. herring's summer value at 14 C). Used "
        "only with Metabolism Q10 > 0 and Water temperature on."
    ),
    "ingestion_q10": (
        "Ingestion Q10 (dimensionless; 0 or 1 = off). Only used when "
        "the project's Water temperature is on (section 181).\n\n"
        "Scales the group's WHOLE functional response on every prey - "
        "attack rate and ceiling 1/h together, so the half-saturation "
        "stays put:\n"
        "  intake(t) = intake * f(t),  f = Q10 ^ (T(t) / 10)\n"
        "normalised to a yearly mean of exactly 1, so the library attack "
        "rates and handling times stay annual means and the growth "
        "budget is unchanged. Library: zooplankton 2.8 (copepod rates, "
        "Hansen et al. 1997). The group must be listed under Group "
        "layers. Decision makers only; a grazing non decision maker "
        "uses Grazing Q10."
    ),
    "growth_q10": (
        "Growth Q10 (dimensionless; 0 or 1 = off). Only used when the "
        "project's Water temperature is on (section 183).\n\n"
        "Scales the rate at which a reserve above the maintenance line "
        "becomes biomass:\n"
        "  growth(t) = growth_rate * f(t),  f = Q10 ^ (T(t) / 10)\n"
        "normalised to a yearly mean of exactly 1, so the derived growth "
        "rate stays an annual mean. Development and growth are paced by "
        "temperature even on a full reserve (copepods ~3.0, Huntley & "
        "Lopez 1992). Starvation keeps the library rate. The group must "
        "be listed under Group layers. Decision makers only, and not "
        "with Income growth kappa."
    ),
    "appetite": (
        "Appetite form (decision makers; section 240). Empty or 'gate' = "
        "the section-133 hunger gate h = min(1, (1 - s)/(1 - u)): full "
        "appetite up to the maintenance level, falling linearly to zero at "
        "a full reserve.\n\n"
        "'reserve_room' = full appetite at every fill; what the group takes "
        "in a tick is capped at the room left in its reserve, (1 - s) x "
        "biomass x Max Energy Reserve, so nothing is eaten that the store "
        "cannot hold. Under ideal conditions the reserve then sits full "
        "(s* = 1) and the derived growth is paid over 1 - u. Library: "
        "every fish group since section 244.10 (cod with livers at the "
        "wild maximum still eat at Cmax). Zooplankton stays on the gate: its realised fill stayed "
        "~0.6 while s* = 1 cut its growth by a third. Move a group only "
        "after a frozen-policy probe shows its fill rising to ~1."
    ),
    "attack_choice": (
        "Attack choice (decision makers; section 265). Empty or 'learned' = "
        "the section-242 reading of the eat shares: foraging time T = sum of "
        "the eat shares and attack probability p_j = eat_j / max eat, so the "
        "policy chooses which prey it attacks when it meets them.\n\n"
        "'fixed' = p = 1 on every prey of the group's menu: it attacks every "
        "prey it meets, the diet is the encounter shares, and the eat shares "
        "set only the foraging time. Field gadoid diets track what the fish "
        "meet (research_notes/\"Vitlingens uteblivna predation\"); with a "
        "full reserve the learned p gets no energy signal and drifts "
        "(resume 264). Since section 347 a 'fixed' group has ONE eat "
        "action, its foraging time (the slot of its first menu prey, open "
        "wherever any menu prey is present; the other eat slots are "
        "masked); it needs the shared, saturating response. The layout's "
        "width is unchanged, but the meaning is not: retrain after "
        "changing it. Library: the five fish groups "
        "(section 265.1); zooplankton and the mammals stay learned."
    ),
    "sda_fraction": (
        "SDA fraction (0-1; section 240). Specific dynamic action, the "
        "heat increment of digesting and depositing a meal, as a share of "
        "the INGESTED energy. Netted from every pair's Assimilation Factor: "
        "the reserve receives (assimilation - SDA) x prey energy. "
        "Assimilation nets egestion (and excretion) but not SDA. 0 = none. "
        "Library: benthivores 0.10, biomass-weighted (cod 0.12, haddock "
        "0.05, plaice 0.15). With SDA set, Feeding Cost holds the foraging "
        "activity only."
    ),
    "growth_cost": (
        "Growth cost c (J per J deposited, >= 0; section 241). The "
        "synthesis cost of new tissue, dissipated. Growth buys a tonne out "
        "of the reserve for Energy Content + c x (Energy Content + s x Max "
        "Energy Reserve): the new tonne's body energy (structure plus the "
        "reserve it takes with it) at 1 + c. Nothing is paid at "
        "maintenance, where nothing is deposited; the cost grows with the "
        "surplus. Enters the ideal reserve s* (the derived growth rate). "
        "Inert in the reserve-funded growth with --no-mass-balance (the "
        "income-funded growth always pays it). 0 = none. Library: benthivores "
        "0.69, biomass-weighted top-down on the engine's assimilation and "
        "SDA (cod 0.49, haddock 0.84, plaice 0.75)."
    ),
    "income_growth_kappa": (
        "Income growth kappa (fraction, 0-1; 0 = the reserve-funded "
        "growth law). Decision makers only (section 184).\n\n"
        "Each tick the group grows out of what it ate this tick:\n"
        "  G = min(kappa x intake - costs,  B x g x (s - u) x energy content)\n"
        "and the rest of the intake goes to the reserve. With nothing to "
        "eat it does not grow; the reserve only pays the costs, so the "
        "fat built in summer is kept for the winter. The reserve-funded "
        "law (kappa 0) converts the reserve into biomass whenever it is "
        "above the maintenance line, eating or not. As in the DEBlipid "
        "and Wisconsin bioenergetics models (Martin et al. 2017). "
        "No library group uses it since section 244 (the planktivores "
        "moved to Material growth share). Set Feeding season with it. Not "
        "combined with Growth Q10 or Material growth share; Starve Rate "
        "must be set."
    ),
    "growth_reference_fill": (
        "Growth paid at fill s* (0-1; 0 = off, the ideal-conditions s*). "
        "The reserve fill at which Max Growth pays the gross production P "
        "(section 340, option A of resume 325.4): g = P / ((s* - u) x ticks "
        "per year). Without it s* is the fill the group settles at with food "
        "at the Holling ceilings every tick, 1 for appetite reserve_room. A "
        "group whose food binds lives at its field mean fill, and at s* = 1 "
        "it would get only (s - u)/(1 - u) of P there. Set it to the field "
        "mean reserve fill (the Start Fill table's mean; with a reserve set "
        "point the mean over its growth window). Only where the food binds: "
        "on a satiated group (fill ~1) it is growth above P."
    ),
    "somatic_production": (
        "Gross production P (1/yr, > 0; 0 = off). The group's measured "
        "gross production rate at ideal conditions, before every loss the "
        "model applies (sections 250, 268, 306).\n\n"
        "Max Growth pays P and nothing else: g = P / ticks per year for a "
        "non decision maker (a producer's P at the light reference day), "
        "g = P / ((s* - u) x ticks per year) for a decision maker. M1, the "
        "booked M2 and r_max stay out, so the model's own losses (M1, the "
        "realised predation, the impacts) decide whether the group grows "
        "or shrinks; checking or unchecking a predator leaves g alone, and "
        "--mortality off does not lower it. Use r_max (with the booked M2) "
        "only where the field rate is NET of the predation the group had.\n\n"
        "Excludes r_max and Feeding season. Library: phytoplankton (both "
        "layers) 244.53 (0.67 /d gross of micrograzing), zooplankton 57.98 "
        "(Huntley & Lopez 1992), the open populations' SMS weight-at-age "
        "growth at the box J/B (planktivores 0.66, benthivores 0.74, "
        "whiting 0.61, water column 0.42), krill 2.1113 (its local P/B; the "
        "booked M2 above it is paid by the exchange), mackerel 0.0707 (lean "
        "growth while in the box)."
    ),
    "material_growth_share": (
        "Material growth share kappa_m (fraction, 0-1; 0 = off). Decision "
        "makers only (section 244).\n\n"
        "The material of a new lean tonne (protein, nitrogen) can only come "
        "from this tick's food; the energy may come from the reserve (fat "
        "holds no nitrogen), but only while the tick's intake exceeds its "
        "costs (section 244.10: no net lean growth below the maintenance "
        "ration). Each tick:\n"
        "  G = min(B x g x (s - u) x price,  kappa_m x intake x price / "
        "energy content,  intake - costs,  reserve above u x ME x B)\n"
        "Nothing eaten, nothing grown; unlike Income growth kappa the costs "
        "are not taken off the top of a share of the intake. kappa_m is the share of "
        "the assimilated intake (net of SDA) that can become lean tissue, "
        "from protein retention and the diet's protein (library: fish "
        "0.43-0.49). The derived growth rate is refused when the share "
        "cannot build the budget in the feeding season under ideal "
        "conditions. Set Feeding season with it. Not combined with Growth "
        "Q10 or Income growth kappa; Starve Rate must be set."
    ),
    "regional_carrying_capacity": (
        "Regional carrying capacity K (t/km2; 0 or empty = off). Decision "
        "makers with r_max only (section 185).\n\n"
        "r_max is the r of a logistic stock, which only holds far below "
        "its capacity. Every tick the group loses the fraction\n"
        "  r_max / 1460 x B_region / K\n"
        "of its biomass and reserve in every cell, B_region its mean "
        "density over the grid. This loss is NOT in the derived Max "
        "Growth, so at ideal food the stock grows at "
        "r_max (1 - B/K) - fishing and settles below K instead of "
        "growing until its food is gone. It stands for recruitment "
        "compensation at the stock scale, so it is regional, not per "
        "cell. K is today's EFFECTIVE capacity (lowered by trawled "
        "nurseries and warming), not the historical ceiling. Needs r_max "
        "> 0, so the loader refuses it on the open-population fish. No "
        "library group has a K since section 243.4; the mechanism stays."
    ),
    "feeding_season_months": (
        "Feeding season (months per year; 0 or empty = 12). Only with "
        "Income growth kappa or Material growth share (sections 184, "
        "244).\n\n"
        "Such a group can only grow while food is there, so "
        "its derived growth rate is paid over these months: "
        "g = gross / ((s* - u) x 1460) x 12 / months. It sizes the rate, "
        "it is not a switch. Needs r_max (a derived growth rate), and the "
        "loader refuses it with Somatic production. Library: mackerel 5.5 "
        "only (section 246); the resident fish have none since section 250."
    ),
    "maintenance_level": (
        "Maintenance Level u (fraction 0-1 of a full reserve).\n\n"
        "The reserve fill that divides growth from starvation:\n"
        "- s > u: biomass grows, dB = B * Max Growth * (s - u); for an "
        "income-funded group (Income growth kappa > 0) that is only the "
        "ceiling, the growth being paid from this tick's intake (none "
        "without food, whatever the reserve), and likewise for a "
        "material-capped group (Material growth share > 0);\n"
        "- s < u: biomass shrinks, loss = B * Starve Rate * (u - s);\n"
        "- appetite is full while s <= u and falls linearly to 0 at "
        "s = 1 (not with the reserve_room appetite, where u is only the "
        "starvation line and the growth floor);\n"
        "- reserve-funded growth never draws the reserve below u * ME * B.\n"
        "It also enters the derived growth rate through s* - u (the "
        "ideal reserve s*, section 160) and is the "
        "centre of the random starting fill in training unless the group "
        "has a Start Fill table. Fish (section 247): the field starvation "
        "line, 2 % whole-body fat or the gadoid liver danger level "
        "(0.057-0.079). Missing = 0. "
        "A high u means a group that needs a fat store before it can "
        "reproduce."
    ),
    "r_max": (
        "Max Net Growth r_max (per year, from the literature): the "
        "population's maximum net growth rate at low density, after "
        "all losses.\n\n"
        "When > 0, Max Growth is DERIVED from it so the group can pay "
        "for its known mortality and still reach r_max:\n"
        "  g = (r_max + M1 + sum M2) / ((s* - u) * 1460)\n"
        "(x 12 / Feeding season for an income-funded or material-capped "
        "group). "
        "M1 = Natural Mortality as an annual rate (only with "
        "--mortality on), sum M2 = Predation Mortality of the checked "
        "predators in the FG Interactions tab, 1460 = ticks per year "
        "at 6 h, s* = the reserve the group settles on under ideal "
        "conditions (see the s* - u term). 0 = set Max Growth by hand.\n"
        "It is a low-density rate: with Regional carrying capacity K the "
        "stock grows at r_max (1 - B/K) instead (section 185)."
        "\n\nThe booked M2 is needed only because r_max is NET of the "
        "predation the group had in the field; a group with a measured "
        "GROSS rate uses Gross production instead (section 306)."
    ),
    "growth_rate": (
        "Max Growth MG (fraction of biomass per tick).\n\n"
        "With a reserve fill s above the Maintenance Level u the cell "
        "grows by dB = B * MG * (s - u), i.e. at most MG * (1 - u) per "
        "tick, and each new tonne is paid from the reserve at the "
        "Energy Content (mass balance).\n"
        "Income-funded group (Income growth kappa > 0, section 184): "
        "B * MG * (s - u) is only the ceiling; the growth is "
        "min(kappa x intake - costs, that ceiling x Energy Content) of "
        "this tick, so with no food there is none and the reserve is "
        "kept. Material-capped group (Material growth share > 0, section "
        "244): min(that ceiling, kappa_m x intake / Energy Content tonnes, "
        "the reserve above u), the energy from the reserve.\n\n"
        "Read-only while r_max > 0: it is then derived from r_max, "
        "Natural Mortality and the checked Predation Mortality pairs. "
        "Edit those instead."
    ),
    "ashore_share": (
        "Time Ashore (share of the 24-h day the animals spend hauled out, 0-0.99).\n\n"
        "For a group whose box biomass is the animals AT SEA (harbour seals: the "
        "colony counts x 0.8 at sea). The animals also spend energy while ashore, "
        "and that energy can only be eaten at sea, so every tonne in the box pays, "
        "each tick and on top of its action cost, Resting Metabolism x Resting "
        "Cost x h / (1 - h): +0.25 x rest at h 0.2. Energy only: the tonne still "
        "forages the whole tick. Follows the water temperature, not the impacts' "
        "energy factor. Not with Income or Material growth (section 324). "
        "0 / empty = off."
    ),
    "starve_rate": (
        "Starve Rate (fraction of biomass per tick).\n\n"
        "Catabolism when the reserve fill s is below the Maintenance "
        "Level u: loss = B * starve rate * (u - s) per tick, worst at "
        "s = 0 (starve rate * u). The reserve shrinks in proportion. "
        "This is how an underfed population declines; it is calibrated to "
        "a fasting time to death (catabolism plus deaths), not to an energy "
        "balance, so lowering u needs a proportionally larger rate to keep "
        "that time (section 247). 0 = use Max "
        "Growth as the starvation rate (not allowed for an "
        "income-funded or material-capped group, whose Max Growth is "
        "season-sized)."
    ),
    "visibility_floor": (
        "Visibility Floor (fraction 0-1; default for every predator).\n\n"
        "The Rest action doubles as hiding (sinking deep, schooling "
        "tight, hauling out). Of the resting share pi_rest the visible "
        "biomass is\n"
        "  visible = 1 - pi_rest * (1 - floor)\n"
        "so the floor is the part that stays detectable even when all "
        "of the group hides. Predators can only eat, and other groups "
        "only observe, the visible biomass.\n"
        "0 = hiding is perfect; 1 = hiding protects nothing. A pair "
        "value in the Visibility Floor matrix overrides it for one "
        "predator (e.g. echolocating porpoises)."
    ),
    "natural_mortality": (
        "Natural Mortality M1 (fraction of biomass per tick).\n\n"
        "Losses that are NOT predation by another group in the model: "
        "disease, old age, unmodelled predators. Applied each tick as "
        "B * (1 - M1), the reserve in proportion. Only active with "
        "train.py, train_gpu.py and inference.py with --mortality on (the default) and scaled "
        "by --mortality_multiplier; with it on, M1 is also added to the "
        "derived Max Growth so the population can pay for it.\n"
        "Annual rate = -1460 * ln(1 - M1) at 6 h ticks."
    ),
    "m1_visual_share": (
        "M1 Visual Share (0-1; 0 = off). Part of Natural Mortality "
        "caused by visual hunters outside the model (e.g. birds, fish "
        "not modelled).\n\n"
        "That part scales with the visible biomass (hiding by Rest "
        "protects) and, with the Daylight calendar, with the light: "
        "high by day, low at night. Visual + Tactile share must be "
        "<= 1; the rest of M1 stays constant. Normalised so a group "
        "hiding the Hide Reference share loses exactly M1 on average."
    ),
    "m1_tactile_share": (
        "M1 Tactile Share (0-1; 0 = off). Part of Natural Mortality "
        "caused by non-visual hunters outside the model (e.g. jellyfish, "
        "filter feeders at depth).\n\n"
        "That part hits HIDDEN (resting) biomass Depth Risk Ratio times "
        "harder than visible biomass, so hiding is not free. Visual + "
        "Tactile share must be <= 1."
    ),
    "depth_risk_ratio": (
        "Depth Risk Ratio rho (>= 0; 0/empty = 1). For the tactile part "
        "of Natural Mortality: risk per tonne of hidden (resting) "
        "biomass relative to visible biomass. rho > 1 makes hiding at "
        "depth dangerous; rho = 1 makes the tactile part independent of "
        "behaviour. Used only with M1 Tactile Share > 0."
    ),
    "hide_reference": (
        "Hide Reference (0-1; 0/empty = 0.5). The resting (hidden) "
        "share at which the exposure-weighted Natural Mortality equals "
        "the M1 value entered above. A group hiding more than this "
        "loses less to visual and more to tactile hunters; one hiding "
        "less, the opposite. Used only with a visual or tactile share."
    ),
    "max_intake_rate": (
        "Max Intake Rate = the attack rate a (per tick).\n\n"
        "How fast a predator clears visible prey in its cell. Per "
        "prey, the intake per tonne of predator is the Holling "
        "functional response\n"
        "  f = a*B / (1 + a*h*B + w*B_pred)   (type II; type III uses "
        "B^2)\n"
        "B = visible prey (t/cell), h = Handling time of the pair, w = "
        "Interference. The CEILING is 1/h, not a; a sets how quickly it "
        "is reached (half-saturation at B = 1/(a*h)). Actual eating is "
        "further scaled by the share choosing Eat and by appetite. "
        "Since section 242 the handling is SHARED: a predator eating "
        "several prey searches for all of them at once, the eat shares "
        "set its foraging time and which prey it attacks, and every "
        "attacked prey adds p*h*a*B to one common denominator; with one "
        "prey it is the formula above. "
        "With the Daylight calendar a pair's Dark Ratio scales a "
        "through the day (annual mean = this value).\n"
        "A pair with handling time 0 eats linearly (a*B, no ceiling) "
        "when the project has any pair with h > 0 or a specialist, "
        "otherwise a flat a per tick."
    ),
    "interference": (
        "Interference w (1/tonne; 0 = off; Beddington-DeAngelis).\n\n"
        "Crowding among predators: w * (own biomass in the cell) is "
        "added to the denominator of every prey's functional response, "
        "so intake per tonne falls as the group packs together. This "
        "spreads predators out and prevents everyone from stacking on "
        "the same prey patch. 0 = pure Holling (no crowding)."
    ),
    "movement_speed": (
        "Movement Speed v (0-1; per tick).\n\n"
        "Of the biomass that chooses a move direction, the share v "
        "crosses into the neighbouring cell this tick and 1 - v stays. "
        "So v is the expected distance in cells per tick for the moving "
        "part; movement is always to one of the 4 neighbours. The Move "
        "cost is paid on all biomass that chose to move, whatever v. "
        "v = 0 removes the move actions entirely."
    ),
    "min_split_biomass": (
        "Indivisible Weight (kg): the mass of one individual (or the "
        "smallest unit that acts as one). 0 = continuous biomass.\n\n"
        "It keeps small populations behaving like animals, not "
        "fluid:\n"
        "- a cell with less than one unit acts as one: a single "
        "(argmax) action instead of a mix;\n"
        "- moves that would leave a destination below the extinction "
        "threshold are cancelled;\n"
        "- cells below Extinction Threshold x this weight die out;\n"
        "- at spawn every occupied cell gets at least 5 units."
    ),
    "extinction_threshold_factor": (
        "Extinction Threshold (multiple of the Indivisible Weight; "
        "default 0.5; 0 = off).\n\n"
        "At the end of each tick a cell holding more than 0 but less "
        "than factor x indivisible weight is set to zero, reserve "
        "included (booked as starvation). Prevents 'ghost' populations "
        "of a few grams spread over the grid. No effect when the "
        "Indivisible Weight is 0."
    ),
    "current_response": (
        "External Forces (0-1): the share of the water's drift "
        "(wind/currents) the group is carried by.\n\n"
        "Only active with --currents on. After the policy's own "
        "movement, a fraction (drift strength x 0.5 x this value) of "
        "the cell's biomass is moved downstream. 1 = passive drifter "
        "(plankton), 0 = holds position against the current (fish, "
        "mammals). An empty field means 0 for decision makers."
    ),
    "initial_biomass_range": (
        "Initial Total Biomass Range (tonnes over the WHOLE grid, not "
        "per cell). Training only.\n\n"
        "Each rollout (or each generation with a spawn seed) draws a "
        "total log-uniformly in [Min, Max] and spreads it over the grid "
        "with the Spawn Strategy below. A wide range trains the "
        "policies on many population sizes. Values are for the "
        "Reference Grid and scaled with the grid's area. Inference "
        "uses the fixed value in the Inference tab instead."
    ),
    "spawn_random": (
        "Random choice (project setting, section 308.9; stored in the "
        "manifest's simulation_settings.spawn_mix.groups, written with Apply "
        "Changes and Save Project).\n\n"
        "In the share of the GPU training worlds set by Project Info's "
        "Random spawn share (train_gpu.py --spawn-mix overrides it), a "
        "checked group draws its start pattern per world, uniformly, from "
        "its own spawn strategy and the project's spawn templates of the "
        "Uniform, Perlin and Colony modes (Env-driven templates are left "
        "out). The totals are drawn as before; only the layout changes. "
        "The training viewer's 'Random choice' boxes start from these "
        "groups. Training-world design, so the policies meet even, patchy "
        "and clumped starts; not biology. Inference and the probes keep "
        "the spawn strategy."
    ),
    "spawn_mix_share": (
        "Random spawn share (project setting, section 308.9; stored in the "
        "manifest's simulation_settings.spawn_mix.share).\n\n"
        "The share (0-1) of the GPU training worlds in which each group "
        "with Random choice checked (Spawn Strategy) draws its start "
        "pattern from its own spawn strategy and the spawn templates. "
        "train_gpu.py --spawn-mix SHARE overrides it for a run; without the "
        "flag this value holds. Empty or 0 = off."
    ),
    "depth_observation": (
        "Depth observation (project setting, section 311; stored in the "
        "manifest's simulation_settings.depth_observation.enabled, written with "
        "Save Project).\n\n"
        "On: every observing decision maker gets five more inputs, the bed depth "
        "of its own cell and of its four neighbours (in units of 100 m, 0 off the "
        "grid), read from the Depth map. Fish sense depth by pressure; without "
        "this input the policies could only learn depth through compass "
        "direction, which train_gpu --frame-average removes. Changes the "
        "observation layout: checkpoints trained without it are refused "
        "(tools/pad_depth_inputs.py pads a run's policies with zero columns as a "
        "starting point)."
    ),
    "depth_observation_observers": (
        "Depth observation observers (section 311; "
        "simulation_settings.depth_observation.observers).\n\n"
        "The decision makers that observe the bed depth, comma-separated ids. "
        "Empty = every decision maker."
    ),
    "temperature_observation": (
        "Temperature observation (project setting, section 403; stored in the "
        "manifest's simulation_settings.temperature_observation.enabled, written "
        "with Save Project).\n\n"
        "On: every observing decision maker gets one more input, the water "
        "temperature of its own layer this tick (deg C / 10, the same in every "
        "cell), with a scenario's shift (inference --temperature-shift, the "
        "viewer's slider) or a training world's (train_gpu --climate-share). "
        "Fish and copepods sense temperature; without it a policy can learn only "
        "one behaviour for every temperature. It also tells March from "
        "September, which the light does not. Needs the Water temperature block. "
        "Changes the observation layout: checkpoints trained without it are "
        "refused."
    ),
    "temperature_observation_observers": (
        "Temperature observation observers (section 403; "
        "simulation_settings.temperature_observation.observers).\n\n"
        "The decision makers that observe the water temperature, comma-separated "
        "ids. Empty = every decision maker with a layer in the Water temperature "
        "block (not the mammals, which have none). A listed group without a "
        "layer is refused."
    ),
    "warmup_reanchor": (
        "Re-anchor after warm-up (project setting, section 274; stored in "
        "the manifest's simulation_settings.warmup.reanchor, written with "
        "Save Project).\n\n"
        "After the warm-up (train --warmup-days, the viewer and long-run "
        "probes, inference.py --warmup-days) a checked group is scaled "
        "back to the total it started with: the settled layout, each "
        "cell's reserve fill and the juvenile share are kept, only the "
        "level is restored. So the reward and the probes score it from "
        "its drawn (training) or manifest (inference) total instead of "
        "the level the start transient left. A group that died out in the "
        "warm-up gets its start fields back.\n\n"
        "Unchecked groups keep what the warm-up gave them - the plankton "
        "should, since the warm-up exists to settle them from season-blind "
        "totals. Not allowed for a group with an Outside Density (open "
        "pool or migrating window): the exchange sets its level, and "
        "re-anchoring would restart its relaxation at every scored start. "
        "No effect without a warm-up. Changing it changes the training "
        "worlds: retrain."
    ),
    "action_costs": (
        "Action Costs: multipliers of Resting Metabolism for the Eat and "
        "Move actions (Rest costs 1 x RM). Each tick, the share of the "
        "biomass choosing an action pays RM x its multiplier from the "
        "energy reserve. They set the energy trade-off the policy "
        "learns: a foraging trip has to pay for itself."
    ),
    "feeding_cost": (
        "Eat cost (multiple of Resting Metabolism; default 3).\n\n"
        "Energy per tonne per tick paid by the biomass that chooses an "
        "Eat action: RM x eat cost (x impact energy factors x Q10 "
        "term). Higher values make hunting expensive, so eating only "
        "pays where prey is dense. Must be >= the rest cost (1); the "
        "editor refuses a group that cannot break even at the "
        "Maintenance Level."
    ),
    "relocation_speed": (
        "Relocation speed (section 276): the group's sustained directed "
        "swimming speed in m/s, from the literature (design.md 2.2, "
        "research_notes/Observabilitetsparen).\n\n"
        "A one-cell (1 km) move takes tau = min(1, 1 km / (speed x tick)) "
        "of the tick. The moving share forages for the rest, 1 - tau, in "
        "the cell it leaves, with the prey choice of the group's eat "
        "actions; it pays tau x the Move cost + (1 - tau) x the Eat cost, "
        "and its share of the tick's intake goes with it. A group of fast "
        "and slow members is written 'share:speed, ...' (shares summing to "
        "1): its tau is the member-weighted tau, not the tau of the mean "
        "speed. Empty = tau 1, a move costs the whole tick's food (the "
        "rule before section 276). Changing it changes what a move costs: "
        "retrain."
    ),
    "movement_cost": (
        "Move cost (multiple of Resting Metabolism; default 3).\n\n"
        "Energy per tonne per tick paid by the biomass that chooses a "
        "move direction: RM x move cost (x impact energy factors x Q10 "
        "term), whatever its Movement Speed. Higher values make "
        "searching expensive and favour staying put. With a Relocation "
        "speed (section 276) it is paid only for the share tau of the tick "
        "the move takes, the Eat cost for the rest."
    ),

    # ------------------------------------------------------------------
    # Non-decision-maker FG editor
    # ------------------------------------------------------------------
    "ndm:r_max": (
        "Net Growth r_max (per year, from the literature): the "
        "producer's maximum net growth at low density.\n\n"
        "When > 0, Max Growth is DERIVED from it so the group can carry "
        "its own losses and its known grazing and predation:\n"
        "  r = (r_max + M1 + sum M2) / 1460\n"
        "M1 = Natural Mortality as a yearly rate (left out with "
        "--mortality off), "
        "sum M2 = Predation Mortality of the checked, active decision-"
        "maker predators in the FG Interactions tab, 1460 = ticks per "
        "year at 6 h. 0 = set Max Growth by hand."
    ),
    "ndm:natural_mortality": (
        "Natural Mortality M1 (fraction of the biomass lost per tick; "
        "0 = none).\n\n"
        "The producer's own losses that no group in the model eats: "
        "respiration, sinking out of the mixed layer, cell lysis. "
        "Removed every tick before growth, so in a dark winter, when "
        "light-limited growth is small, the stock declines. It enters "
        "the growth budget (r_max + M1 + sum M2), so the net growth at "
        "the light reference day is unchanged. Follows --mortality and "
        "--mortality_multiplier like a decision maker's M1. A nutrient "
        "pool is not given back (section 173)."
    ),
    "ndm:growth_rate": (
        "Max Growth r (logistic rate per tick).\n\n"
        "Each cell grows as dB = r * L(t) * B * (1 - B / K), K = Max "
        "Carrying Capacity, L(t) = light factor (1 unless the producer "
        "is light-limited). Then the Seed Rate is added and B is "
        "clipped to [0, K].\n\n"
        "Read-only while r_max > 0: it is then derived from r_max and "
        "the checked Predation Mortality pairs."
    ),
    "max_carrying_capacity": (
        "Max Carrying Capacity K (tonnes per cell).\n\n"
        "Both the logistic K (growth slows to 0 as B approaches K) and "
        "a hard ceiling on biomass per cell. It sets how much food the "
        "base of the web can offer per km2 and so, indirectly, how much "
        "consumer biomass the system can hold. Not scaled with the "
        "grid (it is already per cell). A group with a "
        "capacity_depth_table and a project depth map uses the table "
        "instead; this value is then only the fallback (section 207)."
    ),
    "exposed_share": (
        "Exposed Share phi (0-1, non decision makers; 0 / empty = no "
        "refuge).\n\n"
        "Splits the biomass B per cell into an accessible part A and a "
        "refuge B - A out of the predators' reach: infauna in the top "
        "centimetres of the sediment versus deep burrowers and the arm "
        "tips and siphons that regrow below. Predation, the functional "
        "response and the predators' observations see A only; trawl and "
        "M1 take A and the refuge alike. Each part grows logistically on "
        "its own share of K (phi K and (1 - phi) K), so the group's "
        "derived growth holds. Infauna 0.2 (Dauwe et al. 1998; section "
        "223.12). Starting at A = phi B."
    ),
    "refuge_exchange_rate": (
        "Refuge Exchange Rate k (per tick; needs an Exposed Share).\n\n"
        "How fast the accessible part A relaxes back towards phi B: each "
        "tick A <- phi B + (A - phi B) exp(-k), before growth. 1/k is the "
        "refill time of a cropped layer (regrowing arm tips and siphons, "
        "settlers growing out of reach). 0 = no exchange; very large = a "
        "fixed accessible fraction phi. Annual rate = 1460 * k at 6 h "
        "ticks; infauna 2.5 /yr (0.0017 per tick), section 223.12."
    ),
    "outside_density": (
        "[project] A site value (section 375): saved on the group's entry in "
        "the project file, not in the library, as every field marked "
        "[project] - the outside exchange, recruit import, emigration, "
        "spawning in the box.\n\n"
        "Outside Density (t/km2; 0 / empty = a closed group).\n\n"
        "A decision maker with it MIGRATES (section 246): its box total "
        "relaxes towards this annual mean x the Outside Season, on the group "
        "total (emigrants leave pro rata with their reserve, immigrants enter "
        "on the Entry Edges at the Arrival Fill), and the training reward "
        "takes the migration out (a ledger), so the policy is scored on what "
        "it does locally; it needs the log-energy reward. Mackerel 0.85.\n\n"
        "A non decision maker with it is an OPEN pool:\n\n"
        "Makes the group an OPEN pool (section 245): its density in the box "
        "is set by the population around it, which the water renews "
        "(krill: a 60 km window on the Skagerrak population). The value is "
        "the outside population's annual mean over the box (equal-cell "
        "mean); the group's outside_season (12 monthly factors) and "
        "outside_depth_table (shape by cell depth, renormalised to mean 1) "
        "shape it in time and space. No carrying capacity applies: each "
        "tick B <- T + (B (1 + g) - T) exp(-k) after M1, with g derived "
        "from r_max 0, so the local production replaces the booked losses "
        "at T and the exchange stays out of the growth budget."
    ),
    "outside_exchange_rate": (
        "Outside Exchange Rate k (per tick; needs an Outside Density).\n\n"
        "The inverse residence time of the group in the box: each tick B "
        "relaxes towards the outside density by exp(-k). Krill 20 /yr "
        "(0.0137 per tick at 6 h; residence ~18 days in the eastern "
        "Skagerrak, Rodhe 1987). The loader refuses a k whose exchange "
        "cannot hold the pool (derived g >= exp(k) - 1)."
    ),
    "start_fill": (
        "Start Fill (12 reserve fills s in [0, 1], Jan..Dec; decision makers).\n\n"
        "The field reserve fill of the group by month, the centre of the start "
        "reserve: inference and the long-run probe start at its value on the "
        "start day (interpolated between mid-months; the annual mean without "
        "the daylight calendar), training worlds draw each cell in +- 0.3 "
        "around it. Empty: the old start, u +- 0.3 in training and 0.7 in "
        "inference. A migrating group without it uses its Arrival Fill. Fish "
        "values from fat and liver cycles (section 247)."
    ),
    "outside_fill": (
        "Arrival Fill (12 reserve fills s in [0, 1], Jan..Dec; a migrating "
        "decision maker only).\n\n"
        "The energy reserve the arriving fish bring, per tonne: fill x Max "
        "Energy Reserve, interpolated between mid-months. Emigrants leave "
        "with their own cell's fill. Mackerel: lean after spawning in May "
        "(0.13; juveniles ~3 % fat), at the cap from September (fat cycle of "
        "the box's fish, Wallace 1991 / Jansen et al. 2021; section 246)."
    ),
    "outside_entry": (
        "Entry Edges of a migrating decision maker: the grid edges the "
        "arriving fish enter on, e.g. 'west, north:0-0.5' (row 0 is north, "
        "column 0 west; from-to the share along the edge, west -> east or "
        "north -> south).\n\n"
        "Immigrants are spread evenly over those edge cells; the policy "
        "moves them from there. The export leaves every cell pro rata, so "
        "the policy's spatial choices stand. Mackerel: the west edge and "
        "the western half of the north edge (the Norwegian Trench slope; "
        "section 246)."
    ),
    "outside_entry_depth_table": (
        "Entry by bed depth of a migrating decision maker (section 349): "
        "rows 'depth m: weight', e.g. '0: 0.19, 99.99: 0.19, 100: 0.42, ...'; "
        "the weight at each cell's bed depth (linear between rows, held at "
        "the ends), renormalised to an equal-cell mean of 1 at load.\n\n"
        "The arriving fish are placed by that shape instead of on edge "
        "cells, and a start spawn in Equilibrium mode uses the same shape. "
        "Replaces Entry Edges: the two together are refused. Water column: "
        "saithe GOV bed shares in the box / each bed class's cell share "
        "(0.19 / 0.42 / 2.42 / 0.33 for < 100 / 100-150 / 150-250 / >= 250 m). "
        "Empty = Entry Edges."
    ),
    "outside_entry_residents": (
        "Arrivals join the residents (section 364): 'true' places a "
        "migrating decision maker's immigrants on the cells that already "
        "hold at least one unit (Min Split Biomass), pro rata with their "
        "adult biomass - the mirror of the export, which leaves every cell "
        "pro rata. The Entry Edges (or Entry by bed depth) stay the "
        "fallback when no cell holds a unit.\n\n"
        "For a group whose animals cross the box in days while the model "
        "moves them one cell per tick: where they arrive is below the "
        "model's resolution of the exchange, and an import spread over the "
        "edge cells would fall below the extinction sweep's threshold. "
        "Harbour porpoises (a tagged animal leaves a 60 km square in ~4 d). "
        "Empty = the entry cells."
    ),
    "descend_only_bed_depths": (
        "Descend-only bed classes (section 349): bed-depth class edges in m, "
        "increasing, e.g. '100, 150, 250'. A move into a cell of a SHALLOWER "
        "class than the own cell is masked (both engines); moves within a "
        "class and into deeper classes are free. Needs the project's depth "
        "map (inert without one).\n\n"
        "Water column (provisional): keeps the window fish over the deeper "
        "beds where saithe stand in the field. Empty = off."
    ),
    "outside_season": (
        "Outside Season (12 factors, Jan..Dec; empty = flat; open pool "
        "only).\n\n"
        "Mid-month factors on the Outside Density, interpolated to each "
        "tick on the daylight calendar like the reservoir nitrate table: "
        "a boundary forcing of the outside population, not a behaviour "
        "switch. Keep their mean ~1 so the Outside Density stays the "
        "annual mean the growth budget is paid at. Krill: Q1-Q4 1.0 / 0.6 "
        "/ 1.1 / 1.3 (post-spawning low, lipid-rich autumn; section 245). "
        "Without the daylight calendar the factor is 1."
    ),
    "outside_depth_table": (
        "Outside Density by Depth (rows of depth m and weight; open pool "
        "only).\n\n"
        "The shape of the outside density over the cells' depth, linear "
        "between rows and held outside them, renormalised to a mean of 1 "
        "over the project's depth map, so the Outside Density stays the box "
        "mean. It is also the start pattern of the equilibrium spawn. "
        "Krill: 0.3 over 44 m beds rising to 1.4 at 530 m (little krill "
        "where the bed is shallower than the 70-150 m day layer; section "
        "245). No rows or no depth map = flat."
    ),
    "outside_depth_season": (
        "Outside Depth Season (rows 'depth m: 12 factors Jan..Dec', separated "
        "by '|'; open pool only; empty = none).\n\n"
        "A monthly multiplier on the Outside Density by Depth, linear between "
        "the rows' depths and held outside them; each row's 12 factors must "
        "have a mean of ~1. Each month's map is renormalised to the box mean, "
        "so the box total stays Outside Density x Outside Season and only the "
        "layout moves; a tick mixes the two neighbouring months. Forcing of "
        "the prey's own distribution, not a behaviour switch. Krill: over beds "
        "< 100 m 1.42 Sep-Apr and 0.16 May-Aug (present in winter, nearly "
        "absent in summer; section 295). Needs the daylight calendar and a "
        "depth map."
    ),
    "energy_season": (
        "Energy Season (12 factors, Jan..Dec; non decision makers; empty = "
        "constant).\n\n"
        "Mid-month factors on the group's Energy Content as prey: in month t "
        "a tonne eaten carries E x f(t), so every predator's gain and its "
        "handling time per tonne (h = E / ceiling) follow f. Keep the mean ~1: "
        "Energy Content stays the annual mean the budgets read. Krill: 1.165 "
        "Oct-Mar (~6 kJ/g WW, lipid-rich adults) and 0.835 Apr-Sep (~4.3, "
        "after spawning; section 295). Needs the daylight calendar."
    ),
    "matrix:depth_access_table": (
        "Depth Access: the row's attack rate on the column by the cell's "
        "bed depth, rows 'depth:factor' (empty = a constant a).\n\n"
        "The factors are the pair's encounter per bed depth (a bed feeder "
        "meets the deep krill layer only where the bed is shallower than "
        "~150 m). The loader renormalises them to a mean of 1 over the "
        "depth map's cells, so the pair's attack rate stays the grid mean; "
        "the multiplier acts on a only, never on the visible prey or the "
        "harvest cap, so factors above 1 are fine. Section 245."
    ),
    "juvenile_stage": (
        "Juvenile Stage (decision makers): the fish below their length at "
        "age 1 in the third quarter, carried as a compartment J inside the "
        "group's biomass B (lib/environments/ecosystem_env/stages.py).\n\n"
        "J shares the energy reserve pro rata, so the fill, the hunger and "
        "the growth budget are unchanged; it takes a share of the group's "
        "new tonnes, graduates into the adults, is eaten per pair (Stage "
        "Access in the interaction matrices) and fished at its own "
        "selectivity. Every decision maker that observes the group gets "
        "one more input channel (its J): adding or removing a stage "
        "invalidates the checkpoints. Section 223.32."
    ),
    "juvenile_growth_ratio": (
        "Growth ratio kappa: per-tonne growth of a juvenile over an adult "
        "(> 0; empty = no juvenile stage).\n\n"
        "New tonnes of the group go to J in the share (kappa J + rho A) / "
        "(kappa J + rho A + A), A = B - J, read at the cell's state when "
        "they are made. Planktivores 5.3, benthivores 4.1 (SMS weights at "
        "age, 2013-22)."
    ),
    "juvenile_graduation_rate": (
        "Graduation rate gamma (1/yr, > 0): juveniles become adults at "
        "J <- J exp(-gamma / ticks per year) each tick, inside B.\n\n"
        "The maturation rate of a stage-structured biomass model (de Roos "
        "et al. 2008): (nu - mu) / (1 - z^(1 - mu/nu)), nu the juvenile "
        "growth, mu their mortality, z the mass at entry over the mass at "
        "graduation. A value below nu - mu lets J sustain itself. "
        "Planktivores 0.66, benthivores 1.02 /yr."
    ),
    "juvenile_recruitment": (
        "Recruitment rho by month (12 values >= 0, Jan..Dec): the weight of "
        "the arriving 0-group per adult tonne, in units of an adult tonne's "
        "share of the new tonnes.\n\n"
        "Zero outside the arrival window (Jun-Sep in the box: no age 0 in "
        "the May survey, haddock settle mid-Jul to mid-Aug). Without the "
        "daylight calendar the annual mean applies."
    ),
    "juvenile_recruit_import": (
        "Recruit import I (t/km2/yr, box mean; empty = the group's own "
        "recruitment). Section 250, the open population.\n\n"
        "The box is an open nursery: its recruits are spawned outside it "
        "(0.1-6 % of the stocks; recruitment flat in SSB), so recruitment "
        "is a donor-controlled supply. Each tick I / ticks per year x the "
        "Recruitment month shape (normalised to an annual mean of 1) enters "
        "J in every cell at the month's Start Fill (else 0.7), and the "
        "group's own new tonnes no longer recruit (rho 0). Booked as the "
        "exchange; the reward ledger takes it out. Library: SMS stock "
        "recruits x the box's survey share (planktivores 0.527, "
        "benthivores 0.183); whiting 0.0545, the box's own age-1 Q1 "
        "biomass (section 305)."
    ),
    "juvenile_adult_import": (
        "Adult import I_A (t/km2/yr, box mean; empty = none). Section 305.\n\n"
        "Older immigrants: each tick I_A / ticks per year enters A in every "
        "cell at the month's Start Fill (else 0.7), evenly over the year. "
        "Booked as the exchange with the recruit import; the reward ledger "
        "takes it out, and the extinction sweep spares the arrival cells. "
        "Library: whiting 0.1175, the part of the 250 import (0.172) above "
        "the box's own age-1 Q1 biomass, so its J/B stays at the survey's "
        "0.14-0.19 (the 1-groups keep arriving in their second year)."
    ),
    "juvenile_emigration": (
        "Emigration e_J, e_A (1/yr, two values >= 0; empty = none). Section "
        "250, the open population.\n\n"
        "Per-capita boundary losses: J <- J exp(-e_J / ticks per year), "
        "A <- A exp(-e_A / ticks per year), each cell's reserve pro rata "
        "(the emigrants leave with their own fill). The stock's movement "
        "beyond the grid, not a behaviour; booked as the exchange and taken "
        "out of the reward. Library: survey cohorts (upper bounds), "
        "benthivores 1.1 / 0.17, whiting 0.2 / 0.3, planktivores 0.1 / 0 "
        "(their adults migrate)."
    ),
    "juvenile_natural_mortality": (
        "Stage M1 [M1_J, M1_A] (1/yr, two values; empty = the flat Natural "
        "Mortality). Section 321, the stage package.\n\n"
        "Replaces the species' flat M1 as the loss: per tick J <- J (1 - M1_J "
        "/ ticks per year), A <- A (1 - M1_A / ticks per year), the reserve "
        "pro rata; follows --mortality and --mortality_multiplier. Needs "
        "Gross Production (somatic_production): the fish pay P, so M1 is a "
        "pure loss, out of g. Source: SMS M0 + the partial M2 of predators "
        "WITHOUT a pair in the model (birds while seabirds are muted, "
        "within-group predation such as cod on haddock juveniles or whiting "
        "cannibalism); grey seal excluded, the box's pinniped predation being "
        "the harbour-seal pair. Library: benthivores 0.643 / 0.303, whiting "
        "0.626 / 0.227."
    ),
    "juvenile_outside_exchange": (
        "Juveniles exchange with the outside (section 409; a site value, "
        "written to the project). Needs Outside Density on the group.\n\n"
        "A staged group with an Outside Density migrates on its ADULTS. "
        "Ticked, its juveniles exchange with the water around the box too: "
        "each tick their box total moves towards T_A x s / (1 - s) at the "
        "group's Outside Exchange Rate, T_A the adults' target of the tick "
        "(season and outside scale included) and s the Start Share J/B of "
        "the tick. An export leaves pro rata with each cell's juveniles; an "
        "import joins the residents, pro rata with the biomass of the cells "
        "holding at least one unit and at each cell's own fill, so it brings "
        "no energy the residents do not have (the entry cells at the Arrival "
        "Fill only when no cell holds a unit). Booked as the exchange and "
        "taken out of the reward.\n\n"
        "Why: the box is a sample of a nursery far larger than itself, so "
        "what its predators eat is replaced by mixing. Unticked, the "
        "juveniles are supplied by the Recruit Import alone and the box's "
        "predators can eat them down (the planktivores sat at 0.71 of their "
        "design level, all of it juveniles). Ticked, the group's level is "
        "set outside the box: nothing in the box moves it. Not set in "
        "mareld2.yaml; payoffs change, so retrain."
    ),
    "juvenile_stage_growth": (
        "Stage growth (section 321). The growth ceiling of the material / "
        "income law, B g (s - u) p, becomes g_A (kappa J + A) (s - u) p with "
        "g_A = g / (1 + (kappa - 1) j_ref), j_ref the mean Start Share J/B "
        "(where Gross Production P was read): phi = (1 + (kappa - 1) J/B) / "
        "(1 + (kappa - 1) j_ref) per cell, 1 at j_ref, so g and the budget are "
        "unchanged. An ageing group grows less per tonne, a rejuvenated one "
        "more (SMS g_J / g_A). Set it with a Stage M1: juveniles that grow x "
        "kappa faster but die no faster pile up above the field J/B (whiting "
        "ran away in the design sandbox). Needs Material Growth Share or an "
        "income law."
    ),
    "reserve_set_point": (
        "Reserve set point (section 271, lib/world/set_point.py): with "
        "appetite reserve_room the room ends at a defended level s_T(t) "
        "instead of the full reserve, room = max(s_T B ME - R, 0). Below "
        "s_T the fish eat at full appetite (and make up losses); above it "
        "eating gains nothing.\n\n"
        "s_T follows an annual clock entrained by photoperiod, driven only "
        "by the day length and whether the days are getting longer: it "
        "falls from the Onset day length (falling days) to the Low (rising "
        "days), linearly in the photoperiod change travelled, and returns "
        "to full by the Top day length. The group target is 1 - Member "
        "share x Depth x g. Inert without the daylight calendar. Library: "
        "planktivores, herring 0.554, depth 0.5 (Bull 1996: lipid x0.49 "
        "Sep -> Apr under excess food; Berg et al. 2024), onset 13.64 h (1 "
        "Sep), low 14.11 h (15 Apr), top 17.44 h (1 Jun); "
        "research_notes/\"Ljusstyrd aptit\" design.md."
    ),
    "spawning": (
        "Spawning in the box (section 279, lib/world/spawning.py): one line "
        "per member species whose mature fish build gonads AND spawn in the "
        "box, fields separated by '|':\n"
        "  name | share | gamete MJ/t/yr | reserve share | fast cut | fast "
        "loss MJ/t/d | spawning days | start | end\n"
        "share = member share x in-box x mature (tonnes per tonne of the "
        "group); gamete energy per tonne of those fish; reserve share = the "
        "part of the gametes paid from the reserve; fast cut = the share of "
        "its normal intake a spawning fish does not eat (0 = feeds through), "
        "fast loss = its energy loss per tonne and day while fasting; "
        "spawning days = how long one fish spawns ('-' = the whole window); "
        "start / end = day length in h with '+' (lengthening days) or '-' "
        "(shortening), e.g. 6.3+ and 14.1+.\n\n"
        "Energy only: the gametes leave the reserve while shed, and the "
        "spawners' deficit lowers the top of the reserve room until each "
        "fish's spawning ends (needs appetite reserve_room; subtracted from "
        "a reserve set point). Inert without the daylight calendar. Empty = "
        "none. research_notes/\"Lek i rutan\" summary.md."
    ),
    "set_point_depth": (
        "Depth: how far the member species' target falls at the low, 0-1 "
        "(target 1 - depth). Empty or 0 = no set point."
    ),
    "set_point_member_share": (
        "Member share: the biomass share of the group that defends the "
        "set point (the other members keep target 1), so the group target "
        "is 1 - share x depth x g."
    ),
    "set_point_onset_day_length_h": (
        "Onset day length (h): on falling days, the target starts to fall "
        "when the day is shorter than this."
    ),
    "set_point_low_day_length_h": (
        "Low day length (h): on rising days, the target reaches its low at "
        "this day length (the winter solstice's day length = a low at the "
        "solstice)."
    ),
    "set_point_top_day_length_h": (
        "Top day length (h): on rising days, the target is full again at "
        "this day length."
    ),
    "set_point_observed": (
        "Observed: 1 (default) adds one observation channel, the own room "
        "to the target max(s_T - s, 0) per cell - the fish perceives its "
        "hunger; 0 = no channel (checkpoints trained without it keep "
        "their input width)."
    ),
    "juvenile_recruit_depth_table": (
        "Recruit depth shape (section 270): where the Recruit Import "
        "arrives, by the cell's bed depth, written depth: weight, ... (m; "
        "e.g. 99.9: 2.71, 100: 1, 149.9: 1, 150: 0.21, 249.9: 0.21, 250: "
        "0.05); empty = uniform over the cells.\n\n"
        "The loader reads the table at each cell's depth (linear between "
        "rows, the end values beyond them) and renormalises it to an "
        "equal-cell mean of 1, so the import total stays I. It needs a "
        "Recruit Import and the manifest's depth map (without one the "
        "import is uniform). It only places the arrivals: J then moves "
        "with B. Library: benthivores from NS-IBTS GOV (haddock age 0 in "
        "Q3, cod age 1 in Q1: the recruits settle over < 100 m beds)."
    ),
    "juvenile_start_share": (
        "Start share J/B (one value or 12 monthly values in [0, 1)): the "
        "juvenile share every world starts with, read on its start day "
        "(the annual mean without the daylight calendar)."
    ),
    "juvenile_fishing_selectivity": (
        "Fishing selectivity per impact, written impact = s_J, comma-"
        "separated (e.g. bottom_trawling = 0.15, pelagic_trawling = 4). "
        "s_J is the fishing rate on a juvenile tonne over the group's "
        "mean; an impact not listed has 1.\n\n"
        "The group's loss is unchanged; J loses sum(bf s_J) J of it, "
        "clipped to [0, min(J, the loss)]. From ICES / SMS F at age."
    ),
    "accessible_fraction": (
        "Accessible fraction f of a predation pair (0-1], edited in "
        "fg_library.yaml.\n\n"
        "The share of the prey within the predator's reach at any time, "
        "e.g. infauna in the top centimetres of the sediment. Scales the "
        "prey biomass the pair sees, in the functional response and in "
        "the harvest cap; not the observation (section 208). Since "
        "section 244.9 the library keeps it for habitat and exposure "
        "shares; prey-size shares are written as Stage Access (on a prey "
        "without a Juvenile Stage as [f, f], the same thing)."
    ),
    "capacity_depth_table": (
        "Capacity by Depth (ton per cell = t/km2): rows of depth (m) and "
        "K. K per cell is read off the project's depth map (Depth map on "
        "the Project tab), linear between rows and held at the end rows "
        "outside them. No rows, or no depth map, = the scalar Max "
        "Carrying Capacity everywhere. The preview shows K on the "
        "project's depth map; the equilibrium spawn starts at K (1 - (F + "
        "M2)/r) on it, F from the active baseline maps. Benthos: anchored at the in-grid stations at 100 "
        "and 300 m (sections 207, 209). Saved to the library with Apply "
        "Changes."
    ),
    "depth_map": (
        "Depth map of the project (simulation_settings.depth_map): a .npz "
        "with a 2-D array 'depth' in metres per cell, resampled to the "
        "grid like the impact maps (tools/make_depth_map.py writes "
        "maps/depth.npz from EMODnet). Used in training and inference: "
        "K per cell from every group's Capacity by Depth table, the "
        "equilibrium spawn, and the env_driven ref 'depth'. Stored "
        "relative to the project file. Adds no observation channel, so "
        "checkpoints stay valid, but K and the start pattern change with "
        "it. A configured map that cannot be read stops the loading."
    ),
    "ndm:energy_content": (
        "Energy Content (MJ per tonne). What a predator gains per tonne "
        "eaten, times the pair's Assimilation Factor. Non decision "
        "makers have no energy reserve, so this is their only energy "
        "role: it sets their value as food."
    ),
    "seed_rate": (
        "Seed Rate (fraction of K per tick).\n\n"
        "Every cell receives seed rate x K x a random factor (0.1x-10x, "
        "log-uniform) each tick: spores, larvae and drift-in from "
        "outside. It is the only way back from a grazed-out cell, "
        "since zero biomass cannot grow logistically. 0 = no "
        "recolonisation; too high a value keeps every cell green "
        "whatever the grazing."
    ),
    "light_saturation": (
        "Light Saturation I_k (umol photons/m2/s; one value or 12 "
        "monthly values Jan..Dec; 0/empty = off).\n\n"
        "Makes growth light-limited on the Daylight calendar. "
        "Photosynthesis follows a P-I curve tanh(I / I_k), averaged "
        "over the mixed layer and the tick, so growth is zero at night "
        "and low in a deep or dark winter mixed layer. Max Growth is "
        "then multiplied by P(t) / P_ref (see Light Reference Day).\n"
        "Needs the Daylight calendar and the Light climate; ignored "
        "while Daylight is off. Library phytoplankton: 12 monthly values "
        "from 111 (Nov) to 298 (Jul)."
    ),
    "water_layer": (
        "Which layer of the water column the producer lives in: 'mixed' "
        "(the default, empty) or 'subsurface' (section 180).\n\n"
        "A subsurface producer sits between the mixed layer and the "
        "manifest's nutrients.subsurface_layer.bottom_m: its light comes "
        "through the mixed layer and decays below it at the layer's own "
        "attenuation, its nutrient pool is fed from the reservoir below "
        "and feeds the mixed layer's pool, and a deepening mixed layer "
        "entrains its water and algae (the autumn bloom). Grazers that "
        "feed on concentration dilute it over the layer thickness. Needs "
        "exactly one mixed and one subsurface producer, with one nutrient "
        "yield."),
    "nutrient_half_saturation": (
        "Nutrient Half-Saturation k_N (umol N/l; 0/empty = off).\n\n"
        "Gives the producer a dissolved nutrient pool per cell (section "
        "172). Growth becomes Max Growth x light x N / (N + k_N) x B and "
        "is paid out of the pool, instead of logistic growth toward the "
        "Carrying Capacity, which then only caps the stock. The pool is "
        "refilled from below the mixed layer (project: "
        "simulation_settings.nutrients) and by grazing (Grazing "
        "Regeneration). Ignored unless the project enables nutrients; "
        "needs the Daylight light climate (its mixed-layer depths)."
    ),
    "nutrient_yield": (
        "Nutrient Yield (ton/cell of producer per umol N/l in a 1 m water "
        "column).\n\n"
        "Converts the nutrient concentration to the biomass it can make: "
        "1 umol N/l over 1 m = 14 mg N/m2, times the Redfield C:N mass "
        "ratio and divided by the producer's carbon : wet-weight ratio. "
        "The pool is kept in the producer's own units (ton/cell), so this "
        "is the only stoichiometry in the model."
    ),
    "grazing_regeneration": (
        "Grazing Regeneration (0-1).\n\n"
        "Share of the producer biomass removed by grazers that returns to "
        "the nutrient pool at once (excretion, sloppy feeding, fast "
        "remineralisation in the mixed layer). The rest leaves the cycle "
        "with the grazers. It sets the regenerated, summer production."
    ),
    "stress_loss_max": (
        "Stress Loss Max (fraction of the biomass per tick at full "
        "nutrient exhaustion; 0/empty = off).\n\n"
        "Lysis and aggregate sinking once the nutrient pool runs dry "
        "(section 175): extra loss L_s x c(1 - f)/(f + c), f = N/(N + "
        "k_N) the growth's nutrient limitation. 0 when nutrients are "
        "replete, L_s when exhausted. Exported, not returned to the pool. "
        "Literature after nutrient exhaustion: 0.1-0.5 per day "
        "(0.025-0.125 per 6 h tick). Needs the nutrient pool."
    ),
    "stress_loss_shape": (
        "Stress Loss Shape c (0/empty = 0.1).\n\n"
        "How fast the stress loss rises as nutrients run out. 0.1 is "
        "ERSEM's diatom lysis curve (0.045 / 0.125 / 0.5 per day at f = "
        "1 / 0.3 / 0) without its replete baseline."
    ),
    "stress_regeneration": (
        "Stress Regeneration (0-1).\n\n"
        "Share of the nutrient-stress loss (lysis) that is remineralised "
        "in the mixed layer and returned to the nutrient pool; the rest "
        "sinks out (section 177)."
    ),
    "growth_efficiency": (
        "Growth Efficiency (0-1, grazing non decision makers).\n\n"
        "Tonnes of grazer grown per tonne of prey it takes (gross growth "
        "efficiency). Microzooplankton: 0.3 (Straile 1997). A non "
        "decision maker with a checked, attack-rate-carrying pair in "
        "the FG Interactions grazes in the population step (section 177)."
    ),
    "excretion_regeneration": (
        "Excretion Regeneration (0-1, grazing non decision makers).\n\n"
        "Share of the eaten prey not turned into growth that returns to "
        "the prey's nutrient pool as excreted ammonium. 0.571 x (1 - "
        "0.3) = 0.4 of the intake for microzooplankton."
    ),
    "egestion_regeneration": (
        "Egestion Regeneration (0-1, grazing non decision makers; section "
        "202).\n\n"
        "Share of the egesta - (1 - growth efficiency) x (1 - excretion "
        "regeneration) of the intake - that returns to the grazed "
        "producer's nutrient pool, beside the excretion. 1.0 for "
        "microzooplankton: 0.7 x 0.429 = 0.30 of its intake. 0 = the "
        "egesta leave the system."
    ),
    "mortality_regeneration": (
        "Mortality Regeneration (0-1; section 202).\n\n"
        "Share of the group's natural mortality M1 that is remineralised "
        "in the water column and returns to the producers' nutrient "
        "pools in the same tick. With the two-layer column the return is "
        "split between the mixed and the subsurface pool by where the "
        "group fed this tick (thickness shares if it fed on neither). "
        "0.5 for zooplankton and microzooplankton (ERSEM pe_R1). Inert "
        "without nutrient pools; does not change the derived growth."
    ),
    "grazing_q10": (
        "Grazing Q10 (grazing non decision makers; 0/empty = none).\n\n"
        "Temperature multiplier on the grazing rate, Q10^((T - T_ref)/10), "
        "T from the group's layer in the project's water temperature "
        "(needs the Daylight calendar). Microzooplankton: 2.6."
    ),
    "grazing_t_ref": (
        "Grazing Reference Temperature (deg C).\n\n"
        "The temperature the grazing pair's rates are given at "
        "(microzooplankton: 10 C)."
    ),
    "light_reference_day": (
        "Light Reference Day (day of year 1-365; 0/empty = 105, mid "
        "April): the day on which the light-limited growth factor is 1, "
        "i.e. on which Max Growth applies unchanged. Other days are "
        "scaled by their light relative to this day - the factor is not "
        "normalised over the year. Used only with Light Saturation > 0."
    ),
    "ndm:current_response": (
        "External Forces (0-1): the share of the water's drift "
        "(wind/currents) the group is carried by.\n\n"
        "Only active with --currents on. Each tick a fraction (drift "
        "strength x 0.5 x this value) of the cell's biomass is moved "
        "downstream. 1 = passive drifter (phytoplankton), 0 = attached "
        "(the benthic groups). An empty field means 1 for non decision "
        "makers."
    ),

    # ------------------------------------------------------------------
    # Interaction matrices (row = predator, column = prey)
    # ------------------------------------------------------------------
    "matrix:preys_on": (
        "Predation: checked = the row group eats the column group.\n\n"
        "Gives the predator an 'Eat <prey>' action (masked where the "
        "prey is absent), adds the pair to the functional response, "
        "makes the pair's Predation Mortality count in the prey's "
        "growth, and forces Observability on. A predator with exactly "
        "one prey is a specialist and gets a type III (sigmoid) "
        "response, a generalist type II. Changing the diet changes the "
        "action set: retraining is required."
    ),
    "matrix:predation_mortality": (
        "Predation Mortality M2 (per year, from the literature): the "
        "mortality the row predator causes in the column prey.\n\n"
        "It does NOT kill anything in the tick - actual predation comes "
        "from the functional response. It is added to the prey's "
        "derived Max Growth so the prey can sustain that pressure:\n"
        "  checking a predator raises the prey's growth, unchecking "
        "lowers it.\n"
        "Counts only while Predation is checked, the predator is active "
        "and the prey has r_max > 0."
    ),
    "matrix:observes": (
        "Observability: checked = the row group sees the column group.\n\n"
        "Adds 5 policy inputs: the column group's VISIBLE biomass in "
        "the own cell and in the 4 neighbours (hiding and the pair's "
        "Visibility Floor apply). A group always observes itself, and "
        "always observes its prey. Observing predators lets a policy "
        "learn to flee or hide. Any change alters the input size: "
        "existing checkpoints become invalid."
    ),
    "matrix:encounter_own": (
        "Encounter, own cell (section 275): what the row MEETS of the column "
        "in its own cell during a tick, as components 'share:kappa, ...'.\n\n"
        "Each tick one draw per pair decides whether the row met the column: "
        "P(met) = sum share (1 - exp(-kappa n)), n the column's visible "
        "density (t/km2). Met: the input shows n; not met: 0. kappa is "
        "encounters per 6 h tick per t/km2 (the library's tick; the loader "
        "rescales it to --tick-length); inf = a diffuse target (plankton and "
        "krill layers, bed fauna, the row's own biomass) met wherever "
        "present. One component per observer member and target unit (e.g. "
        "day schools and night singles). The own cell is always entered, so "
        "the shares sum to 1.\n\n"
        "Derived from detection radii, swim paths and target units by "
        "research_notes/Observabilitetsparen/scripts/encounter_components.py "
        "(apply_encounter.py writes the library); not a fit. Once one pair "
        "carries the rule, every observed pair must, the diagonal included: "
        "Apply refuses otherwise, as the loader does. Both Encounter "
        "matrices go together. Changing them changes what the inputs mean: "
        "retrain."
    ),
    "matrix:encounter_neighbour": (
        "Encounter, neighbours (section 275): the same components for each "
        "of the 4 neighbour cells, 'share:kappa, ...'.\n\n"
        "The shares sum to P(enter), the share of the row's 6 h tracks "
        "(correlated random walk) that enter a given neighbour: 0 for a row "
        "that does not move (zooplankton). Per neighbour one draw: met shows "
        "the density, entered but not met shows 0, not entered shows the "
        "row's own-cell reading after its own draw, so nothing leaks through "
        "the neighbours. The path inside an entered neighbour is split in two "
        "equal-count bins (one component each). Replaces the section 273 "
        "Neighbour Weight, which the editor no longer edits."
    ),
    "matrix:assimilation_factor": (
        "Assimilation Factor (0-1; default 1): share of the prey's "
        "Energy Content the predator actually absorbs. The prey biomass "
        "is removed in full; the rest is lost (faeces, inedible parts). "
        "Low values make a prey poor food: the predator must eat more "
        "of it to break even."
    ),
    "matrix:handling_time": (
        "Handling time h (ticks per tonne of prey per tonne of "
        "predator).\n\n"
        "Time spent catching and digesting. It sets the CEILING of the "
        "functional response: at most 1/h tonnes of prey per tonne of "
        "predator per tick, however dense the prey. With the attack "
        "rate a the half-saturation density is 1/(a*h) t/cell. "
        "0 = no ceiling: "
        "linear intake a*B when the project has any pair with h > 0 or "
        "a specialist, otherwise a flat a per tick."
    ),
    "matrix:visibility_floor": (
        "Visibility Floor for this pair (0-1; empty = use the prey's "
        "own Visibility Floor).\n\n"
        "The share of the prey that THIS predator still detects when "
        "the prey hides. Detection is a property of the pair: a "
        "porpoise's biosonar is not fooled by the darkness and depth "
        "that hide herring from seabirds. Limits both what the "
        "predator can eat and what it observes."
    ),
    "matrix:dark_ratio": (
        "Dark Ratio (0-1; empty or 1 = not light dependent): the row "
        "predator's attack rate in darkness relative to full daylight. "
        "Only with the Daylight calendar on.\n\n"
        "  a(t) = a * (rho + (1 - rho) * F(t)) / annual mean\n"
        "F = daylight detection (0 night, 1 day). The library attack "
        "rate stays the annual mean, so the pair hunts harder by day "
        "and less at night, and the season shifts the balance. 0.1 = "
        "strongly visual hunter."
    ),
    "matrix:light_threshold_deg": (
        "Light Threshold (sun elevation in degrees, -18..10; empty = "
        "-6, end of civil twilight): the sun elevation at which the "
        "predator's detection is half way between dark and light. A "
        "lower value = a predator that still sees well in twilight. "
        "Used only with a Dark Ratio < 1 and the Daylight calendar on."
    ),
    "matrix:stage_access": (
        "Stage Access f_J, f_A: the share of the column group's juvenile "
        "and of its adult tonnes this predator can reach (two values in "
        "[0, 1]; columns are the groups with a Juvenile Stage).\n\n"
        "The pair sees f_J J + f_A (B - J) of the prey's visible biomass, "
        "in the functional response and in the harvest cap, and takes "
        "from each part in that ratio; the harvest cap acts per part. "
        "Derived from the predator's prey-size window (largest prey "
        "length / predator length, stomach data) on the prey's stage "
        "lengths, member-weighted for a pooled group. Empty = both parts "
        "at the pair's accessible_fraction (1 unless set in the library); "
        "a pair cannot carry both. Section 223.32, research_notes/"
        "\"Arsungarnas andel\" (A-ring) parameters_B.md.\n\n"
        "A column without a Juvenile Stage (shown when a pair already "
        "carries a Stage Access on it) is one pool: the pair sees one "
        "share of the whole group, so f_J must equal f_A - the same as an "
        "accessible fraction (section 244.9; the library writes prey-size "
        "shares this way, habitat shares as accessible_fraction)."
    ),
    "matrix:max_intake_rate": (
        "Attack Rate a of this pair (the library key max_intake_rate on "
        "the pair; empty = the row's own Max Intake Rate in the FG "
        "Editor).\n\n"
        "Type II: intake = a B_prey / (1 + a h B_prey + w B_pred) per "
        "tonne of predator, a per tonne of prey per cell; the "
        "half-saturation density is 1/(a h). Type III: a is per "
        "(t/cell)^2 and the half-saturation 1/sqrt(a h). The ceiling 1/h "
        "(Handling time) does not move with a. With several attacked "
        "prey the denominator is shared, 1 + sum_k p_k h_k a_k B_k + w "
        "B_pred (section 242). Derive a from encounter "
        "theory or diet data, never from model output (section 220). "
        "Library values are per 6 h tick; another tick length rescales "
        "them at load."
    ),
    "matrix:functional_response": (
        "Functional Response: the Holling type of this pair, 2 or 3 "
        "(empty = by diet breadth: a specialist gets Type III, a "
        "generalist Type II; section 141).\n\n"
        "Type III (prey switching) gives the prey a refuge at low "
        "density; its attack rate is per (t/cell)^2. Measured prey "
        "switching in North Sea gadoids is negative, so every fish -> "
        "fish pair is Type II (section 209)."
    ),
    "matrix:mixed_layer_reference_m": (
        "Mixed-Layer Reference Depth M_ref in metres (empty = a constant "
        "attack rate).\n\n"
        "A grazer feeds on concentration, not on the column total: with "
        "M_ref the pair's attack rate is a M_ref / M(t), M(t) the month's "
        "mixed-layer depth from the Daylight light climate (a prey in the "
        "subsurface layer: M_ref / H(t), H the layer's thickness; "
        "sections 177, 180). The library a is then the value at a mixed "
        "layer of M_ref. Needs the Daylight calendar."
    ),
    "matrix:accessible_fraction": (
        "Accessible Fraction f in (0, 1] (empty = 1): the share of the "
        "column group within the row's reach (infauna out of reach, "
        "Nephrops in burrows, prey outside the size window).\n\n"
        "Scales the prey biomass in the pair's functional response and "
        "harvest cap; the observations are untouched. On a group with a "
        "Juvenile Stage a pair takes either this or a Stage Access "
        "(f_J, f_A), not both (section 208)."
    ),
    "matrix:impact_affects": (
        "Impact Affects: checked = the row group is affected by the "
        "column impact (fishing, noise, ...). The effect itself is "
        "defined by the pair's Impact Table; unchecked, or an empty "
        "table, means no effect. Every group can carry impacts; a non "
        "decision maker (e.g. bottom trawling on the benthos) feels only "
        "the biomass factor."
    ),
    "matrix:impact_table": (
        "Impact Table: how strongly the impact value in a cell affects "
        "the row group. Rows of (value, biomass factor, energy factor), "
        "linearly interpolated and clamped at the ends. Biomass factor "
        "= fraction of the cell's biomass lost per tick; energy factor "
        "= extra cost added to all action costs (decision makers only). "
        "Click to edit."
    ),

    # ------------------------------------------------------------------
    # Derived growth_rate panel (FG Interactions tab). Each term of a
    # row has its own key; the editor puts the FG's own numbers above.
    # ------------------------------------------------------------------
    "growth:panel": (
        "Derived growth_rate: every group's growth rate as computed from "
        "its literature budget (lib/world/growth_budget.py), live.\n\n"
        "Recomputed whenever a Predation cell, an M2 value, an "
        "assimilation factor or a handling time changes, or r_max, "
        "Natural Mortality, the Maintenance Level, Max Energy Reserve, "
        "Energy Content, Resting Metabolism, the Eat cost or Max Intake "
        "Rate is edited in the FG Editor (the last five through the "
        "ideal reserve s*), and Income growth kappa or Feeding season "
        "(the 12 / months factor). Applying an FG re-derives every group, since "
        "a prey's energy moves its predators' s*. Muted groups count as absent "
        "predators. The values are written to the library's "
        "growth_rate with 'Apply All Matrix Changes'. Hover over each "
        "term of a row for what it means."
    ),
    "growth:dm_formula": (
        "Decision maker budget:\n"
        "  g = (r_max + M1 + sum M2) / ((s* - u) x 1460)\n\n"
        "g is the group's Max Growth: per tick a cell grows by "
        "B x g x (s - u). Under ideal conditions (unlimited best prey, "
        "eating every tick) the reserve settles at s*, below a full "
        "reserve because appetite falls as the store fills, and over a "
        "year the growth there is (s* - u) x 1460 x g = r_max + M1 + "
        "sum M2, the GROSS growth. So a well-fed population at low "
        "density can pay its natural mortality (M1) and the predation "
        "pressure of its checked predators (M2) and still grow at its "
        "literature rate r_max. Hungrier populations grow less "
        "(section 160).\n\n"
        "Income-funded group (Income growth kappa > 0, section 184): "
        "g x 12 / Feeding season. It grows only out of what it eats, "
        "G = min(kappa x intake - costs, B x g x (s - u) x energy "
        "content), so the budget has to be produced in its feeding "
        "months; the food decides when. A material-capped group "
        "(Material growth share > 0, section 244) is sized the same way."
    ),
    "growth:ndm_formula": (
        "Non decision maker budget:\n"
        "  r = (r_max + M1 + sum M2) / 1460\n\n"
        "r is the logistic growth rate per tick: at low density "
        "(B << K) and with full light the producer grows about r per "
        "tick, r_max + M1 + sum M2 per year. M1 is the group's own "
        "loss (respiration, sinking, lysis; section 173). No s* - u "
        "factor, as they have no energy reserve."
    ),
    "growth:growth_rate": (
        "g, the derived growth rate per tick at the library tick of "
        "6 h.\n\n"
        "Decision maker: Max Growth, dB = B x g x (s - u) per tick "
        "(for an income-funded or material-capped group the ceiling of "
        "the growth it builds out of this tick's intake).\n"
        "Non decision maker: the logistic r.\n"
        "It replaces the hand-set Max Growth in the FG Editor, which is "
        "read-only while r_max > 0. A run with another --tick-length "
        "converts it in memory as (1 + g)^k - 1; the library keeps the "
        "6 h value."
    ),
    "growth:r_max": (
        "r_max (per year, FG Editor): the literature maximum NET "
        "population growth at low density - recruitment and individual "
        "growth with all mortality already removed. It is the part of "
        "the budget that is left as real increase once M1 and M2 are "
        "paid. Checking or unchecking predators never changes it; it "
        "is the invariant the budget is built around."
    ),
    "growth:somatic": (
        "Somatic production P (per year) of an open population (section "
        "250): the field growth of the fish in the box that g pays at the "
        "reference reserve, g = P / ((s* - u) x ticks per year). r_max and "
        "the booked M2 are not in it: the recruits are imported and the "
        "box's level is set by the realised losses."
    ),
    "growth:m1": (
        "M1, Natural Mortality as an annual rate:\n"
        "  M1 = -1460 x ln(1 - natural_mortality per tick)\n\n"
        "Losses not modelled as predation by another group (disease, "
        "age, unmodelled predators); set in the FG Editor. Adding it to "
        "the budget lets the population replace those losses.\n"
        "Shown here always, but a run with --mortality off applies no M1 in the tick and leaves it out of g too: "
        "growth is then lower by this term's share."
    ),
    "growth:m2": (
        "M2, Predation Mortality of a checked predator on this group "
        "(per year; the Predation Mortality matrix in the FG "
        "Interactions tab).\n\n"
        "The literature mortality that predator causes. It is added to "
        "the prey's growth so the prey can sustain that pressure; it "
        "kills nothing by itself - real predation in the tick comes "
        "from the predator's functional response. Unchecking the pair, "
        "or muting the predator, removes the term. Counts only for "
        "decision-maker predators with M2 > 0."
    ),
    "growth:gate": (
        "s* - u: the energy surplus at the reserve s* this group settles "
        "on under ideal conditions, minus its Maintenance Level u (FG "
        "Editor).\n\n"
        "Growth per tick is g x (s - u) (its ceiling for an "
        "income-funded or material-capped group). The hunger gate closes as the "
        "reserve fills, so a full reserve (s = 1) is never reached and "
        "dividing by 1 - u left every group short of its budget. s* is "
        "where an animal with unlimited prey of its best checked pair, "
        "eating every tick at the Holling ceiling, settles once the growth "
        "is paid from the reserve and dilutes it; dividing by s* - u makes "
        "the production there equal to the gross annual rate (section "
        "160). It depends on the predator's Max Energy Reserve, energy "
        "content, Resting Metabolism, feeding cost and the best prey's "
        "energy, assimilation and handling time. A budget above what that "
        "energy allows is an error, and so is a g above Max Energy "
        "Reserve / energy content (the mass balance caps it). A group "
        "without that data uses 1 - u."
    ),
    "growth:ticks_per_year": (
        "1460 = ticks per year at the library tick length "
        "(365 days x 24 h / 6 h). Converts the annual rates of the "
        "budget into a per-tick growth rate. The library is always "
        "calibrated at 6 h, whatever --tick-length a run uses."
    ),
    "growth:season": (
        "12 / Feeding season: an income-funded group (Income growth kappa "
        "> 0) grows only while it eats, so its annual budget has to be "
        "produced in its feeding months and g is raised by this factor "
        "(section 184). The months size the rate; when the group grows "
        "is decided by its food. s* is unchanged."
    ),
    "growth:hand_set": (
        "This group has no r_max (or r_max = 0), so its growth rate is "
        "the value typed as Max Growth in the FG Editor. It does not "
        "follow the predation matrix: checking a predator does not "
        "raise it. Set r_max > 0 to derive it from the budget."
    ),
    "growth:library_note": (
        "The library (fg_library.yaml) still holds this older growth "
        "rate. The derived value in front of it is what the current "
        "matrix gives; it is written to the library with 'Apply All "
        "Matrix Changes' (or Apply Changes in the FG Editor). Runs "
        "derive it at load anyway; until then only the equilibrium spawn "
        "pattern reads the stored value."
    ),
    "growth:error": (
        "The budget cannot be computed: the Maintenance Level must be "
        "below 1 (otherwise there is no growth window) and Natural "
        "Mortality below 1 per tick. Fix the value in the FG Editor."
    ),

    # ------------------------------------------------------------------
    # Impact editor and impact tables
    # ------------------------------------------------------------------
    "impact_value_range": (
        "Value Range (Min, Max; in the impact's unit). Training only, "
        "and only for an observable impact without an active baseline "
        "map; otherwise it sets no field.\n\n"
        "The range of the random impact field each rollout. Without a "
        "spawn shape every cell is uniform in [Min, Max]; with one, the "
        "pattern is stretched to [Min, Max]. Min = Max gives a constant "
        "field. Training the policies over the whole range of "
        "intensities they may meet lets them respond to any project "
        "scenario. Inference ignores it and uses the .npz maps. Also "
        "sets the allowed values in the Impact Tables."
    ),
    "impact_observable": (
        "Observable by policy: the decision makers see this impact.\n\n"
        "On: adds 5 inputs per policy (the impact value in the own cell "
        "and 4 neighbours), so groups can learn to avoid it; the field "
        "is spawned with the Spawn Strategy below.\n"
        "Off: the impact is zero during training unless it has an active "
        "baseline map, and an inference map still acts on mortality and "
        "costs while the policies cannot see it.\n"
        "Changing it alters the input size: retraining is required."
    ),
    "impact_observed_by": (
        "Observed by: the decision makers that see this observable impact, "
        "as comma-separated group ids (e.g. predatory_fish). Empty = every "
        "decision maker.\n\n"
        "Every policy keeps the impact's 5 inputs; a group outside the list "
        "reads them as zero. The impact's cost and mortality act on every "
        "group with an Impact Table, seen or not. Section 300: the water "
        "column's shallow-bed habitat term is seen by the water column only.\n"
        "Changing it changes what the inputs mean: retraining is required."
    ),
    "impact_baseline_map": (
        "Baseline map: today's field of this impact as a .npz, one value "
        "per cell (e.g. fishing effort in the cell).\n\n"
        "Training: every training world and the training viewer's probes "
        "get this map, whether or not the policies can observe the impact, "
        "so they train in today's world; it replaces the spawned field of "
        "an observable impact.\n"
        "Inference: not read. Add the same file under the Inference tab "
        "to keep today's field in an inference world, or another file "
        "for a scenario (closed wind farm, changed quotas) - one field "
        "per impact, never added on top.\n"
        "No baseline map: absent from training unless observable. Adds "
        "no inputs; checkpoints stay valid."
    ),
    "impact_baseline_map_mute": (
        "Mute the baseline map: training worlds run as if this impact had "
        "no baseline map, and the file stays stored. The training viewer's "
        "probes run without it too, and the equilibrium start pattern "
        "counts it as absent in training and inference alike. "
        "Inference maps are not touched. An observable impact gets its "
        "spawned field back. No inputs change; checkpoints stay valid."
    ),
    "impact_table_value": (
        "Impact value (in the impact's unit) at which this row's "
        "factors apply. Rows are sorted by value and interpolated "
        "linearly; below the first and above the last row the end "
        "values apply. Limited to the impact's Value Range."
    ),
    "impact_table_biomass_factor": (
        "Biomass factor (0-1): FRACTION OF THE CELL'S BIOMASS LOST PER "
        "TICK at this impact value (not the surviving fraction). Applied "
        "before predation, reserve in proportion; the losses of several "
        "impacts add up. Small numbers matter: 0.001 per 6 h tick, "
        "sustained, removes about 77 % of a population in a year."
    ),
    "impact_table_energy_factor": (
        "Energy factor (0-1): EXTRA METABOLIC COST at "
        "this impact value. Added to the cost multiplier of every "
        "action, (1 + sum of energy factors) x the normal Rest/Eat/Move "
        "cost - e.g. stress from noise. 0.5 = all action costs 50 % "
        "higher in that cell. It does not remove reserve directly."
    ),

    # ------------------------------------------------------------------
    # Spawn strategy
    # ------------------------------------------------------------------
    "spawn_mode": (
        "Spawn mode: how the group's starting biomass is spread over "
        "the grid at the start of each rollout (training and "
        "inference).\n"
        "Uniform = evenly; Perlin = smooth patches; Colony = a few "
        "aggregations; Env-driven = follows other groups' fields.\n"
        "Every occupied cell gets at least 5 x the Indivisible Weight; "
        "the total stays exactly the drawn biomass. See the Info panel "
        "for the selected mode."
    ),
    "impact_spawn_mode": (
        "Spawn mode of this impact's random training field. The shape "
        "is stretched to the Value Range (Colony jitter keeps absolute "
        "levels). Env-driven and Equilibrium have no fields to follow "
        "for impacts: they give a constant field at Min, Env-driven "
        "unless noise is added. See the Info panel for the selected mode."
    ),
    "spawn_templates": (
        "Saved spawn settings for this group (or impact) and the "
        "current mode. Pick one to load it; Save stores the current "
        "parameters under a name, Delete removes the selected one. "
        "Stored in the project file."
    ),
    "spawn_scale": (
        "Scale (cells): width of the smoothing of the base octave, "
        "i.e. the typical patch size. Larger = fewer, bigger patches. "
        "Not scaled with the grid size."
    ),
    "spawn_octaves": (
        "Octaves (1-6): number of noise layers. Each further octave "
        "adds finer detail (scale / lacunarity) on top of the base "
        "patches."
    ),
    "spawn_persistence": (
        "Persistence (0-1): amplitude of each octave relative to the "
        "previous one. Low = smooth large patches; high = rough, "
        "detailed field."
    ),
    "spawn_lacunarity": (
        "Lacunarity (~2): factor by which the patch size shrinks from "
        "one octave to the next."
    ),
    "spawn_threshold": (
        "Threshold (0-1): subtracted from the normalised field; cells "
        "that fall to 0 or below get no biomass. Higher = fewer, "
        "sharper-edged patches with empty water between."
    ),
    "spawn_min_frac_of_max": (
        "Min frac of max (0-1; 0 = off): every non-empty cell is lifted "
        "to at least this fraction of the strongest cell. Cells already "
        "zeroed stay empty. High values (> 0.5) flatten the field "
        "towards uniform."
    ),
    "spawn_n_colonies": (
        "N colonies: number of aggregation centres, placed at random "
        "allowed cells. Scaled with the grid's area relative to the "
        "Reference Grid. Few colonies suit apex predators with small, "
        "clumped populations."
    ),
    "spawn_sigma_cells": (
        "Sigma (cells): radius (Gaussian sigma) of each colony. Small = "
        "tight clusters; large = diffuse aggregations."
    ),
    "spawn_amplitude_mode": (
        "Amplitude mode.\n"
        "uniform: all colonies equally strong, summed.\n"
        "jitter: each colony gets its own random strength in "
        "[amplitude min, amplitude max], colonies combine by maximum. "
        "Mainly for impacts: sources of different strength (e.g. noise "
        "at different levels) keep their absolute levels. For biomass "
        "only the relative shape changes."
    ),
    "spawn_amplitude_min": (
        "Amplitude min (0-1): lower bound of each colony's random "
        "strength in jitter mode, relative to the range (for impacts: "
        "Min + (Max - Min) x amplitude)."
    ),
    "spawn_amplitude_max": (
        "Amplitude max (0-1): upper bound of each colony's random "
        "strength in jitter mode, relative to the range."
    ),
    "spawn_floor": (
        "Floor: subtracted from the combined weight; cells that fall to "
        "0 or below get no biomass. Acts as a threshold - higher = "
        "only the strongest areas of the referenced fields are "
        "occupied."
    ),
    "spawn_noise_amp": (
        "Noise amplitude (0 = none): strength of a smooth random field "
        "added to the weights, so the group follows its references "
        "loosely instead of copying them."
    ),
    "spawn_noise_scale": (
        "Noise scale (cells): patch size of the added noise field."
    ),
    "spawn_refs": (
        "Refs: other groups' freshly spawned biomass fields this group "
        "follows. Weight = sum over refs of weight x transform(field), "
        "e.g. zooplankton following phytoplankton. Referenced groups "
        "are spawned first; refs to unknown, muted or later groups are "
        "skipped."
    ),
    "spawn_ref_name": (
        "Ref name: id of the group whose spawned biomass field is used "
        "(e.g. phytoplankton)."
    ),
    "spawn_ref_weight": (
        "Ref weight: signed multiplier of the transformed field. "
        "Positive = attracted to it, negative = avoids it."
    ),
    "spawn_ref_transform": (
        "Ref transform applied to the field before weighting:\n"
        "linear = as is; exp = strongly peaked on the densest cells; "
        "invert = 1 - field/max (high where the reference is low); "
        "gauss_smooth = blurred, for a looser association."
    ),

    # ------------------------------------------------------------------
    # Inference tab
    # ------------------------------------------------------------------
    "inference_initial_biomass": (
        "Initial Biomass (tonnes over the whole grid) for inference.py "
        "and the training probe rollout. Replaces the training range: "
        "no random draw, so scenarios ('noll' vs 'projekt') start from "
        "the same state. Spread with the group's Spawn Strategy, energy "
        "reserve at the Start Fill table's value, else 70 % of full. Scaled with the grid area like the "
        "training range. Empty = 0: the group starts absent."
    ),
    "inference_impact_map": (
        "Impact map (.npz) for inference.py, not read by the training "
        "tool or its probes: a 2-D array (the array named "
        "after the impact, else the first one) with the impact value "
        "per cell, resampled to the grid. Used as is - not clipped to "
        "the Value Range - for every active impact, observable or not. "
        "No map = a zero field. Drop a file here or click to browse."
    ),
    "inference_impact_map_mute": (
        "Mute this inference map: inference.py gets a zero field for this "
        "impact, and the file stays stored. The training tool, its probes "
        "included, reads only the baseline map."
    ),
    # ---- Section 275.9: fields made editable -------------------------------
    "member_species": (
        "Member species (display only): the species or taxa the group "
        "stands for, shown when the live viewer's mouse rests on the "
        "group.\n\n"
        "Entries separated by ';' (names may hold commas): 'name' or "
        "'name = share', the share a fraction of the group's biomass "
        "(biomass-weighted, e.g. herring = 0.554). A remainder of several "
        "species is 'others[n] = share', n the number of species. The "
        "shares sum to at most 1 (1 % rounding allowed). Names are "
        "translated where the viewer knows them (lib/viz/i18n.py SPECIES); "
        "an unknown name is shown as written. Nothing in the simulation "
        "reads it."
    ),
    "reserve_reference_fill": (
        "Reserve eaten with the prey (section 140): empty = a predator gains "
        "only the lean body (Energy Content) per tonne eaten. A value turns "
        "it on (prey_includes_reserve): the predator also gets the prey's "
        "energy reserve with each tonne, as a fish's fat and liver are "
        "eaten with it.\n\n"
        "The value is the reserve fill (0-1) at which the static prey "
        "quality is taken - the gates, the predators' ideal reserve s* and "
        "their derived growth (Energy Content + fill x Max Energy Reserve). "
        "Take the field fill at the season the prey is mostly eaten "
        "(planktivores 0.5, the gadoids 0.45, mackerel its reference fill "
        "0.672). Changing it re-derives the predators' growth_rate."
    ),
    "matrix:food_threshold": (
        "Food Threshold F0 of a grazing non decision maker's pair (section "
        "177; t/km2 at the pair's reference depth, empty = none).\n\n"
        "ERSEM's food-perception term: the grazer perceives F F / (F + F0) "
        "of the prey F, so the response turns sigmoid at low prey and the "
        "prey keeps a refuge. With a Mixed-Layer Reference Depth it is "
        "scaled with the mixed layer like the half-saturation. Rows: the "
        "non decision makers that graze (microzooplankton)."
    ),
    "matrix:edibility_floor": (
        "Edibility Floor e0 of a grazing pair (section 182; [0, 1]): the "
        "edible share of a producer whose nutrient pool is empty.\n\n"
        "The grazer sees e = e0 + (1 - e0) N/(N + K) of the producer, N "
        "its nutrient pool as a concentration and K the Edibility "
        "Half-Saturation: as the pool runs dry the community shifts to "
        "cells (forms) the grazer cannot take - the late-summer Ceratium "
        "layer at the pycnocline. Given together with the half-saturation "
        "or both empty (no edibility term). Needs the project's Nutrients."
    ),
    "matrix:edibility_half_saturation_umol_l": (
        "Edibility Half-Saturation K of a grazing pair (section 182; umol "
        "N/l, > 0): the pool concentration at which half of the producer "
        "above the floor is edible. Given together with the Edibility Floor "
        "or both empty."
    ),
    "nutrients_enabled": (
        "Nutrient pool (simulation_settings.nutrients, sections 172, 174): "
        "the producers with a Nutrient Half-Saturation grow on a per-cell "
        "nitrate pool, r L(t) B N/(N + k_N Y M), instead of logistically, "
        "supplied from below the mixed layer (Evans & Parslow) and by the "
        "regeneration shares. Needs the Daylight calendar's light climate "
        "(the monthly mixed layer). Adds no input channel."
    ),
    "nutrients_surface_umol_l": (
        "Surface nitrate (umol/l), 12 monthly values Jan..Dec: the mixed-layer "
        "pool's initial concentration, taken at the start day's month "
        "(SHARK A17)."
    ),
    "nutrients_sub_mixed_layer_umol_l": (
        "Nitrate just below the mixed layer (umol/l), 12 monthly values: "
        "N0(t), the water the exchange mixes into the pool (Evans & "
        "Parslow). With the subsurface layer on it is that layer's initial "
        "concentration instead; the reservoir then supplies the new "
        "nitrogen."
    ),
    "nutrients_exchange_m_per_day": (
        "Exchange across the pycnocline (m/day): one number or 12 monthly "
        "values (stratified summer vs winter storms; mareld2: 1.0 Nov-Feb, "
        "0.05 in summer, section 203). With the subsurface layer on it is "
        "the exchange between the two layers; entrainment and detrainment "
        "as the mixed layer moves come on top."
    ),
    "nutrients_subsurface_layer": (
        "Subsurface layer (section 180): a second producer and pool in the "
        "layer between the mixed layer and Bottom (the A17 subsurface "
        "chlorophyll maximum), chained reservoir -> subsurface -> mixed "
        "layer, with entrainment and detrainment moving water and algae as "
        "the mixed layer moves. Off = one layer (the fields are kept)."
    ),
    "nutrients_bottom_m": (
        "Bottom of the subsurface layer (m): must lie below the deepest "
        "monthly mixed layer of the light climate."
    ),
    "nutrients_light_attenuation_per_m": (
        "Light attenuation Kd(PAR) inside the subsurface layer (1/m, > 0); "
        "the light reaching its top comes from the Daylight light climate."
    ),
    "nutrients_reservoir_umol_l": (
        "Nitrate of the deep reservoir under the subsurface layer (umol/l), "
        "12 monthly values."
    ),
    "nutrients_reservoir_exchange_m_per_day": (
        "Exchange between the reservoir and the subsurface layer (m/day): "
        "one number or 12 monthly values."
    ),

}


def ndm_help_key(key):
    """The help key of a non-decision-maker field (``ndm:`` variant if any)."""
    nkey = f"ndm:{key}"
    return nkey if nkey in FIELD_HELP else key
