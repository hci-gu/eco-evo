"""Time ashore of a decision maker whose box biomass is the animals AT SEA (section 324).

A DM with ``ashore_share`` h (0 <= h < 1, the share of the 24-h day its animals spend hauled out)
stands for seals at sea: the box biomass was built as the population x (1 - h)
(research_notes/"Bärförmåga för säl och tumlare"/seal_box_kernel.py, x0.8). The animals also spend
energy while ashore, and that energy can only be eaten at sea. Each tonne in the box therefore pays,
every tick and on top of its action cost, the rest cost of the time its animals spend ashore:

    extra cost = resting_metabolism x resting_cost x h / (1 - h)     [MJ/t/tick]

h 0.2 gives +0.25 x the rest cost. The term is energy only: the box tonne still forages the whole
tick (it is the at-sea part of the animals). It follows the water-temperature multiplier of the
resting metabolism, but not the impacts' energy factor, since the animals are on land.
research_notes/"Däggdjurens saknade kostnader" seals_at_sea.md.
"""

KEY = "ashore_share"


def ashore_share(params, sid="?"):
    """The validated share of the day ashore, or None without the key (or at 0)."""
    raw = (params or {}).get(KEY)
    if raw is None or raw == "":
        return None
    try:
        h = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"'{sid}': {KEY} must be a number in [0, 1), got {raw!r}")
    if not 0.0 <= h < 1.0:
        raise ValueError(f"'{sid}': {KEY} must be in [0, 1), got {h:g} (section 324)")
    if h == 0.0:
        return None
    if not (params or {}).get("is_decision_maker", False):
        raise ValueError(f"'{sid}' has {KEY} but is not a decision maker (section 324)")
    for law in ("income_growth_kappa", "material_growth_share"):
        if float((params or {}).get(law, 0.0) or 0.0) > 0.0:
            raise ValueError(
                f"'{sid}' has both {KEY} and {law}; the fed-only growth laws do not "
                "carry the time-ashore cost (section 324)")
    return h


def cost_multiplier(params, sid="?"):
    """Extra cost per tick as a multiple of resting_metabolism (0.0 without the key)."""
    h = ashore_share(params, sid)
    if h is None:
        return 0.0
    rest = float((params or {}).get("resting_cost", 1.0) or 1.0)
    return rest * h / (1.0 - h)
