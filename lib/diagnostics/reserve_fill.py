"""A decision maker's reserve fill for the viewers' fill tab (section 379).

The group's fill is its energy reserve over the reserve it could hold,
sum(R) / (sum(B) x max_energy_reserve): the biomass-weighted mean of the
cells' fill s = R / (B ME). Only decision makers carry a reserve; a non
decision maker's reserve slot holds something else (the refuge's exposed
part, a producer's nutrient pool), so it has no fill.
"""

import numpy as np


def group_fill(fg):
    """The group's fill (0-1), or None for a non decision maker, a group
    without biomass or a reserve capacity of zero."""
    if not getattr(fg, "is_decision_maker", False):
        return None
    reserve = getattr(fg, "energy_reserve", None)
    if reserve is None:
        return None
    biomass = float(np.sum(fg.biomass))
    capacity = biomass * float(getattr(fg, "max_energy_reserve", 0.0) or 0.0)
    if not (biomass > 0.0 and capacity > 0.0 and np.isfinite(capacity)):
        return None
    fill = float(np.sum(reserve)) / capacity
    return fill if np.isfinite(fill) else None


def starvation_lines(fgs):
    """{group id: u} for the decision makers: the fill under which a tonne
    starves (its `maintenance_level`)."""
    return {fid: float(getattr(fg, "maintenance_level", 0.0) or 0.0)
            for fid, fg in fgs.items() if getattr(fg, "is_decision_maker", False)}
