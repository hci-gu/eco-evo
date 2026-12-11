"""Viability of a long-run probe against its first year (section 382).

The long-run probe (``lib/runners/training_progress.py``) samples every
group's biomass as a share of its start. Its viability block (VIABILITY.md
section 1, section 223.18) used to judge the last whole year against that
start - a level that depends on the start day: with
``inference_start_day_of_year`` 306 (commit eea9642) the probe scores from
the turn of the year, the zooplankton start was ~800 t against a 34 000 t
annual mean, and fix130's score fell from +0.33 to -0.64 with unchanged
annual biomasses.

Since section 382 the reference is the mean of probe year 1: a whole year,
so the season cancels in it as it does in the scored years, whatever the
start day. Year 1 holds the transient from the start and was already out of
the scored years; it is now their reference. Floor and ceiling read "the
last year at 0.1x / 10x year 1"; drift (year on year) is unchanged.
A group that collapses inside year 1 and stays there is not caught by the
floor (only an extinction anywhere is): the trajectory tab keeps showing
the ratio to the start.

Pure Python (``math`` only): ``tools/biomass_html.py`` reads it without
the project's dependencies, and the viewers re-score probe records written
before section 382 with ``rescore`` (their annual means are ratios to the
start; the same means over year 1 give the new verdict exactly, ``min``
included).
"""

import math

# Marker of a viability block scored against probe year 1.
REFERENCE = "year 1"


def score_group(means, low, floor, ceiling, max_drift):
    """One group's verdict from its annual means relative to year 1.

    ``means[0]`` is 1 (the reference year), ``means[1:]`` the scored years;
    ``low`` the smallest sample over the whole probe on the same scale.
    Margins in log10 are 1 at the year-1 level / no drift and 0 at the
    bound (negative = fails).
    """
    eq = means[-1]
    prev = means[-2]
    g = dict(annual_mean=list(means), min=low, drift=None, margin=None,
             binding=None, viable=False, years_to_floor=None)
    margins = {"floor": math.log10(eq / floor) / math.log10(1.0 / floor),
               "ceiling": math.log10(ceiling / eq) / math.log10(ceiling)}
    if prev > 0:
        change = abs(math.log10(eq / prev))
        g["drift"] = 10.0 ** change
        margins["drift"] = (math.log10(max_drift) - change) / math.log10(max_drift)
        if floor < eq < prev:
            g["years_to_floor"] = math.log(eq / floor) / math.log(prev / eq)
    binding = min(margins, key=margins.get)
    g.update(margin=margins[binding], binding=binding, viable=margins[binding] >= 0.0)
    return g


def extinct_group(means, low, reference=None):
    """The verdict of a group that touched zero (or a non-finite value)."""
    return dict(annual_mean=list(means), min=low, drift=None, margin=None,
                binding="extinct", viable=False, years_to_floor=None,
                year1_over_start=reference)


def summarise(groups, years, floor, ceiling, max_drift):
    """The block: V = the smallest margin, an extinct group counting lowest."""
    if not groups:
        return None
    worst = min(groups, key=lambda f: (-math.inf if groups[f]["margin"] is None
                                       else groups[f]["margin"]))
    return dict(reference=REFERENCE, years=years, floor=floor, ceiling=ceiling,
                max_drift=max_drift, present=len(groups),
                viable=sum(g["viable"] for g in groups.values()),
                score=groups[worst]["margin"], worst=worst, groups=groups)


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def rescore(viability):
    """A stored viability block on the year-1 reference.

    A block written since section 382 is returned as it is. An older one
    (annual means and ``min`` as ratios to the start) is re-scored from its
    own annual means; a group with fewer than two years is left out, an
    extinct group stays extinct. None when nothing is left.
    """
    if not isinstance(viability, dict) or viability.get("reference") == REFERENCE:
        return viability
    floor = viability.get("floor", 0.1)
    ceiling = viability.get("ceiling", 10.0)
    max_drift = viability.get("max_drift", 2.0)
    groups = {}
    for f, g in (viability.get("groups") or {}).items():
        means = g.get("annual_mean") or []
        if len(means) < 2:
            continue
        if g.get("binding") == "extinct" or g.get("margin") is None:
            groups[f] = extinct_group(means, g.get("min"))
            continue
        if not all(_finite(m) and m > 0 for m in means):
            groups[f] = extinct_group(means, g.get("min"))
            continue
        ref = means[0]
        low = g.get("min")
        verdict = score_group([m / ref for m in means],
                              low / ref if _finite(low) else None,
                              floor, ceiling, max_drift)
        verdict["year1_over_start"] = ref
        groups[f] = verdict
    years = viability.get("years") or []
    return summarise(groups, years, floor, ceiling, max_drift)
