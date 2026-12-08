"""Ecosystem score per simulated year (section 369).

Three composite indices over the functional groups, each read from the
group's mean biomass over a year divided by its mean over the reference
year (year 1 of the same run; the inference start is today's state):

* MSA - Mean Species Abundance (GLOBIO) / Biodiversity Intactness Index
  style: the mean over the groups of min(1, r). Only losses count; a group
  above its reference cannot hide another one's loss. 1 = intact.
* LPI - Living Planet Index style: the geometric mean of r. Gains and
  losses offset each other; an extinct group enters at ``LPI_FLOOR``
  (the LPI's own rule for zeros: a small share of the reference), so one
  extinction does not send the index to zero.
* EQR - the Water Framework Directive's Ecological Quality Ratio, r capped
  at 1, aggregated by its "one-out-all-out" rule: the worst group decides.
  The classes are the generic equidistant boundaries of a normalised EQR
  (0.8 / 0.6 / 0.4 / 0.2: high, good, moderate, poor, bad) on the year-1
  reference - not the intercalibrated limits of any real quality element.

Each group weighs the same (the indices' convention), every group present
in year 1 counts, open pools and migrating groups too: the score describes
the state of the box, not the cause of a change (section 369.7). A year still running is compared with the same days of year 1
(its partial mean against year 1's mean over as many ticks), so the
season does not swing the running point.

The scorer is O(groups) per tick: running sums that close at each year's
end, and year 1's cumulative sums for the partial comparison.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional

LPI_FLOOR = 0.01
# (lower bound, class) of a normalised EQR, best first.
EQR_CLASSES = ((0.8, "high"), (0.6, "good"), (0.4, "moderate"),
               (0.2, "poor"), (0.0, "bad"))


def eqr_class(value: float) -> str:
    """Status class of a normalised EQR in [0, 1]."""
    for bound, name in EQR_CLASSES:
        if value >= bound:
            return name
    return EQR_CLASSES[-1][1]


def score(ratios: Mapping[str, float]) -> Optional[dict]:
    """MSA, LPI and EQR of ``{group: B / B_ref}``; None without a group.

    Returns ``{"msa", "lpi", "eqr", "eqr_class", "worst", "n"}``: ``worst``
    is the group that sets the EQR (the first of equals, in input order).
    """
    r = {f: max(0.0, float(v)) for f, v in ratios.items()
         if v is not None and math.isfinite(float(v))}
    if not r:
        return None
    capped = {f: min(1.0, v) for f, v in r.items()}
    msa = sum(capped.values()) / len(capped)
    lpi = math.exp(sum(math.log(max(v, LPI_FLOOR)) for v in r.values()) / len(r))
    worst = min(capped, key=capped.get)
    eqr = capped[worst]
    return {"msa": msa, "lpi": lpi, "eqr": eqr, "eqr_class": eqr_class(eqr),
            "worst": worst, "n": len(r)}


class YearlyScore:
    """Accumulates group totals tick by tick and scores each year.

    ``add(step, totals)`` takes the state after each tick (``step`` 0, 1,
    ... as inference.py counts them; year k holds steps
    ``k * ticks_per_year`` to ``(k + 1) * ticks_per_year - 1``).
    ``points()`` gives one dict per year reached so far, the last one
    possibly running::

        {"year": 1-based, "first_step", "last_step", "ticks", "complete",
         "ratios": {group: r}, "score": score(ratios) or None}

    Year 1 is the reference: its ratios are 1 by construction.
    """

    def __init__(self, ticks_per_year: int, groups: Iterable[str]) -> None:
        self.tpy = max(1, int(ticks_per_year))
        self.groups = [str(g) for g in groups]
        self._ref_cum: Dict[str, List[float]] = {g: [] for g in self.groups}
        self._done: List[dict] = []
        self._year = None
        self._sums: Dict[str, float] = {}
        self._n = 0
        self._first = 0
        self._last = 0

    def add(self, step: int, totals: Mapping[str, float]) -> None:
        step = int(step)
        year = step // self.tpy
        if self._year is not None and year != self._year:
            self._done.append(self._point(complete=True))
            self._year = None
        if self._year is None:
            self._year = year
            self._sums = {g: 0.0 for g in self.groups}
            self._n = 0
            self._first = step
        for g in self.groups:
            v = float(totals.get(g, 0.0))
            if not math.isfinite(v):
                v = 0.0
            self._sums[g] += v
            if year == 0:
                cum = self._ref_cum[g]
                cum.append((cum[-1] if cum else 0.0) + v)
        self._n += 1
        self._last = step

    def _point(self, complete: bool) -> dict:
        n = self._n
        ratios: Dict[str, float] = {}
        for g in self.groups:
            cum = self._ref_cum[g]
            if not cum:
                continue
            # Same days of year 1 (all of it once this year is complete).
            k = min(n, len(cum))
            ref = cum[k - 1] / k
            if ref <= 0.0:
                continue
            r = (self._sums[g] / n) / ref
            ratios[g] = r
        return {"year": self._year + 1, "first_step": self._first,
                "last_step": self._last, "ticks": n,
                "complete": bool(complete or n >= self.tpy),
                "ratios": ratios,
                "score": score(ratios)}

    def points(self) -> List[dict]:
        if self._year is None:
            return list(self._done)
        return self._done + [self._point(complete=False)]
