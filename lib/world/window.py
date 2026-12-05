"""A training world cut out of the box (section 354).

The box is the project's reference grid (``project_metadata.
reference_grid_{height,width}``, 60 x 60 at 1 km per cell). A window is
an ``height x width`` block of it at ``(row, col)``: same cells, same
1 km scale, so distances, gradients and the depth layout are the box's,
where a resampled small grid (the old 30 x 30) halved every distance.

Every map is built on the box and then cut:

* maps that are pure functions of the cell's depth (K, the descend
  classes) are the same either way;
* maps normalised to an equal-cell mean of 1 (open-pool depth shapes,
  import shapes, a pair's depth access) are normalised on the BOX, so a
  deep window keeps its low weights instead of being lifted to mean 1;
* totals are the window's share of the box total: the share of a fixed
  start pattern (the equilibrium spawns) where the group has one, else
  the area share.

The window's edge is a closed wall (the fish's edge moves are masked as
on the box's own edge; groups with ``--migration on`` re-enter on it).
"""
from typing import NamedTuple

import numpy as np


class Window(NamedTuple):
    row: int
    col: int
    height: int
    width: int
    box_height: int
    box_width: int

    @property
    def shape(self):
        return (int(self.height), int(self.width))

    @property
    def box(self):
        return (int(self.box_height), int(self.box_width))

    @property
    def area_share(self):
        return (self.height * self.width) / float(self.box_height * self.box_width)

    @property
    def is_box(self):
        return self.shape == self.box

    def crop(self, field):
        """``field[..., rows, cols]`` of an array whose last two axes are the
        box; anything else is an error (a map built on the wrong grid)."""
        a = np.asarray(field)
        if a.shape[-2:] != self.box:
            raise ValueError(f"window: a map of shape {a.shape} is not on the box {self.box}")
        return a[..., self.row:self.row + self.height,
                 self.col:self.col + self.width].copy()

    def pattern_share(self, pattern):
        """Share of a box pattern's sum inside the window (the area share
        when the pattern sums to zero)."""
        p = np.asarray(pattern, dtype=np.float64)
        total = float(p.sum())
        if not total > 0.0:
            return self.area_share
        return float(self.crop(p).sum()) / total

    def as_dict(self):
        return {"row": int(self.row), "col": int(self.col),
                "height": int(self.height), "width": int(self.width)}


def make(row, col, shape, box):
    """Validated window of ``shape`` at ``(row, col)`` in ``box``."""
    h, w = (int(v) for v in shape)
    bh, bw = (int(v) for v in box)
    r, c = int(row), int(col)
    if min(h, w) < 3:
        raise ValueError("window: both sides must be at least 3 cells")
    if not (0 <= r and 0 <= c and r + h <= bh and c + w <= bw):
        raise ValueError(f"window {h}x{w} at ({r}, {c}) does not fit the box {bh}x{bw}")
    return Window(r, c, h, w, bh, bw)


def offsets(shape, box):
    """Number of window positions along each axis."""
    return (int(box[0]) - int(shape[0]) + 1, int(box[1]) - int(shape[1]) + 1)


def draw(shape, box, key):
    """The window of ``shape`` for an integer ``key`` (seed and epoch folded
    in by the caller): uniform over every position in the box."""
    n_r, n_c = offsets(shape, box)
    if n_r < 1 or n_c < 1:
        raise ValueError(f"window {tuple(shape)} is larger than the box {tuple(box)}")
    rng = np.random.default_rng(int(key) & 0xFFFFFFFFFFFF)
    return make(int(rng.integers(n_r)), int(rng.integers(n_c)), shape, box)


def reference_box(project):
    """The project's reference grid (height, width), 60 x 60 by default."""
    meta = (project or {}).get("project_metadata", {}) or {}

    def size(key):
        try:
            return max(3, int(meta.get(key, 60)))
        except (TypeError, ValueError):
            return 60
    return (size("reference_grid_height"), size("reference_grid_width"))


__all__ = ["Window", "draw", "make", "offsets", "reference_box"]
