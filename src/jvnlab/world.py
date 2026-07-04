"""Dense JvN29 world with a windowed, LUT-driven stepper.

The grid is a dense ``uint8`` array on a finite patch of the plane. ``origin`` records
the world coordinate of cell ``grid[0, 0]`` so absolute positions survive the automatic
growth that happens when the active pattern nears an edge.

Each step evaluates the transition only over the active bounding box (padded by one, so
newly-born border cells are captured), which keeps per-tick cost proportional to the live
area rather than the whole allocated patch. The evaluation itself is the exact base-32
LUT gather that a GPU kernel would perform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import events
from .lut import RADIX, load_lut
from .states import N_STATES


def random_grid(
    shape: tuple[int, int] = (128, 128),
    weights=None,
    seed: int | None = None,
) -> np.ndarray:
    """Sample a random JvN29 soup.

    ``shape`` is (height, width). ``weights`` is a length-29 sequence of relative
    probabilities per external state (0..28); it is normalised internally. Default is
    equiprobable across all 29 states (including ground). Returns a uint8 grid.
    """
    rng = np.random.default_rng(seed)
    if weights is None:
        p = np.full(N_STATES, 1.0 / N_STATES)
    else:
        p = np.asarray(weights, dtype=float)
        if p.shape != (N_STATES,):
            raise ValueError(f"weights must have length {N_STATES}")
        total = p.sum()
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        p = p / total
    return rng.choice(N_STATES, size=shape, p=p).astype(np.uint8)


@dataclass
class BBox:
    x0: int
    y0: int
    x1: int  # inclusive
    y1: int  # inclusive

    @property
    def empty(self) -> bool:
        return self.x1 < self.x0 or self.y1 < self.y0


class World:
    def __init__(
        self,
        grid: np.ndarray,
        lut: np.ndarray | None = None,
        origin: tuple[int, int] = (0, 0),
        margin: int = 8,
    ):
        self.lut = load_lut() if lut is None else lut
        self.grid = np.ascontiguousarray(grid, dtype=np.uint8)
        self.origin = list(origin)  # [x, y] world coord of grid[0,0]
        self.margin = margin
        self.tick = 0
        self.prev = self.grid.copy()
        self.event = np.zeros_like(self.grid)

    # --- construction helpers ---
    @classmethod
    def from_pattern(cls, grid: np.ndarray, lut=None, margin: int = 16) -> "World":
        """Wrap a pattern grid in a padded world (ground border of ``margin`` cells)."""
        h, w = grid.shape
        big = np.zeros((h + 2 * margin, w + 2 * margin), dtype=np.uint8)
        big[margin : margin + h, margin : margin + w] = grid
        return cls(big, lut=lut, origin=(-margin, -margin), margin=margin)

    # --- geometry ---
    def active_bbox(self) -> BBox:
        ys, xs = np.nonzero(self.grid)
        if len(xs) == 0:
            return BBox(0, 0, -1, -1)
        return BBox(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    @property
    def population(self) -> int:
        return int(np.count_nonzero(self.grid))

    def _grow_if_needed(self) -> None:
        """Pad the grid so at least ``margin`` ground cells surround the active box."""
        bb = self.active_bbox()
        if bb.empty:
            return
        h, w = self.grid.shape
        pl = max(0, self.margin - bb.x0)
        pt = max(0, self.margin - bb.y0)
        pr = max(0, self.margin - (w - 1 - bb.x1))
        pb = max(0, self.margin - (h - 1 - bb.y1))
        if pl or pt or pr or pb:
            self.grid = np.pad(self.grid, ((pt, pb), (pl, pr)))
            self.prev = np.pad(self.prev, ((pt, pb), (pl, pr)))
            self.event = np.pad(self.event, ((pt, pb), (pl, pr)))
            self.origin[0] -= pl
            self.origin[1] -= pt

    def _step_window(self) -> tuple[slice, slice, np.ndarray]:
        """Compute next states over the active box padded by 1. Returns the window
        slices and the next-state block for that window."""
        bb = self.active_bbox()
        if bb.empty:
            return slice(0, 0), slice(0, 0), self.grid[0:0, 0:0]
        h, w = self.grid.shape
        y0 = max(0, bb.y0 - 1)
        y1 = min(h, bb.y1 + 2)
        x0 = max(0, bb.x0 - 1)
        x1 = min(w, bb.x1 + 2)
        # pad the window by 1 with ground so neighbour reads at the border see 0
        win = self.grid[y0:y1, x0:x1]
        p = np.pad(win, 1).astype(np.int32)
        c = p[1:-1, 1:-1]
        n = p[0:-2, 1:-1]
        s = p[2:, 1:-1]
        wn = p[1:-1, 0:-2]
        e = p[1:-1, 2:]
        idx = ((((c * RADIX + n) * RADIX + e) * RADIX + s) * RADIX + wn)
        nxt = self.lut[idx]
        return slice(y0, y1), slice(x0, x1), nxt

    def step(self, record_events: bool = True) -> None:
        self._grow_if_needed()
        ys, xs, nxt = self._step_window()
        prev_block = self.grid[ys, xs].copy()
        # write next states back
        self.prev = self.grid.copy()
        self.grid[ys, xs] = nxt
        if record_events:
            self.event[:] = 0
            self.event[ys, xs] = events.classify(prev_block, nxt)
        self.tick += 1

    def run(self, n: int, record_events: bool = False) -> None:
        for _ in range(n):
            self.step(record_events=record_events)

    def trimmed(self) -> np.ndarray:
        """Return the grid cropped to its active bounding box (for comparison/export)."""
        bb = self.active_bbox()
        if bb.empty:
            return np.zeros((0, 0), dtype=np.uint8)
        return self.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]
