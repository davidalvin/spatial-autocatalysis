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

from . import events, fast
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
        use_numba: bool | None = None,
        bounded: bool = False,
    ):
        self.lut = load_lut() if lut is None else lut
        self.grid = np.ascontiguousarray(grid, dtype=np.uint8)
        self.origin = list(origin)  # [x, y] world coord of grid[0,0]
        self.margin = margin
        # bounded: fixed-size world with a permanent dead (ground) border; the grid never
        # grows, and anything propagating into the border is clipped. Keeps the sim a
        # constant size (and faster — no per-tick grow/realloc).
        self.bounded = bounded
        self.tick = 0
        self.prev = self.grid.copy()
        self.event = np.zeros_like(self.grid)
        # fast path: compiled double-buffered stepper (bit-identical to the numpy path)
        self.use_numba = fast.HAVE_NUMBA if use_numba is None else use_numba
        self._scratch = np.zeros_like(self.grid) if self.use_numba else None

    # --- construction helpers ---
    @classmethod
    def from_pattern(
        cls, grid: np.ndarray, lut=None, margin: int | None = None,
        use_numba: bool | None = None, bounded: bool = False,
    ) -> "World":
        """Wrap a pattern grid in a padded world. Unbounded worlds get a generous ground
        border to grow into; bounded worlds get just a 1-cell dead border and never grow,
        so the simulated area is exactly the pattern's own size."""
        if margin is None:
            margin = 1 if bounded else 16
        h, w = grid.shape
        big = np.zeros((h + 2 * margin, w + 2 * margin), dtype=np.uint8)
        big[margin : margin + h, margin : margin + w] = grid
        return cls(big, lut=lut, origin=(-margin, -margin), margin=margin,
                   use_numba=use_numba, bounded=bounded)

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
        """Pad the grid so at least ``margin`` ground cells surround the active box.
        No-op in bounded worlds (the boundary is fixed)."""
        if self.bounded:
            return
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
            if self._scratch is not None:
                # scratch must track shape; contents are rewritten every tick, borders 0
                self._scratch = np.zeros_like(self.grid)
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

    def _numba_run(self, n: int) -> None:
        """Advance ``n`` ticks via the compiled stepper, growing between sub-batches so
        the active region never reaches the grid border."""
        remaining = n
        parallel = fast.should_parallel(self.grid.shape)
        while remaining > 0:
            self._grow_if_needed()
            # bounded: fixed border, run everything in one call. unbounded: the active box
            # is >= margin cells from the edge, so margin-1 ticks are safe before regrowth.
            b = remaining if self.bounded else min(remaining, max(1, self.margin - 1))
            res = fast.run(self.grid, self._scratch, self.lut, b, parallel)
            if res == 1:
                self.grid, self._scratch = self._scratch, self.grid
            self.tick += b
            remaining -= b

    def step(self, record_events: bool = True) -> None:
        self._grow_if_needed()  # grow first so prev matches the post-grow shape
        prev = self.grid.copy() if record_events else None
        if self.use_numba:
            res = fast.run(
                self.grid, self._scratch, self.lut, 1,
                fast.should_parallel(self.grid.shape),
            )
            if res == 1:
                self.grid, self._scratch = self._scratch, self.grid
        else:
            ys, xs, nxt = self._step_window()
            self.grid[ys, xs] = nxt
        self.tick += 1
        if record_events:
            self.prev = prev
            self.event = events.classify(prev, self.grid)

    def run(self, n: int, record_events: bool = False) -> None:
        if n <= 0:
            return
        if self.use_numba and not record_events:
            self._numba_run(n)
        else:
            for _ in range(n):
                self.step(record_events=record_events)

    def trimmed(self) -> np.ndarray:
        """Return the grid cropped to its active bounding box (for comparison/export)."""
        bb = self.active_bbox()
        if bb.empty:
            return np.zeros((0, 0), dtype=np.uint8)
        return self.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]
