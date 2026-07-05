"""Real-time complexity metrics for a running world.

Two signals, inspired by the BFF paper's use of compression as an order/complexity probe:

* **brotli ratio** — compressed size / raw size of the grid. Noise is incompressible
  (ratio near 1); structure is compressible (ratio drops). If the ratio never moves,
  nothing structured is happening.
* **state frequencies** — the fraction of cells in each of the 29 states over time. If the
  distribution is static (or one state dominates), the dynamics are noise-bound; a shifting
  distribution means states are actually being created and destroyed.

:class:`MetricsTracker` samples these every ``every`` ticks and keeps a rolling history for
plotting (see :mod:`jvnlab.viewer.charts`).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .states import N_STATES

try:
    import brotli

    HAVE_BROTLI = True
except Exception:  # pragma: no cover
    HAVE_BROTLI = False


def state_fractions(grid: np.ndarray) -> np.ndarray:
    """Fraction of cells (0..1) in each external state 0..28."""
    counts = np.bincount(grid.ravel(), minlength=N_STATES)[:N_STATES]
    total = grid.size or 1
    return counts.astype(np.float64) / total


def brotli_ratio(grid: np.ndarray, quality: int = 6) -> float | None:
    """Compressed/raw size ratio of the grid bytes (lower = more structured), or None if
    brotli is unavailable."""
    if not HAVE_BROTLI:
        return None
    raw = np.ascontiguousarray(grid, dtype=np.uint8).tobytes()
    if not raw:
        return None
    return len(brotli.compress(raw, quality=quality)) / len(raw)


class MetricsTracker:
    def __init__(self, every: int = 50, maxlen: int = 4000, quality: int = 6):
        self.every = max(1, every)
        self.quality = quality
        self.ticks: deque[int] = deque(maxlen=maxlen)
        self.ratios: deque[float] = deque(maxlen=maxlen)
        self.freqs: deque[np.ndarray] = deque(maxlen=maxlen)  # each (29,)
        self._last_tick: int | None = None

    def maybe_sample(self, world) -> bool:
        """Sample if at least ``every`` ticks have passed since the last sample."""
        if self._last_tick is not None and world.tick - self._last_tick < self.every:
            return False
        self.sample(world)
        return True

    def sample(self, world) -> None:
        self.ticks.append(world.tick)
        self.freqs.append(state_fractions(world.grid))
        r = brotli_ratio(world.grid, self.quality)
        self.ratios.append(np.nan if r is None else r)
        self._last_tick = world.tick

    # convenience accessors for plotting
    def tick_array(self) -> np.ndarray:
        return np.array(self.ticks, dtype=np.float64)

    def ratio_array(self) -> np.ndarray:
        return np.array(self.ratios, dtype=np.float64)

    def freq_matrix(self) -> np.ndarray:
        """(samples, 29) fractions."""
        if not self.freqs:
            return np.zeros((0, N_STATES))
        return np.vstack(self.freqs)
