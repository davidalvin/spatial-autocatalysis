"""Numba-accelerated JvN29 stepper (fast CPU path).

Performs the *exact same* base-32 LUT gather as the numpy stepper in :mod:`jvnlab.world`
— the same validated 32^5 table — but in a compiled, allocation-free, double-buffered
loop. In practice only a small set of neighbourhood combinations actually occur, so the
working set of the 32 MB table stays cache-resident and this runs ~5x faster than the
numpy gather and ~10x faster than computing the rule arithmetically (whose data-dependent
branches don't vectorise). Because it reuses the identical LUT, it is bit-for-bit
identical to the numpy path (and therefore to Golly); see tests/test_fast.py and
tests/test_golly_parity.py.

A parallel kernel is provided but, measured on this class of grid, per-call thread-launch
overhead makes it slower than the serial loop, so it is off by default (see
:func:`should_parallel`). Real multi-core scaling needs temporal blocking / ghost zones,
which is future work alongside the GPU port.

Grid convention: dense uint8 with a >=1-cell ground border; only the interior
``[1:H-1, 1:W-1]`` is written each tick. Callers keep the active region >= n cells from
the edge before an n-tick run.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - environment without numba
    HAVE_NUMBA = False

# Parallel never won in benchmarking (per-call launch overhead dominates), so keep the
# threshold effectively infinite; the kernel is retained for experimentation.
PARALLEL_THRESHOLD = 1 << 62

if HAVE_NUMBA:

    @njit(cache=True)
    def _step_serial(src, dst, lut):
        H, W = src.shape
        for y in range(1, H - 1):
            for x in range(1, W - 1):
                c = np.int64(src[y, x])
                n = np.int64(src[y - 1, x])
                s = np.int64(src[y + 1, x])
                w = np.int64(src[y, x - 1])
                e = np.int64(src[y, x + 1])
                dst[y, x] = lut[(((c * 32 + n) * 32 + e) * 32 + s) * 32 + w]

    @njit(cache=True, parallel=True)
    def _step_parallel(src, dst, lut):
        H, W = src.shape
        for y in prange(1, H - 1):
            for x in range(1, W - 1):
                c = np.int64(src[y, x])
                n = np.int64(src[y - 1, x])
                s = np.int64(src[y + 1, x])
                w = np.int64(src[y, x - 1])
                e = np.int64(src[y, x + 1])
                dst[y, x] = lut[(((c * 32 + n) * 32 + e) * 32 + s) * 32 + w]

    def run(a, b, lut, n, parallel=False):
        """Advance ``n`` ticks between double buffers ``a`` and ``b`` (same shape, ground
        borders). Returns 0 if the final state is in ``a``, 1 if in ``b``."""
        step = _step_parallel if parallel else _step_serial
        cur = 0
        for _ in range(n):
            if cur == 0:
                step(a, b, lut)
            else:
                step(b, a, lut)
            cur ^= 1
        return cur

    def warmup(lut) -> None:
        """Trigger JIT compilation so the first real step isn't slow."""
        tiny = np.zeros((4, 4), dtype=np.uint8)
        scratch = np.zeros((4, 4), dtype=np.uint8)
        _step_serial(tiny, scratch, lut)
        _step_parallel(tiny, scratch, lut)

else:  # pragma: no cover - only exercised without numba

    def run(a, b, lut, n, parallel=False):
        raise RuntimeError("numba is not installed; use the numpy stepper")

    def warmup(lut) -> None:
        pass


def should_parallel(grid_shape: tuple[int, int]) -> bool:
    h, w = grid_shape
    return HAVE_NUMBA and (h - 2) * (w - 2) >= PARALLEL_THRESHOLD
