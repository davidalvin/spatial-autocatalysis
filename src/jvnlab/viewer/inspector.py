"""Hover inspector: build the readout for a single cell.

Kept free of pygame so it can be unit-tested. ``cell_report`` returns a list of text
lines describing the cell at world coords (wx, wy): its state, neighbours, the state it
will become next tick, and the last event recorded there.
"""

from __future__ import annotations

import numpy as np

from ..lut import RADIX
from ..states import NAMES

_EVENT_NAMES = [
    "none", "construction", "destruction", "excitation",
    "decay", "construct-step", "confluent-change", "other",
]


def _name(state: int) -> str:
    return f"{state} {NAMES.get(state, '?')}"


def cell_report(world, wx: int, wy: int) -> list[str] | None:
    """Return readout lines for the cell, or None if outside the grid."""
    gx = wx - world.origin[0]
    gy = wy - world.origin[1]
    h, w = world.grid.shape
    if not (0 <= gx < w and 0 <= gy < h):
        return None

    def g(y, x):
        return int(world.grid[y, x]) if (0 <= y < h and 0 <= x < w) else 0

    cur = g(gy, gx)
    n, e, s, wst = g(gy - 1, gx), g(gy, gx + 1), g(gy + 1, gx), g(gy, gx - 1)
    prev = int(world.prev[gy, gx]) if world.prev.shape == world.grid.shape else 0
    ev = int(world.event[gy, gx]) if world.event.shape == world.grid.shape else 0

    idx = ((((cur * RADIX + n) * RADIX + e) * RADIX + s) * RADIX + wst)
    nxt = int(world.lut[idx])

    return [
        f"cell ({wx}, {wy})",
        f"state : {_name(cur)}",
        f"prev  : {_name(prev)}",
        f"next  : {_name(nxt)}",
        f"N {_name(n)}",
        f"E {_name(e)}",
        f"S {_name(s)}",
        f"W {_name(wst)}",
        f"event : {_EVENT_NAMES[ev] if 0 <= ev < 8 else ev}",
    ]
