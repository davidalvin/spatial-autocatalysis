"""Color palettes for rendering JvN29 states.

Two palettes are provided:

* ``RAW`` — Golly's official JvN colors (from ``jvnalgo.cpp``), for parity with Golly.
* ``SEMANTIC`` — groups states by role (ground / construction / ordinary / special /
  confluent) with a shared hue per group, and renders excited states as a *lit* version
  of their quiescent counterpart, per the design goal.

Each palette is a ``(29, 3)`` uint8 array indexed by external state. ``EVENT_COLORS`` is
a ``(8, 3)`` array indexed by event code (see :mod:`jvnlab.events`).
"""

from __future__ import annotations

import numpy as np

from .states import GROUP_OF, Group, N_STATES, is_excited, quiescent_of

# Golly's official JvN colors (jvnalgo.cpp `jvncolors`), states 0..28.
RAW = np.array(
    [
        (48, 48, 48),      # 0  ground (dark gray)
        (255, 0, 0),       # 1  construction
        (255, 125, 0), (255, 150, 25), (255, 175, 50), (255, 200, 75),
        (255, 225, 100), (255, 250, 125), (251, 255, 0),  # 2..8 construction gradient
        (89, 89, 255), (106, 106, 255), (122, 122, 255), (139, 139, 255),  # 9..12 ordinary
        (27, 176, 27), (36, 200, 36), (73, 255, 73), (106, 255, 106),       # 13..16 ord excited
        (235, 36, 36), (255, 56, 56), (255, 73, 73), (255, 89, 89),          # 17..20 special
        (185, 56, 255), (191, 73, 255), (197, 89, 255), (203, 106, 255),     # 21..24 spec excited
        (0, 255, 128),     # 25 confluent
        (255, 128, 64),    # 26 confluent (pending)
        (255, 255, 128),   # 27 confluent excited
        (33, 215, 215),    # 28 confluent excited (pending)
    ],
    dtype=np.uint8,
)
assert RAW.shape == (N_STATES, 3)


# Base hue per semantic group (quiescent tone). Excited states are brightened from these.
_GROUP_BASE = {
    Group.GROUND: (18, 18, 22),
    Group.CONSTRUCTION: (150, 150, 165),   # grey/cyan-ish, brightened per step below
    Group.ORDINARY: (40, 70, 200),         # blue family
    Group.ORDINARY_EXCITED: (40, 70, 200),
    Group.SPECIAL: (150, 60, 190),         # purple family
    Group.SPECIAL_EXCITED: (150, 60, 190),
    Group.CONFLUENT: (40, 170, 90),        # green/yellow family
    Group.CONFLUENT_EXCITED: (40, 170, 90),
}


def _lit(rgb: tuple[int, int, int], factor: float = 2.1) -> tuple[int, int, int]:
    """Return a 'lit up' version of a color: push toward white and brighten."""
    return tuple(int(min(255, c * factor + 70)) for c in rgb)


def _build_semantic() -> np.ndarray:
    pal = np.zeros((N_STATES, 3), dtype=np.uint8)
    for s in range(N_STATES):
        g = GROUP_OF[s]
        base = _GROUP_BASE[g]
        if g == Group.CONSTRUCTION:
            # 8 construction states: ramp brightness cyan->white by progression index
            t = (s - 1) / 7.0
            base = (int(60 + 120 * t), int(140 + 100 * t), int(160 + 95 * t))
            pal[s] = base
        elif is_excited(s):
            pal[s] = _lit(_GROUP_BASE[GROUP_OF[quiescent_of(s)]])
        else:
            pal[s] = base
    return pal


SEMANTIC = _build_semantic()

# Event overlay colors, indexed by event code 0..7.
EVENT_COLORS = np.array(
    [
        (0, 0, 0),         # 0 no change
        (0, 255, 120),     # 1 construction  (green)
        (255, 40, 40),     # 2 destruction   (red)
        (255, 230, 60),    # 3 excitation    (bright yellow)
        (60, 120, 255),    # 4 decay         (blue)
        (255, 150, 0),     # 5 construct-step (orange)
        (0, 220, 220),     # 6 confluent-change (cyan)
        (200, 200, 200),   # 7 other         (grey)
    ],
    dtype=np.uint8,
)

PALETTES = {"raw": RAW, "semantic": SEMANTIC}
