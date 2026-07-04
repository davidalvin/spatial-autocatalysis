"""Build and cache the JvN29 transition lookup table.

The LUT is a flat ``uint8`` array of ``32**5 = 33,554,432`` entries (~32 MB), indexed
in base-32 as ``((((C*32 + N)*32 + E)*32 + S)*32 + W)`` with external states. States
29..31 are padding (invalid) and map to the sentinel ``INVALID``; the world stepper
never produces them. The 32-wide radix is deliberate: it is a clean bit-shift index and
ports unchanged to a GPU texture/kernel later.
"""

from __future__ import annotations

import os

import numpy as np

from .rule import transition_vec
from .states import N_STATES

RADIX = 32
LUT_SIZE = RADIX**5
INVALID = 255

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "assets",
    "jvn29_lut.bin",
)


def build_lut() -> np.ndarray:
    """Compute the full 32^5 LUT via the vectorised rule. Fills only the 29^5 valid
    (external) combinations; padding indices keep the :data:`INVALID` sentinel."""
    lut = np.full(LUT_SIZE, INVALID, dtype=np.uint8)
    ns = np.arange(N_STATES, dtype=np.int32)
    # iterate over the centre state; vectorise the inner 29^4 neighbourhood block
    n_g, e_g, s_g, w_g = np.meshgrid(ns, ns, ns, ns, indexing="ij")
    n_f = n_g.ravel()
    e_f = e_g.ravel()
    s_f = s_g.ravel()
    w_f = w_g.ravel()
    for c in range(N_STATES):
        c_f = np.full(n_f.shape, c, dtype=np.int32)
        out = transition_vec(c_f, n_f, e_f, s_f, w_f)
        # scatter into the base-32 indexed table
        idx = ((((c * RADIX + n_f) * RADIX + e_f) * RADIX + s_f) * RADIX + w_f)
        lut[idx] = out
    return lut


def load_lut(path: str | None = None, rebuild: bool = False) -> np.ndarray:
    """Load the cached LUT, building and caching it on first use."""
    path = path or _DEFAULT_PATH
    if not rebuild and os.path.exists(path):
        lut = np.fromfile(path, dtype=np.uint8)
        if lut.size == LUT_SIZE:
            return lut
    lut = build_lut()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lut.tofile(path)
    return lut


def index_of(c: int, n: int, e: int, s: int, w: int) -> int:
    return (((c * RADIX + n) * RADIX + e) * RADIX + s) * RADIX + w
