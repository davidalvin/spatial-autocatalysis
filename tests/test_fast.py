"""The numba fast path must be bit-for-bit identical to the numpy reference path.

Since the numpy path is separately validated against Golly (test_golly_parity), equality
here plus that test means the fast path is also correct against Golly.
"""

import os

import numpy as np
import pytest

from jvnlab import fast, rle
from jvnlab.lut import load_lut
from jvnlab.world import World, random_grid

pytestmark = pytest.mark.skipif(not fast.HAVE_NUMBA, reason="numba not installed")

PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "assets", "patterns", "small-JvN-self-replicator.rle",
)


def _both(grid, ticks):
    lut = load_lut()
    a = World.from_pattern(grid.copy(), lut=lut, use_numba=False)
    b = World.from_pattern(grid.copy(), lut=lut, use_numba=True)
    a.run(ticks)
    b.run(ticks)
    return a, b


def test_replicator_identical():
    a, b = _both(rle.read_file(PATTERN).grid, 400)
    assert np.array_equal(a.trimmed(), b.trimmed())
    assert a.population == b.population


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_soup_identical(seed):
    g = random_grid((60, 90), [0.85] + [0.15 / 28] * 28, seed=seed)
    a, b = _both(g, 200)
    assert np.array_equal(a.trimmed(), b.trimmed())


def test_batched_run_equals_stepwise():
    """World.run(n) (batched numba) must equal n single steps."""
    lut = load_lut()
    g = random_grid((50, 70), [0.9] + [0.1 / 28] * 28, seed=5)
    batched = World.from_pattern(g.copy(), lut=lut, use_numba=True)
    stepwise = World.from_pattern(g.copy(), lut=lut, use_numba=True)
    batched.run(137)
    for _ in range(137):
        stepwise.step(record_events=False)
    assert np.array_equal(batched.trimmed(), stepwise.trimmed())
    assert batched.tick == stepwise.tick == 137
