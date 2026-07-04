import numpy as np
import pytest

from jvnlab.states import N_STATES
from jvnlab.world import random_grid


def test_shape_and_state_range():
    g = random_grid((40, 60), seed=1)
    assert g.shape == (40, 60)
    assert g.dtype == np.uint8
    assert g.min() >= 0 and g.max() <= N_STATES - 1


def test_seed_is_deterministic():
    a = random_grid((32, 32), seed=42)
    b = random_grid((32, 32), seed=42)
    assert np.array_equal(a, b)


def test_equiprobable_is_mostly_nonground():
    # default weights are uniform over all 29 states, so ~28/29 of cells are non-ground
    g = random_grid((200, 200), seed=0)
    frac_ground = np.mean(g == 0)
    assert abs(frac_ground - 1 / N_STATES) < 0.01


def test_weighted_ground_only():
    w = [1.0] + [0.0] * (N_STATES - 1)
    g = random_grid((20, 20), weights=w, seed=3)
    assert np.count_nonzero(g) == 0


def test_bad_weights_length():
    with pytest.raises(ValueError):
        random_grid((4, 4), weights=[1.0, 2.0])
