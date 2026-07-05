import numpy as np
import pytest

from jvnlab import metrics
from jvnlab.states import N_STATES


def test_state_fractions_sum_to_one():
    g = np.array([[0, 9, 9], [25, 0, 13]], dtype=np.uint8)
    f = metrics.state_fractions(g)
    assert f.shape == (N_STATES,)
    assert abs(f.sum() - 1.0) < 1e-9
    assert f[0] == 2 / 6 and f[9] == 2 / 6 and f[25] == 1 / 6 and f[13] == 1 / 6


@pytest.mark.skipif(not metrics.HAVE_BROTLI, reason="brotli not installed")
def test_structure_compresses_better_than_noise():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, N_STATES, size=(120, 120)).astype(np.uint8)
    structured = np.zeros((120, 120), dtype=np.uint8)
    structured[::4, :] = 9  # regular stripes: highly compressible
    r_noise = metrics.brotli_ratio(noise)
    r_struct = metrics.brotli_ratio(structured)
    assert 0 < r_struct < r_noise <= 1.0


@pytest.mark.skipif(not metrics.HAVE_BROTLI, reason="brotli not installed")
def test_tracker_samples_on_cadence():
    class FakeWorld:
        def __init__(self):
            self.tick = 0
            self.grid = np.zeros((20, 20), dtype=np.uint8)

    w = FakeWorld()
    tr = metrics.MetricsTracker(every=50)
    tr.sample(w)  # tick 0
    w.tick = 30
    assert tr.maybe_sample(w) is False  # < 50 since last
    w.tick = 60
    assert tr.maybe_sample(w) is True  # >= 50 since last
    assert list(tr.ticks) == [0, 60]
    assert tr.freq_matrix().shape == (2, N_STATES)
