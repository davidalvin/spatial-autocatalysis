import numpy as np

from jvnlab import lut
from jvnlab.rule import transition
from jvnlab.states import N_STATES


def test_lut_shape_and_valid_entries():
    L = lut.build_lut()
    assert L.size == lut.LUT_SIZE == 32**5
    # exactly the 29^5 valid (external) combinations are filled; rest are INVALID
    assert int((L != lut.INVALID).sum()) == N_STATES**5


def test_lut_matches_rule():
    L = lut.build_lut()
    rng = np.random.default_rng(0)
    for _ in range(5000):
        c, n, e, s, w = (int(x) for x in rng.integers(0, N_STATES, size=5))
        assert L[lut.index_of(c, n, e, s, w)] == transition(c, n, e, s, w)


def test_load_lut_roundtrips(tmp_path):
    path = str(tmp_path / "lut.bin")
    a = lut.load_lut(path=path, rebuild=True)
    b = lut.load_lut(path=path)  # from cache
    assert np.array_equal(a, b)
