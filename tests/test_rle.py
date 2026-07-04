import os

import numpy as np

from jvnlab import rle

PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "assets", "patterns", "small-JvN-self-replicator.rle",
)


def test_known_pattern_header_and_population():
    p = rle.read_file(PATTERN)
    assert p.rule == "JvN29"
    assert (p.width, p.height) == (12314, 21)
    assert p.population == 24866
    assert p.grid.max() <= 28  # all states are valid JvN29 externals


def test_roundtrip():
    p = rle.read_file(PATTERN)
    text = rle.to_rle(p.grid)
    p2 = rle.parse(text)
    assert np.array_equal(p.grid, p2.grid)


def test_multistate_tokens():
    # 'pA'=25 .. 'pD'=28, single letters A..X = 1..24, '.' = 0
    p = rle.parse("x = 6, y = 1, rule = JvN29\nA.XpApD.!")
    assert p.grid[0].tolist() == [1, 0, 24, 25, 28, 0]
