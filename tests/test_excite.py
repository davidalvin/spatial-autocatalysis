import os

import numpy as np

from jvnlab.lut import load_lut
from jvnlab.states import DIRECTION_OF, EXCITE_MAP
from jvnlab.world import World


def test_excite_map_preserves_direction():
    for src, dst in EXCITE_MAP.items():
        assert DIRECTION_OF[src] == DIRECTION_OF[dst]


def _make_viewer(grid, **kw):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from jvnlab.viewer.app import Viewer

    world = World.from_pattern(grid, lut=load_lut(), bounded=True)
    return Viewer(world, grid, width=200, height=100, **kw)


def test_excite_fires_only_excitable_cells():
    # one of each: ordinary-E (9), special-N (18), confluent (25), already-excited
    # ordinary-E* (13), and ground; rate 1.0 => every eligible cell fires at once
    grid = np.zeros((3, 5), dtype=np.uint8)
    grid[1, 0], grid[1, 1], grid[1, 2], grid[1, 3] = 9, 18, 25, 13
    v = _make_viewer(grid, excite_rate=1.0)
    v.noise.excite(v.world)
    bb = v.world.active_bbox()  # bbox hugs the nonzero cells
    row = v.world.grid[bb.y0, bb.x0 : bb.x0 + 4]
    assert list(row) == [13, 22, 26, 13]
    assert v.world.population == 4  # no ground cell was touched


def test_excite_pool_restricts_sources():
    grid = np.zeros((3, 3), dtype=np.uint8)
    grid[1, 0], grid[1, 1] = 9, 25
    v = _make_viewer(grid, excite_rate=1.0, excite_pool=[25])
    v.noise.excite(v.world)
    bb = v.world.active_bbox()
    row = v.world.grid[bb.y0, bb.x0 : bb.x0 + 2]
    assert list(row) == [9, 26]  # arrow untouched, confluent fired
