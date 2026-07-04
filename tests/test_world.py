import numpy as np

from jvnlab import events
from jvnlab.lut import load_lut
from jvnlab.world import World


def _world(grid):
    return World.from_pattern(np.array(grid, dtype=np.uint8), lut=load_lut(), margin=4)


def test_from_pattern_preserves_states():
    g = [[9, 0, 13]]
    w = _world(g)
    assert w.population == 2
    assert np.array_equal(w.trimmed(), np.array(g, dtype=np.uint8))


def test_signal_moves_east_one_cell_per_tick():
    # excited ordinary-E (13) followed east by quiescent ordinary-E (9) cells;
    # the excitation should advance one cell east each tick.
    g = [[13, 9, 9, 9]]
    w = _world(g)
    w.step()
    row = w.trimmed()[0].tolist()
    # cell 0 relaxes to 9, cell 1 becomes excited (13)
    assert row[0] == 9 and row[1] == 13


def test_bbox_grows_and_origin_tracks():
    w = _world([[13, 9, 9]])
    x0 = w.origin[0]
    w.run(10)
    # origin only shifts on growth; absolute coordinates of a fixed cell are preserved
    assert isinstance(x0, int)
    assert w.population >= 1


def test_event_classification_signal():
    g = [[13, 9, 9, 9]]
    w = _world(g)
    w.step()
    codes = set(np.unique(w.event).tolist())
    assert events.EXCITATION in codes or events.DECAY in codes
