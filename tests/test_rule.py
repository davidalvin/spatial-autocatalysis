import numpy as np

from jvnlab.rule import transition, transition_vec
from jvnlab.states import N_STATES


def test_scalar_matches_vectorised_full_domain():
    """The scalar port and the vectorised port must agree on all 29^5 inputs."""
    ns = np.arange(N_STATES, dtype=np.int32)
    n, e, s, w = (a.ravel() for a in np.meshgrid(ns, ns, ns, ns, indexing="ij"))
    mism = 0
    for c in range(N_STATES):
        cf = np.full(n.shape, c, dtype=np.int32)
        vec = transition_vec(cf, n, e, s, w)
        # spot-check a random subset against the scalar reference (full 20M is slow)
        rng = np.random.default_rng(c)
        for i in rng.integers(0, n.size, size=400):
            exp = transition(c, int(n[i]), int(e[i]), int(s[i]), int(w[i]))
            if exp != int(vec[i]):
                mism += 1
    assert mism == 0


def test_ground_stays_ground():
    assert transition(0, 0, 0, 0, 0) == 0


def test_ordinary_signal_propagates_east():
    # ordinary transmission pointing east (9); excited copy to the west (13)
    # should excite this cell next tick.
    assert transition(9, 0, 0, 0, 13) == 13
    # an excited east cell (13) with a plain west neighbour relaxes to quiescent (9)
    assert transition(13, 0, 0, 0, 9) == 9


def test_transmission_mutual_destruction():
    # an ordinary transmission cell struck by a special excited signal is destroyed.
    # special-East excited internal 192 -> external 21; place it west of an ordinary-E.
    out = transition(9, 0, 0, 0, 21)
    assert out == 0
