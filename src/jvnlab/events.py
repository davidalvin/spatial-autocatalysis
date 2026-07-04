"""Per-cell event classification, for the event-overlay view.

Given the previous and next state grids, label what happened at each cell so the
viewer can visualise construction, destruction and signal flow. Event codes:

    0 no change
    1 construction   (blank -> non-blank)
    2 destruction    (non-blank -> blank)
    3 excitation      (quiescent -> excited)
    4 decay           (excited -> quiescent)
    5 construct-step  (a construction/sensitised state advanced)
    6 confluent-change (a confluent cell changed, not covered above)
    7 other change
"""

from __future__ import annotations

import numpy as np

from .states import GROUP_OF, Group, N_STATES, is_excited

NO_CHANGE = 0
CONSTRUCTION = 1
DESTRUCTION = 2
EXCITATION = 3
DECAY = 4
CONSTRUCT_STEP = 5
CONFLUENT_CHANGE = 6
OTHER = 7

# per-state property arrays, indexed by external state
_EXCITED = np.array([is_excited(s) for s in range(N_STATES)], dtype=bool)
_IS_CONSTRUCT = np.array(
    [GROUP_OF[s] == Group.CONSTRUCTION for s in range(N_STATES)], dtype=bool
)
_IS_CONFLUENT = np.array(
    [GROUP_OF[s] in (Group.CONFLUENT, Group.CONFLUENT_EXCITED) for s in range(N_STATES)],
    dtype=bool,
)


def classify(prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """Return a uint8 event grid the same shape as the inputs."""
    changed = prev != nxt
    prev_blank = prev == 0
    nxt_blank = nxt == 0

    prev_exc = _EXCITED[prev]
    nxt_exc = _EXCITED[nxt]
    prev_con = _IS_CONSTRUCT[prev]
    conf = _IS_CONFLUENT[prev] | _IS_CONFLUENT[nxt]

    ev = np.select(
        [
            ~changed,
            prev_blank & ~nxt_blank,
            ~prev_blank & nxt_blank,
            nxt_exc & ~prev_exc,
            prev_exc & ~nxt_exc,
            conf,
            prev_con,
        ],
        [
            NO_CHANGE,
            CONSTRUCTION,
            DESTRUCTION,
            EXCITATION,
            DECAY,
            CONFLUENT_CHANGE,
            CONSTRUCT_STEP,
        ],
        default=OTHER,
    )
    return ev.astype(np.uint8)
