"""JvN29 state model.

The original von Neumann automaton has 29 cell states. Golly (and this port)
represents them *externally* as the integers 0..28, and *internally* as a bit-packed
byte (see ``UNCOMPRESS``). The external numbering is what appears in RLE files and in
the grid arrays; the internal encoding is only used inside the transition rule.

External state groups (this is the numbering used everywhere outside ``rule.py``):

    0            ground / blank / unexcitable
    1..8         sensitised construction states (C0..C, the T/S code path)
    9..12        ordinary transmission, quiescent   (dirs E, N, W, S)
    13..16       ordinary transmission, excited      (dirs E, N, W, S)
    17..20       special transmission, quiescent     (dirs E, N, W, S)
    21..24       special transmission, excited        (dirs E, N, W, S)
    25           confluent, quiescent
    26           confluent, quiescent (delayed-excitation pending)
    27           confluent, excited
    28           confluent, excited  (delayed-excitation pending)

The four confluent states encode a two-tick excitation delay (current output bit +
pending input bit); see ``rule.py`` for the exact semantics.
"""

from __future__ import annotations

from enum import IntEnum

N_STATES = 29
"""Number of JvN29 external states (0..28)."""

# Internal bit-packed encoding, indexed by external state. Ported verbatim from
# Golly's jvnalgo.cpp `uncompress[]` (JvN29 prefix; the final three crossing-confluent
# entries are Nobili32-only and excluded here).
UNCOMPRESS = [
    0,                          # 0  dead
    1, 2, 3, 4, 5, 6, 7, 8,     # 1..8   construction (sensitised) states
    32, 33, 34, 35,             # 9..12  ordinary transmission (quiescent)
    160, 161, 162, 163,         # 13..16 ordinary transmission (excited)
    64, 65, 66, 67,             # 17..20 special transmission (quiescent)
    192, 193, 194, 195,         # 21..24 special transmission (excited)
    16, 144,                    # 25..26 confluent
    17, 145,                    # 27..28 confluent (excited)
]
assert len(UNCOMPRESS) == N_STATES

# Reverse map: internal byte -> external state.
COMPRESS = {internal: external for external, internal in enumerate(UNCOMPRESS)}


class Group(IntEnum):
    GROUND = 0
    CONSTRUCTION = 1        # sensitised construction states
    ORDINARY = 2            # ordinary transmission (quiescent)
    ORDINARY_EXCITED = 3
    SPECIAL = 4             # special transmission (quiescent)
    SPECIAL_EXCITED = 5
    CONFLUENT = 6
    CONFLUENT_EXCITED = 7


# External-state -> semantic group.
GROUP_OF = {
    0: Group.GROUND,
    1: Group.CONSTRUCTION, 2: Group.CONSTRUCTION, 3: Group.CONSTRUCTION,
    4: Group.CONSTRUCTION, 5: Group.CONSTRUCTION, 6: Group.CONSTRUCTION,
    7: Group.CONSTRUCTION, 8: Group.CONSTRUCTION,
    9: Group.ORDINARY, 10: Group.ORDINARY, 11: Group.ORDINARY, 12: Group.ORDINARY,
    13: Group.ORDINARY_EXCITED, 14: Group.ORDINARY_EXCITED,
    15: Group.ORDINARY_EXCITED, 16: Group.ORDINARY_EXCITED,
    17: Group.SPECIAL, 18: Group.SPECIAL, 19: Group.SPECIAL, 20: Group.SPECIAL,
    21: Group.SPECIAL_EXCITED, 22: Group.SPECIAL_EXCITED,
    23: Group.SPECIAL_EXCITED, 24: Group.SPECIAL_EXCITED,
    25: Group.CONFLUENT, 26: Group.CONFLUENT,
    27: Group.CONFLUENT_EXCITED, 28: Group.CONFLUENT_EXCITED,
}

# Direction names for transmission states (matches internal DIRMASK: E=0,N=1,W=2,S=3).
_DIRS = ["E", "N", "W", "S"]

# Human-readable name per external state, for the inspector.
NAMES = {0: "ground"}
for i, d in enumerate(_DIRS):
    NAMES[9 + i] = f"ordinary-{d}"
    NAMES[13 + i] = f"ordinary-{d}*"      # * = excited
    NAMES[17 + i] = f"special-{d}"
    NAMES[21 + i] = f"special-{d}*"
for i in range(1, 9):
    NAMES[i] = f"construct-{i}"
NAMES[25] = "confluent"
NAMES[26] = "confluent+"                  # + = delayed-excitation pending
NAMES[27] = "confluent*"
NAMES[28] = "confluent*+"


# Spontaneous excitation ("electron injection"): quiescent -> excited in place.
# Transmission arrows keep their direction; confluents get the pending-excitation
# bit set (25->26, 27->28), exactly as if a pulse had just arrived on an input.
EXCITE_MAP: dict[int, int] = {
    9: 13, 10: 14, 11: 15, 12: 16,        # ordinary arrows
    17: 21, 18: 22, 19: 23, 20: 24,       # special arrows
    25: 26, 27: 28,                       # confluents (set pending bit)
}


# Transmission direction per external state (matches internal DIRMASK: E=0,N=1,W=2,S=3);
# None for non-transmission states. Ordinary/special quiescent and excited all follow the
# E,N,W,S order within their 4-state block.
DIRECTION_OF: dict[int, int | None] = {s: None for s in range(N_STATES)}
for _base in (9, 13, 17, 21):
    for _k in range(4):
        DIRECTION_OF[_base + _k] = _k  # 0=E, 1=N, 2=W, 3=S

# Direction unit vectors in screen space (x right, y down). North points up (-y).
DIR_VEC = {0: (1, 0), 1: (0, -1), 2: (-1, 0), 3: (0, 1)}


def is_special(state: int) -> bool:
    return GROUP_OF[state] in (Group.SPECIAL, Group.SPECIAL_EXCITED)


def is_excited(state: int) -> bool:
    """True if the state is an 'excited/lit' variant of a quiescent state."""
    return GROUP_OF[state] in (
        Group.ORDINARY_EXCITED,
        Group.SPECIAL_EXCITED,
        Group.CONFLUENT_EXCITED,
    )


def quiescent_of(state: int) -> int:
    """Return the quiescent counterpart of an excited state (identity otherwise)."""
    g = GROUP_OF[state]
    if g == Group.ORDINARY_EXCITED:
        return state - 4
    if g == Group.SPECIAL_EXCITED:
        return state - 4
    if g == Group.CONFLUENT_EXCITED:
        return state - 2
    return state
