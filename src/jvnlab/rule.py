"""JvN29 transition rule.

Direct port of the JvN29 branch of ``jvnalgo::slowcalc`` (and its helper ``bits``)
from Golly's ``gollybase/jvnalgo.cpp``. Kept deliberately faithful to the C++ — the
odd-looking bit arithmetic is the reference behaviour and must not be "cleaned up".

Public entry point: ``transition(c, n, e, s, w)`` taking/returning external states
(0..28), matching ``states.UNCOMPRESS`` / ``states.COMPRESS``.
"""

from __future__ import annotations

import numpy as np

from .states import COMPRESS, N_STATES, UNCOMPRESS

# --- direction constants (jvnalgo.cpp lines 78-83) ---
EAST = 0
NORTH = 1
WEST = 2
SOUTH = 3
FLIPDIR = 2
DIRMASK = 3

# --- state bit fields ---
CONF = 0x10
OTRANS = 0x20
STRANS = 0x40
TEXC = 0x80
CDEXC = 0x80
CROSSEXC = 6
CEXC = 1

# --- mbits accumulator flags ---
BIT_ONEXC = 1
BIT_OEXC_EW = 2
BIT_OEXC_NS = 4
BIT_OEXC = BIT_OEXC_NS | BIT_OEXC_EW
BIT_SEXC = 8
BIT_CEXC = 16
BIT_NS_IN = 32
BIT_EW_IN = 64
BIT_NS_OUT = 128
BIT_EW_OUT = 256
BIT_CROSS = BIT_NS_IN | BIT_EW_IN | BIT_NS_OUT | BIT_EW_OUT
BIT_ANY_OUT = BIT_NS_OUT | BIT_EW_OUT
BIT_OEXC_OTHER = 512
BIT_SEXC_OTHER = 1024


def bits(mcode: int, code: int, direction: int) -> int:
    """Contribution of one neighbour (internal ``code``, lying in ``direction``
    relative to the centre cell ``mcode``) to the centre's mbits accumulator."""
    if (code & (TEXC | OTRANS | STRANS | CONF | CEXC)) == 0:
        return 0
    if code & CONF:
        if (mcode & (OTRANS | STRANS)) and ((mcode & DIRMASK) ^ FLIPDIR) == direction:
            return 0
        if (code & 2) and not (direction & 1):
            return BIT_CEXC
        if (code & 4) and (direction & 1):
            return BIT_CEXC
        if code & 1:
            return BIT_CEXC
        return 0
    if (code & (OTRANS | STRANS)) == 0:
        return 0
    r = 0
    if (code & DIRMASK) == direction:
        if code & OTRANS:
            if direction & 1:
                r |= BIT_NS_IN
                r |= BIT_OEXC_NS if (code & TEXC) else BIT_ONEXC
            else:
                r |= BIT_EW_IN
                r |= BIT_OEXC_EW if (code & TEXC) else BIT_ONEXC
        elif (code & (STRANS | TEXC)) == (STRANS | TEXC):
            r |= BIT_SEXC
        if (mcode & (OTRANS | STRANS)) and (direction ^ (mcode & DIRMASK)) == 2:
            # don't permit these bits to propagate; head to head
            pass
        else:
            if r & BIT_OEXC:
                r |= BIT_OEXC_OTHER
            if r & BIT_SEXC:
                r |= BIT_SEXC_OTHER
    else:
        r |= BIT_NS_OUT if (direction & 1) else BIT_EW_OUT
    return r


# construction-state resolution table (jvnalgo.cpp line 181)
_CRES = [0x22, 0x23, 0x40, 0x41, 0x42, 0x43, 0x10, 0x20, 0x21]


def transition(c: int, n: int, e: int, s: int, w: int) -> int:
    """Next external state of a cell given centre + N/E/S/W external neighbours."""
    ci = UNCOMPRESS[c]
    # Neighbour->direction mapping is verbatim from slowcalc: the north neighbour
    # contributes as if pointing SOUTH into us, etc.
    mbits = (
        bits(ci, UNCOMPRESS[n], SOUTH)
        | bits(ci, UNCOMPRESS[w], EAST)
        | bits(ci, UNCOMPRESS[e], WEST)
        | bits(ci, UNCOMPRESS[s], NORTH)
    )

    if ci < CONF:
        # ground (0) or a construction state (1..8)
        ci = 2 * ci + 1 if (mbits & (BIT_OEXC | BIT_SEXC)) else 2 * ci
        if ci > 8:
            ci = _CRES[ci - 9]
    elif ci & CONF:
        # confluent
        if mbits & BIT_SEXC:
            ci = 0
        else:
            # (Nobili32 crossing branch omitted: JvN29 only.)
            if ci & CROSSEXC:  # was a cross, is no more
                ci = ci & ~(CROSSEXC | CDEXC)
            if (mbits & BIT_OEXC) and not (mbits & BIT_ONEXC):
                ci = ((ci & CDEXC) >> 7) + (CDEXC | CONF)
            else:
                # `mbits & BIT_ANY_OUT || current_rule == JvN29` is always true here
                ci = ((ci & CDEXC) >> 7) + CONF
    else:
        # transmission state (ordinary or special)
        if ((ci & OTRANS) and (mbits & BIT_SEXC)) or (
            (ci & STRANS) and (mbits & BIT_OEXC)
        ):
            ci = 0
        elif mbits & (BIT_SEXC_OTHER | BIT_OEXC_OTHER | BIT_CEXC):
            ci |= 128
        else:
            ci &= 127
    return COMPRESS[ci]


# ---------------------------------------------------------------------------
# Vectorised port (numpy). Mirrors the scalar functions above exactly; used to
# build the LUT quickly and by the world stepper. tests/test_rule.py asserts the
# two agree across the full 29^5 domain.
# ---------------------------------------------------------------------------

# external state (padded to 32) -> internal
_UNCOMPRESS_ARR = np.zeros(32, dtype=np.int32)
_UNCOMPRESS_ARR[:N_STATES] = UNCOMPRESS
# internal byte -> external state (illegal internals map to 0; never produced)
_COMPRESS_ARR = np.zeros(256, dtype=np.uint8)
for _internal, _external in COMPRESS.items():
    _COMPRESS_ARR[_internal] = _external
_CRES_ARR = np.array(_CRES, dtype=np.int32)


def _bits_vec(mcode: np.ndarray, code: np.ndarray, direction: int) -> np.ndarray:
    active = (code & (TEXC | OTRANS | STRANS | CONF | CEXC)) != 0
    is_conf = (code & CONF) != 0
    is_trans = (~is_conf) & ((code & (OTRANS | STRANS)) != 0)

    # confluent-neighbour contribution
    conf_suppress = ((mcode & (OTRANS | STRANS)) != 0) & (
        ((mcode & DIRMASK) ^ FLIPDIR) == direction
    )
    if direction & 1:
        cexc_cond = (code & 4) != 0
    else:
        cexc_cond = (code & 2) != 0
    cexc_cond = cexc_cond | ((code & 1) != 0)
    conf_r = np.where(conf_suppress, 0, np.where(cexc_cond, BIT_CEXC, 0))

    # transmission-neighbour contribution
    otrans = (code & OTRANS) != 0
    texc = (code & TEXC) != 0
    if direction & 1:
        contrib = BIT_NS_IN | np.where(texc, BIT_OEXC_NS, BIT_ONEXC)
    else:
        contrib = BIT_EW_IN | np.where(texc, BIT_OEXC_EW, BIT_ONEXC)
    strans_texc = (code & (STRANS | TEXC)) == (STRANS | TEXC)
    base = np.where(otrans, contrib, np.where(strans_texc, BIT_SEXC, 0))
    h2h = ((mcode & (OTRANS | STRANS)) != 0) & (
        ((direction ^ (mcode & DIRMASK)) == 2)
    )
    add_other = np.where(
        h2h,
        0,
        np.where(base & BIT_OEXC, BIT_OEXC_OTHER, 0)
        | np.where(base & BIT_SEXC, BIT_SEXC_OTHER, 0),
    )
    r_match = base | add_other
    match_dir = (code & DIRMASK) == direction
    r_nomatch = np.where(direction & 1, BIT_NS_OUT, BIT_EW_OUT)
    r_trans = np.where(match_dir, r_match, r_nomatch)

    return np.select([~active, is_conf, is_trans], [0, conf_r, r_trans], default=0)


def transition_vec(
    c: np.ndarray, n: np.ndarray, e: np.ndarray, s: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Vectorised transition over equal-shaped arrays of external states."""
    ci = _UNCOMPRESS_ARR[c]
    ni = _UNCOMPRESS_ARR[n]
    ei = _UNCOMPRESS_ARR[e]
    si = _UNCOMPRESS_ARR[s]
    wi = _UNCOMPRESS_ARR[w]
    mbits = (
        _bits_vec(ci, ni, SOUTH)
        | _bits_vec(ci, wi, EAST)
        | _bits_vec(ci, ei, WEST)
        | _bits_vec(ci, si, NORTH)
    )

    # branch A: ci < CONF (ground / construction)
    a = np.where((mbits & (BIT_OEXC | BIT_SEXC)) != 0, 2 * ci + 1, 2 * ci)
    # cres index is only meaningful for the ci<CONF branch (a in 9..17); clip so the
    # unconditional vectorised eval over other cells can't index out of bounds (those
    # results are discarded by np.select below).
    cres_idx = np.clip(a - 9, 0, _CRES_ARR.size - 1)
    a = np.where(a > 8, _CRES_ARR[cres_idx], a)

    # branch B: confluent
    b_cross = np.where((ci & CROSSEXC) != 0, ci & ~(CROSSEXC | CDEXC), ci)
    cond_oexc = ((mbits & BIT_OEXC) != 0) & ((mbits & BIT_ONEXC) == 0)
    b_val = np.where(
        cond_oexc,
        ((b_cross & CDEXC) >> 7) + (CDEXC | CONF),
        ((b_cross & CDEXC) >> 7) + CONF,
    )
    b = np.where((mbits & BIT_SEXC) != 0, 0, b_val)

    # branch C: transmission
    destroy = (((ci & OTRANS) != 0) & ((mbits & BIT_SEXC) != 0)) | (
        ((ci & STRANS) != 0) & ((mbits & BIT_OEXC) != 0)
    )
    exc = (mbits & (BIT_SEXC_OTHER | BIT_OEXC_OTHER | BIT_CEXC)) != 0
    c_out = np.where(destroy, 0, np.where(exc, ci | 128, ci & 127))

    lt_conf = ci < CONF
    is_conf = (ci & CONF) != 0
    internal = np.select([lt_conf, is_conf], [a, b], default=c_out)
    return _COMPRESS_ARR[internal]
