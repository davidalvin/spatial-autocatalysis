"""Per-state glyphs so states are distinguishable beyond color alone.

Golly draws directional icons for transmission states; we do a fast, simple version:

    transmission (ordinary)  -> a solid arrow in the flow direction
    transmission (special)   -> a hollow arrow in the flow direction
    confluent                -> a diamond (filled centre when excited)
    construction (1..8)      -> the digit
    ground                   -> nothing

Glyphs are rendered once per (palette, state, pixel-size) and cached. The glyph color is
chosen (black/white) for contrast against that state's cell color, so no halo is needed.
Only drawn when cells are large enough to read (see ``MIN_SIZE``).
"""

from __future__ import annotations

from ..states import (
    DIR_VEC,
    DIRECTION_OF,
    GROUP_OF,
    Group,
    is_excited,
    is_special,
)

MIN_SIZE = 8  # don't draw glyphs when a cell is smaller than this many pixels

_cache: dict[tuple[str, int, int], object] = {}
_font_cache: dict[int, object] = {}


def _fg_for(color) -> tuple[int, int, int]:
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    return (0, 0, 0) if lum > 140 else (245, 245, 250)


def _arrow(pygame, surf, sz, direction, filled, fg):
    cx = cy = sz / 2
    dx, dy = DIR_VEC[direction]
    px, py = -dy, dx  # perpendicular
    tip = (cx + dx * sz * 0.42, cy + dy * sz * 0.42)
    base = (cx - dx * sz * 0.10, cy - dy * sz * 0.10)
    b1 = (base[0] + px * sz * 0.30, base[1] + py * sz * 0.30)
    b2 = (base[0] - px * sz * 0.30, base[1] - py * sz * 0.30)
    tail = (cx - dx * sz * 0.40, cy - dy * sz * 0.40)
    if filled:
        pygame.draw.polygon(surf, fg, [tip, b1, b2])
        pygame.draw.line(surf, fg, base, tail, max(1, int(sz * 0.16)))
    else:
        w = max(1, int(sz * 0.10))
        pygame.draw.polygon(surf, fg, [tip, b1, b2], w)
        pygame.draw.line(surf, fg, base, tail, w)


def _diamond(pygame, surf, sz, fg, excited):
    cx = cy = sz / 2
    r = sz * 0.34
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    pygame.draw.polygon(surf, fg, pts, max(1, int(sz * 0.11)))
    if excited:
        pygame.draw.circle(surf, fg, (int(cx), int(cy)), max(1, int(sz * 0.13)))


def _font(pygame, sz):
    key = int(sz)
    f = _font_cache.get(key)
    if f is None:
        f = pygame.font.SysFont("monospace", max(6, int(sz * 0.72)), bold=True)
        _font_cache[key] = f
    return f


def glyph(pygame, state: int, size: int, palette, palette_name: str):
    """Return a cached SRCALPHA surface for ``state`` at ``size`` px, or None."""
    if state == 0 or size < MIN_SIZE:
        return None
    sz = int(size)
    key = (palette_name, state, sz)
    cached = _cache.get(key)
    if cached is not None:
        return cached

    fg = _fg_for(palette[state])
    surf = pygame.Surface((sz, sz), pygame.SRCALPHA)
    g = GROUP_OF[state]
    if DIRECTION_OF[state] is not None:
        _arrow(pygame, surf, sz, DIRECTION_OF[state], filled=not is_special(state), fg=fg)
    elif g in (Group.CONFLUENT, Group.CONFLUENT_EXCITED):
        _diamond(pygame, surf, sz, fg, excited=is_excited(state))
    elif g == Group.CONSTRUCTION:
        txt = _font(pygame, sz).render(str(state), True, fg)
        surf.blit(txt, ((sz - txt.get_width()) // 2, (sz - txt.get_height()) // 2))
    _cache[key] = surf
    return surf
