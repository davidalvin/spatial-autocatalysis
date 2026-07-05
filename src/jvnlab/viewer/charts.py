"""Render the metrics line charts onto a pygame Surface.

Two stacked charts: brotli ratio over time (top), and the 29 state frequencies over time
(bottom, one line per state coloured by the sim palette). Both x-axes are tick number;
y-axes auto-scale. Pure Surface drawing, so it can target a second window or an overlay.
"""

from __future__ import annotations

import numpy as np

from ..states import N_STATES

_BG = (14, 14, 18)
_FRAME = (70, 70, 82)
_TEXT = (220, 220, 228)
_MUTED = (140, 140, 155)


def _axes(pygame, surf, rect, title, font):
    x0, y0, w, h = rect
    pygame.draw.rect(surf, (20, 20, 26), rect)
    pygame.draw.rect(surf, _FRAME, rect, 1)
    surf.blit(font.render(title, True, _TEXT), (x0 + 6, y0 - 20))


def _polyline(pygame, surf, rect, xs, ys, color, xr, ymin, ymax, width=1):
    x0, y0, w, h = rect
    xmin, xspan = xr
    yspan = (ymax - ymin) or 1.0
    pts = []
    for x, y in zip(xs, ys):
        if np.isnan(y):
            continue
        px = x0 + (x - xmin) / xspan * w
        py = y0 + h - (y - ymin) / yspan * h
        py = min(max(py, y0), y0 + h)  # clamp (e.g. ground line pinned to the top)
        pts.append((px, py))
    if len(pts) >= 2:
        pygame.draw.lines(surf, color, False, pts, width)
    elif len(pts) == 1:
        pygame.draw.circle(surf, color, (int(pts[0][0]), int(pts[0][1])), 2)


def render_charts(pygame, surf, tracker, palette, font, small) -> None:
    surf.fill(_BG)
    W, H = surf.get_size()
    ticks = tracker.tick_array()
    if len(ticks) == 0:
        surf.blit(font.render("collecting metrics…", True, _MUTED), (16, 16))
        return
    xmin, xmax = float(ticks[0]), float(ticks[-1])
    xr = (xmin, (xmax - xmin) or 1.0)

    left = 54
    right = 14
    gap = 34
    top = 24
    chart_w = W - left - right
    top_h = int((H - top - gap - 20) * 0.40)
    bot_h = (H - top - gap - 20) - top_h
    top_rect = (left, top, chart_w, top_h)
    bot_rect = (left, top + top_h + gap, chart_w, bot_h)

    # --- brotli ratio ---
    ratios = tracker.ratio_array()
    finite = ratios[np.isfinite(ratios)]
    if finite.size:
        rmin, rmax = float(finite.min()), float(finite.max())
        pad = (rmax - rmin) * 0.1 or 0.01
        rmin, rmax = rmin - pad, rmax + pad
        _axes(pygame, surf, top_rect, "brotli ratio  (lower = more structured)", small)
        _polyline(pygame, surf, top_rect, ticks, ratios, (90, 200, 255), xr, rmin, rmax, 2)
        surf.blit(small.render(f"{rmax:.3f}", True, _MUTED), (6, top - 4))
        surf.blit(small.render(f"{rmin:.3f}", True, _MUTED), (6, top + top_h - 12))
        cur = finite[-1]
        surf.blit(font.render(f"{cur:.4f}", True, (90, 200, 255)),
                  (left + chart_w - 70, top + 2))
    else:
        _axes(pygame, surf, top_rect, "brotli ratio  (brotli not installed)", small)

    # --- state frequencies ---
    _axes(pygame, surf, bot_rect,
          "state frequency  (ground clamped at top; scaled to non-ground)", small)
    freqs = tracker.freq_matrix()  # (samples, 29)
    # scale to the busiest non-ground state so structure states are readable; ground
    # (state 0) usually dominates and would otherwise flatten everything.
    fmax = float(freqs[:, 1:].max()) if freqs.size else 1.0
    fmax = max(fmax, 1e-6)
    for st in range(N_STATES):
        col = (120, 120, 130) if st == 0 else tuple(int(c) for c in palette[st])
        _polyline(pygame, surf, bot_rect, ticks, freqs[:, st], col, xr, 0.0, fmax, 1)
    surf.blit(small.render(f"{fmax * 100:.1f}%", True, _MUTED), (6, top + top_h + gap - 4))
    surf.blit(small.render("0%", True, _MUTED), (6, top + top_h + gap + bot_h - 12))

    # x-axis label
    surf.blit(small.render(f"tick {int(xmin):,} … {int(xmax):,}", True, _MUTED),
              (left, H - 16))
