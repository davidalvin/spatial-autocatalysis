#!/usr/bin/env python3
"""Static glyph close-ups of interesting structures, from the saved final.rle
grids (the only full-state, direction-carrying artifact we persisted). Renders
zoomed windows with the viewer's glyph vocabulary drawn in PIL:

    ordinary transmission -> solid arrow (flow direction)
    special  transmission -> hollow arrow
    confluent             -> diamond (filled centre if excited)
    construction (1..8)   -> the digit
    ground                -> nothing

Picks the most structurally-dense windows (confluent > special > construction).
Animation is NOT possible from saved data: no per-tick states were stored, and
the per-tick closeup.gif uses the semantic palette, which collapses all four
arrow directions to one hue. This is the static substitute.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from jvnlab import rle                                        # noqa: E402
from jvnlab.palettes import SEMANTIC                          # noqa: E402
from jvnlab.states import (                                   # noqa: E402
    DIRECTION_OF, DIR_VEC, GROUP_OF, Group, is_excited, is_special,
)

FIG = os.path.join(ROOT, "paper", "figures")
CELL = 26          # px per cell in the zoom
WIN = 20           # window size in cells
BG = (14, 16, 22)

# which structures to show: (run_dir, caption, window rank within that run)
PANELS = [
    ("runs/phase1-2M/20260705-100159-e03-mut-1e-5",  "mutation 1e-5", 0),
    ("runs/phase1-2M/20260705-100159-e04-mut-1e-4",  "mutation 1e-4", 0),
    ("runs/phase1-2M/20260705-100159-e05-mut-1e-3",  "mutation 1e-3", 0),
    ("runs/phase1-2M/20260705-103255-e10-mix-hi",    "mix  exc 1e-4 + mut 1e-5", 0),
    ("runs/phase1-2M/20260705-103255-e10-mix-hi",    "mix  exc 1e-4 + mut 1e-5", 1),
    ("runs/phase1-2M/20260705-103255-e10-mix-hi",    "mix  exc 1e-4 + mut 1e-5", 2),
]


def font(sz, bold=True):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else "")]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def fg_for(color):
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    return (0, 0, 0) if lum > 140 else (245, 245, 250)


def draw_arrow(d, ox, oy, sz, direction, filled, fg):
    cx, cy = ox + sz / 2, oy + sz / 2
    dx, dy = DIR_VEC[direction]
    px, py = -dy, dx
    tip = (cx + dx * sz * 0.42, cy + dy * sz * 0.42)
    base = (cx - dx * sz * 0.10, cy - dy * sz * 0.10)
    b1 = (base[0] + px * sz * 0.30, base[1] + py * sz * 0.30)
    b2 = (base[0] - px * sz * 0.30, base[1] - py * sz * 0.30)
    tail = (cx - dx * sz * 0.40, cy - dy * sz * 0.40)
    lw = max(1, int(sz * 0.14))
    if filled:
        d.polygon([tip, b1, b2], fill=fg)
        d.line([base, tail], fill=fg, width=lw)
    else:
        d.line([tip, b1, b2, tip], fill=fg, width=max(1, int(sz * 0.11)))
        d.line([base, tail], fill=fg, width=max(1, int(sz * 0.10)))


def draw_diamond(d, ox, oy, sz, fg, excited):
    cx, cy = ox + sz / 2, oy + sz / 2
    r = sz * 0.34
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy), (cx, cy - r)]
    d.line(pts, fill=fg, width=max(1, int(sz * 0.12)))
    if excited:
        rr = max(1, int(sz * 0.13))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fg)


def top_windows(grid, n):
    """Return the n most structure-dense, non-overlapping WIN x WIN windows."""
    h, w = grid.shape
    score = np.zeros_like(grid, dtype=np.float32)
    for s in range(1, 29):
        g = GROUP_OF[s]
        if g in (Group.CONFLUENT, Group.CONFLUENT_EXCITED):
            wgt = 4.0
        elif g in (Group.SPECIAL, Group.SPECIAL_EXCITED):
            wgt = 2.5
        elif g == Group.CONSTRUCTION:
            wgt = 3.0
        elif g in (Group.ORDINARY, Group.ORDINARY_EXCITED):
            wgt = 0.4
        else:
            wgt = 0.0
        score[grid == s] = wgt
    cs = np.pad(np.cumsum(np.cumsum(score, 0), 1), ((1, 0), (1, 0)))
    box = np.full((h, w), -1.0)
    for y in range(0, h - WIN):
        for x in range(0, w - WIN):
            box[y, x] = cs[y + WIN, x + WIN] - cs[y, x + WIN] - cs[y + WIN, x] + cs[y, x]
    picks = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(box), box.shape)
        picks.append((int(x), int(y)))
        # suppress overlapping windows
        box[max(0, y - WIN):y + WIN, max(0, x - WIN):x + WIN] = -1.0
    return picks


def render_window(grid, x0, y0):
    W = WIN * CELL
    img = Image.new("RGB", (W, W), BG)
    d = ImageDraw.Draw(img)
    for j in range(WIN):
        for i in range(WIN):
            s = int(grid[y0 + j, x0 + i])
            ox, oy = i * CELL, j * CELL
            col = tuple(int(c) for c in SEMANTIC[s])
            d.rectangle([ox, oy, ox + CELL - 1, oy + CELL - 1], fill=col)
            if s == 0:
                continue
            fg = fg_for(col)
            g = GROUP_OF[s]
            if DIRECTION_OF[s] is not None:
                draw_arrow(d, ox, oy, CELL, DIRECTION_OF[s], not is_special(s), fg)
            elif g in (Group.CONFLUENT, Group.CONFLUENT_EXCITED):
                draw_diamond(d, ox, oy, CELL, fg, is_excited(s))
            elif g == Group.CONSTRUCTION:
                t = str(s)
                f = font(int(CELL * 0.7))
                tw = d.textlength(t, font=f)
                d.text((ox + (CELL - tw) / 2, oy + CELL * 0.1), t, font=f, fill=fg)
    # subtle grid
    for k in range(WIN + 1):
        d.line([(k * CELL, 0), (k * CELL, W)], fill=(0, 0, 0), width=1)
        d.line([(0, k * CELL), (W, k * CELL)], fill=(0, 0, 0), width=1)
    return img


def legend_strip(width):
    h = 46
    img = Image.new("RGB", (width, h), BG)
    d = ImageDraw.Draw(img)
    items = [
        ("ordinary arrow", "arrow_f", (40, 70, 200)),
        ("special arrow", "arrow_h", (150, 60, 190)),
        ("confluent", "diamond", (40, 170, 90)),
        ("excited", "diamond_x", (150, 220, 170)),
        ("construction", "digit", (170, 200, 230)),
    ]
    x = 12
    sz = 26
    for label, kind, col in items:
        d.rectangle([x, 10, x + sz, 10 + sz], fill=col)
        fg = fg_for(col)
        if kind == "arrow_f":
            draw_arrow(d, x, 10, sz, 0, True, fg)
        elif kind == "arrow_h":
            draw_arrow(d, x, 10, sz, 0, False, fg)
        elif kind == "diamond":
            draw_diamond(d, x, 10, sz, fg, False)
        elif kind == "diamond_x":
            draw_diamond(d, x, 10, sz, fg, True)
        elif kind == "digit":
            f = font(int(sz * 0.7))
            d.text((x + sz * 0.28, 10 + sz * 0.1), "3", font=f, fill=fg)
        d.text((x + sz + 7, 17), label, font=font(15, False), fill=(230, 232, 238))
        x += sz + 12 + int(d.textlength(label, font=font(15, False))) + 22
    return img


def main():
    # how many distinct windows we need per run
    need = {}
    for run, _cap, rank in PANELS:
        need[run] = max(need.get(run, 0), rank + 1)
    grids, wins = {}, {}
    for run, n in need.items():
        grids[run] = rle.read_file(os.path.join(ROOT, run, "final.rle")).grid
        wins[run] = top_windows(grids[run], n)

    panels = []
    for run, cap, rank in PANELS:
        g = grids[run]
        x0, y0 = wins[run][rank]
        img = render_window(g, x0, y0)
        # caption bar
        cw, ch = img.size
        lab_h = 34
        panel = Image.new("RGB", (cw, ch + lab_h), BG)
        panel.paste(img, (0, 0))
        dd = ImageDraw.Draw(panel)
        dd.text((6, ch + 7), cap, font=font(17), fill=(232, 234, 240))
        dd.text((cw - 96, ch + 9), f"@({x0},{y0})", font=font(13, False), fill=(140, 146, 160))
        panels.append(panel)

    cols, rows = 3, 2
    gap = 8
    pw, ph = panels[0].size
    leg = legend_strip(cols * pw + (cols + 1) * gap)
    W = cols * pw + (cols + 1) * gap
    H = rows * ph + (rows + 1) * gap + leg.size[1]
    grid = Image.new("RGB", (W, H), BG)
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        grid.paste(panel, (gap + c * (pw + gap), gap + r * (ph + gap)))
    grid.paste(leg, (gap, rows * ph + (rows + 1) * gap))
    out = os.path.join(FIG, "fig_glyph_closeups.png")
    grid.save(out)
    print("wrote", out, grid.size)


if __name__ == "__main__":
    main()
