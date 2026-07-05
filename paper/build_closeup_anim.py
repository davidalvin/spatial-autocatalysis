#!/usr/bin/env python3
"""Animated glyph close-ups (Figure 7). Reads the per-tick STATE crops captured
by paper/replay_closeups.py and renders a 6-panel animated GIF where every cell
shows its full glyph (arrows with direction, confluent diamonds, construction
digits) — the direction information the saved colour GIFs could not preserve.

Layout: 3 mutation windows (top) + 3 mix windows (bottom), all playing in
lockstep over the captured window of the equilibrated phase.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
sys.path.insert(0, os.path.join(ROOT, "src"))

# reuse the exact glyph vocabulary from the static builder
from build_closeup_glyphs import (                              # noqa: E402
    BG, CELL, WIN, draw_arrow, draw_diamond, fg_for, font, legend_strip,
)
from jvnlab.palettes import SEMANTIC                            # noqa: E402
from jvnlab.states import DIRECTION_OF, GROUP_OF, Group, is_excited, is_special  # noqa: E402

FIG = os.path.join(ROOT, "paper", "figures")
REPLAY = os.environ.get("REPLAY_OUT", os.path.join(ROOT, "runs", "_replay-cache"))

# (npz name, window index, caption)
PANELS = [
    ("e03-mut-1e-5", 0, "mutation 1e-5"),
    ("e04-mut-1e-4", 0, "mutation 1e-4"),
    ("e05-mut-1e-3", 0, "mutation 1e-3"),
    ("e10-mix-hi", 0, "mix  exc 1e-4 + mut 1e-5"),
    ("e10-mix-hi", 1, "mix  exc 1e-4 + mut 1e-5"),
    ("e10-mix-hi", 2, "mix  exc 1e-4 + mut 1e-5"),
]
LAB_H = 34
GAP = 8


def render_cell_grid(grid):
    """One frame: WIN x WIN state array -> glyph image."""
    W = WIN * CELL
    img = Image.new("RGB", (W, W), BG)
    d = ImageDraw.Draw(img)
    for j in range(WIN):
        for i in range(WIN):
            s = int(grid[j, i])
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
    for k in range(WIN + 1):
        d.line([(k * CELL, 0), (k * CELL, W)], fill=(0, 0, 0), width=1)
        d.line([(0, k * CELL), (W, k * CELL)], fill=(0, 0, 0), width=1)
    return img


def main():
    # load crop stacks
    stacks, caps = [], []
    for name, wi, cap in PANELS:
        z = np.load(os.path.join(REPLAY, f"replay_{name}.npz"))
        stacks.append(z["crops"][wi])   # (FRAMES, WIN, WIN)
        caps.append(cap)
    n_frames = min(s.shape[0] for s in stacks)

    pw = WIN * CELL
    ph = pw + LAB_H
    cols, rows = 3, 2
    leg = legend_strip(cols * pw + (cols + 1) * GAP)
    W = cols * pw + (cols + 1) * GAP
    H = rows * ph + (rows + 1) * GAP + leg.size[1]

    frames = []
    step = 2  # subsample 140 -> 70 frames to keep the GIF light
    for fi in range(0, n_frames, step):
        canvas = Image.new("RGB", (W, H), BG)
        dd = ImageDraw.Draw(canvas)
        for i, (name, wi, cap) in enumerate(PANELS):
            r, c = divmod(i, cols)
            x = GAP + c * (pw + GAP)
            y = GAP + r * ph
            canvas.paste(render_cell_grid(stacks[i][fi]), (x, y))
            dd.text((x + 6, y + pw + 7), cap, font=font(17), fill=(232, 234, 240))
        canvas.paste(leg, (GAP, rows * ph + (rows + 1) * GAP))
        frames.append(canvas)

    out = os.path.join(FIG, "fig_glyph_closeups.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=90, loop=0, optimize=True)
    print("wrote", out, frames[0].size, len(frames), "frames")


if __name__ == "__main__":
    main()
