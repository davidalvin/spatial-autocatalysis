#!/usr/bin/env python3
"""Deterministic seed-replay to capture per-tick STATE frames of a zoom window,
so we can render animated glyph close-ups (the recorder only saved colour GIFs,
which drop arrow direction). Because every noise condition equilibrates well
before 2M ticks (mutation -> noise ceiling by ~200k; mix e10 flat by ~200k),
we replay to an equilibrated horizon and capture the final FRAMES ticks.

Writes one .npz per run into the scratchpad: crops (n_win, FRAMES, WIN, WIN)
uint8 + the window origins. Rendering (paper/build_closeup_glyphs.py) reads them.
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from jvnlab import fast                                       # noqa: E402
from jvnlab.lut import load_lut                               # noqa: E402
from jvnlab.noise import Noise                                # noqa: E402
from jvnlab.states import GROUP_OF, Group, N_STATES           # noqa: E402
from jvnlab.world import World, random_grid                   # noqa: E402

OUT = os.environ.get("REPLAY_OUT", os.path.join(ROOT, "runs", "_replay-cache"))
os.makedirs(OUT, exist_ok=True)

HORIZON = 300_000     # equilibrated phase (see summary.csv: attractor reached << 2M)
FRAMES = 140          # per-tick window frames captured at the end
WIN = 20              # window size in cells
NULL_P = 0.9

# (name, seed, mutation_rate, excitation_rate, n_windows)
TARGETS = [
    ("e03-mut-1e-5", 103, 1e-5, 0.0, 1),
    ("e04-mut-1e-4", 104, 1e-4, 0.0, 1),
    ("e05-mut-1e-3", 105, 1e-3, 0.0, 1),
    ("e10-mix-hi",   110, 1e-5, 1e-4, 3),
]


def top_windows(grid, n):
    h, w = grid.shape
    score = np.zeros_like(grid, dtype=np.float32)
    for s in range(1, N_STATES):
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
        box[max(0, y - WIN):y + WIN, max(0, x - WIN):x + WIN] = -1.0
    return picks


def replay(name, seed, mut, exc, n_win):
    lut = load_lut()
    fast.warmup(lut)
    p0 = NULL_P
    weights = [p0] + [(1.0 - p0) / (N_STATES - 1)] * (N_STATES - 1)
    grid = random_grid((200, 200), weights, seed)
    world = World.from_pattern(grid, lut=lut, bounded=True)
    noise = Noise(mutation_rate=mut, excite_rate=exc, seed=seed)

    t0 = time.time()
    pre = HORIZON - FRAMES
    while world.tick < pre:
        noise.apply(world)
        world.step(record_events=False)
        if world.tick % 50_000 == 0:
            print(f"[{name}] {world.tick:,}/{HORIZON:,}  ({time.time()-t0:.0f}s)", flush=True)
    wins = top_windows(world.grid, n_win)
    crops = np.zeros((n_win, FRAMES, WIN, WIN), dtype=np.uint8)
    for f in range(FRAMES):
        noise.apply(world)
        world.step(record_events=False)
        for wi, (x0, y0) in enumerate(wins):
            crops[wi, f] = world.grid[y0:y0 + WIN, x0:x0 + WIN]
    np.savez(os.path.join(OUT, f"replay_{name}.npz"),
             crops=crops, windows=np.array(wins), horizon=HORIZON, frames=FRAMES, win=WIN)
    print(f"[{name}] done in {time.time()-t0:.0f}s -> replay_{name}.npz "
          f"({n_win} win, {FRAMES} frames)", flush=True)


if __name__ == "__main__":
    for t in TARGETS:
        replay(*t)
    print("ALL REPLAYS DONE", flush=True)
