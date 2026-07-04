# JvN Visual Lab

A CPU-first, colorful real-time simulator and viewer for **JvN29** — John von Neumann's
original 29-state cellular automaton. It loads Golly RLE patterns, runs the exact JvN29
rule, renders it with semantic coloring and a signal-flow overlay, and lets you inspect
construction, transmission, destruction, and replication cell by cell.

The reference organism is `small-JvN-self-replicator.rle` (Redstoneboi, 2018): a linear
self-replicator with ~24,866 live cells and period **221,693**.

## Correctness

The JvN29 rule is a faithful port of Golly's `gollybase/jvnalgo.cpp` (see
`reference/jvnalgo.cpp`). **Golly is the oracle**: our engine has been verified
bit-for-bit identical to Golly's `bgolly -a JvN` output on the reference pattern at
generations 100, 1,000, and 10,000 (see `tests/test_golly_parity.py`). A scalar and a
vectorized implementation of the rule are cross-checked against each other over the full
29⁵ input domain.

## Architecture

- **States** (`states.py`) — the 29 external states (0..28) and their internal
  bit-packed encoding, grouped by role (ground / construction / ordinary & special
  transmission, quiescent & excited / confluent).
- **Rule** (`rule.py`) — scalar `transition()` (the readable reference) plus a numpy
  `transition_vec()` used to build the LUT and step the world.
- **LUT** (`lut.py`) — a flat `32⁵` (~32 MB) `uint8` transition table, base-32 indexed
  as `(C,N,E,S,W)`. The 32-wide radix is a clean bit-shift index that ports unchanged to
  a future GPU (WGSL) kernel. Cached to `assets/jvn29_lut.bin`.
- **World** (`world.py`) — a dense `uint8` grid with a windowed stepper that evaluates
  only the active bounding box (padded by 1) via the LUT gather, auto-growing the grid as
  the pattern moves. Tracks a per-tick event grid.
- **Viewer** (`viewer/`) — a pygame app with pan/zoom, play/pause/step, ticks-per-frame
  (1–10,000), semantic/raw palettes, an event-flow overlay, and a hover inspector.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

jvnlab view                 # option 1: run the known self-replicator
jvnlab view --random        # option 2: random soup (equiprobable over all 29 states)
jvnlab build-lut            # (re)build and cache the transition LUT
jvnlab snapshot -n 3 -o f.png   # render a frame headlessly to a PNG

pytest                      # run the test suite (incl. Golly parity)
```

### Random initialization

`--random` seeds the grid from a random soup instead of a pattern. Control the mix:

```bash
jvnlab view --random                              # equiprobable over all 29 states
jvnlab view --random --ground 0.9                 # 90% null (state 0); remaining 10%
                                                  #   spread flatly over the 28 others
jvnlab view --random --density 0.1                # same thing, stated as non-ground = 1-ground
jvnlab view --random --width 300 --height 200     # grid size
jvnlab view --random --weights "20,0,..,1,.."     # explicit 29 relative probabilities
jvnlab view --random --seed 7                      # reproducible
```

Press **`n`** in the viewer to re-roll a fresh soup.

### Edge injector (keeping a soup alive)

A random soup has no sustained energy source, so it quickly freezes into a fixed point or
a short cycle. The injector pumps a **pulse train of an excited transmission state pointing
inward** from one edge — the one thing that both propagates and drives construction:

```bash
jvnlab view --random --ground 0.85 --inject left                 # default: special-E* every 3 ticks
jvnlab view --random --ground 0.9 --inject top --inject-period 5
jvnlab view --random --inject left --inject-state 13             # ordinary-E* instead
```

The default injected state is the **inward-pointing excited special-transmission** state
for the chosen edge (state 21 from the left, 24 from the top, etc.) — empirically the best
at stirring up sustained activity. **Pulse it, don't hold it**: constant injection just
saturates the neighbour into a confluent state and stalls, so `--inject-period` defaults to
3. In the viewer: **`i`** toggles the injector, **`k`** cycles the injected state, and
**`9`/`0`** shorten/lengthen the period.

### Reading the display

States are distinguished by **color** (state group) *and* **glyph** (drawn once cells are
large enough to read): an **arrow** in the flow direction for transmission states —
**solid** = ordinary, **hollow** = special — a **diamond** for confluent states, and the
**digit 1–8** for construction states. Toggle the on-screen **legend** with `l` and the
glyphs with `g`.

### Viewer controls

| key | action | key | action |
|-----|--------|-----|--------|
| space | play / pause | `p` | cycle palette (semantic/raw) |
| `.` / → | single step | `e` | toggle event overlay |
| `[` / `]` | ticks-per-frame down / up | `l` | toggle legend |
| `j` | jump +1000 ticks | `g` | toggle state glyphs |
| `r` | reset | `f` | fit pattern to window |
| `+` / `-` | zoom in / out | drag / wheel | pan / zoom at cursor |
| `n` | new random soup (random mode) | hover (paused) | inspect a cell |
| `i` | toggle edge injector | `k` | cycle injected state |
| `9` / `0` | injector period down / up | `esc` / `q` | quit |

## Regenerating Golly references

With a Golly install providing `bgolly`:

```bash
bgolly -m 1000 -a JvN -o assets/snapshots/golly_reference/gen1000.rle \
    assets/patterns/small-JvN-self-replicator.rle
```

## Status / roadmap

v0.1 is CPU-first and correct. Known next steps: `numba` acceleration for full-period
(221k-tick) runs, then a GPU port reusing the same LUT + neighbor-index scheme.
