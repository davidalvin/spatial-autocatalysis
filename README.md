# Spatial Autocatalysis / JvN Visual Lab

> **📄 Research summary → [`paper/SUMMARY.md`](paper/SUMMARY.md)** — *Can the spontaneous-autocatalysis
> intuition from BFF-style program soups survive the move to an open 2D cellular automaton?* A
> 2-million-tick noise-driven study of JvN29, with figures. Full write-up:
> [`paper/paper.html`](paper/paper.html) · [`paper/paper.pdf`](paper/paper.pdf) ·
> single-file-with-animations [`paper/paper_standalone.html`](paper/paper_standalone.html).

The rest of this README documents the **simulator** the study is built on.

---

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
generations 100, 1,000, 10,000 and 50,000 (see `tests/test_golly_parity.py`). A scalar and
a vectorized implementation of the rule are cross-checked against each other over the full
29⁵ input domain, and the numba fast path is checked bit-for-bit against the numpy
reference path (`tests/test_fast.py`) — so all three implementations agree, and agree with
Golly.

## Architecture

- **States** (`states.py`) — the 29 external states (0..28) and their internal
  bit-packed encoding, grouped by role (ground / construction / ordinary & special
  transmission, quiescent & excited / confluent).
- **Rule** (`rule.py`) — scalar `transition()` (the readable reference) plus a numpy
  `transition_vec()` used to build the LUT and step the world.
- **LUT** (`lut.py`) — a flat `32⁵` (~32 MB) `uint8` transition table, base-32 indexed
  as `(C,N,E,S,W)`. The 32-wide radix is a clean bit-shift index that ports unchanged to
  a future GPU (WGSL) kernel. Cached to `assets/jvn29_lut.bin`.
- **World** (`world.py`) — a dense `uint8` grid that tracks a per-tick event grid. It
  either auto-grows as the pattern moves, or is **bounded** (`world.bounded` in the config):
  a fixed-size arena with a permanent dead border that clips anything reaching the edge, so
  the sim stays a constant size and speed. Bounded is the default for random soups (they
  otherwise expand and slow down); the self-replicator runs unbounded so it can grow. Two interchangeable steppers, both driving the same
  validated LUT: a numpy reference path, and a **numba fast path** (`fast.py`) that runs
  the LUT gather in a compiled, allocation-free, double-buffered loop (~9–10x faster). The
  numba path is used automatically when numba is installed; it is bit-for-bit identical to
  the numpy path (and to Golly).
- **Fast stepper** (`fast.py`) — the compiled hot loop. Uses the LUT gather rather than
  computing the rule arithmetically (the LUT's working set stays cache-resident, and the
  rule's data-dependent branches don't vectorise), which measured ~5x faster than numpy
  and ~10x faster than an arithmetic kernel. Serial: per-tick thread-launch overhead made
  the parallel kernel slower, so multi-core is deferred (needs temporal blocking).
- **Viewer** (`viewer/`) — a pygame app with pan/zoom, play/pause/step, ticks-per-frame
  (1–10,000), semantic/raw palettes, an event-flow overlay, and a hover inspector.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

jvnlab view                 # option 1: run the known self-replicator
jvnlab view --random        # option 2: random soup (equiprobable over all 29 states)
jvnlab new-config world.yaml   # write a commented config you can edit
jvnlab run world.yaml          # run an experiment fully described by a config
jvnlab build-lut            # (re)build and cache the transition LUT
jvnlab snapshot -n 3 -o f.png   # render a frame headlessly to a PNG

pytest                      # run the test suite (incl. Golly parity)
```

### Config files (recommended for iterating)

Rather than remembering flags, describe a whole experiment in a YAML file and run it with
`jvnlab run world.yaml`. Generate a fully-commented starter with `jvnlab new-config`:

```yaml
world:
  width: 200
  height: 120
  bounded: true           # fixed-size dead-bordered world (constant size & speed).
                          # false lets it grow as the pattern spreads (needed for selfrep).

init:
  mode: random            # 'random' soup, or 'selfrep' for the known replicator
  seed: null
  null_probability: 0.9   # fraction of null/ground; rest split flatly over 28 states
  # weights: {0: 90, 9: 1, 10: 1}   # or an explicit soup distribution instead

injection:
  enabled: true
  edge: left              # left | right | top | bottom
  period: 3               # pulse every N ticks
  states:                 # yes/no (or a weight) per state; each pulse draws one
    9: true               #   from the enabled set. One enabled -> fixed injector.
    10: true
    13: true
    # ... all 29 states are listed in the generated template, with names

mutation:
  rate: 0.001             # per-cell per-tick flip probability (~once/1000 ticks); 0 = off
  states:                 # same per-state map as injection: what a cell may become
    0: true               #   (default / all-false = all 29 states)
    9: true

excitation:
  rate: 0.0001            # "electron" noise: excitable cells spontaneously fire in place.
  states:                 # arrows keep their direction (9->13 ...), confluents get the
    9: true               #   pending bit (25->26, 27->28). Never rewrites structure.
    25: true              #   valid: 9-12, 17-20, 25, 27; a number scales that state's rate

metrics:
  enabled: true           # open a 2nd window with live complexity charts
  every: 50               # sample every N ticks

record:
  enabled: true           # save a full experiment folder for this run (see below)
  every: 250000           # snapshot cadence in ticks
  notes: 'ground+wire mutation vs excitation'   # -> report cover page
```

### Live metrics (a second window)

With `metrics.enabled`, a second window plots two signals over time (inspired by the BFF
paper's use of compression as an order probe):

- **brotli compression ratio** of the raw grid — noise is incompressible (ratio near 1),
  structure is compressible (ratio drops). If it never moves, nothing structured is
  emerging.
- **frequency of all 29 states** — one line per state (coloured to match the sim). If the
  distribution is static, the dynamics are noise-bound; a shifting distribution means
  states are actually being created/destroyed. Ground (state 0) usually dominates, so the
  y-axis auto-scales to the non-ground states and pins ground to the top.

Use these to tune your noise/injection settings: crank mutation or injection until the
compression ratio and state mix actually respond. (Needs `brotli`, a dependency; if a
second OS window can't be created it falls back to an in-window overlay.)

The generated template lists all 29 states with their names as comments, so you can flip
`true`/`false` (or give a number to weight it) without looking anything up.

### Recording experiments (`record:`)

With `record.enabled`, every run writes a self-contained experiment folder under
`runs/<timestamp>[-name]/` so results can be reviewed, reproduced, or published later:

- `config.yaml` — verbatim copy of the config the run was launched with
- `meta.json` — git branch/commit (+dirty flag), pinned seed, package versions,
  start/end times, ticks run, final population
- `initial.rle` / `final.rle` — exact start and end grids
- `frames/` — full-grid PNG snapshots every `record.every` ticks
- `run.gif` — the snapshots as a tick-labelled animated GIF
- `metrics.csv` — every metrics sample: tick, brotli ratio, all 29 state fractions
- `metrics.png` — whole-run charts (compression ratio + state-group frequencies)
- `report.pdf` — cover page (metadata + your `record.notes`), the config, the charts,
  and a snapshot contact sheet, all in one document

A recorded random run with `seed: null` gets a concrete seed pinned automatically, so
"that interesting one from last Tuesday" can be re-run exactly. Metrics are always
sampled while recording, even if the live metrics window is disabled. Live resets
(`r`/`n`) are logged in `meta.json`.

### Batch experiment campaigns (`jvnlab batch`)

For systematic studies, describe a whole campaign in a manifest YAML (see
`experiments/jvn29-phase1.yaml`) and run it headless:

```
jvnlab batch experiments/jvn29-phase1.yaml [--jobs 4] [--only e04-mut-1e-4]
```

Each experiment is one recorded run (full folder as above, plus `closeup.gif`: a
per-tick, native-resolution animation of the final `closeup_frames` ticks — zoom in
to watch individual structures). Experiments run in parallel worker processes with
pinned seeds. The manifest tracks `status` / `run_dir` / `wall_seconds` per entry
and is rewritten atomically after every change, so if a campaign dies you just rerun
the same command: completed experiments are skipped, the rest are retried. A
`summary.csv` across all completed runs (compression ratios over time, final
state-group fractions) lands next to the manifest.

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
jvnlab view --random --ground 0.9 --inject left --inject-state random   # varied signals
jvnlab view --random --ground 0.85 --inject left                       # fixed special-E*
jvnlab view --random --inject left --inject-state 13                    # fixed ordinary-E*
jvnlab view --random --inject top --inject-state "9,10,11,12"           # random from a pool
```

`--inject-state` accepts a single state (0..28), **`random`** (each injected cell drawn
from the 8 ordinary transmission states 9..16 — N/E/W/S quiescent and excited), or a
comma-list of states to draw from. The default (no `--inject-state`) is the inward-pointing
excited special-transmission state for the edge. **`random` tends to be the most
interesting**: a single fixed inward state mostly churns/annihilates at the injection
column, whereas a random mix of directions sends signals traveling *across* the whole field
and grows a spreading territory of transmission wires and confluent junctions.

**Pulse it, don't hold it**: constant injection just saturates the neighbour into a
confluent state and stalls, so `--inject-period` defaults to 3. In the viewer: **`i`**
toggles the injector, **`k`** cycles the injected state (random pool first, then fixed
options), and **`9`/`0`** shorten/lengthen the period.

> Note: JvN29 is an *engineered* universal-constructor automaton, not a self-organizing
> one — it has no mobile patterns and construction needs precise pulse codes, so random
> soups don't spontaneously evolve replicators (unlike a substrate such as BFF). Injection
> makes the soup *active and structured*, but "life from noise" is out of scope for this
> rule; see the roadmap.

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
| `9` / `0` | injector period down / up | `m` | toggle random mutation |
| `x` | toggle spontaneous excitation | `esc` / `q` | quit |

## Regenerating Golly references

With a Golly install providing `bgolly`:

```bash
bgolly -m 1000 -a JvN -o assets/snapshots/golly_reference/gen1000.rle \
    assets/patterns/small-JvN-self-replicator.rle
```

## Status / roadmap

v0.1 is CPU-first and correct. The numba fast path (~9–10x) lands a full 221k-period
replicator run in a couple of minutes. Further speedups, in rough order:

- **Active-cell / dirty-region tracking** — the replicator is mostly static tape with a
  moving construction front, so processing only changing cells could add another 5–50x for
  sparse patterns (little benefit for dense soups + mutation).
- **Multi-core** — needs temporal blocking / ghost zones to amortise the per-tick
  thread-launch cost; naive per-tick parallelism was slower.
- **GPU** — the LUT + neighbor-index scheme ports unchanged to a WGSL/CUDA kernel for
  100–1000x on large grids.
- **Hashlife** — for the periodic replicator only (useless with injection/mutation).
