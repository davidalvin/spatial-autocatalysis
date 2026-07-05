# Spatial Autocatalysis — noise-driven structure in von Neumann's 29-state CA

"Program soup" systems like **BFF** show that self-replicating, autocatalytic programs can
emerge spontaneously from random computational material — no replicator placed by hand. We
wanted to know whether the same kind of emergence is reachable in an **open 2D cellular
automaton**, which has none of a program soup's scaffolding: no program boundary, no copy
instruction, just local rules on a grid. As a first test case we took **JvN29**, von Neumann's
original construction-capable 29-state automaton, and drove a random soup with different kinds
of noise — mutation, "spark" excitation, and a mix of both — across a 2-million-tick campaign,
watching for structure that organizes and sustains itself.

## What we found

The headline result: mixing a little structural mutation with steady excitation noise reliably
grows a **persistent, self-sustaining structure** — a lattice of confluent-junction "hubs" laced
with active transmission wire — and it *holds*: the same wiring keeps signal actively pulsing and
looping through it for the remaining 1.8 million ticks of a 2-million-tick run (Figures 1, 2, 7).
That's a genuine finding: undirected noise alone can hold an otherwise-inert, engineered
automaton in a rich, dynamically stable, actively-maintained regime — not just fill it with
static, and not just grind it back down to noise.

We also mapped what each noise ingredient does alone. Mutation by itself eventually saturates
into one shared, incompressible "everything happens everywhere" mix — active, but not organized.
Excitation by itself collapses into a strangely orderly monoculture of one-directional signal
wire — technically the most compressible state in the whole campaign, but a lawn, not a machine.
It's specifically the **combination** that produces the looping, structured regime above.

What we *didn't* find: full autocatalysis — a structure that reliably builds copies of itself,
the way von Neumann's original hand-designed replicator does. We think that's because JvN29's
copy operation is an intricate, precisely-timed spatial construction rather than a cheap
one-instruction "copy" like in BFF-style program soups, so undirected noise is unlikely to
stumble into one by chance. That's an honest boundary of this campaign and the natural next
milestone, not a dead end.

## Figures

### Figure 1 — The money shot
![Final state of the richest run with a confluent-filament inset](figures/fig_hero.png)

A noise-driven JvN29 soup at 2M ticks (`mix-hi`: excitation 10⁻⁴ + mutation 10⁻⁵, 200×200 bounded
grid). Blue = transmission signal, magenta = special transmission, cyan/white = confluent
junctions, green = construction, black = ground. A soup that would otherwise freeze is held in a
structured, actively-maintained regime threaded with persistent confluent filaments (inset, 4×).

### Figure 2 — Time evolution
![Filmstrip of the mix-hi run from 0 to 2M ticks](figures/fig_evolution.png)

`mix-hi` at t = 0, 200k, 500k, 1M, 1.5M, 2M. The soup fills with signal and confluent filaments by
~200k, then holds steady for the remaining 1.8M ticks — a genuinely self-sustaining structure, not
a transient.

### Figure 3 — All ten runs, final state
![Final configurations of all ten runs at 2M ticks](figures/fig_final_grid.png)

The whole campaign at 2M. Baseline stays frozen; excitation (bottom-left) is the ordered
east-arrow monoculture; full mutation (top) fills with a high-entropy mix of every state type;
the mixed runs (bottom-right) combine density with confluent filaments. The visual gradient
mirrors Figure 5B.

### Figure 4 — All ten runs, animated in parallel
![Ten runs playing in lockstep](figures/fig_parallel.gif)

The ten runs playing in lockstep (snapshots every 100k ticks). Watching them together makes the
divergence legible: baseline dies back, excitation settles to the uniform lawn, mutation fills to
noise, the mixed runs fill and keep churning.

### Figure 5 — The quantitative story
![Brotli trajectories and final composition](figures/fig_metrics.png)

**(A)** Brotli compression ratio over 2M ticks. The four mutation runs (purples) converge on one
ceiling — the lowest rate just reaches it latest. Excitation (yellows/orange) sits on an ordered
*floor* (0.12–0.18: the monoculture is very compressible). Mixed `mix-lo` (light teal) is still
climbing at 2M — the monoculture slowly turning over toward the mixed regime.
**(B)** Final composition: mutation → high-entropy mix; excitation → near-pure transmission
monoculture over ground; mixed → almost no ground left.

### Figure 6 — Native-resolution close-ups (animated)
![Per-tick color close-ups of all ten runs](figures/fig_closeups.gif)

Single-cell-scale close-ups of the final ticks, in parallel. The differences in *kind* are
clearest here: static specks (baseline), streaming arrows (excitation), actively churning
confluent junctions (mutation/mixed).

### Figure 7 — Structure in the automaton's own vocabulary (animated)
![Animated glyph-level close-ups of structures](figures/fig_glyph_closeups.gif)

The densest windows of the equilibrated phase, drawn *in motion* with the full glyph set: solid
arrow = ordinary transmission (flow direction), hollow arrow = special transmission, diamond =
confluent junction (dotted when excited), digit = construction cell. The mix windows (bottom)
show the most machine-like material — confluent clusters (light-blue) with construction cells and
excited signal (black arrows) pulsing and looping through them, the clearest example of the
self-sustaining structure this campaign found.

## Running this yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

jvnlab view --random                        # watch a live random soup
jvnlab view --random --inject left          # keep it alive with an edge injector
jvnlab batch experiments/jvn29-phase1.yaml   # reproduce the noise campaign above
pytest                                      # run the test suite (incl. Golly parity)
```

Full simulator documentation — architecture, all CLI flags, the config file format, viewer
controls — lives in [`docs/SIMULATOR.md`](docs/SIMULATOR.md).
