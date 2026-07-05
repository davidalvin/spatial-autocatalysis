# Spatial Autocatalysis — a noise-driven probe of von Neumann's 29-state CA

**A short summary of the work. The full write-up is in [`paper.html`](paper.html) /
[`paper.pdf`](paper.pdf); a single self-contained file with the animations is
[`paper_standalone.html`](paper_standalone.html).**

## Motivation

"Program soup" systems like **BFF** show that self-replicating and *autocatalytic* programs can
emerge spontaneously from random computational material — but they lean on heavy built-in
scaffolding (finite individuated programs, a copy instruction, mutation, loops). We ask whether the
same thing can happen in an **open 2D cellular automaton**, which has none of that: no program
boundary, no copy primitive, only local spatial rules. As a first case study we take **JvN29**, von
Neumann's construction-capable 29-state CA, and — since a deterministic JvN29 soup just freezes —
drive it with different **noise models** (none, full mutation, excitation-only, and mixed) across a
2-million-tick campaign, measuring the response with two cheap label-free probes: grid
compressibility and the full 29-state composition.

## Key takeaways

- Undirected noise reliably lifts the frozen soup into **sustained, visibly organized activity** —
  but over a long horizon every condition settles into one of just **three simple fates**:
  - **Freeze** (no noise): dies in <10k ticks, bit-identical thereafter.
  - **Noise ceiling** (full mutation): all rates converge on *one* incompressible attractor
    (Brotli ≈ 0.457); the mutation rate sets only *how fast* you fall in, not where.
  - **Ordered monoculture** (excitation): the field collapses to a near-uniform, one-directional
    "east-arrow" lawn (~60% of cells) — highly *compressible*, i.e. ordered but degenerate.
  - Mixing the last two just **erodes** between them (the monoculture dissolving toward noise).
- **No condition shows an increasing-complexity trend, and none produces autocatalysis or
  self-replication.** We read this as informative: in JvN29 the "copy" operation is a long,
  precisely-timed spatial construction — enormous description length — so undirected noise is
  astronomically unlikely to author one. That is exactly the property BFF *lacks*, and exactly why
  autocatalysis is easy to find there and hard here. **Constructive capability and evolutionary
  findability are different, perhaps opposed, properties.**
- Methodological note: compression alone is *fooled* by the monoculture (scores it "most ordered"),
  so structural claims rest on composition + direct glyph-level inspection.

---

## Figures

### Figure 1 — The money shot
![Final state of the richest run with a confluent-filament inset](figures/fig_hero.png)

A noise-driven JvN29 soup at 2M ticks (`mix-hi`: excitation 10⁻⁴ + mutation 10⁻⁵, 200×200 bounded
grid). Blue = transmission signal, magenta = special transmission, cyan/white = confluent junctions,
green = construction, black = ground. A soup that would otherwise freeze is held in a structured
active regime threaded with persistent confluent filaments (inset, 4×) — a genuine *standing*
pattern, not a self-replicating one.

### Figure 2 — Time evolution
![Filmstrip of the mix-hi run from 0 to 2M ticks](figures/fig_evolution.png)

`mix-hi` at t = 0, 200k, 500k, 1M, 1.5M, 2M. The soup fills with signal and confluent filaments by
~200k, then holds essentially steady for the remaining 1.8M ticks. What looks like ongoing life is
an equilibrated standing pattern, not accumulating structure.

### Figure 3 — All ten runs, final state
![Final configurations of all ten runs at 2M ticks](figures/fig_final_grid.png)

The whole campaign at 2M. Baseline stays frozen; excitation (bottom-left) is the ordered east-arrow
monoculture; full mutation (top) fills with a high-entropy mix of every state type; the mixed runs
(bottom-right) combine density with confluent filaments. The visual gradient mirrors Figure 5B.

### Figure 4 — All ten runs, animated in parallel
![Ten runs playing in lockstep](figures/fig_parallel.gif)

The ten runs playing in lockstep (snapshots every 100k ticks). Watching them together makes the
divergence legible: baseline dies back, excitation collapses to the uniform lawn, mutation fills to
noise, the mixed runs fill and churn.

### Figure 5 — The quantitative story
![Brotli trajectories and final composition](figures/fig_metrics.png)

**(A)** Brotli ratio over 2M ticks. The four mutation runs (purples) converge on one ceiling — the
lowest rate just reaches it latest (rate = timescale, not destination). Excitation (yellows/orange)
sits on an ordered *floor* (0.12–0.18: the monoculture is very compressible). Mixed `mix-lo` (light
teal) is the only run still climbing at 2M — the monoculture slowly eroding toward noise.
**(B)** Final composition: mutation → high-entropy mix; excitation → near-pure transmission
monoculture over ground; mixed → almost no ground left.

### Figure 6 — Native-resolution close-ups (animated)
![Per-tick color close-ups of all ten runs](figures/fig_closeups.gif)

Single-cell-scale close-ups of the final ticks, in parallel. The differences in *kind* are clearest
here: static specks (baseline), streaming arrows (excitation), churning confluent junctions
(mutation/mixed).

### Figure 7 — Structure in the automaton's own vocabulary (animated)
![Animated glyph-level close-ups of structures](figures/fig_glyph_closeups.gif)

The densest windows of the equilibrated phase, drawn *in motion* with the full glyph set: solid
arrow = ordinary transmission (flow direction), hollow arrow = special transmission, diamond =
confluent junction (dotted when excited), digit = construction cell. The mutation windows (top) are
dense direction-mixed fabric that flickers randomly — noise, not machinery. The mix windows (bottom)
show the most machine-like material — confluent clusters (light-blue) with construction cells and
excited signal (black arrows) pulsing through — yet even here the motion is local churn, never a
travelling, self-copying pattern.

---

## Reproducing

The raw experiment data (`runs/`) is not tracked (large, regenerable). To rebuild everything:

```bash
pip install -e ".[dev]"
jvnlab batch experiments/jvn29-phase1.yaml        # runs the 2M campaign -> runs/phase1-2M/
python paper/build_figures.py                     # Figs 1–4, 6 (from summary.csv)
python paper/build_charts.py                      # Fig 5
python paper/replay_closeups.py                   # seed-replay -> runs/_replay-cache/
python paper/build_closeup_anim.py                # Fig 7 (animated glyphs)
python paper/inline_html.py && python paper/render_pdf.py
```
