"""YAML world configuration for the JvN Visual Lab.

A config file describes a whole experiment so it can be run with
``jvnlab run world.yaml`` without any other flags. See :func:`template` for the schema;
``jvnlab new-config world.yaml`` writes a fully-commented starter file.

The loader normalises everything into a plain dict of keyword arguments for
``viewer.app.launch`` (plus a ``random_spec`` when in random mode).
"""

from __future__ import annotations

import os

import numpy as np

from .states import EXCITE_MAP, NAMES, N_STATES

_BUNDLED_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "assets", "patterns", "small-JvN-self-replicator.rle",
)


def _parse_state_set(spec):
    """Parse a per-state selection into (states, weights).

    Accepts a list of state ints (equal weight), or a dict {state: bool|number}.
    Returns (list_of_states, list_of_weights) or None if nothing is enabled.
    """
    if spec is None:
        return None
    states: list[int] = []
    weights: list[float] = []
    if isinstance(spec, list):
        for s in spec:
            states.append(int(s))
            weights.append(1.0)
    elif isinstance(spec, dict):
        for k, v in spec.items():
            s = int(k)
            if isinstance(v, bool):
                if v:
                    states.append(s)
                    weights.append(1.0)
            else:
                w = float(v)
                if w > 0:
                    states.append(s)
                    weights.append(w)
    else:
        raise ValueError("state set must be a list of states or a {state: on/off} map")
    for s in states:
        if not (0 <= s < N_STATES):
            raise ValueError(f"state {s} out of range 0..{N_STATES - 1}")
    if not states:
        return None
    return states, weights


def _init_weights(init: dict) -> np.ndarray | None:
    """Build a length-29 probability vector for the random soup, or None for pattern
    mode / uniform default."""
    if "weights" in init and init["weights"] is not None:
        parsed = _parse_state_set(init["weights"])
        if parsed is None:
            raise ValueError("init.weights enables no states")
        states, ws = parsed
        vec = np.zeros(N_STATES)
        for s, w in zip(states, ws):
            vec[s] = w
        return vec
    null_p = init.get("null_probability", init.get("ground", None))
    if null_p is not None:
        p = float(null_p)
        if not (0.0 <= p <= 1.0):
            raise ValueError("null_probability must be between 0 and 1")
        return np.array([p] + [(1.0 - p) / (N_STATES - 1)] * (N_STATES - 1))
    return None  # uniform over all 29


def load(path: str) -> dict:
    """Load a YAML config and return kwargs for ``viewer.app.launch``."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    raw = yaml.safe_load(text) or {}

    world = raw.get("world", {}) or {}
    width = int(world.get("width", 160))
    height = int(world.get("height", 120))
    bounded_opt = world.get("bounded", None)

    init = raw.get("init", {}) or {}
    mode = str(init.get("mode", "random")).lower()
    seed = init.get("seed", None)

    # default: bound random soups (keeps them fast/constant), let the replicator grow
    is_random = mode == "random"
    bounded = is_random if bounded_opt is None else bool(bounded_opt)

    kwargs: dict = {"bounded": bounded}
    if mode in ("selfrep", "pattern", "replicator"):
        kwargs["pattern_path"] = init.get("pattern") or _BUNDLED_PATTERN
        kwargs["random_spec"] = None
    elif mode == "random":
        kwargs["pattern_path"] = None
        weights = _init_weights(init)
        kwargs["random_spec"] = {
            "shape": (height, width),
            "weights": None if weights is None else weights.tolist(),
            "seed": seed,
        }
    else:
        raise ValueError(f"init.mode must be 'random' or 'selfrep', got {mode!r}")

    inj = raw.get("injection", {}) or {}
    if inj.get("enabled", False):
        from .viewer.app import RANDOM_INJECT, inward_state

        edge = str(inj.get("edge", "left")).lower()
        if edge not in ("left", "right", "top", "bottom"):
            raise ValueError(f"injection.edge must be left/right/top/bottom, got {edge!r}")
        kwargs["inject_edge"] = edge
        kwargs["inject_period"] = int(inj.get("period", 3))
        parsed = _parse_state_set(inj.get("states"))
        if parsed is None:
            kwargs["inject_state"] = inward_state(edge)  # default fixed
            kwargs["inject_pool"] = None
            kwargs["inject_weights"] = None
        else:
            states, ws = parsed
            if len(states) == 1:
                kwargs["inject_state"] = states[0]
                kwargs["inject_pool"] = None
                kwargs["inject_weights"] = None
            else:
                kwargs["inject_state"] = RANDOM_INJECT
                kwargs["inject_pool"] = states
                uniform = all(w == ws[0] for w in ws)
                kwargs["inject_weights"] = None if uniform else ws

    mut = raw.get("mutation", {}) or {}
    rate = float(mut.get("rate", 0.0))
    if rate > 0:
        if not (0.0 <= rate <= 1.0):
            raise ValueError("mutation.rate must be between 0 and 1")
        kwargs["mutation_rate"] = rate
        parsed = _parse_state_set(mut.get("states"))
        if parsed is None:
            kwargs["mutation_pool"] = None  # all 29 states
            kwargs["mutation_weights"] = None
        else:
            states, ws = parsed
            kwargs["mutation_pool"] = states
            uniform = all(w == ws[0] for w in ws)
            kwargs["mutation_weights"] = None if uniform else ws

    exc = raw.get("excitation", {}) or {}
    rate = float(exc.get("rate", 0.0))
    if rate > 0:
        if not (0.0 <= rate <= 1.0):
            raise ValueError("excitation.rate must be between 0 and 1")
        kwargs["excite_rate"] = rate
        parsed = _parse_state_set(exc.get("states"))
        if parsed is None:
            kwargs["excite_pool"] = None  # all excitable states
            kwargs["excite_weights"] = None
        else:
            states, ws = parsed
            bad = [s for s in states if s not in EXCITE_MAP]
            if bad:
                raise ValueError(
                    f"excitation.states {bad} are not excitable; valid states are "
                    f"{sorted(EXCITE_MAP)} (quiescent arrows and confluents)"
                )
            kwargs["excite_pool"] = states
            # weights scale each state's rate (true == 1.0); omit when all default
            kwargs["excite_weights"] = None if all(w == 1.0 for w in ws) else ws

    met = raw.get("metrics", {}) or {}
    if met.get("enabled", False):
        kwargs["metrics_enabled"] = True
        kwargs["metrics_every"] = int(met.get("every", 50))

    rec = raw.get("record", {}) or {}
    if rec.get("enabled", False):
        # pin an explicit seed so a recorded random run is exactly reproducible
        if kwargs.get("random_spec") is not None and seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**32))
            kwargs["random_spec"]["seed"] = seed
        kwargs["record_spec"] = {
            "dir": str(rec.get("dir", "runs")),
            "name": rec.get("name") or None,
            "every": int(rec.get("every", 250_000)),
            "gif_ms": int(rec.get("gif_ms", 250)),
            "notes": str(rec.get("notes") or ""),
            "config_path": os.path.abspath(path),
            "config_text": text,
            "seed": seed,
        }
    return kwargs


def template() -> str:
    """Return a fully-commented starter YAML config as a string."""
    lines = [
        "# JvN Visual Lab world config.  Run with:  jvnlab run world.yaml",
        "",
        "world:",
        "  width: 200",
        "  height: 120",
        "  # bounded: fixed-size world with a dead border (recommended). The grid never",
        "  # grows, so the sim stays a constant size and speed. Set false to let the world",
        "  # expand as the pattern spreads (needed for the self-replicator to run).",
        "  bounded: true",
        "",
        "init:",
        "  # mode: 'random' (soup) or 'selfrep' (the known self-replicator pattern)",
        "  mode: random",
        "  seed: null              # int for reproducibility, or null",
        "  pattern: null           # selfrep mode: path to an RLE, or null = bundled replicator",
        "  # random mode: fraction of null/ground (state 0); the rest is split flatly",
        "  # over the 28 non-ground states.  Ignored if 'weights' is set below.",
        "  null_probability: 0.9",
        "  # weights: optional explicit soup distribution {state: relative_weight}.",
        "  #   Overrides null_probability.  States not listed get weight 0.",
        "  weights: null",
        "",
        "injection:",
        "  enabled: true",
        "  edge: left              # left | right | top | bottom",
        "  period: 3               # inject a pulse every N ticks (pulse it; don't hold)",
        "  # states to inject: each pulse draws a random cell from the states set to true",
        "  # (equal probability).  Set exactly one true for a fixed injector.  You can also",
        "  # give a number instead of true/false to weight it.",
        "  states:",
    ]
    for s in range(N_STATES):
        # default: enable the 8 ordinary transmission states (9..16). Keys must be
        # left-aligned (consistent indentation) or YAML rejects the mapping.
        on = "true" if 9 <= s <= 16 else "false"
        entry = f"{s}: {on}"
        lines.append(f"    {entry:<12}# {NAMES.get(s, '?')}")
    lines += [
        "",
        "mutation:",
        "  # Randomly flip cells to shake a stuck system out of a rut. 'rate' is the",
        "  # per-cell per-tick probability, so 0.001 ~= a given cell mutates once every",
        "  # ~1000 ticks. 0 disables it. Applied within the active region each tick.",
        "  rate: 0.0",
        "  # states a mutated cell may become: same format as injection.states — set true",
        "  # to allow a state (equal probability among the allowed), or a number to weight",
        "  # it. All false (or 'states: null') = draw from all 29 states.",
        "  states:",
    ]
    for s in range(N_STATES):
        # default: allow every state (matches the all-29 fallback). Keys must be
        # left-aligned (consistent indentation) or YAML rejects the mapping.
        entry = f"{s}: true"
        lines.append(f"    {entry:<12}# {NAMES.get(s, '?')}")
    lines += [
        "",
        "excitation:",
        "  # 'Electron' noise: excitable cells spontaneously fire in place at this",
        "  # per-cell per-tick rate. Arrows keep their direction; confluents get the",
        "  # pending-excitation bit, as if a pulse had just arrived. Unlike mutation,",
        "  # this never rewrites structure -- it only excites what is already there.",
        "  rate: 0.0",
        "  # which excitable states may fire: true/false, or a number to scale that",
        "  # state's rate relative to 'rate'. null = all excitable states.",
        "  states:",
    ]
    for s in sorted(EXCITE_MAP):
        entry = f"{s}: true"
        lines.append(
            f"    {entry:<12}# {NAMES.get(s, '?')} -> {NAMES.get(EXCITE_MAP[s], '?')}"
        )
    lines += [
        "",
        "metrics:",
        "  # Open a second window with live line charts: brotli compression ratio (order",
        "  # probe) and the frequency of all 29 states over time. Sampled every N ticks.",
        "  enabled: true",
        "  every: 50",
        "",
        "record:",
        "  # Save an experiment folder for this run under '<dir>/<timestamp>[-name]/':",
        "  # the config used, git checkpoint, seed, initial/final grids as RLE,",
        "  # full-grid snapshots every 'every' ticks (also assembled into run.gif),",
        "  # metrics.csv + charts, and a report.pdf tying it all together.",
        "  # A recorded random run gets a pinned seed so it is exactly reproducible.",
        "  enabled: false",
        "  dir: runs",
        "  name: null              # optional slug for the folder name",
        "  every: 250000           # snapshot cadence in ticks",
        "  gif_ms: 250             # per-frame duration in run.gif (milliseconds)",
        "  notes: ''               # hypothesis / what you changed -> report cover page",
    ]
    return "\n".join(lines) + "\n"


def write_template(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(template())
