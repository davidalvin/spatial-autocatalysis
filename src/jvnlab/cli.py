"""Command-line entry points for the JvN Visual Lab."""

from __future__ import annotations

import argparse
import os

from .states import N_STATES

_DEFAULT_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "assets", "patterns", "small-JvN-self-replicator.rle",
)


def _add_random_args(sp) -> None:
    sp.add_argument("--random", action="store_true",
                    help="start from a random soup instead of a pattern")
    sp.add_argument("--width", type=int, default=128, help="random grid width")
    sp.add_argument("--height", type=int, default=128, help="random grid height")
    sp.add_argument("--seed", type=int, default=None, help="random seed")
    sp.add_argument("--ground", type=float, default=None,
                    help="fraction of ground (state 0) cells; the rest is spread equally "
                         "over the 28 non-ground states")
    sp.add_argument("--density", type=float, default=None,
                    help="fraction of non-ground cells (= 1 - ground); spread equally "
                         "over the 28 non-ground states")
    sp.add_argument("--weights", type=str, default=None,
                    help=f"explicit comma-separated relative probabilities for all "
                         f"{N_STATES} states (0..28); overrides --density")


def _add_inject_args(sp) -> None:
    sp.add_argument("--inject", choices=["left", "right", "top", "bottom"], default=None,
                    help="pump a pulse train of a state in from this edge")
    sp.add_argument("--inject-state", type=str, default=None,
                    help="what to inject: a state 0..28; 'random' (each cell drawn from "
                         "the 8 ordinary transmission states 9..16, N/E/W/S quiescent and "
                         "excited); or a comma-list of states to draw from randomly. "
                         "Default is the inward excited special-transmission state.")
    sp.add_argument("--inject-period", type=int, default=3,
                    help="inject a pulse every N ticks (default 3; do not hold constant)")


def _parse_inject_state(s):
    """Return (inject_state, inject_pool). state=-1 signals random draw from pool."""
    from .viewer.app import RANDOM_INJECT, DEFAULT_INJECT_POOL
    if s is None:
        return None, None
    s = s.strip().lower()
    if s in ("random", "rand", "r"):
        return RANDOM_INJECT, DEFAULT_INJECT_POOL
    if "," in s:
        pool = [int(x) for x in s.split(",") if x.strip() != ""]
        if not pool:
            raise SystemExit("--inject-state pool is empty")
        return RANDOM_INJECT, pool
    return int(s), None


def _random_spec(args) -> dict | None:
    """Build a random_spec dict from parsed args, or None if not in random mode."""
    if not getattr(args, "random", False):
        return None
    weights = None
    if args.weights:
        parts = [float(x) for x in args.weights.split(",") if x.strip() != ""]
        if len(parts) != N_STATES:
            raise SystemExit(f"--weights needs exactly {N_STATES} values, got {len(parts)}")
        weights = parts
    else:
        # --ground sets the fraction of state 0; --density is its complement. Either way
        # the remaining probability is split flatly across the 28 non-ground states.
        ground = None
        if args.ground is not None:
            ground = args.ground
        elif args.density is not None:
            ground = 1.0 - args.density
        if ground is not None:
            if not (0.0 <= ground <= 1.0):
                raise SystemExit("--ground/--density must be between 0 and 1")
            weights = [ground] + [(1.0 - ground) / (N_STATES - 1)] * (N_STATES - 1)
    return {"shape": (args.height, args.width), "weights": weights, "seed": args.seed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jvnlab", description="JvN Visual Lab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("view", help="launch the real-time viewer")
    v.add_argument("pattern", nargs="?", default=_DEFAULT_PATTERN)
    _add_random_args(v)
    _add_inject_args(v)

    r = sub.add_parser("run", help="launch the viewer from a YAML world config")
    r.add_argument("config", help="path to a YAML config (see 'jvnlab new-config')")

    nc = sub.add_parser("new-config", help="write a commented starter YAML config")
    nc.add_argument("path", nargs="?", default="world.yaml")

    b = sub.add_parser("batch",
                       help="run a manifest of recorded experiments (resumable)")
    b.add_argument("manifest", help="campaign YAML (see src/jvnlab/batch.py docstring)")
    b.add_argument("--jobs", type=int, default=4,
                   help="parallel worker processes (default 4)")
    b.add_argument("--only", default=None, help="run just this experiment name")

    sub.add_parser("build-lut", help="(re)build and cache the transition LUT")

    s = sub.add_parser("snapshot", help="render one frame headless to a PNG")
    s.add_argument("pattern", nargs="?", default=_DEFAULT_PATTERN)
    s.add_argument("-n", "--frames", type=int, default=1)
    s.add_argument("-o", "--out", default="snapshot.png")
    _add_random_args(s)
    _add_inject_args(s)

    args = parser.parse_args(argv)

    if args.cmd == "new-config":
        from . import config
        config.write_template(args.path)
        print(f"wrote {args.path}")
        return 0

    if args.cmd == "run":
        from . import config
        from .viewer.app import launch
        launch(**config.load(args.config))
        return 0

    if args.cmd == "batch":
        from .batch import run_batch
        return run_batch(args.manifest, jobs=args.jobs, only=args.only)

    if args.cmd == "build-lut":
        from .lut import load_lut
        lut = load_lut(rebuild=True)
        print(f"built LUT: {lut.size} entries")
        return 0

    if args.cmd == "view":
        from .viewer.app import launch
        spec = _random_spec(args)
        istate, ipool = _parse_inject_state(args.inject_state)
        launch(
            pattern_path=None if spec else args.pattern, random_spec=spec,
            inject_edge=args.inject, inject_state=istate, inject_pool=ipool,
            inject_period=args.inject_period,
        )
        return 0

    if args.cmd == "snapshot":
        import numpy as np
        from .viewer.app import launch
        spec = _random_spec(args)
        istate, ipool = _parse_inject_state(args.inject_state)
        arr = launch(
            pattern_path=None if spec else args.pattern,
            headless_frames=max(1, args.frames),
            save_png=args.out,
            random_spec=spec,
            inject_edge=args.inject, inject_state=istate, inject_pool=ipool,
            inject_period=args.inject_period,
        )
        print(f"wrote {args.out} ({np.asarray(arr).shape})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
