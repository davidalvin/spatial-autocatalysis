"""Command-line entry points for the JvN Visual Lab."""

from __future__ import annotations

import argparse
import os

_DEFAULT_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "assets", "patterns", "small-JvN-self-replicator.rle",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jvnlab", description="JvN Visual Lab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("view", help="launch the real-time viewer")
    v.add_argument("pattern", nargs="?", default=_DEFAULT_PATTERN)

    sub.add_parser("build-lut", help="(re)build and cache the transition LUT")

    s = sub.add_parser("snapshot", help="render one frame headless to a PNG")
    s.add_argument("pattern", nargs="?", default=_DEFAULT_PATTERN)
    s.add_argument("-n", "--frames", type=int, default=1)
    s.add_argument("-o", "--out", default="snapshot.png")

    args = parser.parse_args(argv)

    if args.cmd == "build-lut":
        from .lut import load_lut
        lut = load_lut(rebuild=True)
        print(f"built LUT: {lut.size} entries")
        return 0

    if args.cmd == "view":
        from .viewer.app import launch
        launch(args.pattern)
        return 0

    if args.cmd == "snapshot":
        import numpy as np
        from .viewer.app import launch
        arr = launch(args.pattern, headless_frames=max(1, args.frames), save_png=args.out)
        print(f"wrote {args.out} ({np.asarray(arr).shape})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
