"""Experiment recorder: capture everything needed to review or publish a run.

Enabled via the ``record:`` block in a YAML config. Each run gets its own folder
under ``record.dir`` (default ``runs/``), named ``YYYYmmdd-HHMMSS[-name]``, holding:

* ``config.yaml``   — verbatim copy of the config the run was launched with
* ``meta.json``     — git branch/commit/dirty flag, seed, package versions,
                      start/end times, ticks run, final population, reset log
* ``initial.rle`` / ``final.rle`` — exact start and end grids (reproducibility)
* ``frames/``       — full-grid PNG snapshots every ``record.every`` ticks
* ``run.gif``       — the snapshots assembled into an animated GIF (tick-labelled)
* ``metrics.csv``   — every metrics sample: tick, brotli ratio, all 29 state fractions
* ``metrics.png``   — brotli-ratio and state-group-frequency charts for the whole run
* ``report.pdf``    — all of the above in one reviewable document

Heavy imports (PIL, matplotlib) are deferred so the sim loop stays lean.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

from .palettes import PALETTES
from .states import GROUP_OF, N_STATES, Group

# target pixel size of the long edge of saved frames (nearest-neighbour upscale)
_FRAME_TARGET = 800
_BG = (12, 12, 16)  # matches the viewer's background

# chart series: readable roll-up of the 29 states into semantic groups
_GROUP_LABELS = {
    Group.CONSTRUCTION: ("construction", "#8899aa"),
    Group.ORDINARY: ("ordinary", "#2846c8"),
    Group.ORDINARY_EXCITED: ("ordinary*", "#7c96ff"),
    Group.SPECIAL: ("special", "#963cbe"),
    Group.SPECIAL_EXCITED: ("special*", "#d08cff"),
    Group.CONFLUENT: ("confluent", "#28aa5a"),
    Group.CONFLUENT_EXCITED: ("confluent*", "#78e6a0"),
}


def _git_info(cwd: str) -> dict:
    """Best-effort git checkpoint of the code that produced the run."""
    def run(*args):
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    if commit is None:
        return {"available": False}
    status = run("status", "--porcelain")
    return {
        "available": True,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": commit,
        "dirty": bool(status),
        "describe": run("log", "-1", "--format=%h %s"),
    }


def _versions() -> dict:
    vs = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pygame", "numba", "brotli", "PIL", "matplotlib"):
        try:
            m = __import__(mod)
            vs[mod] = getattr(m, "__version__", "?")
        except Exception:
            vs[mod] = None
    return vs


class Recorder:
    """Writes one experiment folder; see the module docstring for the contents."""

    def __init__(self, spec: dict):
        self.every = max(1, int(spec.get("every", 250_000)))
        self.gif_ms = max(20, int(spec.get("gif_ms", 250)))
        self.notes = str(spec.get("notes") or "")
        self.config_text = spec.get("config_text") or ""
        self.config_path = spec.get("config_path")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = spec.get("name")
        folder = f"{stamp}-{name}" if name else stamp
        self.dir = os.path.join(spec.get("dir") or "runs", folder)
        self.frames_dir = os.path.join(self.dir, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)

        with open(os.path.join(self.dir, "config.yaml"), "w", encoding="utf-8") as f:
            f.write(self.config_text)

        self._t0 = time.time()
        self.meta: dict = {
            "started": datetime.now().astimezone().isoformat(timespec="seconds"),
            "config": self.config_path,
            "snapshot_every": self.every,
            "git": _git_info(os.getcwd()),
            "versions": _versions(),
            "seed": spec.get("seed"),
            "resets": [],
        }
        self._write_meta()

        self.frames: list[tuple[int, str]] = []  # (tick, png path)
        # per-tick native-resolution frames for the end-of-run closeup animation
        self.closeup_ms = max(20, int(spec.get("closeup_ms", 50)))
        self.closeup: list[np.ndarray] = []
        self._next_frame_tick = 0
        self._csv = open(os.path.join(self.dir, "metrics.csv"), "w", encoding="utf-8")
        self._csv.write(
            "tick,brotli_ratio," + ",".join(f"f{s}" for s in range(N_STATES)) + "\n"
        )
        self._finalized = False

    # --- capture -----------------------------------------------------------
    def start(self, world) -> None:
        """Record the exact starting grid and the tick-0 frame."""
        self._save_rle(world, "initial.rle")
        self.snapshot(world)

    def maybe_snapshot(self, world) -> None:
        if world.tick >= self._next_frame_tick:
            self.snapshot(world)

    def snapshot(self, world) -> None:
        from PIL import Image

        rgb = PALETTES["semantic"][world.grid]
        h, w = rgb.shape[:2]
        scale = max(1, _FRAME_TARGET // max(h, w))
        img = Image.fromarray(rgb, "RGB")
        if scale > 1:
            img = img.resize((w * scale, h * scale), Image.NEAREST)
        path = os.path.join(self.frames_dir, f"t{world.tick:012d}.png")
        img.save(path)
        self.frames.append((world.tick, path))
        self._next_frame_tick = (world.tick // self.every + 1) * self.every

    def capture_closeup(self, world) -> None:
        """Buffer a native-resolution (1 px per cell) frame for closeup.gif: a per-tick
        animation of the final stretch, meant to be zoomed into to watch structures."""
        self.closeup.append(PALETTES["semantic"][world.grid].copy())

    def log_metrics(self, tick: int, ratio: float, freqs: np.ndarray) -> None:
        row = f"{tick},{'' if np.isnan(ratio) else f'{ratio:.6f}'},"
        self._csv.write(row + ",".join(f"{x:.6f}" for x in freqs) + "\n")
        self._csv.flush()

    def note_reset(self, world) -> None:
        """A live reset/reroll started a new segment: log it and re-key the cadence."""
        self.meta["resets"].append({"at_frame_count": len(self.frames)})
        self._next_frame_tick = 0
        self.snapshot(world)

    # --- outputs ------------------------------------------------------------
    def finalize(self, world, tracker=None) -> None:
        """Write the derived artifacts: final grid, GIF, charts, PDF, meta."""
        if self._finalized:
            return
        self._finalized = True
        if not self.frames or self.frames[-1][0] != world.tick:
            self.snapshot(world)
        self._save_rle(world, "final.rle")
        self._csv.close()

        self.meta.update(
            finished=datetime.now().astimezone().isoformat(timespec="seconds"),
            wall_seconds=round(time.time() - self._t0, 1),
            ticks=int(world.tick),
            final_population=int(world.population),
            frame_count=len(self.frames),
        )
        self._write_meta()

        try:
            self._write_gif()
        except Exception as e:  # a broken gif must not lose the rest of the run
            print(f"[recorder] gif failed: {e}")
        try:
            self._write_closeup_gif()
        except Exception as e:
            print(f"[recorder] closeup gif failed: {e}")
        try:
            self._write_charts_and_pdf()
        except Exception as e:
            print(f"[recorder] charts/pdf failed: {e}")
        print(f"[recorder] run saved to {self.dir}")

    def _save_rle(self, world, filename: str) -> None:
        from . import rle

        grid = world.trimmed()
        if grid.size == 0:
            grid = np.zeros((1, 1), dtype=np.uint8)
        with open(os.path.join(self.dir, filename), "w", encoding="utf-8") as f:
            f.write(rle.to_rle(grid))

    def _write_meta(self) -> None:
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)

    def _write_gif(self) -> None:
        from PIL import Image, ImageDraw

        # frames can differ in size when the world grew: centre on a common canvas
        sizes = []
        for _, p in self.frames:
            with Image.open(p) as im:
                sizes.append(im.size)
        cw, ch = max(s[0] for s in sizes), max(s[1] for s in sizes)
        out = []
        for tick, p in self.frames:
            canvas = Image.new("RGB", (cw, ch), _BG)
            with Image.open(p) as im:
                canvas.paste(im, ((cw - im.size[0]) // 2, (ch - im.size[1]) // 2))
            ImageDraw.Draw(canvas).text((6, 6), f"tick {tick:,}", fill=(235, 235, 240))
            out.append(canvas)
        out[0].save(
            os.path.join(self.dir, "run.gif"), save_all=True, append_images=out[1:],
            duration=self.gif_ms, loop=0, optimize=True,
        )

    def _write_closeup_gif(self) -> None:
        if len(self.closeup) < 2:
            return
        from PIL import Image

        # native resolution and no labels: every pixel is one cell, so the viewer can
        # zoom in and watch individual structures tick by tick
        h = max(f.shape[0] for f in self.closeup)
        w = max(f.shape[1] for f in self.closeup)
        out = []
        for f in self.closeup:
            if f.shape[:2] != (h, w):  # world grew mid-capture: centre on canvas
                canvas = np.empty((h, w, 3), dtype=np.uint8)
                canvas[:] = _BG
                y0 = (h - f.shape[0]) // 2
                x0 = (w - f.shape[1]) // 2
                canvas[y0 : y0 + f.shape[0], x0 : x0 + f.shape[1]] = f
                f = canvas
            out.append(Image.fromarray(f, "RGB"))
        out[0].save(
            os.path.join(self.dir, "closeup.gif"), save_all=True,
            append_images=out[1:], duration=self.closeup_ms, loop=0, optimize=True,
        )

    def _load_csv(self):
        """(ticks, ratios, freqs[samples,29]) from metrics.csv, or None if empty."""
        path = os.path.join(self.dir, "metrics.csv")
        data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
        if data.size == 0:
            return None
        return data[:, 0], data[:, 1], data[:, 2:]

    def _metrics_figure(self, plt):
        loaded = self._load_csv()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        fig.suptitle("Run metrics")
        ax1.set_ylabel("brotli ratio\n(lower = more structured)")
        ax2.set_ylabel("fraction of cells")
        ax2.set_xlabel("tick")
        if loaded is not None:
            ticks, ratios, freqs = loaded
            ax1.plot(ticks, ratios, lw=1, color="#cc5544")
            for grp, (label, color) in _GROUP_LABELS.items():
                cols = [s for s in range(N_STATES) if GROUP_OF[s] == grp]
                ax2.plot(ticks, freqs[:, cols].sum(axis=1), lw=1,
                         label=label, color=color)
            ax2.set_yscale("log")
            ax2.legend(fontsize=7, ncol=4, loc="upper right")
        fig.tight_layout()
        return fig

    def _write_charts_and_pdf(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        fig = self._metrics_figure(plt)
        fig.savefig(os.path.join(self.dir, "metrics.png"), dpi=150)

        with PdfPages(os.path.join(self.dir, "report.pdf")) as pdf:
            pdf.savefig(self._cover_page(plt))
            for page in self._text_pages(plt, "Config", self.config_text):
                pdf.savefig(page)
                plt.close(page)
            pdf.savefig(fig)
            for page in self._frame_pages(plt):
                pdf.savefig(page)
                plt.close(page)
        plt.close(fig)

    def _cover_page(self, plt):
        m = self.meta
        git = m.get("git", {})
        rows = [
            ("started", m.get("started")),
            ("finished", m.get("finished")),
            ("wall time", f"{m.get('wall_seconds', 0):,.0f} s"),
            ("ticks", f"{m.get('ticks', 0):,}"),
            ("final population", f"{m.get('final_population', 0):,}"),
            ("frames", m.get("frame_count")),
            ("snapshot every", f"{self.every:,} ticks"),
            ("seed", m.get("seed")),
            ("git branch", git.get("branch")),
            ("git commit", (git.get("commit") or "")[:12] +
             ("  (dirty!)" if git.get("dirty") else "")),
            ("git head", git.get("describe")),
            ("resets", len(m.get("resets", []))),
            ("versions", ", ".join(f"{k} {v}" for k, v in
                                   m.get("versions", {}).items() if v)),
        ]
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.text(0.08, 0.94, "JvN Visual Lab — experiment report",
                 fontsize=16, weight="bold")
        fig.text(0.08, 0.91, os.path.basename(self.dir), fontsize=11, color="#555555")
        y = 0.85
        for k, v in rows:
            fig.text(0.08, y, k, fontsize=9, weight="bold", family="monospace")
            fig.text(0.30, y, str(v), fontsize=9, family="monospace", wrap=True)
            y -= 0.025
        if self.notes:
            fig.text(0.08, y - 0.02, "Notes", fontsize=11, weight="bold")
            fig.text(0.08, y - 0.045, self.notes, fontsize=9, wrap=True, va="top")
        return fig

    def _text_pages(self, plt, title: str, text: str, per_page: int = 76):
        lines = text.splitlines() or [""]
        pages = []
        for i in range(0, len(lines), per_page):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.95, f"{title} ({i // per_page + 1})",
                     fontsize=12, weight="bold")
            fig.text(0.08, 0.92, "\n".join(lines[i : i + per_page]),
                     fontsize=6.5, family="monospace", va="top")
            pages.append(fig)
        return pages

    def _frame_pages(self, plt, cols: int = 2, rows: int = 3):
        pages = []
        per = cols * rows
        for i in range(0, len(self.frames), per):
            fig, axes = plt.subplots(rows, cols, figsize=(8.27, 11.69))
            fig.suptitle(f"Snapshots ({i // per + 1})", fontsize=12, weight="bold")
            for ax, (tick, path) in zip(axes.ravel(), self.frames[i : i + per]):
                ax.imshow(plt.imread(path))
                ax.set_title(f"tick {tick:,}", fontsize=8)
            for ax in axes.ravel():
                ax.axis("off")
            fig.tight_layout()
            pages.append(fig)
        return pages
