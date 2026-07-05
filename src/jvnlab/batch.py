"""Resumable batch runner for recorded experiment campaigns.

A campaign is a manifest YAML::

    defaults:
      max_ticks: 2000000
      width: 200
      height: 200
      null_probability: 0.9
      metrics_every: 1000
      snapshot_every: 100000
      closeup_frames: 200       # per-tick frames captured at the end -> closeup.gif
      closeup_gif_ms: 50
      gif_ms: 250
      runs_dir: runs
    experiments:
      - name: e04-mut-1e-4
        seed: 104
        mutation_rate: 1.0e-4   # full 29-state pool
        excitation_rate: 0.0    # all excitable states
        status: pending         # pending | running | complete | failed

Run with ``jvnlab batch manifest.yaml [--jobs N] [--only NAME]``. Experiments run
headless (no pygame) in parallel worker processes; each gets a full recorder folder
(config, git checkpoint, frames, GIFs, metrics, PDF). The manifest is rewritten
atomically after every status change, so a crashed campaign resumes by simply
rerunning the command: ``complete`` entries are skipped, everything else is retried
from scratch. A ``summary.csv`` across all completed experiments is written next to
the manifest at the end.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .metrics import brotli_ratio, state_fractions
from .states import GROUP_OF, N_STATES, Group

_STATUS_TODO = ("pending", "running", "failed")  # 'running' at load time = crashed


def load_manifest(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        m = yaml.safe_load(f) or {}
    if not m.get("experiments"):
        raise ValueError(f"{path}: manifest has no 'experiments' list")
    names = [e.get("name") for e in m["experiments"]]
    if len(set(names)) != len(names) or not all(names):
        raise ValueError(f"{path}: experiment names must be unique and non-empty")
    return m


def save_manifest(path: str, manifest: dict) -> None:
    """Atomic rewrite so a crash mid-save can't corrupt the campaign state."""
    import yaml

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    os.replace(tmp, path)


def _resolved(exp: dict, defaults: dict) -> dict:
    """Full parameter set for one experiment: defaults overlaid with the entry."""
    p = {
        "max_ticks": 2_000_000,
        "width": 200,
        "height": 200,
        "null_probability": 0.9,
        "metrics_every": 1000,
        "snapshot_every": 100_000,
        "closeup_frames": 200,
        "closeup_gif_ms": 50,
        "gif_ms": 250,
        "runs_dir": "runs",
        "mutation_rate": 0.0,
        "excitation_rate": 0.0,
        "notes": "",
    }
    p.update(defaults or {})
    p.update({k: v for k, v in exp.items()
              if k not in ("status", "run_dir", "wall_seconds", "error")})
    return p


def run_experiment(exp: dict, defaults: dict) -> dict:
    """Execute one experiment headless; returns manifest fields for the entry.

    Top-level function so it is picklable for ProcessPoolExecutor workers.
    """
    import yaml

    from . import fast
    from .lut import load_lut
    from .noise import Noise
    from .recorder import Recorder
    from .world import World, random_grid

    p = _resolved(exp, defaults)
    name = p["name"]
    seed = p.get("seed")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**32))
    max_ticks = int(p["max_ticks"])
    metrics_every = max(1, int(p["metrics_every"]))
    closeup_start = max_ticks - max(0, int(p["closeup_frames"]))

    t0 = time.time()
    lut = load_lut()
    fast.warmup(lut)

    p0 = float(p["null_probability"])
    weights = [p0] + [(1.0 - p0) / (N_STATES - 1)] * (N_STATES - 1)
    grid = random_grid((int(p["height"]), int(p["width"])), weights, seed)
    world = World.from_pattern(grid, lut=lut, bounded=True)
    noise = Noise(
        mutation_rate=float(p["mutation_rate"]),
        excite_rate=float(p["excitation_rate"]),
        seed=seed,
    )

    rec = Recorder({
        "dir": p["runs_dir"], "name": name, "every": int(p["snapshot_every"]),
        "gif_ms": int(p["gif_ms"]), "closeup_ms": int(p["closeup_gif_ms"]),
        "notes": p.get("notes") or "", "seed": seed,
        "config_text": yaml.safe_dump({"experiment": {**p, "seed": seed}},
                                      sort_keys=False),
    })
    rec.start(world)

    def sample() -> None:
        freqs = state_fractions(world.grid)
        r = brotli_ratio(world.grid)
        rec.log_metrics(world.tick, np.nan if r is None else r, freqs)

    sample()
    progress_every = max(metrics_every, max_ticks // 8)
    while world.tick < max_ticks:
        if noise.active:
            noise.apply(world)
            world.step(record_events=False)
        elif world.tick < closeup_start:
            # deterministic stretch: run in batched chunks (numba fast path)
            chunk = min(metrics_every - world.tick % metrics_every,
                        closeup_start - world.tick)
            world.run(chunk)
        else:
            world.step(record_events=False)
        if world.tick % metrics_every == 0:
            sample()
        if world.tick % progress_every == 0:
            print(f"[{name}] {world.tick:,}/{max_ticks:,}", flush=True)
        rec.maybe_snapshot(world)
        if world.tick > closeup_start:
            rec.capture_closeup(world)

    if world.tick % metrics_every != 0:
        sample()
    rec.finalize(world)
    return {
        "run_dir": rec.dir,
        "wall_seconds": round(time.time() - t0, 1),
        "seed": seed,
        "ticks": int(world.tick),
        "final_population": int(world.population),
    }


def _group_fractions(freqs: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for grp in Group:
        cols = [s for s in range(N_STATES) if GROUP_OF[s] == grp]
        out[grp.name.lower()] = float(freqs[cols].sum())
    return out


def _summary_row(exp: dict) -> dict | None:
    """Summary fields for one completed experiment, read from its run folder."""
    csv = os.path.join(exp.get("run_dir") or "", "metrics.csv")
    if not os.path.isfile(csv):
        return None
    data = np.genfromtxt(csv, delimiter=",", skip_header=1, ndmin=2)
    if data.size == 0:
        return None
    ticks = data[:, 0]
    row = {
        "name": exp["name"], "seed": exp.get("seed"),
        "ticks": exp.get("ticks"), "wall_seconds": exp.get("wall_seconds"),
        "final_population": exp.get("final_population"),
        "run_dir": exp.get("run_dir"),
    }
    end = ticks[-1]
    for frac, label in ((0.25, "ratio_25pct"), (0.5, "ratio_50pct"), (1.0, "ratio_end")):
        i = int(np.argmin(np.abs(ticks - end * frac)))
        row[label] = round(float(data[i, 1]), 6)
    for k, v in _group_fractions(data[-1, 2:]).items():
        row[f"final_{k}"] = round(v, 6)
    return row


def write_summary(manifest_path: str, manifest: dict) -> str | None:
    rows = [r for e in manifest["experiments"]
            if e.get("status") == "complete" and (r := _summary_row(e))]
    if not rows:
        return None
    out = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), "summary.csv")
    cols = list(rows[0])
    with open(out, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    return out


def run_batch(path: str, jobs: int = 4, only: str | None = None) -> int:
    manifest = load_manifest(path)
    defaults = manifest.get("defaults", {}) or {}
    exps = manifest["experiments"]

    todo = [e for e in exps
            if (only is None or e["name"] == only)
            and e.get("status", "pending") in _STATUS_TODO]
    done = sum(1 for e in exps if e.get("status") == "complete")
    if only is not None and not any(e["name"] == only for e in exps):
        print(f"no experiment named {only!r} in {path}")
        return 1
    print(f"{len(todo)} to run, {done} already complete")
    if todo:
        for e in todo:
            e["status"] = "running"
            e.pop("error", None)
        save_manifest(path, manifest)

        failed = 0
        with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
            futures = {pool.submit(run_experiment, dict(e), defaults): e for e in todo}
            for fut in as_completed(futures):
                e = futures[fut]
                try:
                    e.update(fut.result())
                    e["status"] = "complete"
                    print(f"[{e['name']}] complete in {e['wall_seconds']:,.0f}s "
                          f"-> {e['run_dir']}")
                except Exception as exc:
                    failed += 1
                    e["status"] = "failed"
                    e["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"[{e['name']}] FAILED: {e['error']}")
                save_manifest(path, manifest)
        if failed:
            print(f"{failed} experiment(s) failed; rerun the same command to retry")

    summary = write_summary(path, manifest)
    if summary:
        print(f"summary -> {summary}")
    return 0 if all(e.get("status") == "complete" for e in exps) else 1
