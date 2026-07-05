import json
import os

from jvnlab import config


def _write(tmp_path, text):
    p = tmp_path / "w.yaml"
    p.write_text(text)
    return str(p)


def test_record_config(tmp_path):
    p = _write(tmp_path, """
init: {mode: random, seed: 7}
injection: {enabled: false}
record: {enabled: true, dir: out, name: exp1, every: 500, notes: hi}
""")
    kw = config.load(p)
    rs = kw["record_spec"]
    assert rs["dir"] == "out" and rs["name"] == "exp1" and rs["every"] == 500
    assert rs["notes"] == "hi" and rs["seed"] == 7
    assert "init:" in rs["config_text"]  # verbatim copy of the yaml


def test_record_pins_seed_for_random_runs(tmp_path):
    p = _write(tmp_path, """
init: {mode: random}
injection: {enabled: false}
record: {enabled: true}
""")
    kw = config.load(p)
    seed = kw["record_spec"]["seed"]
    assert seed is not None
    assert kw["random_spec"]["seed"] == seed


def test_record_absent_by_default(tmp_path):
    p = _write(tmp_path, "init: {mode: random}\n")
    assert "record_spec" not in config.load(p)


def test_recorder_end_to_end(tmp_path):
    """Headless run with recording: the full experiment folder must appear."""
    from jvnlab.viewer.app import launch

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    cfg = _write(tmp_path, f"""
world: {{width: 40, height: 30}}
init: {{mode: random, seed: 3, null_probability: 0.9}}
injection: {{enabled: false}}
metrics: {{enabled: false}}
record:
  enabled: true
  dir: {tmp_path / 'runs'}
  name: smoke
  every: 50
  notes: smoke test
""")
    launch(**config.load(cfg), headless_frames=3)

    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("-smoke")
    for f in ("config.yaml", "meta.json", "initial.rle", "final.rle",
              "metrics.csv", "metrics.png", "run.gif", "report.pdf"):
        assert (run_dir / f).exists(), f"missing {f}"
        assert (run_dir / f).stat().st_size > 0, f"empty {f}"

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["seed"] == 3 and meta["ticks"] > 0 and meta["frame_count"] >= 2
    assert meta["git"]["available"] and len(meta["git"]["commit"]) == 40

    frames = list((run_dir / "frames").iterdir())
    assert len(frames) == meta["frame_count"]

    csv_lines = (run_dir / "metrics.csv").read_text().splitlines()
    assert csv_lines[0].startswith("tick,brotli_ratio,f0,")
    assert len(csv_lines) >= 2  # header + at least the tick-0 sample
