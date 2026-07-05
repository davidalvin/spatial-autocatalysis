import yaml

from jvnlab import batch


def _manifest(tmp_path, **overrides):
    m = {
        "defaults": {
            "max_ticks": 2000,
            "width": 40,
            "height": 30,
            "metrics_every": 200,
            "snapshot_every": 500,
            "closeup_frames": 20,
            "runs_dir": str(tmp_path / "runs"),
        },
        "experiments": [
            {"name": "t1-baseline", "seed": 1, "status": "pending"},
            {"name": "t2-noisy", "seed": 2, "mutation_rate": 1.0e-3,
             "excitation_rate": 1.0e-3, "status": "pending"},
        ],
    }
    m.update(overrides)
    p = tmp_path / "campaign.yaml"
    p.write_text(yaml.safe_dump(m, sort_keys=False))
    return p


def test_batch_runs_and_records(tmp_path):
    p = _manifest(tmp_path)
    assert batch.run_batch(str(p), jobs=1) == 0

    m = yaml.safe_load(p.read_text())
    for e in m["experiments"]:
        assert e["status"] == "complete"
        assert e["ticks"] == 2000 and e["wall_seconds"] >= 0
        run_dir = tmp_path / "runs"
        assert e["run_dir"].startswith(str(run_dir))
        for f in ("config.yaml", "meta.json", "run.gif", "closeup.gif",
                  "metrics.csv", "report.pdf", "final.rle"):
            assert (run_dir / e["run_dir"].split("/")[-1] / f).exists(), f

    summary = (tmp_path / "summary.csv").read_text().splitlines()
    assert summary[0].startswith("name,seed,ticks,")
    assert len(summary) == 3  # header + both experiments

    # the config copied into the run folder is the fully-resolved experiment
    cfg = yaml.safe_load(
        (run_dir / m["experiments"][1]["run_dir"].split("/")[-1] / "config.yaml")
        .read_text()
    )
    assert cfg["experiment"]["mutation_rate"] == 1.0e-3
    assert cfg["experiment"]["seed"] == 2


def test_batch_resume_skips_complete(tmp_path):
    p = _manifest(tmp_path)
    m = yaml.safe_load(p.read_text())
    m["experiments"][0].update(status="complete", run_dir="/nonexistent/keep")
    p.write_text(yaml.safe_dump(m, sort_keys=False))

    batch.run_batch(str(p), jobs=1)
    m2 = yaml.safe_load(p.read_text())
    assert m2["experiments"][0]["run_dir"] == "/nonexistent/keep"  # untouched
    assert m2["experiments"][1]["status"] == "complete"


def test_batch_only_selects_one(tmp_path):
    p = _manifest(tmp_path)
    batch.run_batch(str(p), jobs=1, only="t1-baseline")
    m = yaml.safe_load(p.read_text())
    assert m["experiments"][0]["status"] == "complete"
    assert m["experiments"][1]["status"] == "pending"


def test_batch_marks_failures(tmp_path):
    p = _manifest(tmp_path)
    m = yaml.safe_load(p.read_text())
    m["experiments"][1]["mutation_rate"] = "not-a-number"
    p.write_text(yaml.safe_dump(m, sort_keys=False))

    assert batch.run_batch(str(p), jobs=1) == 1
    m2 = yaml.safe_load(p.read_text())
    assert m2["experiments"][0]["status"] == "complete"
    assert m2["experiments"][1]["status"] == "failed"
    assert "error" in m2["experiments"][1]
