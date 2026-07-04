"""Golly is the correctness oracle: our engine must match it bit-for-bit.

Reference snapshots live in ``assets/snapshots/golly_reference/genN.rle`` (produced by
``bgolly -m N -a JvN``). Each is compared against our engine's trimmed grid at tick N.
Snapshots that are not present are skipped, so the fast checkpoints run in CI while the
expensive long-horizon ones only run where they've been generated.
"""

import os

import numpy as np
import pytest

from jvnlab import rle
from jvnlab.lut import load_lut
from jvnlab.world import World

ROOT = os.path.dirname(os.path.dirname(__file__))
PATTERN = os.path.join(ROOT, "assets", "patterns", "small-JvN-self-replicator.rle")
REF_DIR = os.path.join(ROOT, "assets", "snapshots", "golly_reference")


@pytest.mark.parametrize("gen", [100, 1000])
def test_matches_golly(gen):
    ref_path = os.path.join(REF_DIR, f"gen{gen}.rle")
    if not os.path.exists(ref_path):
        pytest.skip(f"no golly reference for gen {gen}")
    world = World.from_pattern(rle.read_file(PATTERN).grid, lut=load_lut())
    world.run(gen)
    ours = world.trimmed()
    golly = rle.read_file(ref_path).grid
    assert ours.shape == golly.shape
    assert np.array_equal(ours, golly)
