"""Tests for the MVTec 3D-AD sample loader."""

from pathlib import Path

import numpy as np
import pytest

from inspect3d.data import load_sample

DATA = Path("data/mvtec3d/cable_gland")
TEST_HOLE = DATA / "test/hole/rgb/000.png"
TRAIN_GOOD = DATA / "train/good/rgb/000.png"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="dataset not available")


def test_rgb_and_xyz_are_aligned() -> None:
    """RGB and point cloud have the same height and width (organized point cloud)."""
    s = load_sample(TEST_HOLE)
    assert s.rgb.shape == s.xyz.shape
    assert s.rgb.dtype == np.uint8
    assert s.xyz.dtype == np.float32


def test_defect_sample_has_mask() -> None:
    """A test sample with a defect has a non-empty mask and the right label."""
    s = load_sample(TEST_HOLE)
    assert s.label == "hole"
    assert s.mask.shape == s.rgb.shape[:2]
    assert s.mask.any()


def test_train_sample_has_empty_mask() -> None:
    """A training sample has no gt folder, so the mask is all False."""
    s = load_sample(TRAIN_GOOD)
    assert s.label == "good"
    assert not s.mask.any()
