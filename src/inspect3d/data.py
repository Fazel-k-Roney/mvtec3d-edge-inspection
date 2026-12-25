"""Load MVTec 3D-AD samples: RGB image, organized point cloud and ground-truth mask."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image


@dataclass
class Sample:
    """One sample of MVTec 3D-AD."""

    rgb: np.ndarray  # (H, W, 3) uint8
    xyz: np.ndarray  # (H, W, 3) float32, (0, 0, 0) = missing point
    mask: np.ndarray  # (H, W) bool, True = defect pixel
    label: str  # "good" or the defect type, e.g. "hole"
    rgb_path: Path


def load_sample(rgb_path: str | Path) -> Sample:
    """Load the RGB image, point cloud and mask that belong to one rgb/NNN.png file."""
    rgb_path = Path(rgb_path)
    sample_dir = rgb_path.parent.parent  # e.g. .../test/hole
    stem = rgb_path.stem  # e.g. "000"
    xyz_path = sample_dir / "xyz" / f"{stem}.tiff"
    mask_path = sample_dir / "gt" / f"{stem}.png"

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    xyz = tifffile.imread(xyz_path).astype(np.float32)

    if mask_path.exists():
        mask = np.asarray(Image.open(mask_path)) > 0
    else:
        mask = np.zeros(rgb.shape[:2], dtype=bool)

    return Sample(rgb=rgb, xyz=xyz, mask=mask, label=sample_dir.name, rgb_path=rgb_path)
