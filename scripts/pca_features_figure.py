"""Show DINOv3 patch features as an image: first 3 PCA components mapped to RGB."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inspect3d.data import load_sample
from inspect3d.features_rgb import RGBFeatureExtractor


def pca_rgb(feats: np.ndarray) -> np.ndarray:
    """Project (g, g, d) features to 3 PCA components and scale them to [0, 1]."""
    g = feats.shape[0]
    flat = feats.reshape(-1, feats.shape[-1])
    flat = flat - flat.mean(axis=0)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    comp = flat @ vt[:3].T
    comp = (comp - comp.min(axis=0)) / (comp.max(axis=0) - comp.min(axis=0))
    return comp.reshape(g, g, 3)


def main(out_path: str, rgb_paths: list[str]) -> None:
    """One row per sample: RGB image and PCA image of its patch features."""
    extractor = RGBFeatureExtractor()
    fig, axes = plt.subplots(len(rgb_paths), 2, figsize=(8, 4 * len(rgb_paths)))
    for row, path in zip(axes, rgb_paths):
        s = load_sample(path)
        feats = extractor(s.rgb)
        row[0].imshow(s.rgb)
        row[0].set_title(f"RGB ({s.label})")
        row[1].imshow(pca_rgb(feats))
        row[1].set_title(f"DINOv3 patches, PCA ({feats.shape[0]}x{feats.shape[1]})")
        for ax in row:
            ax.axis("off")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
