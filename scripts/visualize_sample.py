"""Show one MVTec 3D-AD sample: RGB image, depth map and ground-truth mask overlay."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inspect3d.data import load_sample


def main(rgb_path: str, out_path: str) -> None:
    """Load one sample and save a figure with three panels."""
    s = load_sample(rgb_path)

    depth = s.xyz[..., 2].copy()
    missing = (s.xyz == 0).all(axis=2)
    depth[missing] = np.nan

    overlay = s.rgb.copy()
    overlay[s.mask] = [255, 0, 0]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(s.rgb)
    axes[0].set_title("RGB")
    im = axes[1].imshow(depth, cmap="viridis")
    axes[1].set_title("Depth z (white = missing)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(overlay)
    axes[2].set_title(f"Defect mask in red ({s.label})")
    for ax in axes:
        ax.axis("off")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
