"""Figure for the Phase 1 gate: raw vs. cleaned depth for several samples."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inspect3d.data import load_sample
from inspect3d.preprocess import remove_plane


def main(out_path: str, rgb_paths: list[str]) -> None:
    """Plot raw depth and depth after plane removal, one row per sample."""
    fig, axes = plt.subplots(len(rgb_paths), 2, figsize=(8, 4 * len(rgb_paths)))
    for row, path in zip(axes, rgb_paths):
        s = load_sample(path)
        foreground, _ = remove_plane(s.xyz)

        raw = s.xyz[..., 2].copy()
        raw[(s.xyz == 0).all(axis=2)] = np.nan
        clean = raw.copy()
        clean[~foreground] = np.nan

        name = f"{Path(path).parts[-5]}/{s.label}/{Path(path).stem}"
        row[0].imshow(raw, cmap="viridis")
        row[0].set_title(f"raw: {name}")
        row[1].imshow(clean, cmap="viridis")
        row[1].set_title(f"after RANSAC ({foreground.sum()} points kept)")
        for ax in row:
            ax.axis("off")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
