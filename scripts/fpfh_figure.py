"""Normals and FPFH features for a good and a bent cable_gland."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from inspect3d.data import load_sample
from inspect3d.features_3d import fpfh_map, pool_to_grid
from inspect3d.preprocess import remove_plane

ROOT = Path("data/mvtec3d/cable_gland")
SAMPLES = ["train/good/rgb/000.png", "test/bent/rgb/000.png"]
OUT = Path("results/figures/fpfh_features.png")


def to_unit(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)


def main() -> None:
    rows = []
    for rel in SAMPLES:
        s = load_sample(ROOT / rel)
        fg, _ = remove_plane(s.xyz)
        feats, normals, valid, spacing = fpfh_map(s.xyz, fg)
        grid = pool_to_grid(feats, valid)
        print(f"{rel}: points {valid.sum()}, spacing {spacing:.5f}, "
              f"features {feats.shape}, grid {grid.shape}")
        rows.append((s, feats, normals, valid, grid))

    # One PCA for both samples, so colors are comparable
    pca = PCA(3).fit(np.concatenate([r[1][r[3]] for r in rows]))
    proj = [pca.transform(r[1][r[3]]) for r in rows]
    lo, hi = np.concatenate(proj).min(0), np.concatenate(proj).max(0)

    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.6 * len(rows)))
    for i, ((s, feats, normals, valid, grid), p) in enumerate(zip(rows, proj)):
        normal_img = np.where(valid[..., None], (normals + 1) / 2, 0)
        fpfh_img = np.zeros(valid.shape + (3,))
        fpfh_img[valid] = to_unit(p, lo, hi)
        g_valid = np.any(grid != 0, axis=-1)
        grid_img = np.zeros(g_valid.shape + (3,))
        grid_img[g_valid] = to_unit(pca.transform(grid[g_valid]), lo, hi)

        panels = [(s.rgb, f"RGB ({s.label})"), (normal_img, "normals"),
                  (fpfh_img, "FPFH (PCA, 224x224)"), (grid_img, "FPFH pooled (28x28)")]
        for ax, (img, title) in zip(axes[i], panels):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=110)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
