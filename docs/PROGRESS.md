# Progress

## Phase 0 — Setup (done, 2026-12-15)
- WSL2 + Ubuntu, uv (Python 3.12.16), ruff, pytest, PyCharm (uv interpreter on WSL). Public GitHub repo.

## Phase 1 — Data and 3D basics (done, 2026-12-27)
- src/inspect3d/data.py: load_sample() returns RGB, organized xyz and mask. 3 loader tests pass.
- First figure: RGB, depth, mask overlay (results/figures/cable_gland_hole_000.png).
- src/inspect3d/preprocess.py: RANSAC table removal. Gate figure: results/figures/plane_removal.png.
- Findings: cable_gland is 400x400; a hole defect covers ~304 px (~0.2 %); ~44 % of pixels
  have no 3D point; the table is tilted; tire has ~94k foreground points vs ~23-26k for cable_gland.

## Next
- Phase 2: DINOv3 ViT-S/16 feature extractor, patch-feature PCA image, memory bank, first heatmaps.

## Phase 2 — RGB branch (gate met, 2027-01-02)
- DINOv3 ViT-S/16 at 448 px: 789 tokens = 1 CLS + 4 register + 784 patches (28x28x384).
- PatchCore (3x3 aggregation, coreset 10 %, nearest neighbour, bilinear upsample + Gaussian sigma 4).
- cable_gland RGB: I-AUROC 0.900, P-AUROC 0.976 (results/metrics/cable_gland_rgb.json).
- Heatmaps: cut, hole, thread localized; bent barely visible in RGB (expected 3D case).
