# Decisions

## D1 — uv instead of pixi/conda
- Decision: manage Python and dependencies with uv and pyproject.toml.
- Alternatives: pixi, conda, pip + venv.
- Why: all dependencies are on PyPI; standard pyproject.toml works directly in Colab, Docker and CI.
- How measured: n/a (tooling choice).

## D2 — Local categories: cable_gland and tire
- Decision: develop on cable_gland and tire locally; all 10 categories are evaluated in Colab.
- Alternatives: bagel, cookie (food categories).
- Why: industrial parts for the demo; both have geometric defects (bent, cut, hole) useful for the 3D branch.
- How measured: n/a.

## D3 — Dataset is downloaded inside Colab, not stored on Google Drive
- Decision: the Colab notebook downloads MVTec 3D-AD from the official site at the start of each run.
- Alternatives: store the full dataset on Google Drive.
- Why: free Google Drive is 15 GB shared with Gmail/Photos; Colab has enough temporary disk.
- How measured: n/a.

## D4 — Table removal with RANSAC, 5 mm threshold
- Decision: fit the table plane with Open3D segment_plane (ransac_n=3, 1000 iterations, distance 5 mm).
- Alternatives: a fixed z threshold; a per-category plane fitted once.
- Why: the table is tilted relative to the camera, so one z threshold cuts the part on one side
  and keeps the table on the other. RANSAC fits the tilted plane.
- How measured: visual check on 3 samples (results/figures/plane_removal.png). Known issues:
  part points within 5 mm of the table are removed; a few isolated noise points remain.
  Effect on scores to be measured in Phase 3.

## D5 — System libraries for Open3D
- Decision: install libusb-1.0-0, libgl1, libgomp1 with apt.
- Why: open3d-cpu fails to import without libusb-1.0.so.0. The Dockerfile (Phase 6) needs the same packages.

## D6 — Coreset 10 % as the first setting
- Decision: greedy coreset with ratio 0.1 on a 128-d random projection (as in PatchCore).
- Alternatives: 1 % or 25 %; no coreset.
- Why: standard PatchCore setting; keeps 17,483 of ~175k patches for cable_gland.
- How measured: results/metrics/cable_gland_rgb.json. It took 1188 s on the laptop CPU,
  the slowest step so far. Ratio vs. accuracy vs. time is part of the Phase 4 ablation.

## D7 — torch.cdist for nearest-neighbour search (no FAISS yet)
- Decision: exact nearest neighbour with torch.cdist.
- Alternatives: FAISS.
- Why: fast enough for one category; one fewer dependency. Revisit for latency in Phase 5.
