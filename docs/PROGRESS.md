# Progress

## Phase 0 — Setup (done, 2026-12-15)
- WSL2 + Ubuntu, uv (Python 3.12.16), ruff, pytest, PyCharm (uv interpreter on WSL).
- Public repo on GitHub. Smoke test passes.
- Data: cable_gland and tire extracted to data/mvtec3d/ (not in git). Structure verified:
  train/validation = good only; test = good + defect types.
- Gate met: pytest runs, repo on GitHub, WSL2 and virtual environment explained.

## Next
- Phase 1: loader for RGB, xyz.tiff and masks; visualize; RANSAC plane removal.
