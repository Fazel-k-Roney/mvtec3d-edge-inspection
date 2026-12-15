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
