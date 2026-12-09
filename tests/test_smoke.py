"""Smoke test: checks that the package can be imported."""

import inspect3d


def test_package_imports() -> None:
    """The package exists and has the main() entry point."""
    assert hasattr(inspect3d, "main")
