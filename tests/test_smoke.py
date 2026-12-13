"""Smoke test: the package imports and the src layout is wired up correctly."""

import toolsluice


def test_package_is_importable() -> None:
    assert toolsluice.__name__ == "toolsluice"
