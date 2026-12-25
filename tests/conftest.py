"""Shared test configuration (shared file: do not edit from module work).

Hypothesis runs derandomized so the suite is deterministic; set
``HYPOTHESIS_PROFILE=thorough`` for a longer randomized run.

The suite passes on a machine without a font that draws Korean, as many Linux machines are.
Two markers say what such a test needs:

- ``needs_korean_font``: it checks that Korean is really drawn, so it is skipped there.
- ``draws_korean``: it draws Korean labels but does not look at the glyphs. It runs there too,
  and only there the warnings about Korean characters are ignored.

``INTARSIA_EXPECT_KOREAN_FONT`` states what a CI job was set up for. With ``yes`` nothing is
skipped for want of a font; ``tests/viz/test_korean_font.py`` fails if ``yes`` or ``no`` is
not what the library finds.
"""

from __future__ import annotations

import os
from functools import lru_cache

import pytest
from hypothesis import HealthCheck, settings

settings.register_profile(
    "default",
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("thorough", max_examples=1000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

EXPECT_KOREAN_FONT = "INTARSIA_EXPECT_KOREAN_FONT"


@lru_cache(maxsize=1)
def korean_font() -> str | None:
    """The family in which the library draws Korean here, by its own rule."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return None
    from intarsia.viz import _mpl

    face = _mpl._face_for("가", (), False, False)
    return None if face is None else face.family


@pytest.fixture(name="korean_font")
def _korean_font() -> str | None:
    return korean_font()


def pytest_configure(config: pytest.Config) -> None:
    for line in (
        "needs_korean_font: checks drawn Korean glyphs; skipped where no font has them",
        "draws_korean: draws Korean labels, with or without a font for them",
    ):
        config.addinivalue_line("markers", line)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    concerned = [
        item
        for item in items
        if item.get_closest_marker("needs_korean_font") or item.get_closest_marker("draws_korean")
    ]
    if not concerned or korean_font() is not None:
        return
    skipping = os.environ.get(EXPECT_KOREAN_FONT) != "yes"
    for item in concerned:
        if item.get_closest_marker("draws_korean"):
            for message in (
                "No font that matplotlib can use draws Korean",
                r"Glyph \d+ \(\\N\{HANGUL",
            ):
                item.add_marker(pytest.mark.filterwarnings(f"ignore:{message}:UserWarning"))
        elif skipping:
            item.add_marker(pytest.mark.skip(reason="no installed font draws Korean"))
