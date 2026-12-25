"""The fonts of this machine are the ones that the CI job was set up with."""

from __future__ import annotations

import os

import pytest

EXPECTED = os.environ.get("INTARSIA_EXPECT_KOREAN_FONT", "")


@pytest.mark.skipif(not EXPECTED, reason="INTARSIA_EXPECT_KOREAN_FONT is not set")
def test_korean_font_is_as_expected(korean_font: str | None) -> None:
    """Otherwise a CI job could skip, or run, the Korean tests without anybody noticing."""
    pytest.importorskip("matplotlib")
    assert EXPECTED in {"yes", "no"}
    assert (korean_font is not None) == (EXPECTED == "yes"), f"Korean is drawn in {korean_font}"
