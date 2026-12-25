"""The examples in the guide pages run and show real output."""

from __future__ import annotations

import doctest
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide"


@pytest.mark.parametrize("page", ["analysis", "filtering", "preparation"])
def test_guide_examples(page: str) -> None:
    text = (GUIDE / f"{page}.md").read_text(encoding="utf-8")
    test = doctest.DocTestParser().get_doctest(text, {}, page, f"{page}.md", 0)
    assert len(test.examples) > 5
    output: list[str] = []
    result = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE).run(
        test, out=output.append
    )
    assert result.failed == 0, "".join(output)
