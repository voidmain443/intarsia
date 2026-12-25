"""The examples in the simulation guide run and show real output."""

from __future__ import annotations

import doctest
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide"


def test_guide_examples() -> None:
    text = (GUIDE / "simulation.md").read_text(encoding="utf-8")
    test = doctest.DocTestParser().get_doctest(text, {}, "simulation", "simulation.md", 0)
    assert len(test.examples) > 30
    output: list[str] = []
    result = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE).run(
        test, out=output.append
    )
    assert result.failed == 0, "".join(output)
