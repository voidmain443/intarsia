"""Every example in the rendering guide runs, in order, as one session."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "rendering.md"


@pytest.mark.draws_korean
def test_guide_examples_run(tmp_path, monkeypatch) -> None:
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    from intarsia.viz import get_theme

    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), flags=re.DOTALL)
    assert len(blocks) >= 6
    namespace: dict[str, object] = {}
    try:
        for block in blocks:
            exec(compile(block, str(GUIDE), "exec"), namespace)
    finally:
        plt.close("all")
    assert get_theme().name == "light"
    assert {p.suffix for p in tmp_path.iterdir()} == {".svg", ".png", ".pdf"}
