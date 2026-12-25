"""The guide page: its code runs, and it shows pictures that exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from intarsia.plot import charts

PAGE = Path(__file__).resolve().parents[3] / "docs" / "guide" / "charts.md"
TEXT = PAGE.read_text(encoding="utf-8")


@pytest.mark.draws_korean
def test_code_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", TEXT, flags=re.DOTALL)
    assert len(blocks) > 10
    code = "\n".join(blocks)
    try:
        with plt.rc_context({"figure.max_open_warning": 0}):
            exec(compile(code, str(PAGE), "exec"), {})
    finally:
        plt.close("all")
    assert (tmp_path / "variants.png").stat().st_size > 1000


@pytest.mark.skipif(
    not (PAGE.parents[1] / "assets").is_dir(), reason="the source distribution has no pictures"
)
def test_pictures_exist() -> None:
    pictures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", TEXT)
    assert len(pictures) > 10
    for picture in pictures:
        assert (PAGE.parent / picture).is_file(), picture


def test_every_chart_is_described() -> None:
    for name in charts.__all__:
        assert name in TEXT, name
