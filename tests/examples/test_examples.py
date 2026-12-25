"""Every script in ``examples/`` runs, writes its pictures, and writes nowhere else."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example(script: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    spec = importlib.util.spec_from_file_location(script.stem, script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.main(tmp_path / "out")
    finally:
        plt.close("all")

    pictures = list((tmp_path / "out").iterdir())
    assert pictures
    assert all(p.stat().st_size > 1000 for p in pictures)
    assert not list(elsewhere.iterdir())


def test_every_tutorial_has_a_script() -> None:
    tutorials = {p.stem.replace("-", "_") for p in (ROOT / "docs" / "tutorials").glob("*.md")}
    assert tutorials - {"index"} == {p.stem for p in SCRIPTS}
