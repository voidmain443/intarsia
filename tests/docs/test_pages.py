"""Every Python example in the documentation runs and prints what the page says.

How examples, outputs and pictures are written is described in ``docs/_pages.py``.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import intarsia as ia

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


examples = _load("intarsia_docs_pages", ROOT / "docs" / "_pages.py")
PAGES = examples.pages()
MAX_SKIPS = 6  # over the whole documentation: an example that does not run is an exception


@pytest.fixture
def clean_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """An empty directory, the default theme, and no figures left behind."""
    pytest.importorskip("matplotlib").use("Agg")
    for library in ("pandas", "polars", "pyarrow", "duckdb"):
        pytest.importorskip(library)
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    ia.plot.reset_colors()
    with plt.rc_context({"figure.max_open_warning": 0}):
        yield
    plt.close("all")
    ia.set_theme("light")
    ia.plot.reset_colors()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
@pytest.mark.usefixtures("clean_session")
def test_page(page: Path) -> None:
    # Examples may define classes, which look up their module by name.
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for block in examples.blocks_of(page.read_text(encoding="utf-8")):
        if not block.skip:
            examples.run_block(block, namespace, str(page.relative_to(ROOT)))


def test_skipped_blocks_are_rare() -> None:
    skipped = [
        f"{page.relative_to(ROOT)}:{block.line} {block.skip}"
        for page in PAGES
        for block in examples.blocks_of(page.read_text(encoding="utf-8"))
        if block.skip
    ]
    assert len(skipped) <= MAX_SKIPS, skipped


def test_every_output_follows_a_python_block() -> None:
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        shown = sum(f["info"].strip() == "output" for f in examples.FENCE.finditer(text))
        compared = sum(block.output is not None for block in examples.blocks_of(text))
        assert shown == compared, page


def test_pictures_exist() -> None:
    if not (ROOT / "docs" / "assets").is_dir():
        pytest.skip("the source distribution does not carry the pictures")
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        targets = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)
        targets += re.findall(r'(?:src|srcset)="([^"]+)"', text)
        for target in targets:
            assert (page.parent / target).is_file(), f"{page.relative_to(ROOT)}: {target}"


def test_every_subpackage_has_a_reference_page() -> None:
    documented = {p.stem for p in (ROOT / "docs" / "api").glob("*.md")} - {"index"}
    assert documented == set(ia._SUBMODULES)


def test_no_personal_data_and_no_invented_urls() -> None:
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"/(?:Users|home)/\w", text), page
        assert not re.search(r"[\w.]+@[\w-]+\.\w{2,}", text), page
        assert not re.search(r"https?://\S*intarsia", text), page
        assert "img.shields.io" not in text, page
