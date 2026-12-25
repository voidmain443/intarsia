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


@pytest.mark.draws_korean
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
            if target.startswith("https://"):  # a badge
                continue
            assert (page.parent / target).is_file(), f"{page.relative_to(ROOT)}: {target}"


def test_every_subpackage_has_a_reference_page() -> None:
    documented = {p.stem for p in (ROOT / "docs" / "api").glob("*.md")} - {"index"}
    assert documented == set(ia._SUBMODULES)


# The addresses of the project. Nothing else that carries its name is real.
OWN_ADDRESS = re.compile(
    r"https://github\.com/voidmain443/intarsia(?:\.git|[/#].*)?"
    r"|https://voidmain443\.github\.io/intarsia/.*"
    r"|https://pypi\.org/project/intarsia/.*"
    r"|https://raw\.githubusercontent\.com/voidmain443/intarsia/main/.*"
    r"|https://img\.shields\.io/pypi/(?:v|pyversions)/intarsia"
)
BADGE = re.compile(r"https://img\.shields\.io/(?:pypi/(?:v|pyversions)/intarsia|badge/[\w-]+)")


def _invented(text: str) -> list[str]:
    """Addresses that name the project or its account but are not one of its own, and
    pictures of img.shields.io that are none of the badges."""
    addresses = [a.rstrip(".,;:*_") for a in re.findall(r"""https?://[^\s<>()\[\]"'`]+""", text)]
    return [
        address
        for address in addresses
        if (re.search("intarsia|voidmain443", address, re.I) and not OWN_ADDRESS.fullmatch(address))
        or ("img.shields.io" in address and not BADGE.fullmatch(address))
    ]


def _public_files() -> list[Path]:
    """The pages, and what else GitHub and PyPI show (the source distribution lacks some)."""
    names = ("CHANGELOG.md", "CITATION.cff", "CODE_OF_CONDUCT.md", "SECURITY.md", "pyproject.toml")
    root = [ROOT / name for name in names if (ROOT / name).is_file()]
    github = [p for p in (ROOT / ".github").rglob("*") if p.suffix in {".md", ".yml"}]
    return sorted([*PAGES, *root, *github])


def test_no_personal_data_and_only_real_addresses_of_the_project() -> None:
    for page in _public_files():
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"/(?:Users|home)/\w", text), page
        assert not re.search(r"[\w.]+@[\w-]+\.\w{2,}", text), page
        assert _invented(text) == [], page


@pytest.mark.parametrize(
    "address",
    [
        "https://intarsia.dev",
        "https://intarsia.readthedocs.io/en/latest/",
        "http://github.com/voidmain443/intarsia",
        "https://github.com/voidmain443/intarsia-extras",
        "https://github.com/intarsia/intarsia",
        "https://github.com/voidmain443",
        "https://test.pypi.org/project/intarsia/",
        "https://img.shields.io/pypi/dm/intarsia",
        "https://img.shields.io/github/stars/example/example",
    ],
)
def test_an_invented_address_is_found(address: str) -> None:
    assert _invented(f"See [this]({address}).") == [address]
