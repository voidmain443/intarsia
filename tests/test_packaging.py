"""What the project says about itself outside of the code: metadata, README on PyPI, addresses.

The build itself is checked in CI, where ``tests/check_dist.py`` reads the built files.
"""

from __future__ import annotations

import importlib.util
import io
import re
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

import intarsia as ia

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://voidmain443.github.io/intarsia/"
RAW = "https://raw.githubusercontent.com/voidmain443/intarsia/main/"
BLOB = "https://github.com/voidmain443/intarsia/blob/main/"
CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_dist = _load("check_dist")


def _for_pypi(text: str) -> str:
    """What the build makes of the README: the substitutions of pyproject.toml, in order."""
    hook = CONFIG["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    for rule in hook["substitutions"]:
        text = re.sub(rule["pattern"], rule["replacement"], text)
    return text


def _metadata(description: str, urls: dict[str, str]) -> bytes:
    lines = ["Metadata-Version: 2.4", "Name: intarsia", "Version: 0"]
    lines += [f"Project-URL: {name}, {url}" for name, url in urls.items()]
    lines += ["Description-Content-Type: text/markdown", "", description]
    return "\n".join(lines).encode()


def test_the_readme_on_pypi_has_no_relative_targets() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = _for_pypi(readme)
    assert check_dist.relative_targets(readme)  # the pictures, on purpose
    assert check_dist.problems(_metadata(shown, CONFIG["project"]["urls"])) == []
    assert shown.count(f"]({RAW}docs/assets/") == readme.count("](docs/assets/") > 0
    for target in check_dist.targets(shown):
        if target.startswith(BLOB):
            assert (ROOT / target.removeprefix(BLOB)).is_file(), target


def test_the_build_rewrites_relative_targets_only() -> None:
    text = (
        "![a](docs/assets/a.svg) [b](LICENSE) [c](#c) [d](https://example.com/d) [e](docs/e.md#f)"
    )
    assert _for_pypi(text) == (
        f"![a]({RAW}docs/assets/a.svg) [b]({BLOB}LICENSE) [c](#c) [d](https://example.com/d) "
        f"[e]({BLOB}docs/e.md#f)"
    )


@pytest.mark.parametrize("page", ["README.md", "README.ko.md", "CONTRIBUTING.md", "SECURITY.md"])
def test_links_to_the_site_lead_to_pages(page: str) -> None:
    text = (ROOT / page).read_text(encoding="utf-8")
    for target in check_dist.targets(text):
        if target.startswith(SITE):
            name = target.removeprefix(SITE).partition("#")[0] or "index.html"
            assert (ROOT / "docs" / name).with_suffix(".md").is_file(), target


@pytest.mark.parametrize(
    "text",
    [
        "![a](docs/a.svg)",
        "[a](LICENSE)",
        "[a](/LICENSE)",
        "[![a](https://example.com/a.svg)](LICENSE)",
        "[a][b]\n\n[b]: docs/b.md",
        '<img src="docs/a.svg">',
    ],
)
def test_the_check_finds_relative_targets(text: str) -> None:
    (problem,) = check_dist.problems(_metadata(text, check_dist.URLS))
    assert "relative target" in problem


def test_the_check_reads_both_kinds_of_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def build(folder: Path, metadata: bytes) -> list[str]:
        folder.mkdir()
        wheel, sdist = folder / "intarsia-0-py3-none-any.whl", folder / "intarsia-0.tar.gz"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("intarsia-0.dist-info/METADATA", metadata)
        with tarfile.open(sdist, "w:gz") as archive:
            info = tarfile.TarInfo("intarsia-0/PKG-INFO")
            info.size = len(metadata)
            archive.addfile(info, io.BytesIO(metadata))
        return [str(wheel), str(sdist)]

    text = "한국어 [a](https://example.com) `[code](x)`\n\n```python\nf[0](x)\n```\n"
    good = build(tmp_path / "good", _metadata(text, check_dist.URLS))
    assert check_dist.main(good) == 0
    assert check_dist.main(good[:1]) == 2  # one of the two is missing
    capsys.readouterr()
    assert check_dist.main(build(tmp_path / "bad", _metadata(text, {}))) == 1
    assert capsys.readouterr().out.count("Project-URL") == 2


def test_the_citation_names_the_current_version() -> None:
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.findall(r"^version: (.+)$", citation, flags=re.MULTILINE) == [ia.__version__]
