"""The notes of a GitHub release come from the changelog, or the release stops."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).with_name("release_notes.py")


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_notes = _load()

CHANGELOG = """# Changelog

Intro.

## Unreleased

Not yet.

## 0.2.0 - 2030-02-28

One sentence that
goes on.

### Added

- A piece that
  goes on (`a | b`).
- Another one.

```md
## 0.1.0 - 2030-01-31
as it
stands
```

## 0.1.0 - 2030-01-31

First release.
"""


def test_the_section_of_one_version_with_its_lines_joined() -> None:
    assert release_notes.notes(CHANGELOG, "0.2.0") == (
        "One sentence that goes on.\n\n### Added\n\n"
        "- A piece that goes on (`a | b`).\n- Another one.\n\n"
        "```md\n## 0.1.0 - 2030-01-31\nas it\nstands\n```"
    )
    assert release_notes.notes(CHANGELOG, "0.1.0") == "First release."


@pytest.mark.parametrize("version", ["0.3.0", "0.2", "0.2.0rc1", "Unreleased", ""])
def test_a_version_without_a_section_is_an_error(version: str) -> None:
    with pytest.raises(ValueError, match="found 0"):
        release_notes.notes(CHANGELOG, version)


@pytest.mark.parametrize(
    "heading",
    ["## 0.1.0", "## 0.1.0 - soon", "## 0.1.0 - 2030-02-30", "## v0.1.0 - 2030-01-31",
     "## 0.1.0 (2030-01-31)", "### 0.1.0 - 2030-01-31"],
)  # fmt: skip
def test_the_heading_has_one_form(heading: str) -> None:
    with pytest.raises(ValueError, match=r"'## 0\.1\.0 - YYYY-MM-DD', found 0"):
        release_notes.notes(f"{heading}\n\nText.\n", "0.1.0")


def test_two_sections_or_an_empty_one_are_errors() -> None:
    section = "## 0.1.0 - 2030-01-31\n\nText.\n\n"
    with pytest.raises(ValueError, match="found 2"):
        release_notes.notes(section * 2, "0.1.0")
    with pytest.raises(ValueError, match="empty"):
        release_notes.notes("## 0.1.0 - 2030-01-31\n\n## 0.0.1 - 2030-01-01\n\nText.\n", "0.1.0")


def test_the_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(CHANGELOG, encoding="utf-8")
    assert release_notes.main(["0.1.0"], path) == 0
    assert capsys.readouterr() == ("First release.\n", "")
    assert release_notes.main(["9.9.9"], path) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("::error::CHANGELOG.md needs exactly one section '## 9.9.9 - ")
    assert release_notes.main([], path) == 2


def test_every_heading_of_the_changelog_is_unreleased_or_a_release() -> None:
    changelog = release_notes.CHANGELOG.read_text(encoding="utf-8")
    titles = [title for title, _ in release_notes.sections(changelog)]
    assert titles
    for title in titles:
        if title != "Unreleased":
            version = release_notes.version_of(title)
            assert version is not None, f"not of the form '## X.Y.Z - YYYY-MM-DD': {title!r}"
            assert release_notes.notes(changelog, version)
