"""Print the notes of a release: the section of ``CHANGELOG.md`` for one version.

Usage::

    python tests/release_notes.py 0.1.0 > release-notes.md

The heading of the section is the version and the date: ``## 0.1.0 - 2030-01-31``. Without such
a section the script fails, and ``release.yml`` stops before anything is published. Needs only
the standard library.
"""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
_FENCE = re.compile(r" {0,3}(```|~~~)")
_HEADING = re.compile(r"## +(.*?) *")
_RELEASE = re.compile(r"(\d\S*) - (\d{4}-\d{2}-\d{2})")
# Lines that start something new, and lines that the next one does not continue.
_STARTS = re.compile(r"\s*(?:$|[-*+] |\d+[.)] |[#>|<]|\[[^\]]+\]: )")
_ENDS = re.compile(r"\s*(?:$|[#|<]|\[[^\]]+\]: )")


def sections(changelog: str) -> list[tuple[str, str]]:
    """Title and text of every second-level section. Headings inside of code do not count."""
    found: list[tuple[str, list[str]]] = []
    fenced = False
    for line in changelog.splitlines():
        fenced ^= bool(_FENCE.match(line))
        heading = None if fenced else _HEADING.fullmatch(line)
        if heading:
            found.append((heading[1], []))
        elif found:
            found[-1][1].append(line)
    return [(title, "\n".join(lines).strip()) for title, lines in found]


def version_of(title: str) -> str | None:
    """The version that a heading announces, or None if it lacks the form or a real date."""
    match = _RELEASE.fullmatch(title)
    if match is None:
        return None
    try:
        date.fromisoformat(match[2])
    except ValueError:
        return None
    return match[1]


def unwrap(text: str) -> str:
    """Join wrapped lines: GitHub shows every line break in the notes of a release."""
    lines: list[str] = []
    fenced = joinable = False
    for line in text.splitlines():
        fence = bool(_FENCE.match(line))
        if joinable and not fence and not _STARTS.match(line):
            lines[-1] += " " + line.strip()
            continue
        lines.append(line)
        fenced ^= fence
        joinable = not fenced and not fence and not _ENDS.match(line)
    return "\n".join(lines)


def notes(changelog: str, version: str) -> str:
    """The notes for ``version``. Raises ``ValueError`` if there is not exactly one section."""
    texts = [text for title, text in sections(changelog) if version_of(title) == version]
    if len(texts) != 1:
        raise ValueError(
            f"CHANGELOG.md needs exactly one section '## {version} - YYYY-MM-DD', "
            f"found {len(texts)}"
        )
    if not texts[0]:
        raise ValueError(f"the section for {version} in CHANGELOG.md is empty")
    return unwrap(texts[0])


def main(arguments: list[str], changelog: Path = CHANGELOG) -> int:
    if len(arguments) != 1:
        print("give one version, for example 0.1.0", file=sys.stderr)
        return 2
    try:
        text = notes(changelog.read_text(encoding="utf-8"), arguments[0])
    except ValueError as exc:
        print(f"::error::{exc}", file=sys.stderr)  # GitHub shows it on the page of the run
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
