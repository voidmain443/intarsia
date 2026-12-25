"""What PyPI will show: check the metadata of built files. Needs only the standard library.

Usage::

    uv build
    python tests/check_dist.py dist/*

PyPI shows the README without the repository around it, so every link and picture in it has to
be an absolute address or an anchor.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

URLS = {
    "Homepage": "https://voidmain443.github.io/intarsia/",
    "Documentation": "https://voidmain443.github.io/intarsia/",
    "Repository": "https://github.com/voidmain443/intarsia",
    "Issues": "https://github.com/voidmain443/intarsia/issues",
    "Changelog": "https://github.com/voidmain443/intarsia/blob/main/CHANGELOG.md",
}

_CODE = re.compile(r"^(```|~~~).*?^\1[^\n]*$|`[^`\n]+`", re.MULTILINE | re.DOTALL)
_TARGETS = (
    re.compile(r"\]\(\s*<?([^)>\s]*)"),  # [text](target), ![text](target "title")
    re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?([^>\s]+)", re.MULTILINE),  # [name]: target
    re.compile(r"""\b(?:href|src|srcset)\s*=\s*["']([^"']*)""", re.IGNORECASE),
)


def targets(markdown: str) -> list[str]:
    """The targets of all links and pictures outside of code."""
    text = _CODE.sub("", markdown)
    return [target for pattern in _TARGETS for target in pattern.findall(text)]


def relative_targets(markdown: str) -> list[str]:
    """Those that work in the repository only."""
    return [t for t in targets(markdown) if not re.match(r"https?://\w|mailto:\w|#\w", t)]


def read_metadata(path: Path) -> bytes:
    """``METADATA`` of a wheel, ``PKG-INFO`` of a source distribution."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            (name,) = (n for n in wheel.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n))
            return wheel.read(name)
    with tarfile.open(path) as sdist:
        (name,) = (n for n in sdist.getnames() if re.fullmatch(r"[^/]+/PKG-INFO", n))
        member = sdist.extractfile(name)
        assert member is not None
        return member.read()


def problems(metadata: bytes) -> list[str]:
    """Everything that is wrong with the metadata of one file."""
    message = BytesParser().parsebytes(metadata)
    body = message.get_payload(decode=True)
    description = body.decode("utf-8") if isinstance(body, bytes) else ""
    found = [f"relative target in the description: {t!r}" for t in relative_targets(description)]
    if not targets(description):
        found.append("the description has no links at all: is it the README?")
    if message["Description-Content-Type"] != "text/markdown":
        found.append(f"content type of the description: {message['Description-Content-Type']!r}")
    urls = dict(value.split(", ", 1) for value in message.get_all("Project-URL", []))
    if urls != URLS:
        found.append(f"Project-URL: expected {URLS}, found {urls}")
    return found


def main(names: list[str]) -> int:
    paths = [Path(name) for name in names if name.endswith((".whl", ".tar.gz"))]
    if {path.suffix for path in paths} != {".whl", ".gz"}:
        print("give a wheel and a source distribution, for example dist/*")
        return 2
    failed = False
    for path in paths:
        found = problems(read_metadata(path))
        failed = failed or bool(found)
        print(f"{path.name}: {'FAILED' if found else 'ok'}")
        for problem in found:
            print(f"  {problem}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
