"""Run the Python examples of a documentation page.

Shared by ``docs/gallery.py``, which saves the pictures the examples draw, and by
``tests/docs``, which compares what they print. The blocks of a page run in order, in one
session. Three kinds of fence matter:

- ```` ```python ```` with ``>>>`` prompts is a doctest: the outputs in it are compared.
- ```` ```python ```` without prompts is executed.
- ```` ```output ```` right after such a block is what it printed, followed by the ``repr`` of
  its last expression, as in a notebook (``...`` stands for anything).

An image right after a block (and its output) is the picture that the last expression of the
block returned. So the code above a picture is always the code that drew it. The picture
stands for the ``repr``, as in a notebook.

A block that cannot run needs a visible reason on the line above its fence::

    <!-- docs-test: skip, needs a database server -->
"""

from __future__ import annotations

import ast
import contextlib
import doctest
import io
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS

FENCE = re.compile(
    r"^(?P<indent> *)(?P<ticks>`{3,})(?P<info>[^\n`]*)\n(?P<body>.*?)^(?P=indent)(?P=ticks) *$",
    flags=re.MULTILINE | re.DOTALL,
)
SKIP = re.compile(r"<!-- docs-test: skip, (?P<reason>\S[^>]*) -->\s*\Z")
PICTURE = re.compile(r"\s*!\[[^\]]*\]\((?P<path>[^)\s]+)\)")


@dataclass(frozen=True)
class Block:
    """A Python block with what the page shows after it."""

    line: int
    code: str
    output: str | None
    picture: str | None
    skip: str | None


def pages() -> list[Path]:
    """All pages with examples: the site and the Markdown files at the root."""
    root = [ROOT / name for name in ("README.md", "README.ko.md", "CONTRIBUTING.md")]
    site = [p for p in (ROOT / "docs").rglob("*.md") if "assets" not in p.parts]
    return sorted([*root, *site])


def blocks_of(text: str) -> list[Block]:
    """The Python blocks of a page."""
    found: list[Block] = []
    fences = list(FENCE.finditer(text))
    for i, fence in enumerate(fences):
        if fence["info"].strip() != "python":
            continue
        end = fence.end()
        after = fences[i + 1] if i + 1 < len(fences) else None
        output = None
        if (
            after is not None
            and after["info"].strip() == "output"
            and not text[end : after.start()].strip()
        ):
            output = textwrap.dedent(after["body"])
            end = after.end()
        picture = PICTURE.match(text, end)
        marker = SKIP.search(text[: fence.start()])
        found.append(
            Block(
                line=text.count("\n", 0, fence.start()) + 2,
                code=textwrap.dedent(fence["body"]),
                output=output,
                picture=picture["path"] if picture else None,
                skip=marker["reason"] if marker else None,
            )
        )
    return found


def run_block(block: Block, namespace: dict[str, Any], name: str) -> Any:
    """Run one block in ``namespace`` and return the value of its last expression.

    Raises ``AssertionError`` if it prints something else than the page shows.
    """
    if re.search(r"^>>> ", block.code, flags=re.MULTILINE):
        _run_doctest(block, namespace, name)
        return None
    tree = ast.parse("\n" * (block.line - 1) + block.code, filename=name)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body[-1].value)
        del tree.body[-1]
    value = None
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(tree, name, "exec"), namespace)
        if last is not None:
            value = eval(compile(last, name, "eval"), namespace)
            if value is not None and block.picture is None:
                print(repr(value))
    if block.output is not None:
        checker = doctest.OutputChecker()
        got = printed.getvalue()
        if not checker.check_output(block.output, got, FLAGS):
            example = doctest.Example(block.code, block.output)
            raise AssertionError(
                f"{name}, line {block.line}: the page shows another output\n"
                + checker.output_difference(example, got, FLAGS)
            )
    return value


def _run_doctest(block: Block, namespace: dict[str, Any], name: str) -> None:
    parser = doctest.DocTestParser()
    test = parser.get_doctest(block.code + "\n", {}, name, name, block.line - 1)
    test.globs = namespace  # shared: later blocks see the names of earlier ones
    report: list[str] = []
    result = doctest.DocTestRunner(optionflags=FLAGS).run(
        test, out=report.append, clear_globs=False
    )
    if result.failed:
        raise AssertionError("".join(report))
