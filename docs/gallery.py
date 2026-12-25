"""Draw every picture of the documentation: ``uv run python docs/gallery.py [page ...]``.

A picture belongs to the code block right above it (see ``docs/_pages.py``). This script runs
the blocks of each page twice, once in the light and once in the dark theme, and saves what a
block returns under the path that the page shows: ``map.svg`` and ``map-dark.svg``. So a page
never shows a picture that its code does not draw.

The output is deterministic: running the script twice gives byte-identical files, and a diff
of ``docs/assets`` is a diff of the drawings.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import intarsia as ia

sys.path.insert(0, str(Path(__file__).parent))
from _pages import ROOT, blocks_of, pages, run_block

DPI = 160


def save(value: Any, path: Path) -> None:
    """Save a diagram, an animation, or matplotlib axes or figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(value, "to_svg"):
        if path.suffix == ".svg":
            path.write_text(value.to_svg(), encoding="utf-8")
        else:
            value.save(path)
        return
    figure = getattr(value, "figure", value)
    if not isinstance(figure, mpl.figure.Figure):
        raise TypeError(f"the block above {path.name} returns {value!r}, not a picture")
    metadata = {"Date": None} if path.suffix == ".svg" else {"Software": None}
    figure.savefig(path, dpi=DPI, metadata=metadata, bbox_inches="tight", pad_inches=0.12)


@contextlib.contextmanager
def session(theme: str) -> Iterator[None]:
    """An empty working directory and a fresh look for one page."""
    before = Path.cwd()
    ia.set_theme(theme)
    ia.plot.reset_colors()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            extra = {"svg.hashsalt": "intarsia", "figure.max_open_warning": 0}
            with ia.viz.mpl_style(theme), plt.rc_context(extra):
                yield
        finally:
            os.chdir(before)
            plt.close("all")
            ia.set_theme("light")
            ia.plot.reset_colors()


def draw(page: Path) -> list[Path]:
    """Draw the pictures of one page and return their paths."""
    blocks = blocks_of(page.read_text(encoding="utf-8"))
    last = max((i for i, b in enumerate(blocks) if b.picture and not b.skip), default=-1)
    drawn: list[Path] = []
    themes = [("light", ""), ("dark", "-dark")]
    if page.parent == ROOT:
        del themes[1]  # a README has one picture for all readers
    for theme, ending in themes if last >= 0 else ():
        with session(theme):
            namespace: dict[str, Any] = {"__name__": "__main__"}
            for block in blocks[: last + 1]:
                if block.skip:
                    continue
                value = run_block(block, namespace, str(page.relative_to(ROOT)))
                if block.picture:
                    path = (page.parent / block.picture).resolve()
                    path = path.with_name(f"{path.stem}{ending}{path.suffix}")
                    save(value, path)
                    drawn.append(path)
    return drawn


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("page", nargs="*", type=Path, help="pages to draw (default: all)")
    chosen = [p.resolve() for p in parser.parse_args().page] or pages()
    for page in chosen:
        for path in draw(page):
            print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
