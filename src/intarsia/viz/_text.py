"""Text measurement without a font engine: widths, wrapping, truncation.

Widths come from a bundled table holding, for every character, the widest advance found
over common sans-serif fonts (see ``_metrics``). Measured boxes are therefore upper bounds:
the text drawn by any of those fonts fits inside.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Literal, NamedTuple

from intarsia.viz._errors import RenderError
from intarsia.viz._metrics import BOLD, REGULAR

__all__ = [
    "LINE_HEIGHT",
    "TextSize",
    "Weight",
    "is_wide",
    "measure_text",
    "normalize_text",
    "truncate_text",
    "wrap_text",
]

Weight = Literal["normal", "bold"]

LINE_HEIGHT = 1.25
"""Default distance between baselines, in em. One line of text is this tall."""

MIDDLE_SHIFT = 0.355
"""Distance from the middle of a line box down to its baseline, in em.

Half the cap height, so capitals, digits and Hangul look vertically centered.
"""

_UNKNOWN = 1.2  # characters outside the table
_EMOJI = 1.4  # color emoji are wider than one em in common fonts
_ITALIC_OVERHANG = 0.1  # a slanted last letter leans out of its advance box
_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]")


class TextSize(NamedTuple):
    """Width and height of a block of text, in the unit of the font size.

    Examples
    --------
    >>> from intarsia.viz import measure_text
    >>> size = measure_text("register request", size=12)
    >>> size.width > size.height > 0
    True
    """

    width: float
    height: float


def _table(blocks: tuple[tuple[int, str], ...]) -> dict[str, float]:
    return {
        chr(start + i // 2): int(digits[i : i + 2], 16) / 100
        for start, digits in blocks
        for i in range(0, len(digits), 2)
    }


@lru_cache(maxsize=2)
def _widths(weight: Weight) -> dict[str, float]:
    if weight not in ("normal", "bold"):
        raise RenderError(f"weight must be 'normal' or 'bold', got {weight!r}.")
    return _table(BOLD if weight == "bold" else REGULAR)


def is_wide(char: str, /) -> bool:
    """Whether ``char`` is an East Asian wide or full-width character."""
    return unicodedata.east_asian_width(char) in ("W", "F")


def is_invisible(char: str, /) -> bool:
    """Whether ``char`` takes no horizontal space (combining marks, joiners)."""
    return unicodedata.category(char) in ("Mn", "Me", "Cf")


@lru_cache(maxsize=8192)
def _char_width(char: str, weight: Weight) -> float:
    if is_invisible(char):
        return 0.0
    known = _widths(weight).get(char)
    if known is not None:
        return known
    if ord(char) >= 0x1F000 and unicodedata.category(char) in ("So", "Sk"):
        return _EMOJI
    return 1.0 if is_wide(char) else _UNKNOWN


def normalize_text(text: str, /) -> str:
    """The form in which every part of the library measures and draws ``text``.

    Unicode is composed (NFC, so decomposed Hangul from file names becomes syllables),
    line ends become ``\\n``, tabs become spaces, and characters that XML forbids are
    replaced.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub("\r\n|[\r\x85\u2028\u2029]", "\n", text).replace("\t", " ")
    return _ILLEGAL.sub("\ufffd", text)


def line_width(line: str, size: float, weight: Weight, italic: bool) -> float:
    """Width of one normalized line."""
    if not line:
        return 0.0
    em = sum(_char_width(ch, weight) for ch in line)
    return (em + (_ITALIC_OVERHANG if italic else 0.0)) * size


def _check_size(size: float) -> None:
    if not 0 < size < float("inf"):
        raise RenderError(f"size must be a positive number, got {size!r}.")


def measure_text(
    text: str,
    /,
    *,
    size: float,
    weight: Weight = "normal",
    italic: bool = False,
    line_height: float = LINE_HEIGHT,
) -> TextSize:
    """Size of the box that holds ``text`` in any common sans-serif font.

    Needs no font and no matplotlib, and gives the same answer on every machine. The width
    is a safe upper bound: East Asian wide characters count as one em and characters
    outside the bundled table are estimated generously.

    Parameters
    ----------
    text
        The text; ``\\n`` starts a new line.
    size
        Font size in pixels.
    weight
        ``"normal"`` or ``"bold"``.
    italic
        Reserve room for the slant of the last letter.
    line_height
        Distance between baselines as a multiple of ``size``.

    Returns
    -------
    TextSize
        ``(width, height)`` of the block.

    Examples
    --------
    >>> from intarsia.viz import measure_text
    >>> measure_text("주문 접수", size=10)
    TextSize(width=43.6, height=12.5)
    >>> measure_text("two\\nlines", size=10).height
    25.0
    """
    _check_size(size)
    lines = normalize_text(text).split("\n")
    width = max(line_width(line, size, weight, italic) for line in lines)
    return TextSize(round(width, 6), len(lines) * size * line_height)


def _clusters(text: str) -> list[str]:
    """Split into user-perceived characters (marks and joined emoji stay together)."""
    out: list[str] = []
    for ch in text:
        if out and (is_invisible(ch) or out[-1].endswith("\u200d")):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def truncate_text(
    text: str,
    max_width: float,
    /,
    *,
    size: float,
    weight: Weight = "normal",
    italic: bool = False,
    ellipsis: str = "…",
) -> str:
    """Cut ``text`` so that it measures at most ``max_width``, marking the cut.

    Line breaks become spaces. Returns an empty string when not even the ellipsis fits.

    Examples
    --------
    >>> from intarsia.viz import truncate_text
    >>> truncate_text("Approve purchase order", 80, size=10)
    'Approve purc…'
    """
    _check_size(size)
    line = normalize_text(text).replace("\n", " ")
    if line_width(line, size, weight, italic) <= max_width:
        return line
    clusters = _clusters(line)
    lo, hi, best = 0, len(clusters), ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = "".join(clusters[:mid]).rstrip() + ellipsis
        if line_width(candidate, size, weight, italic) <= max_width:
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def wrap_text(
    text: str,
    max_width: float,
    /,
    *,
    size: float,
    weight: Weight = "normal",
    italic: bool = False,
    max_lines: int | None = None,
    ellipsis: str = "…",
) -> str:
    """Break ``text`` into lines that each measure at most ``max_width``.

    Lines break at spaces. A word that is too long on its own breaks after ``_``, ``-``,
    ``/``, ``.`` or ``:`` if it can, and between characters otherwise (a single character
    wider than ``max_width`` gets its own line). Existing line breaks are kept.

    Parameters
    ----------
    text, max_width
        What to wrap, and into which width.
    size, weight, italic
        The font, as in `measure_text`.
    max_lines
        Keep at most this many lines; the last one then ends with ``ellipsis``.
    ellipsis
        Marks text removed because of ``max_lines``.

    Returns
    -------
    str
        The lines joined with ``\\n``, ready for `Text` and `measure_text`.

    Examples
    --------
    >>> from intarsia.viz import wrap_text
    >>> print(wrap_text("Approve purchase order", 70, size=10))
    Approve
    purchase
    order
    >>> wrap_text("Approve purchase order", 70, size=10, max_lines=2)
    'Approve\\npurchase…'
    """
    _check_size(size)
    if max_lines is not None and max_lines < 1:
        raise RenderError(f"max_lines must be at least 1, got {max_lines!r}.")

    def fits(line: str) -> bool:
        return line_width(line, size, weight, italic) <= max_width

    lines: list[str] = []
    for paragraph in normalize_text(text).split("\n"):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}" if line else word
            if fits(candidate):
                line = candidate
                continue
            if line:
                lines.append(line)
            line = ""
            for part in re.findall(r"[^_\-/.:]*[_\-/.:]+|[^_\-/.:]+", word):
                for chunk in [part] if fits(part) else _clusters(part):
                    if line and not fits(line + chunk):
                        lines.append(line)
                        line = ""
                    line += chunk
        lines.append(line)
    if max_lines is not None and len(lines) > max_lines:
        last = lines[max_lines - 1]
        while last and not fits(last + ellipsis):
            last = "".join(_clusters(last)[:-1]).rstrip()
        lines = [*lines[: max_lines - 1], last + ellipsis if fits(last + ellipsis) else last]
    return "\n".join(lines)
