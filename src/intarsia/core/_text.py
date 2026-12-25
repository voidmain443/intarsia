"""Text rendering helpers shared by every ``__repr__`` in the library.

Activity labels are often Korean, Japanese or Chinese. Those characters take two
terminal cells, so ``str.ljust`` misaligns columns. Always pad with :func:`pad`.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "count_noun",
    "display_width",
    "format_cell",
    "format_grid",
    "format_timestamps",
    "pad",
    "pluralize",
    "truncate",
]

_IRREGULAR_PLURALS = {
    "analysis": "analyses",
    "axis": "axes",
    "child": "children",
    "criterion": "criteria",
    "datum": "data",
    "index": "indices",
    "matrix": "matrices",
    "person": "people",
    "series": "series",
    "vertex": "vertices",
}


def pluralize(noun: str, /) -> str:
    """Return the plural of an English noun as intarsia's reprs use it.

    Regular rules (``case -> cases``, ``activity -> activities``, ``batch -> batches``,
    ``process -> processes``) plus a few irregular nouns (``index -> indices``,
    ``analysis -> analyses``, ``vertex -> vertices``). Only the last word of a phrase
    changes (``start activity -> start activities``) and capitalization is kept.

    Examples
    --------
    >>> from intarsia.core import pluralize
    >>> [pluralize(w) for w in ("case", "activity", "dependency", "day", "batch", "index")]
    ['cases', 'activities', 'dependencies', 'days', 'batches', 'indices']
    """
    head, space, word = noun.rpartition(" ")
    lower = word.lower()
    if lower in _IRREGULAR_PLURALS:
        plural = _IRREGULAR_PLURALS[lower]
        plural = plural.capitalize() if word[:1].isupper() else plural
    elif not word:
        plural = word
    elif lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        plural = word[:-1] + "ies"
    elif lower.endswith(("s", "x", "z", "ch", "sh")):
        plural = word + "es"
    else:
        plural = word + "s"
    return head + space + plural


def count_noun(n: int, noun: str, plural: str | None = None, /) -> str:
    """Return a count with its noun in the right number: ``"1 case"``, ``"2,500 cases"``.

    The one way to put a count into a ``repr`` or a message, so that no text says
    "1 rules".

    Parameters
    ----------
    n
        The count. Shown with thousands separators.
    noun
        The singular noun.
    plural
        The plural, for nouns :func:`pluralize` gets wrong.

    Examples
    --------
    >>> from intarsia.core import count_noun
    >>> count_noun(1, "rule"), count_noun(0, "rule"), count_noun(12500, "activity")
    ('1 rule', '0 rules', '12,500 activities')
    >>> count_noun(2, "run") + " · " + count_noun(1, "parameter")
    '2 runs · 1 parameter'
    >>> count_noun(3, "criterion"), count_noun(2, "die", "dice")
    ('3 criteria', '2 dice')
    """
    word = noun if n == 1 else (plural if plural is not None else pluralize(noun))
    return f"{n:,} {word}"


def display_width(text: str, /) -> int:
    """Number of terminal cells ``text`` occupies (East Asian wide characters count 2).

    Examples
    --------
    >>> from intarsia.core import display_width
    >>> display_width("abc"), display_width("주문 접수")
    (3, 9)
    """
    if text.isascii():
        return len(text)
    width = 0
    for ch in text:
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def pad(text: str, width: int, /, align: str = "left") -> str:
    """Pad ``text`` with spaces to ``width`` terminal cells (``align``: left or right).

    Examples
    --------
    >>> from intarsia.core import pad
    >>> pad("접수", 6), pad("7", 3, "right")
    ('접수  ', '  7')
    """
    fill = " " * max(0, width - display_width(text))
    return fill + text if align == "right" else text + fill


def truncate(text: str, width: int, /) -> str:
    """Cut ``text`` to at most ``width`` terminal cells, ending with ``…`` when cut.

    Examples
    --------
    >>> from intarsia.core import truncate
    >>> truncate("register request", 9), truncate("주문 접수 완료", 8)
    ('register…', '주문 접…')
    """
    if display_width(text) <= width:
        return text
    out: list[str] = []
    used = 0
    for ch in text:
        w = display_width(ch)
        if used + w > width - 1:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def format_timestamps(values: Sequence[Any], /) -> list[str]:
    """Render timestamps that are shown together, with one precision for all of them.

    Timestamps print **to the second** (``2025-01-06 01:40:58``; midnight as the date
    alone), which is what a reader compares. Digits below a second appear only when
    they matter: when two *different* timestamps of the group would otherwise read the
    same. Then all of them get milliseconds, microseconds or nanoseconds, the fewest
    digits that tell them apart. A timestamp shown on its own prints to the second.
    Display only: the values keep their nanoseconds. Missing timestamps give ``""``.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.core import format_timestamps
    >>> stamp = np.datetime64("2025-01-06T01:40:58.942140672")
    >>> format_timestamps([stamp, np.datetime64("2025-01-07")])
    ['2025-01-06 01:40:58', '2025-01-07']
    >>> format_timestamps([stamp, stamp + np.timedelta64(20, "ms")])
    ['2025-01-06 01:40:58.942', '2025-01-06 01:40:58.962']
    """
    stamps = [
        None if v is None or np.isnat(v) else int(v.astype("datetime64[ns]").astype(np.int64))
        for v in values
    ]
    present = {s for s in stamps if s is not None}
    digits = 0
    for digits in (0, 3, 6, 9):
        step = 10 ** (9 - digits)
        if len({s // step for s in present}) == len(present):
            break
    out: list[str] = []
    for stamp in stamps:
        if stamp is None:
            out.append("")
            continue
        seconds, below = divmod(stamp, 1_000_000_000)
        date, _, clock = str(np.datetime64(seconds, "s")).partition("T")
        if digits:
            out.append(f"{date} {clock}.{below:09d}"[: len(date) + 10 + digits])
        else:
            out.append(date if clock == "00:00:00" else f"{date} {clock}")
    return out


def format_cell(value: Any, /) -> str:
    """Render one table cell as text.

    Floats use up to 6 significant digits, timestamps print to the second (see
    :func:`format_timestamps` for timestamps that are shown together), tuples
    (variants) are shown as ``⟨a, b, c⟩``, missing values as an empty string.

    Examples
    --------
    >>> from intarsia.core import format_cell
    >>> [format_cell(v) for v in (1234.5678, ("a", "b"), None, "x")]
    ['1234.57', '⟨a, b⟩', '', 'x']
    >>> format_cell(np.datetime64("2024-01-01T09:00", "ns"))
    '2024-01-01 09:00:00'
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, float | np.floating):
        v = float(value)
        if v != v:
            return "nan"
        return f"{v:.6g}"
    if isinstance(value, np.datetime64):
        return format_timestamps([value])[0]
    if isinstance(value, tuple | frozenset | list):
        items = sorted(value, key=str) if isinstance(value, frozenset) else value
        return "⟨" + ", ".join(format_cell(v) for v in items) + "⟩"
    return str(value)


def format_grid(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    right: Sequence[bool],
    *,
    max_width: int = 60,
) -> list[str]:
    """Lay out a header and text rows as aligned lines (wide-character aware).

    Examples
    --------
    The building block of every aligned text table: pass the cells already formatted and
    say which columns are numbers (right-aligned).

    >>> from intarsia.core import format_grid
    >>> for line in format_grid(["activity", "n"], [["접수", "3"], ["check", "12"]], [False, True]):
    ...     print(line)
    activity   n
    접수       3
    check     12
    """
    n = len(header)
    cells = [[truncate(c.replace("\n", " "), max_width) for c in row] for row in rows]
    head = [truncate(h, max_width) for h in header]
    widths = [
        max([display_width(head[j])] + [display_width(row[j]) for row in cells]) for j in range(n)
    ]
    lines = []
    for row in [head, *cells]:
        parts = [pad(row[j], widths[j], "right" if right[j] else "left") for j in range(n)]
        lines.append("  ".join(parts).rstrip())
    return lines
