"""One color per activity, for the whole session."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog, Table, factorize, is_missing
from intarsia.viz import Theme, get_theme, to_hex

__all__ = ["ACTIVITY", "activity_colors", "assign", "column_scope", "reset_colors"]

ACTIVITY = "activity"

# (what is colored, palette size) -> {label: palette slot}, in order of first appearance.
_slots: dict[tuple[str, int], dict[str, int]] = {}
_lock = Lock()


def column_scope(name: str) -> str:
    """The namespace in which the values of a column claim colors."""
    return f"column:{name}"


def assign(
    scope: str,
    ranked: Sequence[str],
    t: Theme,
    *,
    colors: Mapping[str, str] | None = None,
    position: Mapping[str, float] | None = None,
) -> dict[str, str]:
    """Colors for the labels of one chart; labels left out belong to "other".

    A label keeps the slot it got first. Unknown labels claim the slots nobody in this chart
    uses, the first ones of ``ranked`` first. Among themselves they are ordered by
    ``position``, because the palette separates neighbors best. Two labels that got the same
    slot in unrelated charts never share it in one chart: the later one becomes "other".
    """
    size = len(t.categorical)
    with _lock:
        book = _slots.setdefault((scope, size), {})
        present = set(ranked)
        taken: dict[int, str] = {}
        for label, slot in book.items():
            if label in present:
                taken.setdefault(slot, label)
        free = [slot for slot in range(size) if slot not in taken]
        new = [label for label in ranked if label not in book][: len(free)]
        if position is not None:
            new.sort(key=lambda label: position.get(label, 0.0))
        for slot, label in zip(free, new, strict=False):
            book[label] = slot
            taken[slot] = label
    out = {label: t.categorical[slot] for slot, label in taken.items()}
    out |= {label: to_hex(c) for label, c in (colors or {}).items() if label in present}
    return {label: out[label] for label in ranked if label in out}


def rank_activities(log: EventLog) -> tuple[list[str], dict[str, float]]:
    """Activities by frequency, and where in their cases they occur on average."""
    n = log.n_activities
    count = np.bincount(log.activity_codes, minlength=n)
    where = np.bincount(log.activity_codes, weights=log.positions, minlength=n) / count
    ranked = [log.activities[i] for i in np.argsort(-count, kind="stable")]
    return ranked, dict(zip(log.activities, where.tolist(), strict=True))


def rank_variants(variants: Table) -> tuple[list[str], dict[str, float]]:
    """The same from a table of variants."""
    count: dict[str, float] = {}
    where: dict[str, float] = {}
    for variant, cases in zip(variants["variant"], variants["cases"].tolist(), strict=True):
        for i, label in enumerate(variant):
            count[label] = count.get(label, 0) + cases
            where[label] = where.get(label, 0) + cases * i
    ranked = sorted(count, key=lambda label: (-count[label], label))
    return ranked, {label: where[label] / count[label] for label in ranked}


def activity_colors(
    activities: EventLog | Iterable[str], /, *, theme: str | Theme | None = None
) -> dict[str, str]:
    """The colors the charts of this session use for activities.

    An activity gets a color the first time a chart (or this function) sees it and keeps it
    until :func:`reset_colors`, in every chart and also when a filtered log has fewer
    activities. There are only as many colors as the theme's palette has; the most frequent
    activities get them, the others are missing from the result and drawn in the theme's
    ``other`` color.

    Parameters
    ----------
    activities
        A log, or activity labels with the most important first.
    theme
        Theme name, `Theme`, or ``None`` for the current theme.

    Returns
    -------
    dict
        ``{activity: "#rrggbb"}``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import activity_colors
    >>> log = ia.datasets.request_handling()
    >>> colors = activity_colors(log)
    >>> smaller = log.filter_events(log.labels != "register request")
    >>> activity_colors(smaller)["decide"] == colors["decide"]
    True
    """
    t = get_theme(theme)
    if isinstance(activities, EventLog):
        ranked, position = rank_activities(activities)
        return assign(ACTIVITY, ranked, t, position=position)
    return assign(ACTIVITY, list(dict.fromkeys(str(a) for a in activities)), t)


def reset_colors() -> None:
    """Forget which activity and attribute value has which color.

    Useful between unrelated logs in one session, and to make a script independent of what
    ran before it.

    Examples
    --------
    >>> from intarsia.plot.charts import reset_colors
    >>> reset_colors()
    """
    with _lock:
        _slots.clear()


def categories(values: NDArray[Any]) -> tuple[list[str], NDArray[np.int64]]:
    """Distinct values as text, most frequent first, and the code of each element."""

    def text(value: Hashable) -> str:
        return "–" if is_missing(value) else str(value)

    raw, first = factorize(values)
    # The last entry is where the code -1 of missing values leads.
    labels = np.array([*(text(v) for v in raw), text(None)], dtype=object)
    names, inverse = np.unique(labels.astype(str), return_inverse=True)
    codes = inverse.ravel()[first]
    count = np.bincount(codes, minlength=names.shape[0])
    order = np.argsort(-count, kind="stable")[: np.count_nonzero(count)]
    rank = np.zeros(names.shape[0], dtype=np.int64)
    rank[order] = np.arange(order.shape[0])
    return names[order].tolist(), rank[codes]
