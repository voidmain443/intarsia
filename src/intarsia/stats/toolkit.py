"""Vectorized building blocks for analyses of your own.

What :mod:`intarsia.stats`, ``filters``, ``prep``, ``org`` and ``predict`` are made of: masks of
events, positions of events, times in integer nanoseconds, grouping, and matching of ordered
steps. Everything works on whole arrays and depends on NumPy only. Event arrays have one entry
per event in the canonical order of the log, case arrays one entry per case.

The functions trust their input. Checking options and warning about unknown activities
(:func:`intarsia.core.warn_missing_activities`) is up to the public function that calls them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SECONDS,
    SHARE,
    DurationLike,
    EventLog,
    PieceError,
    Table,
    option_error,
    parse_duration,
)

__all__ = [
    "Activities",
    "PairCounter",
    "activity_flags",
    "activity_labels",
    "activity_mask",
    "as_labels",
    "as_names",
    "begin_ns",
    "case_bounds",
    "cases_with",
    "compact",
    "distinct_pairs",
    "duration_stats",
    "expand_ranges",
    "first_where",
    "last_where",
    "match_steps",
    "parse_steps",
    "previous_match",
    "read_only",
    "result_table",
    "same_case",
    "sample_std",
    "share_of",
    "ts_ns",
    "waiting_ns",
    "window_ns",
]

Activities: TypeAlias = str | Iterable[str]
"""One activity label, or several meaning "any of these"."""

Ints: TypeAlias = NDArray[np.int64]
Floats: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]

A = TypeVar("A", bound=NDArray[Any])

_CHUNK = 1 << 22  # pairs expanded at once
_DENSE = 1 << 22  # largest key space counted with a dense array


# ---------------------------------------------------------------------- activities


def activity_labels(log: EventLog) -> NDArray[np.str_]:
    """The vocabulary as a string array (index it with activity codes).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import activity_labels
    >>> activity_labels(ia.EventLog.from_text("ba, c")).tolist()
    ['a', 'b', 'c']
    """
    return np.asarray(log.activities, dtype=str)


def as_labels(activity: Activities) -> tuple[str, ...]:
    """Normalize one label or several to a tuple of distinct labels.

    Examples
    --------
    >>> from intarsia.stats.toolkit import as_labels
    >>> as_labels("pay"), as_labels(["card", "cash", "card"])
    (('pay',), ('card', 'cash'))
    """
    if isinstance(activity, str) or not isinstance(activity, Iterable):
        return (str(activity),)
    return tuple(dict.fromkeys(str(a) for a in activity))


def activity_flags(log: EventLog, activity: Activities) -> Mask:
    """Which codes of the vocabulary are among the given labels.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import activity_flags
    >>> activity_flags(ia.EventLog.from_text("ba, c"), ["a", "c"]).tolist()
    [True, False, True]
    """
    wanted = set(as_labels(activity))
    return np.fromiter((a in wanted for a in log.activities), dtype=bool, count=log.n_activities)


def activity_mask(log: EventLog, activity: Activities) -> Mask:
    """Which events carry one of the given labels.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import activity_mask
    >>> activity_mask(ia.EventLog.from_text("ba, c"), "a").tolist()
    [False, True, False]
    """
    return activity_flags(log, activity)[log.activity_codes]


def cases_with(log: EventLog, events: Mask) -> Mask:
    """Which cases contain at least one of the marked events.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import cases_with
    >>> log = ia.EventLog.from_text("ba, c")
    >>> cases_with(log, log.activity_codes == 0).tolist()
    [True, False]
    """
    return np.bincount(log.case_index[events], minlength=log.n_cases) > 0


def first_where(log: EventLog, events: Mask) -> Ints:
    """Index of the first marked event of each case, ``-1`` where there is none.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import first_where
    >>> log = ia.EventLog.from_text("aba, b")
    >>> first_where(log, log.activity_codes == 0).tolist()
    [0, -1]
    """
    found = np.flatnonzero(events)[::-1]
    out = np.full(log.n_cases, -1, dtype=np.int64)
    out[log.case_index[found]] = found  # the last write, i.e. the earliest event, wins
    return out


def last_where(log: EventLog, events: Mask) -> Ints:
    """Index of the last marked event of each case, ``-1`` where there is none.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import last_where
    >>> log = ia.EventLog.from_text("aba, b")
    >>> last_where(log, log.activity_codes == 0).tolist()
    [2, -1]
    """
    found = np.flatnonzero(events)
    out = np.full(log.n_cases, -1, dtype=np.int64)
    out[log.case_index[found]] = found
    return out


def as_names(value: str | Iterable[str], option: str, *, where: str) -> list[str]:
    """Normalize an option holding one name or several (columns, features) to a list.

    Raises :class:`intarsia.PieceError` if a name is not a ``str``.

    Examples
    --------
    >>> from intarsia.stats.toolkit import as_names
    >>> as_names("cost", "columns", where="f()"), as_names(["a", "b", "a"], "columns", where="f()")
    (['cost'], ['a', 'b'])
    """
    names = [value] if isinstance(value, str) or not isinstance(value, Iterable) else list(value)
    for name in names:
        if not isinstance(name, str):
            raise PieceError(
                f"{where}: option `{option}` must hold names (str), got "
                f"{type(name).__name__} {name!r}"
            )
    return list(dict.fromkeys(names))


# ---------------------------------------------------------------------- time


def ts_ns(log: EventLog, needed_for: str) -> Ints:
    """Timestamps as integer nanoseconds; ``MissingRoleError`` on order-only logs.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import ts_ns
    >>> log = ia.EventLog.from_text("ab", start="1970-01-01", step="1s")
    >>> ts_ns(log, "my_function()").tolist()
    [0, 1000000000]
    """
    column = log.roles.require("timestamp", needed_for=needed_for)
    return log[column].view(np.int64)


def begin_ns(log: EventLog, needed_for: str) -> Ints:
    """When each event began: its start timestamp if known, never later than its timestamp.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import begin_ns
    >>> log = ia.EventLog.from_text("ab", start="1970-01-01", step="1s")
    >>> begin_ns(log, "my_function()").tolist()  # no start timestamps: the timestamps
    [0, 1000000000]
    """
    ts = ts_ns(log, needed_for)
    if not log.has_start_timestamps:
        return ts
    start = log.start_timestamps
    return np.where(np.isnat(start), ts, np.minimum(ts, start.view(np.int64)))


def same_case(log: EventLog) -> Mask:
    """Whether event ``i + 1`` belongs to the case of event ``i``, length ``n_events - 1``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import same_case
    >>> same_case(ia.EventLog.from_text("ab, c")).tolist()
    [True, False]
    """
    index = log.case_index
    same: Mask = index[1:] == index[:-1]
    return same


def waiting_ns(log: EventLog, needed_for: str) -> tuple[Mask, Ints]:
    """How long the arrow into each event took: the one definition behind every table.

    With start timestamps, from the completion of the previous event of the case to the start
    of this one, where overlaps count as zero; without them (or where the start is unknown),
    from completion to completion. :meth:`intarsia.DFG.from_log` measures its edges the same way.

    Returns ``(has_predecessor, nanoseconds)`` per event.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import waiting_ns
    >>> log = ia.EventLog.from_text("ab, c", start="2024-01-01", step="1s")
    >>> has_previous, ns = waiting_ns(log, "my_function()")
    >>> has_previous.tolist(), ns.tolist()
    ([False, True, False], [0, 1000000000, 0])
    """
    ts, begin = ts_ns(log, needed_for), begin_ns(log, needed_for)
    has_previous = np.zeros(log.n_events, dtype=bool)
    has_previous[1:] = same_case(log)
    wait = np.zeros(log.n_events, dtype=np.int64)
    wait[1:] = np.maximum(begin[1:] - ts[:-1], 0)
    wait[~has_previous] = 0
    return has_previous, wait


def case_bounds(
    log: EventLog, needed_for: str
) -> tuple[NDArray[np.datetime64], NDArray[np.datetime64]]:
    """When each case began (earliest beginning of an event) and its last timestamp.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import case_bounds
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1h")
    >>> start, end = case_bounds(log, "my_function()")
    >>> str(start[0])[:16], str(end[0])[:16]
    ('2024-01-01T00:00', '2024-01-01T02:00')
    """
    begin = begin_ns(log, needed_for)
    first = log.offsets[:-1]
    start = np.minimum.reduceat(begin, first) if log.n_cases else begin
    return start.view("datetime64[ns]"), log.timestamps[log.offsets[1:] - 1]


def window_ns(value: DurationLike | None, name: str = "within") -> int | None:
    """Parse a time window; ``None`` and infinity mean "no limit".

    Examples
    --------
    >>> from intarsia.stats.toolkit import window_ns
    >>> window_ns("1min"), window_ns(None), window_ns(float("inf"))
    (60000000000, None, None)
    """
    if value is None:
        return None
    seconds = parse_duration(value)
    if not seconds >= 0:
        raise option_error(name, value, "a non-negative duration")
    return None if math.isinf(seconds) or seconds > 9e9 else round(seconds * 1e9)


# ---------------------------------------------------------------------- grouping


def share_of(part: NDArray[Any], total: float) -> Floats:
    """``part / total``, or zeros when the total is zero.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import share_of
    >>> share_of(np.array([1, 3]), 4).tolist(), share_of(np.array([0]), 0).tolist()
    ([0.25, 0.75], [0.0])
    """
    out: Floats = part / total if total else np.zeros(part.shape[0], dtype=np.float64)
    return out


def compact(keys: Ints, size: int) -> tuple[Ints, Ints]:
    """Sorted distinct keys and, per element, the position of its key among them.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import compact
    >>> ids, group = compact(np.array([7, 2, 7]), 10)
    >>> ids.tolist(), group.tolist()
    ([2, 7], [1, 0, 1])
    """
    if size <= _DENSE:
        used = np.zeros(size, dtype=bool)
        used[keys] = True
        return np.flatnonzero(used), (np.cumsum(used) - 1)[keys]
    ids, inverse = np.unique(keys, return_inverse=True)
    return ids, np.asarray(inverse, dtype=np.int64).ravel()


def duration_stats(keys: Ints, seconds: Floats, size: int) -> tuple[Ints, Ints, dict[str, Floats]]:
    """Per-group duration statistics.

    Returns the sorted distinct keys, the group sizes, and the columns
    ``total/mean/median/std/min/max_duration``. ``std`` is the sample standard deviation
    (``ddof=1``), ``nan`` for a single observation.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import duration_stats
    >>> ids, sizes, stats = duration_stats(np.array([1, 1, 4]), np.array([2.0, 4.0, 9.0]), 5)
    >>> ids.tolist(), sizes.tolist(), stats["mean_duration"].tolist()
    ([1, 4], [2, 1], [3.0, 9.0])
    """
    ids, group = compact(keys, size)
    names = ("total", "mean", "median", "std", "min", "max")
    if ids.shape[0] == 0:
        return ids, ids.copy(), {f"{n}_duration": np.empty(0, dtype=np.float64) for n in names}
    # Sorting by value inside each group also makes sums independent of the event order.
    values = seconds[np.lexsort((seconds, group))]
    counts = np.bincount(group, minlength=ids.shape[0])
    ends = np.cumsum(counts)
    starts = ends - counts
    total = np.add.reduceat(values, starts)
    mean = total / counts
    squares = np.add.reduceat((values - np.repeat(mean, counts)) ** 2, starts)
    return (
        ids,
        counts,
        {
            "total_duration": total,
            "mean_duration": mean,
            "median_duration": (values[starts + (counts - 1) // 2] + values[starts + counts // 2])
            / 2,
            "std_duration": sample_std(squares, counts),
            "min_duration": values[starts],
            "max_duration": values[ends - 1],
        },
    )


def sample_std(squares: Floats, counts: Ints) -> Floats:
    """Sample standard deviation from sums of squared deviations (``nan`` for n = 1).

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import sample_std
    >>> sample_std(np.array([8.0, 0.0]), np.array([3, 1])).tolist()
    [2.0, nan]
    """
    out = np.sqrt(squares / np.maximum(counts - 1, 1))
    out[counts < 2] = np.nan
    return out


def distinct_pairs(rows: Ints, codes: Ints, n_codes: int) -> tuple[Ints, Ints, Ints, Ints, Ints]:
    """Distinct ``(row, code)`` pairs of aligned arrays, sorted by row then code.

    Returns ``(row, code, count, first, last)`` where ``first`` and ``last`` are the
    positions of the first and last occurrence in the input.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import distinct_pairs
    >>> found = distinct_pairs(np.array([0, 0, 1]), np.array([2, 2, 1]), 3)
    >>> [part.tolist() for part in found]
    [[0, 1], [2, 1], [2, 1], [0, 2], [1, 2]]
    """
    if rows.shape[0] == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty, empty
    keys = rows * n_codes + codes
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    ends = np.append(starts[1:], keys.shape[0])
    row, code = np.divmod(ordered[starts], n_codes)
    return row, code, ends - starts, order[starts], order[ends - 1]


def expand_ranges(starts: Ints, counts: Ints) -> Iterator[tuple[Ints, Ints]]:
    """Expand each row ``r`` into the pairs ``(r, starts[r] + 0 .. counts[r] - 1)``.

    The pairs come in chunks of bounded size, so memory does not grow with their number.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import expand_ranges
    >>> [(i.tolist(), j.tolist()) for i, j in expand_ranges(np.array([5, 9]), np.array([2, 1]))]
    [([0, 0, 1], [5, 6, 9])]
    """
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1]) if counts.shape[0] else 0
    lo = 0
    while lo < counts.shape[0]:
        done = int(cumulative[lo - 1]) if lo else 0
        if done == total:
            return
        hi = max(lo + 1, int(np.searchsorted(cumulative, done + _CHUNK, side="right")))
        part = counts[lo:hi]
        left = np.repeat(np.arange(lo, hi, dtype=np.int64), part)
        within = np.arange(left.shape[0], dtype=np.int64) - np.repeat(np.cumsum(part) - part, part)
        yield left, starts[left] + within
        lo = hi


class PairCounter:
    """Count integer keys that arrive in chunks.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import PairCounter
    >>> counter = PairCounter(10)
    >>> counter.add(np.array([3, 3, 1]))
    >>> counter.add(np.array([3]))
    >>> [part.tolist() for part in counter.result()]
    [[1, 3], [1, 3]]
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self.ids: list[Ints] = []
        self.counts: list[Ints] = []

    def add(self, keys: Ints) -> None:
        """Count one more chunk of keys."""
        ids, group = compact(keys, self.size)
        self.ids.append(ids)
        self.counts.append(np.bincount(group, minlength=ids.shape[0]))

    def result(self) -> tuple[Ints, Ints]:
        """Sorted distinct keys and how often each was added."""
        if not self.ids:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        ids, group = compact(np.concatenate(self.ids), self.size)
        out = np.zeros(ids.shape[0], dtype=np.int64)
        np.add.at(out, group, np.concatenate(self.counts))
        return ids, out


# ---------------------------------------------------------------------- results


_UNITS = {
    **dict.fromkeys(("events", "cases", "frequency", "pairs", "activities", "variants"), COUNT),
    **dict.fromkeys(("rework_cases", "repetitions", "drop_off", "length"), COUNT),
    **dict.fromkeys(("share", "conversion", "step_conversion", "confidence", "jaccard"), SHARE),
    **dict.fromkeys(("rework_rate", "case_share", "event_share", "main_share"), SHARE),
    **dict.fromkeys(("duration", "span", "service_time", "busy_time"), SECONDS),
    **dict.fromkeys(("median_from_previous", "median_from_start"), SECONDS),
}
_SUFFIXES = {"_duration": SECONDS, "_length": COUNT, "_share": SHARE}


def result_table(data: Mapping[str, Any], units: Mapping[str, str] | None = None) -> Table:
    """Build a result table whose columns carry the units their names have in intarsia.

    ``cases``, ``events`` and ``frequency`` are counts, ``share`` a share, ``duration`` and
    everything ending in ``_duration`` seconds, and so on. Only for tables whose column names
    you chose yourself: a column named by the data (an attribute, an activity) says nothing
    about its unit. ``units`` adds to or overrides the units found.

    Examples
    --------
    >>> from intarsia.stats.toolkit import result_table
    >>> result_table({"activity": ["a"], "cases": [1200], "mean_duration": [5400.0]})
    activity  cases  mean_duration
    a         1,200         1h 30m
    [1 row × 3 columns]
    """
    found = {}
    for name in data:
        unit = _UNITS.get(name)
        if unit is None:
            unit = next((u for suffix, u in _SUFFIXES.items() if name.endswith(suffix)), None)
        if unit is not None:
            found[name] = unit
    return Table(data, units={**found, **(units or {})})


def read_only(array: A) -> A:
    """Make an array you own read-only and return it, as results handed out should be.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import read_only
    >>> read_only(np.zeros(3)).flags.writeable
    False
    """
    array.flags.writeable = False
    return array


# ---------------------------------------------------------------------- ordered steps


def parse_steps(steps: Iterable[Activities], name: str) -> tuple[tuple[str, ...], ...]:
    """Normalize a list of steps; each step is one label or several alternatives.

    Examples
    --------
    >>> from intarsia.stats.toolkit import parse_steps
    >>> parse_steps(["view", ("card", "cash")], "steps")
    (('view',), ('card', 'cash'))
    """
    if isinstance(steps, str) or not isinstance(steps, Iterable):
        raise PieceError(
            f"{name} must be a list of activities such as ['view', 'buy'], got {steps!r}"
        )
    parsed = tuple(as_labels(s) for s in steps)
    if not parsed:
        raise option_error(name, steps, "a list with at least one activity")
    return parsed


def match_steps(
    log: EventLog,
    steps: Sequence[Activities],
    *,
    directly: bool,
    window: int | None,
    needed_for: str,
) -> list[Ints]:
    """Find every way to complete the first ``k`` steps in order.

    Element ``k`` of the result has one entry per event ``e``: the index of the latest
    possible first event of a chain that matches steps ``0..k`` and ends in ``e``, or
    ``-1`` if there is none. Keeping only the *latest* origin loses nothing: if that chain
    exceeds the time window, so does every chain that started earlier. Event indices grow
    along the log, so a running maximum finds the origin, and comparing it with the first
    event of the case tells whether it belongs to the same case.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.stats.toolkit import match_steps
    >>> log = ia.EventLog.from_text("aab, b")
    >>> found = match_steps(log, ["a", "b"], directly=False, window=None, needed_for="f()")
    >>> [origin.tolist() for origin in found]  # event 2 completes the pattern begun at event 1
    [[0, 1, -1, -1], [-1, -1, 1, -1]]
    """
    n = log.n_events
    ts = ts_ns(log, needed_for) if window is not None else None
    case_start = log.offsets[:-1][log.case_index]
    origins = [np.where(activity_mask(log, steps[0]), np.arange(n, dtype=np.int64), -1)]
    for step in steps[1:]:
        before = np.full(n, -1, dtype=np.int64)
        reached = origins[-1] if directly else np.maximum.accumulate(origins[-1])
        before[1:] = reached[:-1]
        ok = activity_mask(log, step) & (before >= case_start)
        if ts is not None and window is not None:
            ok &= ts - ts[before] <= window
        origins.append(np.where(ok, before, -1))
    return origins


def previous_match(origins: Ints) -> Ints:
    """Index of the latest event strictly before each event with a match, ``-1`` if none.

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.stats.toolkit import previous_match
    >>> previous_match(np.array([0, -1, 2, -1])).tolist()
    [-1, 0, 0, 2]
    """
    n = origins.shape[0]
    out = np.full(n, -1, dtype=np.int64)
    marked = np.where(origins >= 0, np.arange(n, dtype=np.int64), -1)
    out[1:] = np.maximum.accumulate(marked)[:-1]
    return out
