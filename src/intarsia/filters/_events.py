"""Filters on events, attributes and time, and trims that shorten cases."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    EventLog,
    OptionError,
    PieceError,
    TimestampLike,
    Trace,
    check_choice,
    check_range,
    factorize,
    parse_timestamp,
    piece,
    warn_missing_activities,
)
from intarsia.filters._common import keep_or_drop
from intarsia.stats.toolkit import (
    Activities,
    activity_mask,
    as_labels,
    as_names,
    case_bounds,
    cases_with,
    distinct_pairs,
    first_where,
    last_where,
    ts_ns,
)

__all__ = [
    "activities",
    "attribute",
    "between",
    "prefix",
    "rare_activities",
    "since",
    "suffix",
    "time_range",
    "until",
    "where",
]

MaskLike: TypeAlias = NDArray[np.bool_] | Callable[[EventLog], NDArray[np.bool_]]
"""A boolean array, or a function that computes one from the log."""


# ---------------------------------------------------------------------- predicates


@piece
def where(
    log: EventLog,
    /,
    *,
    events: MaskLike | None = None,
    cases: MaskLike | None = None,
    traces: Callable[[Trace], bool] | None = None,
) -> EventLog:
    """Keep the events or cases that satisfy any condition you can express.

    Works at **event level** with ``events`` and at **case level** with ``cases`` or
    ``traces``. Give exactly one.

    Parameters
    ----------
    events
        Boolean array with one entry per event, or a function from the log to one.
    cases
        Boolean array with one entry per case, or a function from the log to one.
    traces
        Function called with each :class:`Trace` that tells whether to keep the case.
        Convenient but slow (a Python call per case); prefer ``cases`` for large logs.

    Notes
    -----
    In a pipeline use functions: an array only fits the log it was computed from.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> (log | ia.filters.where(events=lambda log: log["cost"] >= 200)).n_events
    18
    >>> (log | ia.filters.where(cases=lambda log: log.case_lengths > 5)).case_ids
    array([3, 5])
    >>> (log | ia.filters.where(traces=lambda t: t[-1] == "reject request")).case_ids
    array([2, 4, 5])
    """
    if sum(option is not None for option in (events, cases, traces)) != 1:
        raise OptionError("where() needs exactly one of events=..., cases=... or traces=...")
    if events is not None:
        return log.filter_events(events(log) if callable(events) else events)
    if cases is not None:
        return log.filter_cases(cases(log) if callable(cases) else cases)
    if not callable(traces):
        raise PieceError(f"where(traces=...) needs a function, got {type(traces).__name__}")
    return log.filter_cases(
        np.fromiter((bool(traces(t)) for t in log), dtype=bool, count=log.n_cases)
    )


def _matches(values: NDArray[Any], wanted: Any) -> NDArray[np.bool_]:
    if callable(wanted):
        mask = np.asarray(wanted(values))
        if mask.dtype.kind != "b" or mask.shape != values.shape:
            raise PieceError(
                "a function given to attribute() must turn the column array into a boolean "
                f"array of the same length, got dtype {mask.dtype} and shape {mask.shape}"
            )
        return mask
    if isinstance(wanted, str) or not isinstance(wanted, Iterable):
        wanted = [wanted]
    try:
        chosen = set(wanted)
    except TypeError as exc:
        raise PieceError(f"attribute() needs hashable values in keep / drop: {exc}") from None
    missing = any(v is None or v != v for v in chosen)
    uniques, codes = factorize(values)
    # Missing values have code -1 and so read the extra last flag.
    flags = np.fromiter((*(u in chosen for u in uniques), missing), dtype=bool)
    return flags[codes]


@piece
def attribute(
    log: EventLog,
    /,
    *,
    column: str,
    keep: Any = None,
    drop: Any = None,
    level: Literal["event", "case"] | None = None,
) -> EventLog:
    """Keep or remove events or cases by the value of a column.

    For a case attribute this works at **case level**. For an event column it works at
    **event level** by default; with ``level="case"`` it keeps (or removes) the whole
    cases that have at least one matching event.

    Parameters
    ----------
    column
        Name of an event column or a case attribute.
    keep, drop
        Give exactly one: a value, a collection of values, or a function that turns the
        column array into a boolean array. ``None`` inside a collection matches missing
        values.
    level
        ``"event"`` or ``"case"``; by default the level at which the column is stored.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> (log | ia.filters.attribute(column="tier", keep="gold")).case_ids
    array([3, 5])
    >>> (log | ia.filters.attribute(column="resource", drop=["Hana", "Sora"])).n_events
    21
    >>> cheap = ia.filters.attribute(column="cost", drop=lambda c: c > 300, level="case")
    >>> (log | cheap).case_ids
    array([1, 2, 6])
    """
    chosen, keeping = keep_or_drop("attribute", keep, drop)
    as_names([column], "column", where="attribute()")
    stored = "case" if column in log.case_columns or column == log.roles.case else "event"
    if level is not None:
        check_choice(level, ("event", "case"), "level", where="attribute()")
    if stored == "case":
        if level == "event":
            raise OptionError(f"{column!r} is stored once per case; use level='case'")
        return log.filter_cases(_matches(log.case_attr(column), chosen) == keeping)
    mask = _matches(log[column], chosen)
    if level == "case":
        return log.filter_cases(cases_with(log, mask) == keeping)
    return log.filter_events(mask == keeping)


@piece
def time_range(
    log: EventLog,
    /,
    *,
    start: TimestampLike | None = None,
    end: TimestampLike | None = None,
    mode: Literal["events", "contained", "intersecting", "started", "completed"] = "events",
) -> EventLog:
    """Keep what happened in a period of time.

    The period is half-open, ``start <= time < end``, so consecutive periods never share
    an event. Works at **event level** for ``mode="events"``, at **case level** otherwise.
    Needs timestamps.

    Parameters
    ----------
    start, end
        Bounds of the period (UTC when they carry no offset); leave one out for an open
        period.
    mode
        * ``"events"``: events inside the period (cases may be cut),
        * ``"contained"``: cases that start and complete inside it,
        * ``"intersecting"``: cases in progress at some moment of it,
        * ``"started"``: cases that start inside it,
        * ``"completed"``: cases whose last event is inside it.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> week = dict(start="2024-03-05", end="2024-03-08")
    >>> {
    ...     mode: (log | ia.filters.time_range(**week, mode=mode)).case_ids.tolist()
    ...     for mode in ("contained", "intersecting", "started", "completed")
    ... }
    {'contained': [], 'intersecting': [1, 2, 3, 4, 5], 'started': [3, 4, 5], 'completed': [1, 2]}
    """
    check_choice(
        mode,
        ("events", "contained", "intersecting", "started", "completed"),
        "mode",
        where="time_range()",
    )
    ts_ns(log, "time_range()")
    low = None if start is None else parse_timestamp(start)
    high = None if end is None else parse_timestamp(end)
    if (low is not None and np.isnat(low)) or (high is not None and np.isnat(high)):
        raise OptionError("start and end must be valid timestamps; leave a bound out with None")

    def inside(times: NDArray[np.datetime64]) -> NDArray[np.bool_]:
        keep = np.ones(times.shape[0], dtype=bool)
        if low is not None:
            keep &= times >= low
        if high is not None:
            keep &= times < high
        return keep

    if mode == "events":
        return log.filter_events(inside(log.timestamps))
    first, last = case_bounds(log, "time_range()")
    if mode == "started":
        return log.filter_cases(inside(first))
    if mode == "completed":
        return log.filter_cases(inside(last))
    if mode == "contained":
        return log.filter_cases(inside(first) & inside(last))
    keep = np.ones(log.n_cases, dtype=bool)
    if low is not None:
        keep &= last >= low
    if high is not None:
        keep &= first < high
    return log.filter_cases(keep)


# ---------------------------------------------------------------------- projection


@piece
def activities(
    log: EventLog, /, *, keep: Activities | None = None, drop: Activities | None = None
) -> EventLog:
    """Project the log on some activities: keep or remove their events.

    Works at **event level**; cases left without events disappear.

    Parameters
    ----------
    keep, drop
        Give exactly one: an activity or a list of activities. One that does not occur in
        the log gives an :class:`intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb, b")
    >>> (log | ia.filters.activities(drop="b")).to_traces()
    [('a', 'c'), ('a', 'c')]
    """
    chosen, keeping = keep_or_drop("activities", keep, drop)
    chosen = as_labels(chosen)
    warn_missing_activities(log, chosen, where="activities()")
    return log.filter_events(activity_mask(log, chosen) == keeping)


@piece
def rare_activities(
    log: EventLog, /, *, min_share: float = 0.01, of: Literal["cases", "events"] = "cases"
) -> EventLog:
    """Remove the events of rare activities.

    Works at **event level**; cases left without events disappear.

    Parameters
    ----------
    min_share
        Activities with a smaller share than this are removed.
    of
        ``"cases"``: share of the cases that contain the activity; ``"events"``: share of
        all events.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*9, axc")
    >>> (log | ia.filters.rare_activities(min_share=0.2)).activities
    ('a', 'b', 'c')
    """
    check_choice(of, ("cases", "events"), "of", where="rare_activities()")
    check_range(min_share, "min_share", low=0, high=1, where="rare_activities()")
    codes = log.activity_codes.astype(np.int64)
    if of == "cases":
        codes_once = distinct_pairs(log.case_index, codes, log.n_activities)[1]
        counts, total = np.bincount(codes_once, minlength=log.n_activities), log.n_cases
    else:
        counts, total = np.bincount(codes, minlength=log.n_activities), log.n_events
    common = counts >= min_share * total - 1e-9
    return log.filter_events(common[codes])


# ---------------------------------------------------------------------- trims


@piece
def between(
    log: EventLog,
    /,
    *,
    start: Activities,
    end: Activities,
    until: Literal["first", "last"] = "first",
) -> EventLog:
    """Trim every case to the segment between two activities, both included.

    Works at **event level**. The segment begins at the first ``start`` event. Cases
    without a ``start`` followed by an ``end`` are removed.

    Parameters
    ----------
    start, end
        An activity, or several of which any counts. One that does not occur in the log
        gives an :class:`intarsia.MissingActivityWarning`.
    until
        Whether the segment stops at the ``"first"`` or the ``"last"`` ``end`` event that
        comes after its beginning.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("xabcycz, ba")
    >>> (log | ia.filters.between(start="a", end="c")).to_traces()
    [('a', 'b', 'c')]
    >>> (log | ia.filters.between(start="a", end="c", until="last")).to_traces()
    [('a', 'b', 'c', 'y', 'c')]
    """
    check_choice(until, ("first", "last"), "until", where="between()")
    warn_missing_activities(log, (*as_labels(start), *as_labels(end)), where="between()")
    events = np.arange(log.n_events, dtype=np.int64)
    first = first_where(log, activity_mask(log, start))[log.case_index]
    ends = activity_mask(log, end) & (first >= 0) & (events > first)
    last = (first_where if until == "first" else last_where)(log, ends)[log.case_index]
    return log.filter_events((events >= first) & (events <= last))


@piece
def prefix(log: EventLog, /, *, n: int) -> EventLog:
    """Trim every case to its first ``n`` events.

    Works at **event level**. Shorter cases stay whole.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abcd, a") | ia.filters.prefix(n=2)).to_traces()
    [('a', 'b'), ('a',)]
    """
    check_range(n, "n", low=1, integer=True, where="prefix()")
    return log.filter_events(log.positions < n)


@piece
def suffix(log: EventLog, /, *, n: int) -> EventLog:
    """Trim every case to its last ``n`` events.

    Works at **event level**. Shorter cases stay whole.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abcd, a") | ia.filters.suffix(n=2)).to_traces()
    [('c', 'd'), ('a',)]
    """
    check_range(n, "n", low=1, integer=True, where="suffix()")
    return log.filter_events(
        log.positions >= log.case_lengths[log.case_index] - min(n, log.n_events)
    )


@piece
def until(log: EventLog, /, *, activity: Activities, inclusive: bool = True) -> EventLog:
    """Trim every case to the events up to the first occurrence of an activity.

    Works at **event level**. Cases without the activity stay whole; combine with
    :func:`contains` to remove them.

    Parameters
    ----------
    activity
        An activity, or several of which any counts. One that does not occur in the log
        gives an :class:`intarsia.MissingActivityWarning`.
    inclusive
        Whether to keep the occurrence itself.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abcb, ac") | ia.filters.until(activity="b")).to_traces()
    [('a', 'b'), ('a', 'c')]
    """
    warn_missing_activities(log, as_labels(activity), where="until()")
    stop = first_where(log, activity_mask(log, activity))[log.case_index]
    events = np.arange(log.n_events, dtype=np.int64)
    return log.filter_events((stop < 0) | (events < stop + bool(inclusive)))


@piece
def since(log: EventLog, /, *, activity: Activities, inclusive: bool = True) -> EventLog:
    """Trim every case to the events from the first occurrence of an activity on.

    Works at **event level**. Cases without the activity are removed.

    Parameters
    ----------
    activity
        An activity, or several of which any counts. One that does not occur in the log
        gives an :class:`intarsia.MissingActivityWarning`.
    inclusive
        Whether to keep the occurrence itself.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abcb, ac") | ia.filters.since(activity="b")).to_traces()
    [('b', 'c', 'b')]
    """
    warn_missing_activities(log, as_labels(activity), where="since()")
    begin = first_where(log, activity_mask(log, activity))[log.case_index]
    events = np.arange(log.n_events, dtype=np.int64)
    return log.filter_events((begin >= 0) & (events >= begin + (not inclusive)))
