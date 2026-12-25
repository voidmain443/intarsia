"""Statistics about time: where it is spent and how the load develops."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    SHARE,
    DurationLike,
    EventLog,
    OptionError,
    Table,
    check_choice,
    check_range,
    option_error,
    parse_duration,
    piece,
)
from intarsia.stats._flow import directly_follows
from intarsia.stats.toolkit import (
    activity_labels,
    begin_ns,
    case_bounds,
    duration_stats,
    read_only,
    result_table,
    share_of,
    ts_ns,
    waiting_ns,
)

__all__ = [
    "active_cases_over_time",
    "arrivals_over_time",
    "bottlenecks",
    "events_over_time",
    "service_times",
    "sojourn_times",
    "throughput_over_time",
    "waiting_times",
    "weekday_hour_matrix",
]

_DAY = 86_400 * 10**9
_MAX_BUCKETS = 5_000_000


# ---------------------------------------------------------------------- per activity


def _per_activity(log: EventLog, events: NDArray[np.bool_], ns: NDArray[np.int64]) -> Table:
    codes = log.activity_codes.astype(np.int64)[events]
    ids, count, stats = duration_stats(codes, ns[events] / 1e9, log.n_activities)
    total = stats["total_duration"]
    table = result_table(
        {
            "activity": activity_labels(log)[ids],
            "events": count,
            "share": share_of(total, float(total.sum())),
            **stats,
        }
    )
    return table.take(np.argsort(-total, kind="stable"))


@piece
def waiting_times(log: EventLog, /) -> Table:
    """Measure how long cases wait before each activity.

    The waiting time of an event runs from the timestamp (completion) of the previous
    event of its case to the moment the event begins; overlapping work counts as zero. The
    first event of a case has no waiting time.

    **Without a start-timestamp role** the log does not say when work began, so the whole
    time since the previous event is attributed to the target activity. Read the result as
    an upper bound: it includes the time spent working on the activity.

    Returns
    -------
    Table
        ``activity``, ``events`` (measured), ``share`` (of the total waiting time),
        ``total_duration``, ``mean_duration``, ``median_duration``, ``std_duration``,
        ``min_duration``, ``max_duration`` in seconds; largest total first. Activities
        without a measurement are left out.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> waits = ia.stats.waiting_times(ia.datasets.request_handling())
    >>> str(waits["activity"][0]), ia.humanize_duration(waits["mean_duration"][0])
    ('decide', '14h 5m')
    """
    return _per_activity(log, *waiting_ns(log, "waiting_times()"))


@piece
def service_times(log: EventLog, /) -> Table:
    """Measure how long each activity is being worked on.

    The service time of an event is the time from its start timestamp to its timestamp.
    Events whose start timestamp is missing are left out. The node layers
    ``mean_service_time``... of :meth:`intarsia.DFG.from_log` hold the same numbers.

    **Without a start-timestamp role** the log cannot separate working from waiting, so
    the time since the previous event of the case is attributed to the target activity
    instead (first events are left out). It is then the same upper bound that
    :func:`waiting_times` and :func:`sojourn_times` report; do not add them up.

    Returns
    -------
    Table
        The columns of :func:`waiting_times`; ``share`` is of the total service time.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_records(
    ...     [
    ...         (1, "pick", "2024-01-01 09:00", "2024-01-01 09:20"),
    ...         (1, "pack", "2024-01-01 10:00", "2024-01-01 10:05"),
    ...     ],
    ...     columns=["case_id", "activity", "start_timestamp", "timestamp"],
    ... )
    >>> ia.stats.service_times(log).select("activity", "total_duration").to_records()
    [{'activity': 'pick', 'total_duration': 1200.0}, {'activity': 'pack', 'total_duration': 300.0}]
    >>> ia.stats.waiting_times(log).select("activity", "total_duration").to_records()
    [{'activity': 'pack', 'total_duration': 2400.0}]
    """
    return _service(log, "service_times()")


def _service(log: EventLog, needed_for: str) -> Table:
    if not log.has_start_timestamps:
        return _per_activity(log, *waiting_ns(log, needed_for))
    known = ~np.isnat(log.start_timestamps)
    return _per_activity(log, known, ts_ns(log, needed_for) - begin_ns(log, needed_for))


@piece
def sojourn_times(log: EventLog, /) -> Table:
    """Measure how long cases stay at each activity: waiting plus service time.

    With a start-timestamp role the sojourn time of an event is its waiting time (see
    :func:`waiting_times`) plus the time from its beginning to its timestamp; the first
    event of a case contributes its service time.

    **Without a start-timestamp role** it is the time since the previous event of the
    case, attributed to the target activity; the first event of a case is left out.

    Returns
    -------
    Table
        The columns of :func:`waiting_times`; ``share`` is of the total sojourn time.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2", start="2024-01-01", step="10min")
    >>> ia.stats.sojourn_times(log).select("activity", "events", "mean_duration").to_dict()
    {'activity': ['b', 'c'], 'events': [2, 2], 'mean_duration': [600.0, 600.0]}
    """
    measured, wait = waiting_ns(log, "sojourn_times()")
    if not log.has_start_timestamps:
        return _per_activity(log, measured, wait)
    service = ts_ns(log, "sojourn_times()") - begin_ns(log, "")
    known = ~np.isnat(log.start_timestamps)
    return _per_activity(log, measured | known, wait + service)


@piece
def bottlenecks(
    log: EventLog,
    /,
    *,
    by: Literal["transition", "activity"] = "transition",
    rank: Literal["total", "mean", "median"] = "total",
    k: int | None = 10,
) -> Table:
    """Rank the places where cases spend the most time.

    The numbers are those of the process map, for the arrows and for the activities:

    * ``by="transition"`` ranks the time **between** two activities. It is the duration of
      the arrow in :func:`directly_follows` and :meth:`DFG.from_log`: with start timestamps
      from the completion of ``source`` to the start of ``target`` (waiting; overlapping
      work counts as zero), without them from completion to completion.
    * ``by="activity"`` ranks the time **inside** the activities, from start to completion.
      It is their service time in :func:`service_times` and in the node layers of the DFG.
      Without start timestamps nobody knows it; the time since the previous event is ranked
      instead, which includes the waiting. To rank activities by how long cases wait *for*
      them, use :func:`waiting_times`.

    Parameters
    ----------
    by
        Rank transitions (``source`` to ``target``) or activities.
    rank
        Statistic to rank by. ``"total"`` finds what costs the process most overall,
        ``"mean"`` and ``"median"`` what is slowest each time it happens.
    k
        Number of rows; ``None`` for all.

    Returns
    -------
    Table
        ``source``, ``target`` and ``frequency`` (or ``activity`` and ``events``, those
        measured), ``share`` (of the total time ranked), ``total_duration``,
        ``mean_duration``, ``median_duration``, ``max_duration`` in seconds; slowest first,
        ties by label.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> top = ia.stats.bottlenecks(ia.datasets.request_handling(), k=2)
    >>> top.select("source", "target", "frequency", "share")
    source            target            frequency  share
    check ticket      decide                    5  16.2%
    register request  examine casually          3  14.9%
    [2 rows × 4 columns]
    """
    where = "bottlenecks()"
    check_choice(by, ("transition", "activity"), "by", where=where)
    check_choice(rank, ("total", "mean", "median"), "rank", where=where)
    if k is not None:
        check_range(k, "k", low=0, integer=True, where=where)
    if by == "activity":
        table, labels = _service(log, where), ["activity", "events"]
        table = table.take(np.argsort(table["activity"], kind="stable"))
    else:
        log.roles.require("timestamp", needed_for=where)
        table, labels = directly_follows(log), ["source", "target", "frequency"]
        total = table["total_duration"]
        table = table.with_column("share", share_of(total, float(total.sum())), unit=SHARE)
        table = table.take(np.lexsort((table["target"], table["source"])))
    durations = [f"{s}_duration" for s in ("total", "mean", "median", "max")]
    order = np.argsort(-table[f"{rank}_duration"], kind="stable")[:k]
    return table.select(*labels, "share", *durations).take(order)


# ---------------------------------------------------------------------- over time


def _offset_ns(utc_offset: DurationLike) -> int:
    seconds = parse_duration(utc_offset)
    if not abs(seconds) <= 86_400:
        raise option_error("utc_offset", utc_offset, "between -24h and 24h")
    return round(seconds * 1e9)


class _Buckets:
    """Consecutive time buckets: maps nanoseconds to bucket numbers and back."""

    def __init__(self, every: DurationLike, utc_offset: DurationLike) -> None:
        self.shift = _offset_ns(utc_offset)
        self.months = {"month": 1, "quarter": 3, "year": 12}.get(str(every), 0)
        if self.months:
            return
        seconds = parse_duration(every)
        if not 0 < seconds < 9e9 or round(seconds * 1e9) < 1:
            raise option_error("every", every, "a positive duration")
        self.width = round(seconds * 1e9)
        # Whole weeks start on Monday; 1970-01-01 was a Thursday.
        self.origin = 4 * _DAY if self.width % (7 * _DAY) == 0 else 0

    def number(self, ns: NDArray[np.int64]) -> NDArray[np.int64]:
        local = ns + self.shift
        if self.months:
            month = local.view("datetime64[ns]").astype("datetime64[M]").astype(np.int64)
            return month // self.months
        return (local - self.origin) // self.width

    def start(self, number: NDArray[np.int64]) -> NDArray[np.datetime64]:
        if self.months:
            months = (number * self.months).astype("datetime64[M]")
            return months.astype("datetime64[ns]")
        return (number * self.width + self.origin).view("datetime64[ns]")


def _axis(
    buckets: _Buckets, *numbers: NDArray[np.int64]
) -> tuple[int, int, NDArray[np.datetime64]]:
    """First bucket, number of buckets and bucket starts covering all given numbers."""
    if numbers[0].shape[0] == 0:
        return 0, 0, np.empty(0, dtype="datetime64[ns]")
    low = min(int(np.min(x)) for x in numbers)
    size = max(int(np.max(x)) for x in numbers) - low + 1
    if size > _MAX_BUCKETS:
        raise OptionError(
            f"this log would need {size:,} time buckets; pass a longer one, e.g. every='1d'"
        )
    return low, size, buckets.start(np.arange(low, low + size, dtype=np.int64))


def _histogram(
    ns: NDArray[np.int64], every: DurationLike, utc_offset: DurationLike, column: str
) -> Table:
    buckets = _Buckets(every, utc_offset)
    number = buckets.number(ns)
    low, size, start = _axis(buckets, number)
    return result_table({"time": start, column: np.bincount(number - low, minlength=size)})


@piece
def events_over_time(
    log: EventLog, /, *, every: DurationLike = "1d", utc_offset: DurationLike = 0
) -> Table:
    """Count events per time bucket.

    Parameters
    ----------
    every
        Bucket width: a duration (``"1h"``, ``"1d"``, ``"1w"``; whole weeks start on
        Monday) or ``"month"``, ``"quarter"`` or ``"year"``.
    utc_offset
        Offset of your local time from UTC, e.g. ``"9h"`` for Seoul, so that days begin
        at local midnight. The offset is fixed: daylight saving time is not modelled.

    Returns
    -------
    Table
        ``time`` (start of the bucket, in the shifted local time) and ``events``. Buckets
        without events between the first and the last one are listed with zero.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab, ab", start="2024-01-01", step="1h", case_step="2d")
    >>> ia.stats.events_over_time(log)
    time        events
    2024-01-01       2
    2024-01-02       0
    2024-01-03       2
    [3 rows × 2 columns]
    """
    return _histogram(ts_ns(log, "events_over_time()"), every, utc_offset, "events")


@piece
def arrivals_over_time(
    log: EventLog, /, *, every: DurationLike = "1d", utc_offset: DurationLike = 0
) -> Table:
    """Count the cases that start in each time bucket.

    A case starts at its earliest start timestamp, or at its first timestamp if the log has
    no start timestamps.

    Parameters
    ----------
    every, utc_offset
        As in :func:`events_over_time`.

    Returns
    -------
    Table
        ``time`` (start of the bucket) and ``cases``, without gaps.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.arrivals_over_time(ia.datasets.request_handling(), every="1w")
    time        cases
    2024-03-04      6
    [1 row × 2 columns]
    """
    start, _ = case_bounds(log, "arrivals_over_time()")
    return _histogram(start.view(np.int64), every, utc_offset, "cases")


@piece
def throughput_over_time(
    log: EventLog, /, *, every: DurationLike = "1d", utc_offset: DurationLike = 0
) -> Table:
    """Count the cases whose last event falls in each time bucket.

    Parameters
    ----------
    every, utc_offset
        As in :func:`events_over_time`.

    Returns
    -------
    Table
        ``time`` (start of the bucket) and ``cases``, without gaps.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> done = ia.stats.throughput_over_time(ia.datasets.request_handling(), every="1w")
    >>> done["cases"]
    array([4, 2])
    """
    _, end = case_bounds(log, "throughput_over_time()")
    return _histogram(end.view(np.int64), every, utc_offset, "cases")


@piece
def active_cases_over_time(
    log: EventLog, /, *, every: DurationLike = "1d", utc_offset: DurationLike = 0
) -> Table:
    """Count the cases in progress in each time bucket (work in progress).

    A case is in progress in every bucket that overlaps the span from its start to its
    last event, both included.

    Parameters
    ----------
    every, utc_offset
        As in :func:`events_over_time`.

    Returns
    -------
    Table
        ``time`` (start of the bucket) and ``cases``, without gaps.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, ab", start="2024-01-01", step="1d", case_step="1d")
    >>> ia.stats.active_cases_over_time(log)["cases"]
    array([1, 2, 2])
    """
    start, end = case_bounds(log, "active_cases_over_time()")
    buckets = _Buckets(every, utc_offset)
    first, last = buckets.number(start.view(np.int64)), buckets.number(end.view(np.int64))
    low, size, axis = _axis(buckets, first, last)
    enter = np.bincount(first - low, minlength=size + 1)
    leave = np.bincount(last - low + 1, minlength=size + 1)
    return result_table({"time": axis, "cases": np.cumsum(enter - leave)[:size]})


@piece
def weekday_hour_matrix(log: EventLog, /, *, utc_offset: DurationLike = 0) -> NDArray[np.int64]:
    """Count events by weekday and hour of the day.

    Parameters
    ----------
    utc_offset
        Offset of your local time from UTC, e.g. ``"9h"`` for Seoul. Without it, hours are
        UTC hours.

    Returns
    -------
    numpy.ndarray
        Shape ``(7, 24)``: row 0 is Monday, column 0 is midnight to 1 a.m. Read-only.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> matrix = ia.stats.weekday_hour_matrix(ia.datasets.request_handling())
    >>> matrix.shape, matrix.sum(axis=1)
    ((7, 24), array([10, 10,  7,  8,  7,  0,  0]))
    """
    local = ts_ns(log, "weekday_hour_matrix()") + _offset_ns(utc_offset)
    hours = local // (3600 * 10**9)
    weekday = (hours // 24 + 3) % 7  # 1970-01-01 was a Thursday
    return read_only(np.bincount(weekday * 24 + hours % 24, minlength=168).reshape(7, 24))
