"""Statistics of whole logs, activities and variants."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog, Table, check_choice, check_range, piece
from intarsia.stats.toolkit import (
    activity_labels,
    distinct_pairs,
    duration_stats,
    result_table,
    same_case,
    share_of,
)

__all__ = [
    "activity_frequency",
    "activity_position",
    "end_activities",
    "rework",
    "rework_rate",
    "self_loops",
    "start_activities",
    "summary",
    "variant_coverage",
    "variants",
]


@piece
def summary(log: EventLog, /) -> Table:
    """Summarize a log in one row of numbers, one column per statistic.

    Made for computing: every value has its own column and its own type, and the rows of
    several logs can be stacked and compared. :meth:`EventLog.describe` shows the main
    numbers of the same log as text, one line each, for reading on screen. Both use the same
    definitions, and here too durations read as ``3h`` when the table is printed.

    Returns
    -------
    Table
        One row with ``cases``, ``events``, ``activities``, ``variants`` and
        ``min_length``, ``median_length``, ``mean_length``, ``p95_length``,
        ``max_length`` (events per case). With timestamps also ``first_event``,
        ``last_event``, ``span`` (seconds between them) and ``min_duration``,
        ``median_duration``, ``mean_duration``, ``p95_duration``, ``max_duration``
        (seconds per case). Statistics of an empty log are ``nan`` / ``NaT``.

    Examples
    --------
    >>> import intarsia as ia
    >>> table = ia.stats.summary(ia.datasets.request_handling())
    >>> table.select("cases", "events", "median_length", "median_duration", "max_duration")
    cases  events  median_length  median_duration  max_duration
        6      42              5           2d 16h            7d
    [1 row × 5 columns]
    >>> row = table.row(0)  # plain numbers, durations in seconds
    >>> row["cases"], row["events"], row["variants"], row["median_length"]
    (6, 42, 5, 5.0)
    """
    data: dict[str, Any] = {
        "cases": [log.n_cases],
        "events": [log.n_events],
        "activities": [log.n_activities],
        "variants": [log.variants().n_rows],
        **_spread(log.case_lengths, "length"),
    }
    if log.has_timestamps:
        first, last = log.time_range or (np.datetime64("NaT", "ns"), np.datetime64("NaT", "ns"))
        ends = np.array([first, last], dtype="datetime64[ns]")
        span = (ends[1:] - ends[:1]) / np.timedelta64(1, "s")
        data |= {"first_event": ends[:1], "last_event": ends[1:], "span": span}
        data |= _spread(log.case_durations(), "duration")
    return result_table(data)


def _spread(values: NDArray[Any], what: str) -> dict[str, list[float]]:
    if values.shape[0] == 0:
        numbers = [float("nan")] * 5
    else:
        low, median, p95, high = np.quantile(values, [0.0, 0.5, 0.95, 1.0]).tolist()
        numbers = [low, median, float(np.mean(values)), p95, high]
    names = ("min", "median", "mean", "p95", "max")
    return {f"{n}_{what}": [v] for n, v in zip(names, numbers, strict=True)}


# ---------------------------------------------------------------------- activities


def _case_activity(log: EventLog) -> tuple[NDArray[np.int64], ...]:
    codes = log.activity_codes.astype(np.int64)
    return distinct_pairs(log.case_index, codes, log.n_activities)


@piece
def activity_frequency(log: EventLog, /) -> Table:
    """Count how often each activity occurs and in how many cases.

    Returns
    -------
    Table
        ``activity``, ``events``, ``event_share`` (of all events), ``cases`` (with at
        least one occurrence), ``case_share`` (of all cases); most frequent first, ties by
        label.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.activity_frequency(ia.EventLog.from_text("abb, ac"))
    activity  events  event_share  cases  case_share
    a              2        40.0%      2      100.0%
    b              2        40.0%      1       50.0%
    c              1        20.0%      1       50.0%
    [3 rows × 5 columns]
    """
    n = log.n_activities
    events = np.bincount(log.activity_codes, minlength=n)
    cases = np.bincount(_case_activity(log)[1], minlength=n)
    order = np.argsort(-events, kind="stable")
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "events": events[order],
            "event_share": share_of(events[order], log.n_events),
            "cases": cases[order],
            "case_share": share_of(cases[order], log.n_cases),
        }
    )


def _boundary(log: EventLog, events: NDArray[np.int64]) -> Table:
    cases = np.bincount(log.activity_codes[events], minlength=log.n_activities)
    order = np.argsort(-cases, kind="stable")
    order = order[cases[order] > 0]
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "cases": cases[order],
            "share": share_of(cases[order], log.n_cases),
        }
    )


@piece
def start_activities(log: EventLog, /) -> Table:
    """Count which activities cases start with.

    Returns
    -------
    Table
        ``activity``, ``cases``, ``share`` (of all cases); most frequent first, ties by
        label. Activities that never start a case are left out.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.start_activities(ia.EventLog.from_text("ab*3, ba")).to_records()
    [{'activity': 'a', 'cases': 3, 'share': 0.75}, {'activity': 'b', 'cases': 1, 'share': 0.25}]
    """
    return _boundary(log, log.offsets[:-1])


@piece
def end_activities(log: EventLog, /) -> Table:
    """Count which activities cases end with.

    Returns
    -------
    Table
        ``activity``, ``cases``, ``share`` (of all cases); most frequent first, ties by
        label. Activities that never end a case are left out.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.end_activities(ia.EventLog.from_text("ab*3, ba")).to_records()
    [{'activity': 'b', 'cases': 3, 'share': 0.75}, {'activity': 'a', 'cases': 1, 'share': 0.25}]
    """
    return _boundary(log, log.offsets[1:] - 1)


@piece
def activity_position(log: EventLog, /) -> Table:
    """Measure where in their cases activities occur.

    The normalized position of an event is ``0`` for the first and ``1`` for the last
    event of its case; the only event of a one-event case has position ``0``.

    Returns
    -------
    Table
        ``activity``, ``events``, ``mean_position`` (normalized, ``0`` to ``1``) and
        ``mean_index`` (events before it in the case, on average); earliest activity first.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.activity_position(ia.EventLog.from_text("abc, acb, ab"))
    activity  events  mean_position  mean_index
    a              3              0           0
    c              2           0.75         1.5
    b              3       0.833333     1.33333
    [3 rows × 4 columns]
    """
    n, codes = log.n_activities, log.activity_codes
    events = np.bincount(codes, minlength=n)
    relative = log.positions / np.maximum(log.case_lengths - 1, 1)[log.case_index]
    mean = np.bincount(codes, weights=relative, minlength=n) / events
    index = np.bincount(codes, weights=log.positions, minlength=n) / events
    order = np.argsort(mean, kind="stable")
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "events": events[order],
            "mean_position": mean[order],
            "mean_index": index[order],
        }
    )


@piece
def rework(log: EventLog, /, *, by: Literal["activity", "case"] = "activity") -> Table:
    """Measure rework: activities executed more than once in the same case.

    Every occurrence of an activity after its first one in a case is a *repetition*.

    Parameters
    ----------
    by
        ``"activity"`` for one row per activity, ``"case"`` for one row per case.

    Returns
    -------
    Table
        By activity: ``activity``, ``events``, ``cases`` (with the activity),
        ``rework_cases`` (with it more than once), ``repetitions``, ``rework_rate``
        (``rework_cases / cases``); most repetitions first, ties by label.

        By case: ``case_id``, ``events``, ``repetitions``, ``rework_rate``
        (``repetitions / events``), in canonical case order.

    See Also
    --------
    rework_rate : the share of cases with any rework, as one number.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcbd, abd, abbb")
    >>> ia.stats.rework(log).head(1).to_records()
    [{'activity': 'b', 'events': 6, 'cases': 3, 'rework_cases': 2, 'repetitions': 3, \
'rework_rate': 0.6666666666666666}]
    >>> ia.stats.rework(log, by="case")["repetitions"]
    array([1, 0, 2])
    """
    check_choice(by, ("activity", "case"), "by", where="rework()")
    row, code, count, _, _ = _case_activity(log)
    if by == "case":
        repeated = log.case_lengths - np.bincount(row, minlength=log.n_cases)
        return result_table(
            {
                "case_id": log.case_ids,
                "events": log.case_lengths,
                "repetitions": repeated,
                "rework_rate": repeated / log.case_lengths,
            }
        )
    n = log.n_activities
    events = np.bincount(log.activity_codes, minlength=n)
    cases = np.bincount(code, minlength=n)
    again = np.bincount(code[count > 1], minlength=n)
    order = np.argsort(cases - events, kind="stable")
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "events": events[order],
            "cases": cases[order],
            "rework_cases": again[order],
            "repetitions": (events - cases)[order],
            "rework_rate": (again / cases)[order],
        }
    )


@piece
def rework_rate(log: EventLog, /) -> float:
    """Return the share of cases in which some activity occurs more than once.

    ``nan`` for an empty log.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.rework_rate(ia.EventLog.from_text("abcbd, abd, abbb, ab"))
    0.5
    """
    if log.n_cases == 0:
        return float("nan")
    row, _, count, _, _ = _case_activity(log)
    return float(np.unique(row[count > 1]).shape[0] / log.n_cases)


@piece
def self_loops(log: EventLog, /) -> Table:
    """Count activities directly followed by themselves.

    Returns
    -------
    Table
        ``activity``, ``frequency`` (immediate repetitions), ``cases`` (with at least one),
        ``share`` (``frequency`` over all occurrences of the activity); most frequent first,
        ties by label. Activities without a self-loop are left out.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.self_loops(ia.EventLog.from_text("abbbc, abcb")).to_records()
    [{'activity': 'b', 'frequency': 2, 'cases': 1, 'share': 0.4}]
    """
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    loop = np.flatnonzero(same_case(log) & (codes[1:] == codes[:-1]))
    count = np.bincount(codes[loop], minlength=n)
    cases = np.bincount(distinct_pairs(log.case_index[loop], codes[loop], n)[1], minlength=n)
    events = np.bincount(codes, minlength=n)
    order = np.argsort(-count, kind="stable")
    order = order[count[order] > 0]
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "frequency": count[order],
            "cases": cases[order],
            "share": count[order] / events[order],
        }
    )


# ---------------------------------------------------------------------- variants


@piece
def variants(log: EventLog, /, *, k: int | None = None) -> Table:
    """List the variants (distinct activity sequences) with their coverage.

    Parameters
    ----------
    k
        Only the ``k`` most frequent variants; ``None`` for all. Shares stay shares of the
        whole log.

    Returns
    -------
    Table
        ``variant`` (tuple of labels), ``cases``, ``share``, ``cumulative_share``
        (of this and all more frequent variants), ``length`` (events per case) and, when
        the log has timestamps, ``median_duration`` (seconds). Most frequent first, ties
        in lexicographic order: row ``k`` is the variant ``log.variant_index`` calls ``k``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed", start="2024-01-01", step="30min")
    >>> ia.stats.variants(log)
    variant       cases  share  cumulative_share  length  median_duration
    ⟨a, b, c, d⟩      3  50.0%             50.0%       4           1h 30m
    ⟨a, c, b, d⟩      2  33.3%             83.3%       4           1h 30m
    ⟨a, e, d⟩         1  16.7%            100.0%       3               1h
    [3 rows × 6 columns]
    >>> ia.stats.variants(log, k=1)["cases"].tolist()
    [3]
    """
    if k is not None:
        check_range(k, "k", low=0, integer=True, where="variants()")
    base = log.variants()
    index = log.variant_index
    cases = np.bincount(index, minlength=base.n_rows)
    length = np.zeros(base.n_rows, dtype=np.int64)
    length[index] = log.case_lengths
    data: dict[str, Any] = {
        "variant": base["variant"],
        "cases": cases,
        "share": share_of(cases, log.n_cases),
        "cumulative_share": share_of(np.cumsum(cases), log.n_cases),
        "length": length,
    }
    if log.has_timestamps:
        _, _, stats = duration_stats(index, log.case_durations(), base.n_rows)
        data["median_duration"] = stats["median_duration"]
    table = result_table(data)
    return table if k is None else table.head(k)


@piece
def variant_coverage(log: EventLog, /, *, k: int = 10) -> float:
    """Return the share of cases that follow one of the ``k`` most frequent variants.

    ``nan`` for an empty log.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.variant_coverage(ia.EventLog.from_text("abcd*3, acbd*2, aed*5"), k=2)
    0.8
    """
    check_range(k, "k", low=0, integer=True, where="variant_coverage()")
    if log.n_cases == 0:
        return float("nan")
    return float(np.count_nonzero(log.variant_index < k) / log.n_cases)
