"""Statistics about how activities follow each other."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog, Table, check_range, piece, warn_missing_activities
from intarsia.stats.toolkit import (
    Activities,
    PairCounter,
    activity_labels,
    activity_mask,
    as_labels,
    compact,
    distinct_pairs,
    duration_stats,
    expand_ranges,
    result_table,
    same_case,
    sample_std,
    share_of,
    ts_ns,
    waiting_ns,
)

__all__ = ["directly_follows", "eventually_follows", "temporal_profile", "transition_times"]


@piece
def directly_follows(log: EventLog, /) -> Table:
    """Describe every directly-follows relation of the log.

    The tabular sibling of :meth:`DFG.from_log`, with more statistics and the same numbers.

    **The duration of an arrow is the time between its two activities**: with start
    timestamps from the completion of ``source`` to the start of ``target`` (the waiting
    time; overlapping work counts as zero), without them from completion to completion,
    which then includes the work on ``target``. :func:`bottlenecks` ranks the same numbers.

    Returns
    -------
    Table
        ``source``, ``target``, ``frequency`` (occurrences), ``share`` (of all direct
        successions), ``cases`` (with at least one occurrence) and, when the log has
        timestamps, ``total_duration``, ``mean_duration``, ``median_duration``,
        ``std_duration`` (sample, ``nan`` for one occurrence), ``min_duration``,
        ``max_duration``, in seconds. Most frequent first, ties by label.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, acbb")
    >>> ia.stats.directly_follows(log)
    source  target  frequency  share  cases
    a       b               2  28.6%      2
    b       c               2  28.6%      2
    a       c               1  14.3%      1
    b       b               1  14.3%      1
    c       b               1  14.3%      1
    [5 rows × 5 columns]
    """
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    at = np.flatnonzero(same_case(log))
    pairs = codes[at] * n + codes[at + 1]
    ids, group = compact(pairs, n * n)
    frequency = np.bincount(group, minlength=ids.shape[0])
    in_cases = distinct_pairs(log.case_index[at], group, max(ids.shape[0], 1))[1]
    labels = activity_labels(log)
    source, target = np.divmod(ids, max(n, 1))
    data: dict[str, Any] = {
        "source": labels[source],
        "target": labels[target],
        "frequency": frequency,
        "share": share_of(frequency, at.shape[0]),
        "cases": np.bincount(in_cases, minlength=ids.shape[0]),
    }
    if log.has_timestamps:
        _, wait = waiting_ns(log, "directly_follows()")
        data |= duration_stats(group, wait[at + 1] / 1e9, ids.shape[0])[2]
    return result_table(data).take(np.argsort(-frequency, kind="stable"))


@piece
def eventually_follows(log: EventLog, /) -> Table:
    """Count in how many cases one activity is eventually followed by another.

    ``source`` is eventually followed by ``target`` in a case if some occurrence of
    ``target`` comes anywhere after some occurrence of ``source``.

    Returns
    -------
    Table
        ``source``, ``target``, ``cases``, ``share`` (of all cases), ``confidence`` (of
        the cases that contain ``source``); most frequent first, ties by label.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.eventually_follows(ia.EventLog.from_text("abc*3, ac")).head(3)
    source  target  cases   share  confidence
    a       c           4  100.0%      100.0%
    a       b           3   75.0%       75.0%
    b       c           3   75.0%      100.0%
    [3 rows × 5 columns]
    """
    n = log.n_activities
    row, code, _, first, last = distinct_pairs(
        log.case_index, log.activity_codes.astype(np.int64), n
    )
    per_case = np.bincount(row, minlength=log.n_cases)
    starts = np.cumsum(per_case) - per_case
    counter = PairCounter(n * n)
    for i, j in expand_ranges(starts[row], per_case[row]):
        follows = first[i] < last[j]
        counter.add(code[i][follows] * n + code[j][follows])
    ids, cases = counter.result()
    source, target = np.divmod(ids, max(n, 1))
    labels = activity_labels(log)
    order = np.argsort(-cases, kind="stable")
    return result_table(
        {
            "source": labels[source],
            "target": labels[target],
            "cases": cases,
            "share": share_of(cases, log.n_cases),
            "confidence": cases / np.bincount(code, minlength=n)[source],
        }
    ).take(order)


@piece
def transition_times(
    log: EventLog, /, *, source: Activities | None = None, target: Activities | None = None
) -> Table:
    """List every single transition with its duration, for looking at distributions.

    The single measurements behind :func:`directly_follows` and :func:`bottlenecks`, so the
    mean of ``duration`` is their ``mean_duration``.

    Parameters
    ----------
    source, target
        Keep only transitions from / to this activity (or any of several). A label that
        does not occur in the log matches nothing and gives an
        :class:`intarsia.MissingActivityWarning`.

    Returns
    -------
    Table
        One row per pair of consecutive events of a case: ``case_id``, ``source``,
        ``target``, ``start`` (completion of the source event), ``end`` (start of the
        target event, or its completion if the start is not known; never before ``start``)
        and ``duration`` (seconds from ``start`` to ``end``), in canonical event order.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> times = ia.stats.transition_times(log, target="pay compensation")
    >>> [ia.humanize_duration(s) for s in times["duration"]]
    ['4h 35m', '2h 15m', '18h 50m']
    """
    _, wait = waiting_ns(log, "transition_times()")
    warn_missing_activities(
        log, (*as_labels(source or ()), *as_labels(target or ())), where="transition_times()"
    )
    keep = same_case(log)
    if source is not None:
        keep = keep & activity_mask(log, source)[:-1]
    if target is not None:
        keep = keep & activity_mask(log, target)[1:]
    at = np.flatnonzero(keep)
    labels, codes = activity_labels(log), log.activity_codes
    completed, gap = log.timestamps[at], wait[at + 1]
    return result_table(
        {
            "case_id": log.case_ids[log.case_index[at]],
            "source": labels[codes[at]],
            "target": labels[codes[at + 1]],
            "start": completed,
            "end": completed + gap.view("timedelta64[ns]"),
            "duration": gap / 1e9,
        }
    )


@piece
def temporal_profile(log: EventLog, /, *, max_distance: int | None = None) -> Table:
    """Compute the mean and spread of the time between every ordered activity pair.

    Every pair of events of a case, not only neighbours, contributes one measurement: the
    seconds from the timestamp (completion) of the earlier to that of the later one, also
    when the log has start timestamps. The result is the *temporal profile* of
    Stertz, Mangler and Rinderle-Ma, "Temporal Conformance Checking at Runtime based on
    Time-infused Process Models" (2020), used to spot cases with unusual timing.

    Parameters
    ----------
    max_distance
        Only compare events at most this many steps apart. The work grows with the square
        of the case length, so set this for logs with cases of thousands of events.

    Returns
    -------
    Table
        ``source``, ``target``, ``pairs`` (of events measured), ``mean_duration`` and
        ``std_duration`` (sample standard deviation, ``nan`` for one measurement), in
        seconds, sorted by source and target.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb", start="2024-01-01", step="1min")
    >>> ia.stats.temporal_profile(log)
    source  target  pairs  mean_duration  std_duration
    a       b           2         1m 30s           42s
    a       c           2         1m 30s           42s
    b       c           1             1m             –
    c       b           1             1m             –
    [4 rows × 5 columns]
    """
    if max_distance is not None:
        check_range(max_distance, "max_distance", low=1, integer=True, where="temporal_profile()")
    ts = ts_ns(log, "temporal_profile()")
    n = log.n_activities
    size = n * n
    codes = log.activity_codes.astype(np.int64)
    events = np.arange(log.n_events, dtype=np.int64)
    later = log.offsets[1:][log.case_index] - events - 1
    if max_distance is not None:
        later = np.minimum(later, min(max_distance, log.n_events))
    parts: list[tuple[NDArray[Any], ...]] = []
    for i, j in expand_ranges(events + 1, later):
        ids, group = compact(codes[i] * n + codes[j], size)
        seconds = (ts[j] - ts[i]) / 1e9
        count = np.bincount(group)
        mean = np.bincount(group, weights=seconds) / count
        parts.append((ids, count, mean, np.bincount(group, weights=(seconds - mean[group]) ** 2)))
    if parts:  # merge the chunks (sums of squares shift by n * (chunk mean - mean)^2)
        keys, counts, means, squares = (np.concatenate(p) for p in zip(*parts, strict=True))
        ids, group = compact(keys, size)
        count = np.bincount(group, weights=counts).astype(np.int64)
        mean = np.bincount(group, weights=counts * means) / count
        spread = np.bincount(group, weights=squares + counts * (means - mean[group]) ** 2)
    else:
        ids = count = np.empty(0, dtype=np.int64)
        mean = spread = np.empty(0, dtype=np.float64)
    source, target = np.divmod(ids, max(n, 1))
    labels = activity_labels(log)
    return result_table(
        {
            "source": labels[source],
            "target": labels[target],
            "pairs": count,
            "mean_duration": mean,
            "std_duration": sample_std(spread, count),
        }
    )
