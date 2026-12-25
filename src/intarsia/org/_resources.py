"""Organizational mining: what resources do and how they work together."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SHARE,
    EventLog,
    SchemaError,
    Table,
    check_choice,
    check_range,
    factorize,
    normalize_activities,
    piece,
)
from intarsia.stats.toolkit import (
    PairCounter,
    activity_labels,
    begin_ns,
    distinct_pairs,
    expand_ranges,
    result_table,
    same_case,
    share_of,
    ts_ns,
)

__all__ = [
    "handover_matrix",
    "handover_of_work",
    "resource_activity_matrix",
    "resource_summary",
    "resource_workload",
    "roles",
    "working_together",
]

_MAX_RESOURCES = 5_000


def _resources(log: EventLog, needed_for: str) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Sorted resource names and one code per event (``-1`` where the resource is missing)."""
    column = log.roles.require("resource", needed_for=needed_for)
    uniques, codes = factorize(log[column])
    names, remap = normalize_activities(uniques)  # str labels in sorted order
    return np.asarray(names, dtype=str), remap[codes]


def _wide(
    first: str, rows: NDArray[Any], names: NDArray[np.str_], cells: NDArray[Any], unit: str
) -> Table:
    """A matrix as a table: a label column, then one column of ``unit`` per name."""
    if first in names:
        raise SchemaError(
            f"{first!r} is both the name of the label column and a value in the log; rename the "
            "value to build this matrix"
        )
    columns = {name: cells[:, j] for j, name in enumerate(names.tolist())}
    return Table({first: rows, **columns}, units=dict.fromkeys(columns, unit))


# ---------------------------------------------------------------------- collaboration


def _handovers(
    log: EventLog, needed_for: str, include_self: bool
) -> tuple[NDArray[np.str_], NDArray[np.int64], NDArray[np.int64]]:
    """Resource names, ``source * n + target`` per handover, and where it happens."""
    names, codes = _resources(log, needed_for)
    valid = same_case(log) & (codes[1:] >= 0) & (codes[:-1] >= 0)
    if not include_self:
        valid &= codes[1:] != codes[:-1]
    at = np.flatnonzero(valid)
    return names, codes[at] * names.shape[0] + codes[at + 1], at


@piece
def handover_of_work(log: EventLog, /, *, include_self: bool = False) -> Table:
    """Count how often work passes directly from one resource to another.

    A handover happens between two consecutive events of a case. Pairs in which a resource
    is missing are ignored.

    Parameters
    ----------
    include_self
        Also count consecutive events of the same resource.

    Returns
    -------
    Table
        ``source``, ``target``, ``frequency``, ``share`` (of all counted handovers), ``cases``
        (in which it happens); most frequent first, ties by name.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    See Also
    --------
    handover_matrix : the same counts as a matrix.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.org.handover_of_work(ia.datasets.request_handling()).head(3)
    source  target  frequency  share  cases
    Hana    Dami            6  18.2%      6
    Sora    Hana            5  15.2%      4
    Jun     Hana            3   9.1%      3
    [3 rows × 5 columns]
    """
    names, keys, at = _handovers(log, "handover_of_work()", include_self)
    n = max(names.shape[0], 1)
    # Distinct (case, pair) combinations, then grouped by pair.
    ids, group = np.unique(keys, return_inverse=True)
    group = np.asarray(group, dtype=np.int64).ravel()
    count = np.bincount(group, minlength=ids.shape[0])
    pairs = distinct_pairs(log.case_index[at], group, max(ids.shape[0], 1))[1]
    source, target = np.divmod(ids, n)
    return result_table(
        {
            "source": names[source],
            "target": names[target],
            "frequency": count,
            "share": share_of(count, keys.shape[0]),
            "cases": np.bincount(pairs, minlength=ids.shape[0]),
        }
    ).take(np.argsort(-count, kind="stable"))


@piece
def handover_matrix(log: EventLog, /, *, include_self: bool = False) -> Table:
    """Arrange the handovers of :func:`handover_of_work` as a square matrix.

    Parameters
    ----------
    include_self
        Also count consecutive events of the same resource (the diagonal).

    Returns
    -------
    Table
        A column ``source``, then one column of counts per receiving resource. Rows and
        columns list all resources in the same sorted order.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_columns(
    ...     {"case_id": [1, 1, 1], "activity": ["a", "b", "c"], "resource": ["Mina", "Jun", "Jun"]}
    ... )
    >>> ia.org.handover_matrix(log, include_self=True)
    source  Jun  Mina
    Jun       1     0
    Mina      1     0
    [2 rows × 3 columns]
    """
    names, keys, _ = _handovers(log, "handover_matrix()", include_self)
    n = _bounded(names, "handover_matrix()")
    return _wide("source", names, names, np.bincount(keys, minlength=n * n).reshape(n, n), COUNT)


def _bounded(names: NDArray[np.str_], what: str) -> int:
    n = int(names.shape[0])
    if n > _MAX_RESOURCES:
        raise SchemaError(
            f"{what} supports up to {_MAX_RESOURCES:,} resources, this log has {n:,}. Keep the "
            "most active ones first, or give the resource role to a team column."
        )
    return n


@piece
def working_together(log: EventLog, /) -> Table:
    """Count in how many cases two resources both take part.

    Returns
    -------
    Table
        One row per unordered pair: ``resource_a``, ``resource_b`` (in sorted order),
        ``cases`` they share, ``share`` (of all cases) and ``jaccard`` (shared cases over
        cases with either of them); most cases first, ties by name. Pairs that never meet
        are left out.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.org.working_together(ia.datasets.request_handling()).head(2)
    resource_a  resource_b  cases   share  jaccard
    Dami        Hana            6  100.0%   100.0%
    Dami        Sora            6  100.0%   100.0%
    [2 rows × 5 columns]
    """
    names, codes = _resources(log, "working_together()")
    n = max(names.shape[0], 1)
    known = codes >= 0
    row, who, _, _, _ = distinct_pairs(log.case_index[known], codes[known], n)
    ends = np.cumsum(np.bincount(row, minlength=log.n_cases))[row]
    at = np.arange(row.shape[0], dtype=np.int64)
    counter = PairCounter(n * n)
    for i, j in expand_ranges(at + 1, ends - at - 1):
        counter.add(who[i] * n + who[j])
    ids, cases = counter.result()
    a, b = np.divmod(ids, n)
    per_resource = np.bincount(who, minlength=n)
    return result_table(
        {
            "resource_a": names[a],
            "resource_b": names[b],
            "cases": cases,
            "share": share_of(cases, log.n_cases),
            "jaccard": cases / (per_resource[a] + per_resource[b] - cases),
        }
    ).take(np.argsort(-cases, kind="stable"))


# ---------------------------------------------------------------------- profiles


def _profiles(log: EventLog, needed_for: str) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Resource names and the resource x activity count matrix."""
    names, codes = _resources(log, needed_for)
    known = codes >= 0
    m = log.n_activities
    keys = codes[known] * m + log.activity_codes[known]
    return names, np.bincount(keys, minlength=names.shape[0] * m).reshape(names.shape[0], m)


@piece
def resource_activity_matrix(
    log: EventLog, /, *, normalize: Literal["resource", "activity"] | None = None
) -> Table:
    """Cross-tabulate who does what.

    Parameters
    ----------
    normalize
        ``None`` for event counts, ``"resource"`` for shares of each resource's events
        (rows sum to 1), ``"activity"`` for shares of each activity's events (columns sum
        to 1, or 0 for an activity that never has a resource).

    Returns
    -------
    Table
        A column ``resource``, then one column per activity, both in sorted order.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> matrix = ia.org.resource_activity_matrix(ia.datasets.request_handling())
    >>> matrix.select("resource", "decide", "reinitiate request").row(1)
    {'resource': 'Hana', 'decide': 9, 'reinitiate request': 3}
    """
    if normalize is not None:
        check_choice(
            normalize, ("resource", "activity"), "normalize", where="resource_activity_matrix()"
        )
    names, counts = _profiles(log, "resource_activity_matrix()")
    cells: NDArray[Any] = counts
    if normalize == "resource":
        cells = counts / counts.sum(axis=1, keepdims=True)
    elif normalize == "activity":
        cells = counts / np.maximum(counts.sum(axis=0, keepdims=True), 1)
    return _wide("resource", names, activity_labels(log), cells, SHARE if normalize else COUNT)


@piece
def resource_summary(log: EventLog, /) -> Table:
    """Describe every resource in one row.

    Returns
    -------
    Table
        ``resource``, ``events``, ``cases``, ``activities`` (distinct), ``main_activity``
        (the most frequent, ties by label), ``main_share`` (its share of the resource's
        events) and, with timestamps, ``first_event`` and ``last_event``; most events
        first, ties by name.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> people = ia.org.resource_summary(ia.datasets.request_handling())
    >>> people.select("resource", "events", "cases", "main_activity", "main_share").head(2)
    resource  events  cases  main_activity  main_share
    Hana          12      6  decide              75.0%
    Sora           9      6  check ticket       100.0%
    [2 rows × 5 columns]
    """
    names, counts = _profiles(log, "resource_summary()")
    _, codes = _resources(log, "resource_summary()")
    n, events = names.shape[0], counts.sum(axis=1)
    known = codes >= 0
    who = distinct_pairs(log.case_index[known], codes[known], max(n, 1))[1]
    main = counts.argmax(axis=1) if n else np.empty(0, dtype=np.int64)
    data: dict[str, Any] = {
        "resource": names,
        "events": events,
        "cases": np.bincount(who, minlength=n),
        "activities": np.count_nonzero(counts, axis=1),
        "main_activity": activity_labels(log)[main],
        "main_share": counts[np.arange(n), main] / events,
    }
    if log.has_timestamps:
        ts = ts_ns(log, "resource_summary()")[known]
        first = np.full(n, np.iinfo(np.int64).max)
        last = np.full(n, np.iinfo(np.int64).min)
        np.minimum.at(first, codes[known], ts)
        np.maximum.at(last, codes[known], ts)
        data["first_event"] = first.view("datetime64[ns]")
        data["last_event"] = last.view("datetime64[ns]")
    return result_table(data).take(np.argsort(-events, kind="stable"))


@piece
def resource_workload(log: EventLog, /) -> Table:
    """Measure how much each resource works.

    Returns
    -------
    Table
        ``resource``, ``events``, ``event_share`` (of the events that have a resource),
        ``cases`` and, when the log has start timestamps, ``service_time`` (seconds, sum
        over the resource's events) and ``busy_time`` (seconds during which the resource
        works on at least one event, so parallel work counts once); most events first,
        ties by name. Events without a start timestamp count as instantaneous.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_records(
    ...     [
    ...         (1, "a", "Mina", "2024-01-01 09:00", "2024-01-01 10:00"),
    ...         (2, "a", "Mina", "2024-01-01 09:30", "2024-01-01 10:30"),
    ...     ],
    ...     columns=["case_id", "activity", "resource", "start_timestamp", "timestamp"],
    ... )
    >>> ia.org.resource_workload(log)
    resource  events  event_share  cases  service_time  busy_time
    Mina           2       100.0%      2            2h     1h 30m
    [1 row × 6 columns]
    """
    names, codes = _resources(log, "resource_workload()")
    n = names.shape[0]
    known = np.flatnonzero(codes >= 0)
    codes = codes[known]
    events = np.bincount(codes, minlength=n)
    who = distinct_pairs(log.case_index[known], codes, max(n, 1))[1]
    data: dict[str, Any] = {
        "resource": names,
        "events": events,
        "event_share": share_of(events, known.shape[0]),
        "cases": np.bincount(who, minlength=n),
    }
    if log.has_start_timestamps:
        begin = begin_ns(log, "resource_workload()")[known]
        end = ts_ns(log, "resource_workload()")[known]
        data["service_time"] = _sums(codes, end - begin, n)
        data["busy_time"] = _sums(*_uncovered(codes, begin, end), n)
    return result_table(data).take(np.argsort(-events, kind="stable"))


def _sums(codes: NDArray[np.int64], ns: NDArray[np.int64], n: int) -> NDArray[np.float64]:
    return np.bincount(codes, weights=ns / 1e9, minlength=n)


def _uncovered(
    codes: NDArray[np.int64], begin: NDArray[np.int64], end: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The part of each interval that no earlier interval of its resource covers."""
    if codes.shape[0] == 0:
        return codes, begin
    order = np.lexsort((begin, codes))
    codes, begin, end = codes[order], begin[order], end[order]
    # Lay the resources out one after the other in time, so one running maximum serves all.
    # Ranks instead of nanoseconds keep the shifted numbers far from overflow.
    points, rank = np.unique(np.concatenate((begin, end)), return_inverse=True)
    rank = np.asarray(rank, dtype=np.int64).ravel()[codes.shape[0] :]
    size = points.shape[0]
    reach = np.maximum.accumulate(rank + codes * size)
    previous = np.concatenate(([-1], reach[:-1]))
    covered = np.where(previous >= codes * size, points[previous % size], begin)
    return codes, np.maximum(end - np.maximum(begin, covered), 0)


# ---------------------------------------------------------------------- roles


@piece
def roles(log: EventLog, /, *, similarity: float = 0.7, n_roles: int | None = None) -> Table:
    """Group resources that do similar work into roles.

    Each resource is described by the shares of its events per activity. Starting from
    one group per resource, the two groups with the highest average cosine similarity are
    merged again and again (average linkage) until no pair is similar enough. The result
    is deterministic and does not depend on the order of the events.

    Parameters
    ----------
    similarity
        Smallest average similarity, between 0 and 1, at which two groups are merged.
        Higher values give more, purer roles.
    n_roles
        Merge down to this number of roles instead, ignoring ``similarity``.

    Returns
    -------
    Table
        One row per resource: ``role`` (0 is the role with the most events),
        ``resource``, ``events`` and ``main_activity`` (the most frequent activity of the
        whole role); sorted by role, then most events first.

    Raises
    ------
    MissingRoleError
        If the log has no resource role.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.org.roles(ia.datasets.request_handling()).tail(4)
    role  resource  events  main_activity
       3  Jun            6  examine casually
       4  Mina           4  register request
       4  Yuri           2  register request
       5  Teo            3  examine thoroughly
    [4 rows × 4 columns]
    """
    check_range(similarity, "similarity", low=0, high=1, where="roles()")
    if n_roles is not None:
        check_range(n_roles, "n_roles", low=1, integer=True, where="roles()")
    names, counts = _profiles(log, "roles()")
    n = _bounded(names, "roles()")
    events = counts.sum(axis=1)
    if n == 0:
        labels = np.empty(0, dtype=str)
        return result_table(
            {"role": events, "resource": names, "events": events, "main_activity": labels}
        )
    group = _average_linkage(counts, similarity, n_roles)
    size = np.bincount(group, weights=events)
    rank = np.empty(size.shape[0], dtype=np.int64)
    rank[np.argsort(-size, kind="stable")] = np.arange(size.shape[0])
    role = rank[group]
    totals = np.zeros((size.shape[0], counts.shape[1]), dtype=np.int64)
    np.add.at(totals, role, counts)
    main = activity_labels(log)[totals.argmax(axis=1)]
    order = np.lexsort((-events, role))
    return result_table(
        {
            "role": role[order],
            "resource": names[order],
            "events": events[order],
            "main_activity": main[role[order]],
        }
    )


def _average_linkage(
    counts: NDArray[np.int64], threshold: float, n_groups: int | None
) -> NDArray[np.int64]:
    """Group rows by average-linkage clustering on cosine similarity.

    Groups are numbered by their first member. Ties merge the pair that comes first.
    """
    n = counts.shape[0]
    unit = counts / np.linalg.norm(counts, axis=1, keepdims=True)
    # Rounding makes equal similarities compare equal, hence ties deterministic.
    score = np.round(unit @ unit.T, 12)
    np.fill_diagonal(score, -np.inf)
    size = np.ones(n)
    member = np.arange(n, dtype=np.int64)
    nearest = score.argmax(axis=1)
    best = score[member, nearest]
    remaining = n
    while remaining > (n_groups or 1):
        i = int(np.argmax(best))
        j = int(nearest[i])
        if n_groups is None and best[i] < threshold - 1e-9:
            break
        i, j = min(i, j), max(i, j)
        merged = np.round((size[i] * score[i] + size[j] * score[j]) / (size[i] + size[j]), 12)
        merged[[i, j]] = -np.inf
        score[i], score[:, i] = merged, merged
        score[j], score[:, j] = -np.inf, -np.inf
        size[i] += size[j]
        member[member == j] = i
        remaining -= 1
        # Only rows that pointed at a changed group, or are now closer to it, need a new
        # nearest neighbour.
        stale = np.flatnonzero((nearest == i) | (nearest == j) | (merged >= best))
        stale = np.union1d(stale, [i, j])
        nearest[stale] = score[stale].argmax(axis=1)
        best[stale] = score[stale, nearest[stale]]
    _, group = np.unique(member, return_inverse=True)
    return np.asarray(group, dtype=np.int64).ravel()
