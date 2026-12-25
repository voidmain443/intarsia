"""Process order: where an activity typically sits between the start and the end of a case.

A process map is drawn in this order. Steps that go against it are rework and are drawn
as such, however often they happen (internal).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from intarsia.core import EventLog

__all__ = ["merge_orders", "order_from_graph", "order_from_log"]

Edge = tuple[str, str]
_DIGITS = 9
_MAX_CASES = 4000
_MAX_SOLVE = 250


def order_from_log(log: EventLog, keep: Iterable[str] | None = None) -> dict[str, float]:
    """Where every activity comes in its cases, judged by first occurrences.

    For two activities that occur in the same case, the one that occurs first precedes the
    other. The position of an activity is the mean share of cases in which the others
    precede it: 0 for an activity that always comes first, 1 for one that always comes
    last. Only first occurrences count, so an activity that starts a rework loop comes
    after everything a case does before it loops, and the loop itself does not pull the
    repeated activities toward the end.

    Parameters
    ----------
    log
        The event log.
    keep
        Restrict the result to these activities (the others are ignored).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot._order import order_from_log
    >>> order_from_log(ia.EventLog.from_text("abcd*3, abcbcd"))
    {'a': 0.0, 'b': 0.333333333, 'c': 0.666666667, 'd': 1.0}
    """
    names = list(log.activities)
    if log.n_events == 0:
        return {}
    wanted = set(names) if keep is None else set(keep)
    column = np.full(len(names), -1, dtype=np.int64)
    kept = [i for i, name in enumerate(names) if name in wanted]
    column[kept] = np.arange(len(kept))
    k = len(kept)
    if k == 0:
        return {}
    codes = column[log.activity_codes.astype(np.int64)]
    offsets = np.asarray(log.offsets, dtype=np.int64)
    case = np.asarray(log.case_index, dtype=np.int64)
    n_cases = len(offsets) - 1
    if n_cases > _MAX_CASES:  # an estimate from evenly spread cases is enough
        chosen = np.unique(np.linspace(0, n_cases - 1, _MAX_CASES).astype(np.int64))
        renumber = np.full(n_cases, -1, dtype=np.int64)
        renumber[chosen] = np.arange(len(chosen))
        case = renumber[case]
        n_cases = len(chosen)
    use = (codes >= 0) & (case >= 0)
    index = np.arange(log.n_events, dtype=np.int64)
    first = np.full((n_cases, k), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, (case[use], codes[use]), index[use])
    present = first < np.iinfo(np.int64).max
    position = np.zeros(k)
    for a in range(k):
        rows = present[:, a]
        if not rows.any():
            continue
        others = first[rows]
        together = present[rows].sum(axis=0).astype(float)
        earlier = (others < others[:, [a]]).sum(axis=0).astype(float)
        together[a] = 0.0
        seen = together > 0
        position[a] = float((earlier[seen] / together[seen]).mean()) if seen.any() else 0.5
    return {names[i]: round(float(position[c]), _DIGITS) for c, i in enumerate(kept)}


def order_from_graph(
    activities: Iterable[str],
    edges: Mapping[Edge, float],
    starts: Mapping[str, float],
    ends: Mapping[str, float],
) -> dict[str, float] | None:
    """The same measure estimated from a directly-follows graph alone.

    The graph is read as a Markov chain that starts in the start activities and leaves
    through the end activities. For two activities ``a`` and ``b``, the chance that a case
    reaches ``a`` first and ``b`` later is compared with the chance of the opposite; the
    position of an activity is the mean share with which the others precede it. So start
    activities come first, an optional step comes before the activity it leads to even
    when most cases skip it, and an activity that opens a rework loop comes after what
    the loop repeats. Returns ``None`` when the graph has no start activities or is too
    large for the computation; the layout then orients the graph by its weights alone.

    Examples
    --------
    >>> from intarsia.plot._order import order_from_graph
    >>> edges = {("a", "b"): 9.0, ("b", "c"): 10.0, ("c", "b"): 1.0, ("c", "d"): 9.0}
    >>> order_from_graph("abcd", edges, {"a": 9.0}, {"d": 9.0})
    {'a': 0.0, 'b': 0.333333333, 'c': 0.666666667, 'd': 1.0}
    """
    names = list(activities)
    n = len(names)
    if n == 0:
        return {}
    if n > _MAX_SOLVE:
        return None
    index = {name: i for i, name in enumerate(names)}
    flow = np.zeros((n, n))
    for (a, b), weight in edges.items():
        if a in index and b in index and weight > 0 and np.isfinite(weight):
            flow[index[a], index[b]] += weight
    last = np.array([max(float(ends.get(name, 0.0)), 0.0) for name in names])
    begin = np.array([max(float(starts.get(name, 0.0)), 0.0) for name in names])
    if begin.sum() <= 0:
        return None
    begin = begin / begin.sum()
    total = flow.sum(axis=1) + last
    chain = np.divide(flow, total[:, None], out=np.zeros_like(flow), where=total[:, None] > 0)
    # reach[a, b]: probability that a case now at a gets to b (later or never)
    reach = np.zeros((n, n))
    for v in range(n):
        rest = np.arange(n) != v
        if n == 1:
            break
        try:
            reach[rest, v] = np.linalg.solve(
                np.eye(n - 1) - chain[np.ix_(rest, rest)], chain[rest, v]
            )
        except np.linalg.LinAlgError:
            return None
    if not np.all(np.isfinite(reach)):
        return None
    reach = np.clip(reach, 0.0, 1.0)
    ever = begin + begin @ reach  # probability that a case gets to the activity at all
    # first[a, b]: probability that a case gets to a before it gets to b
    both = 1.0 - reach * reach.T
    first = np.divide(
        ever[:, None] - ever[None, :] * reach.T, both, out=np.zeros((n, n)), where=both > 1e-12
    )
    first = np.clip(first, 0.0, 1.0)
    then = first * reach  # a first, b later
    pair = then + then.T
    share = np.divide(then, pair, out=np.full((n, n), np.nan), where=pair > 1e-12)
    np.fill_diagonal(share, np.nan)
    out: dict[str, float] = {}
    for at, name in enumerate(names):
        column = share[:, at]
        known = column[np.isfinite(column)]
        if ever[at] <= 1e-12:
            out[name] = 1.0  # never reached from a start: after everything else
        else:
            out[name] = float(known.mean()) if known.size else 0.5
    return {name: round(out[name], _DIGITS) for name in names}


def merge_orders(
    parts: Iterable[tuple[Mapping[str, float] | None, Mapping[str, float]]],
) -> dict[str, float] | None:
    """One order for several processes: the mean of their orders, weighted by frequency."""
    total: dict[str, float] = {}
    weight: dict[str, float] = {}
    for order, counts in parts:
        if order is None:
            return None
        for name, value in order.items():
            w = max(float(counts.get(name, 0.0)), 1e-9)
            total[name] = total.get(name, 0.0) + value * w
            weight[name] = weight.get(name, 0.0) + w
    return {name: round(total[name] / weight[name], _DIGITS) for name in total}
