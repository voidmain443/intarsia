"""The (flexible) heuristics miner of Weijters, van der Aalst, de Medeiros and Ribeiro."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import EmptyLogError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.models.heuristics import HeuristicsNet

__all__ = ["heuristics"]

Edge = tuple[int, int]
Bindings = dict[str, dict[frozenset[str], int]]


def _counts(log: EventLog) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``follows[a, b]`` = number of ``a b``; ``loops[a, b]`` = number of ``a b a``."""
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    case = log.case_index
    same_case = case[1:] == case[:-1]
    follows = np.bincount((codes[:-1] * n + codes[1:])[same_case], minlength=n * n)
    loops = np.zeros(n * n, dtype=np.int64)
    if codes.shape[0] >= 3:
        hit = (case[2:] == case[:-2]) & (codes[2:] == codes[:-2]) & (codes[1:-1] != codes[:-2])
        loops = np.bincount((codes[:-2] * n + codes[1:-1])[hit], minlength=n * n)
    return follows.reshape(n, n).astype(np.int64), loops.reshape(n, n).astype(np.int64)


def _replay(
    log: EventLog,
    edges: set[Edge],
    follows: NDArray[np.int64],
    and_threshold: float,
) -> tuple[Bindings, Bindings]:
    """Observe which successors (predecessors) an activity is actually combined with.

    Inside a trace, an event of ``b`` is linked to the latest earlier event of each of its
    predecessors ``a`` in the dependency graph, unless another ``b`` already occurred in
    between (that one used it up). Of the links of one event, far ones are dropped when
    they are not concurrent enough with the nearer ones (``and_threshold``). The
    activities an event stays linked to form its output and its input binding.
    """
    acts = log.activities
    causes: dict[int, list[int]] = {}
    for a, b in sorted(edges):
        causes.setdefault(b, []).append(a)
    counts: list[list[int]] = follows.tolist()

    def together(x: int, y: int, weight: int) -> bool:
        return bool((counts[x][y] + counts[y][x]) / (weight + 1) >= and_threshold)

    outputs: Bindings = {}
    inputs: Bindings = {}
    code_of = {a: i for i, a in enumerate(acts)}
    for variant, count in log.to_variants().items():
        trace = [code_of[a] for a in variant]
        latest: dict[int, int] = {}
        links_out: dict[int, list[int]] = {}
        for j, b in enumerate(trace):
            previous_b = latest.get(b, -1)
            for a in causes.get(b, ()):
                i = latest.get(a)
                if i is not None and previous_b <= i:
                    links_out.setdefault(i, []).append(j)
            latest[b] = j
        # AND-splits: keep targets (nearest first) that are concurrent with those kept.
        links_in: dict[int, list[int]] = {}
        for i, targets in links_out.items():
            a = trace[i]
            kept: list[int] = []
            for j in targets:  # ascending positions: nearest first
                b = trace[j]
                if all(together(b, trace[k], counts[a][b] + counts[a][trace[k]]) for k in kept):
                    kept.append(j)
                    links_in.setdefault(j, []).append(i)
        # AND-joins: keep sources (nearest first) that are concurrent with those kept.
        final_out: dict[int, set[int]] = {}
        for j, sources in links_in.items():
            b = trace[j]
            kept = []
            for i in sorted(sources, reverse=True):
                a = trace[i]
                if all(together(a, trace[k], counts[a][b] + counts[trace[k]][b]) for k in kept):
                    kept.append(i)
                    final_out.setdefault(i, set()).add(b)
            key = frozenset(acts[trace[i]] for i in kept)
            row = inputs.setdefault(acts[b], {})
            row[key] = row.get(key, 0) + count
        for i, targets_ in final_out.items():
            key = frozenset(acts[b] for b in targets_)
            row = outputs.setdefault(acts[trace[i]], {})
            row[key] = row.get(key, 0) + count
    return inputs, outputs


@piece
def heuristics(
    log: EventLog,
    /,
    *,
    dependency_threshold: float = 0.5,
    and_threshold: float = 0.65,
    loop_one_threshold: float = 0.5,
    loop_two_threshold: float = 0.5,
    min_edge_count: int = 1,
    relative_to_best: float | None = None,
    all_connected: bool = True,
    bindings: bool = True,
) -> HeuristicsNet:
    """Discover a heuristics net: a dependency graph that is robust to noise.

    Instead of asking *whether* ``b`` ever follows ``a``, the heuristics miner asks how
    sure it is that ``a`` causes ``b``. With ``|a > b|`` the number of times ``b`` directly
    follows ``a``::

        dependency(a, b) = (|a > b| - |b > a|) / (|a > b| + |b > a| + 1)      a != b
        dependency(a, a) = |a > a| / (|a > a| + 1)                            length-one loop
        loop2(a, b)      = (|a b a| + |b a b|) / (|a b a| + |b a b| + 1)      length-two loop

    A value near 1 means a clear causal direction with much evidence; noise that runs
    against the main flow gets a negative value and disappears.

    Parameters
    ----------
    log
        The event log.
    dependency_threshold
        An edge between two different activities needs a ``dependency(a, b)`` *above*
        this value. A single stray observation has dependency 0.5, so at the default it
        is never enough on its own.
    and_threshold
        Minimum concurrency for two successors ``b``, ``c`` of ``a`` to form an AND-split,
        measured as ``(|b > c| + |c > b|) / (|a > b| + |a > c| + 1)`` (mirrored for the
        predecessors of an AND-join). Below it they are alternatives. Only affects the
        bindings.
    loop_one_threshold
        A self-loop needs a ``dependency(a, a)`` above this value.
    loop_two_threshold
        A loop of length two needs a ``loop2(a, b)`` above this value; it adds the edges
        ``a -> b`` and ``b -> a``. Not applied to activities that have a self-loop.
    min_edge_count
        Minimum number of observations for an edge accepted through one of the
        thresholds.
    relative_to_best
        If set, an edge must also come within this distance of the strongest dependency
        leaving its source activity. ``None`` disables the check.
    all_connected
        The all-activities-connected heuristic: an activity that got no cause (no
        follower) from the thresholds is connected to its strongest one anyway, unless it
        mostly starts (ends) cases. No activity is left hanging in the middle of nowhere.
    bindings
        Replay the log on the dependency graph to count the split and join patterns: the
        sets of successors (predecessors) each activity was actually combined with.

    Returns
    -------
    HeuristicsNet
        ``edges[(a, b)]`` holds the frequency ``|a > b|`` and the dependency measure that
        the edge was judged by (``loop2`` for an edge that exists because of a loop of
        length two), plus activity counts, start and end activities and, if requested,
        ``input_bindings`` and ``output_bindings``.

    Raises
    ------
    EmptyLogError
        If the log has no cases.

    Notes
    -----
    Long-distance dependencies are not mined. Bindings are observed by replay rather than
    estimated from counts; ``and_threshold`` only decides which co-occurring successors
    are trusted to be concurrent.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.discover.heuristics(ia.datasets.simple("L1"))  # abcd*3, acbd*2, aed
    >>> net
    HeuristicsNet(5 activities · 6 dependencies · 6 cases)
    >>> net.edges["a", "b"]
    HeuristicsEdge(frequency=3, dependency=0.75)
    >>> sorted((sorted(k), n) for k, n in net.output_bindings["a"].items())
    [(['b', 'c'], 5), (['e'], 1)]
    >>> noisy = ia.EventLog.from_text("abcd*50, acbd")  # once, b and c are swapped
    >>> sorted(ia.discover.heuristics(noisy).edges)
    [('a', 'b'), ('b', 'c'), ('c', 'd')]
    >>> len(ia.discover.heuristics(noisy, dependency_threshold=-1).edges)
    6
    """
    for name, value in (
        ("dependency_threshold", dependency_threshold),
        ("loop_one_threshold", loop_one_threshold),
        ("loop_two_threshold", loop_two_threshold),
    ):
        if not -1.0 <= value <= 1.0:
            raise OptionError(f"{name} must lie in [-1, 1], got {value!r}")
    if not 0.0 <= and_threshold <= 1.0:
        raise OptionError(f"and_threshold must lie in [0, 1], got {and_threshold!r}")
    if min_edge_count < 1:
        raise OptionError(f"min_edge_count must be at least 1, got {min_edge_count!r}")
    if log.n_cases == 0:
        raise EmptyLogError(
            "cannot discover a heuristics net from an empty log (0 cases); check the "
            "filters applied before heuristics()"
        )
    acts = log.activities
    n = len(acts)
    codes = log.activity_codes
    follows, loops = _counts(log)
    backward = follows.T
    dependency = (follows - backward) / (follows + backward + 1)
    own = np.diagonal(follows)
    np.fill_diagonal(dependency, own / (own + 1))
    loop2 = (loops + loops.T) / (loops + loops.T + 1)
    seen = follows > 0
    off_diagonal = ~np.eye(n, dtype=bool)

    measure = dependency.copy()  # the value each accepted edge is reported with
    accepted = np.zeros((n, n), dtype=bool)
    # 1. loops of length one
    self_loop = (np.diagonal(dependency) > loop_one_threshold) & (own >= min_edge_count)
    accepted[np.arange(n), np.arange(n)] = self_loop
    # 2. loops of length two (between activities without a self-loop)
    free = ~self_loop
    pair = (
        (loop2 > loop_two_threshold)
        & (loops + loops.T >= min_edge_count)
        & seen
        & seen.T
        & off_diagonal
        & free[:, None]
        & free[None, :]
    )
    accepted |= pair
    measure[pair] = np.maximum(measure[pair], loop2[pair])
    # 3. dependencies above the threshold
    strong = (dependency > dependency_threshold) & (follows >= min_edge_count) & off_diagonal
    if relative_to_best is not None:
        best = np.where(seen & off_diagonal, dependency, -np.inf).max(axis=1, initial=-np.inf)
        strong &= dependency >= best[:, None] - relative_to_best
    accepted |= strong
    # 4. every activity gets a cause and a follower
    if all_connected and n > 1:
        starts = np.bincount(codes[log.offsets[:-1]], minlength=n)
        ends = np.bincount(codes[log.offsets[1:] - 1], minlength=n)
        candidates = seen & off_diagonal
        incoming = np.where(off_diagonal, follows, 0).sum(axis=0)
        outgoing = np.where(off_diagonal, follows, 0).sum(axis=1)
        # strongest dependency first, then most observations, then alphabetical
        score = np.where(candidates, dependency, -np.inf)
        for b in range(n):
            lacks = not (accepted[:, b] & off_diagonal[:, b]).any()
            if lacks and candidates[:, b].any() and starts[b] < incoming[b]:
                a = int(np.lexsort((np.arange(n), -follows[:, b], -score[:, b]))[0])
                accepted[a, b] = True
        for a in range(n):
            lacks = not (accepted[a] & off_diagonal[a]).any()
            if lacks and candidates[a].any() and ends[a] < outgoing[a]:
                b = int(np.lexsort((np.arange(n), -follows[a], -score[a]))[0])
                accepted[a, b] = True

    rows, cols = np.nonzero(accepted)
    chosen = list(zip(rows.tolist(), cols.tolist(), strict=True))
    inputs: Bindings = {}
    outputs: Bindings = {}
    if bindings:
        inputs, outputs = _replay(log, set(chosen), follows, and_threshold)
    graph = _totals(log)
    return HeuristicsNet(
        {
            (acts[a], acts[b]): (int(follows[a, b]), float(np.clip(measure[a, b], -1.0, 1.0)))
            for a, b in chosen
        },
        activities=acts,
        activity_counts=graph[0],
        start_activities=graph[1],
        end_activities=graph[2],
        input_bindings=inputs,
        output_bindings=outputs,
        n_cases=log.n_cases,
    )


def _totals(log: EventLog) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Activity counts, start counts and end counts of a non-empty log."""
    acts = log.activities
    n = len(acts)
    codes = log.activity_codes
    totals = np.bincount(codes, minlength=n).tolist()
    first = np.bincount(codes[log.offsets[:-1]], minlength=n).tolist()
    last = np.bincount(codes[log.offsets[1:] - 1], minlength=n).tolist()
    return (
        dict(zip(acts, totals, strict=True)),
        dict(zip(acts, first, strict=True)),
        dict(zip(acts, last, strict=True)),
    )
