"""Splitting and resampling logs, and the stability of discovered models."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal, TypeAlias

import numpy as np

from intarsia.core import (
    EmptyLogError,
    EventLog,
    OptionError,
    Piece,
    PieceError,
    SchemaError,
    Seed,
    as_rng,
    piece,
)
from intarsia.models import DFG

__all__ = ["bootstrap_logs", "kfold", "stability", "train_test_split"]

Edge: TypeAlias = tuple[str, str]


@piece
def train_test_split(
    log: EventLog,
    /,
    *,
    test: float = 0.2,
    by: Literal["random", "time"] = "random",
    seed: Seed = None,
) -> tuple[EventLog, EventLog]:
    """Split the cases of a log into a training and a test log.

    Parameters
    ----------
    test
        Share of the cases that go to the test log. Both logs get at least one case.
    by
        ``"random"``, or ``"time"``: the cases that started last are the test log, as in
        real use, where a model meets later cases. Cases that start together are ordered
        by case id.
    seed
        Random seed for ``by="random"``.

    Returns
    -------
    tuple of EventLog
        ``(train, test)``.

    Notes
    -----
    Splitting by time compares *start* times. Training cases may still be running when the
    first test case starts.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import train_test_split
    >>> log = ia.EventLog.from_text("abc*10")
    >>> [part.n_cases for part in train_test_split(log, test=0.3, seed=1)]
    [7, 3]
    """
    if not 0 < test < 1:
        raise OptionError(f"test must be a share between 0 and 1, got {test!r}")
    if log.n_cases < 2:
        raise EmptyLogError(f"splitting needs at least two cases, the log has {log.n_cases}")
    n_test = min(max(round(test * log.n_cases), 1), log.n_cases - 1)
    if by == "random":
        order = as_rng(seed).permutation(log.n_cases)
    elif by == "time":
        column = log.roles.require("timestamp", needed_for="train_test_split(by='time')")
        order = np.argsort(log[column][log.offsets[:-1]], kind="stable")
    else:
        raise OptionError(f"by must be 'random' or 'time', got {by!r}")
    return log.take_cases(order[:-n_test]), log.take_cases(order[-n_test:])


@piece
def kfold(log: EventLog, /, *, k: int = 5, seed: Seed = None) -> list[tuple[EventLog, EventLog]]:
    """Split the cases into ``k`` folds for cross-validation.

    Returns
    -------
    list of tuple
        ``k`` pairs ``(train, test)``. Every case is in exactly one test log, and test
        sizes differ by at most one case.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import kfold
    >>> folds = kfold(ia.EventLog.from_text("abc*10"), k=3, seed=1)
    >>> [(train.n_cases, test.n_cases) for train, test in folds]
    [(6, 4), (7, 3), (7, 3)]
    """
    if k < 2:
        raise OptionError(f"k must be at least 2, got {k!r}")
    if log.n_cases < k:
        raise EmptyLogError(f"{k} folds need at least {k} cases, the log has {log.n_cases}")
    parts = np.array_split(as_rng(seed).permutation(log.n_cases), k)
    return [
        (
            log.take_cases(np.concatenate([p for j, p in enumerate(parts) if j != i])),
            log.take_cases(part),
        )
        for i, part in enumerate(parts)
    ]


@piece
def bootstrap_logs(log: EventLog, /, *, n: int = 100, seed: Seed = None) -> Iterator[EventLog]:
    """Yield ``n`` bootstrap samples of a log: as many cases, drawn with replacement.

    Cases get fresh ids ``0, 1, 2, ...`` because one may appear several times. The samples
    are made one at a time, so they never fill the memory.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import bootstrap_logs
    >>> log = ia.EventLog.from_text("abc*8, ac*2")
    >>> [sample.to_variants().get(("a", "c"), 0) for sample in bootstrap_logs(log, n=5, seed=0)]
    [3, 1, 2, 1, 1]
    """
    if n < 1:
        raise OptionError(f"n must be at least 1, got {n!r}")
    streams = as_rng(seed).spawn(n)
    return (log.sample(log.n_cases, replace=True, seed=stream) for stream in streams)


def _relations(model: Any) -> tuple[set[Edge], set[str]]:
    """Directly-follows pairs and activities of any model."""
    edges = getattr(model, "edges", None)
    if edges is None:
        from intarsia.discover import footprints

        try:
            model = footprints(model)
        except PieceError:
            raise PieceError(
                f"cannot read edges off a {type(model).__name__}; pass edges=, a function that "
                "returns the (source, target) pairs of a model"
            ) from None
        edges = model.directly_follows
    return set(edges), set(model.activities)


@piece
def stability(
    log: EventLog,
    /,
    *,
    discover: Piece[EventLog, Any] | Callable[[EventLog], Any] = DFG.from_log,
    n: int = 100,
    edges: Callable[[Any], Iterable[Edge]] | None = None,
    seed: Seed = None,
) -> DFG:
    """Tell which parts of a discovered model would survive a different sample of cases.

    Runs the discovery on ``n`` bootstrap samples of the log and counts how often each edge
    and activity appears in the model.

    Parameters
    ----------
    discover
        A piece from a log to a model: a :class:`DFG` or heuristics net, or a process tree
        or Petri net (whose directly-follows pairs are then compared). Use something that
        simplifies, such as ``filters.top_variants(k=5) | discover.dfg()``; the default,
        the complete directly-follows graph, only loses rare edges.
    n
        Number of bootstrap samples.
    edges
        For other models: a function that returns the ``(source, target)`` pairs. The
        activities are then those mentioned by the pairs.
    seed
        Random seed.

    Returns
    -------
    DFG
        The directly-follows graph of the whole log with the layers ``stability`` (share of
        samples with the element, 0 to 1) and ``in_model`` (1.0 if the model of the whole
        log has it) on edges and activities. Edges a model allows but the log never shows
        appear in the layers only.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import stability
    >>> log = ia.EventLog.from_text("abc*50, acb*48, ac*2")
    >>> flow = ia.filters.top_variants(k=1) | ia.as_piece(ia.DFG.from_log)
    >>> found = stability(log, discover=flow, n=200, seed=1)
    >>> found.edge_metrics["stability"]["a", "b"], found.edge_metrics["in_model"]["a", "b"]
    (0.575, 1.0)
    """
    if n < 1:
        raise OptionError(f"n must be at least 1, got {n!r}")
    if log.n_cases == 0:
        raise EmptyLogError("stability() needs a log with cases")

    def read(model: Any) -> tuple[set[Edge], set[str]]:
        if edges is None:
            return _relations(model)
        pairs = {(str(a), str(b)) for a, b in edges(model)}
        return pairs, {a for pair in pairs for a in pair}

    reference = read(discover(log))
    totals: tuple[dict[Edge, int], dict[str, int]] = ({}, {})
    for sample in bootstrap_logs(log, n=n, seed=seed):
        pairs, names = read(discover(sample))
        for pair in pairs:
            totals[0][pair] = totals[0].get(pair, 0) + 1
        for name in names:
            totals[1][name] = totals[1].get(name, 0) + 1
    graph = DFG.from_log(log)
    all_edges = sorted({*graph.edges, *reference[0], *totals[0]})
    nodes = sorted({*graph.activities, *reference[1], *totals[1]})
    if len(nodes) > len(graph.activities):
        extra = sorted(set(nodes) - set(graph.activities))
        raise SchemaError(f"the discovered model has activities the log lacks: {extra}")
    return (
        graph.with_edge_metric("stability", {e: totals[0].get(e, 0) / n for e in all_edges})
        .with_edge_metric("in_model", {e: float(e in reference[0]) for e in all_edges})
        .with_node_metric("stability", {a: totals[1].get(a, 0) / n for a in nodes})
        .with_node_metric("in_model", {a: float(a in reference[1]) for a in nodes})
    )
