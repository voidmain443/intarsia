"""Directly-follows graphs: the plain one and the simplified process map."""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping

import numpy as np

from intarsia.core.errors import OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.models.dfg import DFG

__all__ = ["dfg", "process_map"]

Edge = tuple[str, str]
_DURATION_LAYERS = ("mean_duration", "median_duration", "min_duration", "max_duration")
_SERVICE_LAYERS = (
    "mean_service_time",
    "median_service_time",
    "min_service_time",
    "max_service_time",
)


def _share(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise OptionError(f"{name} must be a share between 0 and 1, got {value!r}")
    return value


@piece
def dfg(log: EventLog, /, *, case_frequency: bool = False, durations: bool = True) -> DFG:
    """Discover the directly-follows graph of an event log.

    An edge ``(a, b)`` counts how often an event of ``b`` comes right after an event of
    ``a`` in the same case. This is :meth:`DFG.from_log <intarsia.models.DFG.from_log>` as a
    piece, plus optional metric layers.

    Parameters
    ----------
    log
        The event log. An empty log gives an empty graph.
    case_frequency
        Add the layer ``"case_frequency"`` to edges and to activities: the number of
        *cases* in which the edge (the activity) occurs at least once. Unlike the plain
        frequency it is not inflated by loops.
    durations
        Keep the time layers that a log with timestamps provides, in seconds: on the
        edges ``mean_duration``, ``median_duration``, ``min_duration`` and
        ``max_duration``, the time between the two activities, and, for a log with start
        timestamps, on the activities ``mean_service_time``, ``median_service_time``,
        ``min_service_time`` and ``max_service_time``. With start timestamps the time on
        an edge runs from the completion of the first activity to the start of the next
        (the wait; overlapping activities count as 0); without them from completion to
        completion, which includes the work on the second activity. See
        :meth:`DFG.from_log <intarsia.models.DFG.from_log>`. A log without timestamps never
        has these layers.

    Returns
    -------
    DFG
        Edge frequencies, start and end activities, activity counts and the requested
        metric layers.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abab, ab, ac", start="2024-01-01", step="1h")
    >>> graph = log | ia.discover.dfg(case_frequency=True)
    >>> graph
    DFG(3 activities · 3 edges · 3 cases)
    >>> graph.edges["a", "b"], graph.edge_metrics["case_frequency"]["a", "b"]
    (3, 2.0)
    >>> graph.edge_metrics["mean_duration"]["a", "b"], graph.node_metrics["case_frequency"]["a"]
    (3600.0, 3.0)
    >>> sorted(ia.discover.dfg(log, durations=False).edge_metrics)
    []

    With start timestamps the time on an arrow is the wait between the two activities,
    and the activities carry their own service time:

    >>> timed = ia.EventLog.from_records(
    ...     [
    ...         {
    ...             "case": 1,
    ...             "activity": "a",
    ...             "start": "2024-01-01 09:00",
    ...             "end": "2024-01-01 09:30",
    ...         },
    ...         {
    ...             "case": 1,
    ...             "activity": "b",
    ...             "start": "2024-01-01 10:00",
    ...             "end": "2024-01-01 12:00",
    ...         },
    ...     ],
    ...     case="case",
    ...     activity="activity",
    ...     timestamp="end",
    ...     start_timestamp="start",
    ... )
    >>> graph = ia.discover.dfg(timed)
    >>> graph.edge_metrics["mean_duration"]["a", "b"], graph.node_metrics["mean_service_time"]["b"]
    (1800.0, 7200.0)
    """
    graph = DFG.from_log(log)
    edge_layers = {
        name: layer
        for name, layer in graph.edge_metrics.items()
        if durations or name not in _DURATION_LAYERS
    }
    node_layers: dict[str, Mapping[str, float]] = {
        name: layer
        for name, layer in graph.node_metrics.items()
        if durations or name not in _SERVICE_LAYERS
    }
    if case_frequency and log.n_events:
        acts = log.activities
        n = len(acts)
        codes = log.activity_codes.astype(np.int64)
        case = log.case_index
        same_case = case[1:] == case[:-1]
        pairs = (codes[:-1] * n + codes[1:])[same_case]
        distinct = np.unique(case[1:][same_case] * (n * n) + pairs) % (n * n)
        keys, counts = np.unique(distinct, return_counts=True)
        edge_layers["case_frequency"] = {
            (acts[key // n], acts[key % n]): float(count)
            for key, count in zip(keys.tolist(), counts.tolist(), strict=True)
        }
        per_activity = np.bincount(np.unique(case * n + codes) % n, minlength=n)
        node_layers["case_frequency"] = {
            a: float(count) for a, count in zip(acts, per_activity.tolist(), strict=True)
        }
    elif case_frequency:
        edge_layers["case_frequency"] = {}
        node_layers["case_frequency"] = {}
    return DFG(
        graph.edges,
        activities=graph.activities,
        start_activities=graph.start_activities,
        end_activities=graph.end_activities,
        activity_counts=graph.activity_counts,
        n_cases=graph.n_cases,
        edge_metrics=edge_layers,
        node_metrics=node_layers,
        meta=graph.meta,
    )


Arrow = tuple[str, str, int]  # source, target, kind: 0 start arrow, 1 edge, 2 end arrow


def _connect(
    arrows: Mapping[Arrow, int], shown: set[Arrow], n_activities: int, *, backwards: bool
) -> None:
    """Add to ``shown`` the strongest arrows that tie every activity to the start (the end).

    Starting from the start of the process (its end when ``backwards``), activities are
    reached along the arrows already shown. Whenever none of those leads further, the
    most frequent hidden arrow from a reached activity to an unreached one is shown as
    well, until every activity is reached.
    """
    root_kind = 2 if backwards else 0
    leaving: dict[str, list[tuple[int, int, Arrow]]] = {}
    heap: list[tuple[int, int, Arrow]] = []
    for arrow, frequency in arrows.items():
        source, target, kind = arrow
        item = (0 if arrow in shown else 1, -frequency, arrow)
        if kind == root_kind:
            heap.append(item)
        elif kind == 1:
            leaving.setdefault(target if backwards else source, []).append(item)
    heapq.heapify(heap)
    reached: set[str] = set()
    while heap and len(reached) < n_activities:
        _, _, arrow = heapq.heappop(heap)
        activity = arrow[0] if backwards else arrow[1]
        if activity in reached:
            continue
        reached.add(activity)
        shown.add(arrow)
        for item in leaving.get(activity, ()):
            if (item[2][0] if backwards else item[2][1]) not in reached:
                heapq.heappush(heap, item)


@piece
def process_map(log: EventLog, /, *, activities: float = 1.0, paths: float = 1.0) -> DFG:
    """Discover a simplified directly-follows graph, as process mining tools draw it.

    Two sliders decide how much detail the map keeps:

    1. **activities**: the events of the least frequent activities are removed from the
       log, and the graph is computed on what remains. A path that led through a removed
       activity therefore still shows, as a direct edge between its neighbours.
    2. **paths**: of the arrows of that graph, the most frequent ones are kept. The arrows
       are its edges, the arrows from the start of the process to the activities that
       cases begin with, and those from the activities that cases end with to the end;
       all are ranked together by how often they were taken.

    The rule for the arrows: **the most frequent arrows come first, and an arrow that is
    less frequent than a hidden one is shown only because an activity would otherwise be
    cut off.** Every activity of the map stays on a way from the start to the end: where
    the most frequent arrows alone do not reach an activity (or do not lead on from it),
    the most frequent arrow that does is shown as well. Start and end arrows follow the
    same rule, so a start that one case in a thousand took disappears like any other rare
    arrow.

    Parameters
    ----------
    log
        The event log. An empty log gives an empty graph.
    activities
        Share of the distinct activities to keep, most frequent first (ties: alphabetical);
        at least one is kept. ``1.0`` keeps all.
    paths
        Share of the arrows (edges, start arrows and end arrows) to keep, most frequent
        first (ties: alphabetical). The arrows that only keep the map connected come on
        top of this share, so ``0.0`` gives the backbone: the strongest arrows that still
        connect everything.

    Returns
    -------
    DFG
        The simplified graph. Counts are those of the log after step 1, so the frequency
        of a kept edge is exact. What was removed is recorded in two metric layers:
        ``node_metrics["event_share"]`` is each kept activity's share of all events of the
        original log, and ``edge_metrics["path_share"]`` is each kept edge's share of all
        directly-follows steps left after step 1. One minus the sum of a layer is the
        share that the map hides.

        The start and end activities of the result are those whose start or end arrow
        is shown, with their frequencies; ``n_cases`` is the number of cases of the log.
        Layers that describe activities (``mean_service_time`` and the like, for a log
        with start timestamps) are kept for the activities of the map.

        ``meta["simplified"]`` summarizes the same for captions and reports: the two
        thresholds (``activities``, ``paths``), how many activities and arrows there were
        and how many are shown (``n_activities``, ``n_activities_shown``, ``n_paths``,
        ``n_paths_shown``; paths are the arrows left after step 1, start and end arrows
        included), and the shares ``activities_shown``, ``paths_shown``, ``events_shown``
        (events of the log that belong to a shown activity) and ``steps_shown``
        (directly-follows steps that run along a shown edge).

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    >>> full = ia.discover.process_map(log)
    >>> simple = log | ia.discover.process_map(activities=0.8, paths=0.5)
    >>> full.n_edges, simple.activities, sorted(simple.edges)
    (9, ('a', 'b', 'c', 'd'), [('a', 'b'), ('b', 'c'), ('c', 'd')])
    >>> round(1 - sum(simple.node_metrics["event_share"].values()), 3)  # hidden events
    0.02
    >>> round(1 - sum(simple.edge_metrics["path_share"].values()), 3)  # hidden steps
    0.311
    >>> shown = simple.meta["simplified"]
    >>> f"{shown['activities_shown']:.0%} of activities, {shown['paths_shown']:.0%} of paths"
    '80% of activities, 56% of paths'
    """
    activities = _share(activities, "activities")
    paths = _share(paths, "paths")
    n = log.n_activities
    codes = log.activity_codes
    counts = np.bincount(codes, minlength=n)
    keep_n = min(n, max(1, math.ceil(activities * n - 1e-9)))
    kept_log = log
    if keep_n < n:
        ranked = np.lexsort((np.arange(n), -counts))  # most frequent first, then by label
        keep = np.zeros(n, dtype=bool)
        keep[ranked[:keep_n]] = True
        kept_log = log.filter_events(keep[codes])
    graph = DFG.from_log(kept_log)
    edges = graph.edges
    arrows: dict[Arrow, int] = {(a, b, 1): frequency for (a, b), frequency in edges.items()}
    arrows.update({("", a, 0): frequency for a, frequency in graph.start_activities.items()})
    arrows.update({(a, "", 2): frequency for a, frequency in graph.end_activities.items()})
    quota = math.ceil(paths * len(arrows) - 1e-9)
    shown = set(sorted(arrows, key=lambda arrow: (-arrows[arrow], arrow))[:quota])
    _connect(arrows, shown, len(graph.activities), backwards=False)
    _connect(arrows, shown, len(graph.activities), backwards=True)
    chosen = {(a, b) for a, b, kind in shown if kind == 1}
    total_steps = sum(edges.values())
    edge_layers: dict[str, Mapping[Edge, float]] = {
        name: {edge: value for edge, value in layer.items() if edge in chosen}
        for name, layer in graph.edge_metrics.items()
    }
    edge_layers["path_share"] = {edge: edges[edge] / total_steps for edge in sorted(chosen)}
    return DFG(
        {edge: edges[edge] for edge in chosen},
        activities=graph.activities,
        start_activities={a: f for a, f in graph.start_activities.items() if ("", a, 0) in shown},
        end_activities={a: f for a, f in graph.end_activities.items() if (a, "", 2) in shown},
        activity_counts=graph.activity_counts,
        n_cases=graph.n_cases,
        edge_metrics=edge_layers,
        node_metrics={
            **graph.node_metrics,
            "event_share": {a: count / log.n_events for a, count in graph.activity_counts.items()},
        },
        meta={
            **graph.meta,
            "simplified": {
                "activities": activities,
                "paths": paths,
                "n_activities": n,
                "n_activities_shown": keep_n,
                "n_paths": len(arrows),
                "n_paths_shown": len(shown),
                "activities_shown": keep_n / n if n else 1.0,
                "paths_shown": len(shown) / len(arrows) if arrows else 1.0,
                "events_shown": kept_log.n_events / log.n_events if log.n_events else 1.0,
                "steps_shown": (
                    sum(edges[edge] for edge in chosen) / total_steps if total_steps else 1.0
                ),
            },
        },
    )
