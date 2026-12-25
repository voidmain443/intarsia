"""``OCDFG``: the object-centric directly-follows graph."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SECONDS,
    ModelError,
    Pipeable,
    SchemaError,
    Table,
    count_noun,
    piece,
    to_datetime64,
    warn_missing_activities,
)
from intarsia.models import DFG
from intarsia.ocel._flatten import _rows, start_column
from intarsia.ocel._ocel import OCEL

__all__ = ["OCDFG", "discover_ocdfg"]

Ints = NDArray[np.int64]
Key = tuple[str, str]

_STATISTICS = ("mean", "median", "min", "max")


class OCDFG(Pipeable):
    """An object-centric directly-follows graph: one directly-follows graph per object type,
    drawn over shared activities.

    An edge of type ``item`` from ``pick`` to ``pack`` with frequency 12 says that for 12 items
    the event after a ``pick`` was a ``pack``, whatever happened to other objects in between.
    Every type therefore keeps its true flow, which no flattened log can offer for all types at
    once.

    Immutable. Build it with `discover_ocdfg`.

    Parameters
    ----------
    graphs
        ``{object type: DFG}``. In each `DFG` a case is an object, so its ``activity_counts``
        count event-object pairs.
    activity_counts
        ``{activity: number of events}``, each event counted once. Defaults to the largest
        count of any type.
    event_counts
        ``{(object type, activity): number of events with an object of that type}``.
    object_counts
        ``{(object type, activity): number of distinct objects in such events}``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.OCEL.from_event_table(
    ...     {
    ...         "activity": ["order", "pack", "pack", "ship"],
    ...         "timestamp": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04"],
    ...         "order_id": ["o1", "o1", "o1", None],
    ...         "item_ids": [["i1", "i2"], ["i1"], ["i2"], ["i1", "i2"]],
    ...     },
    ...     objects={"order": "order_id", "item": "item_ids"},
    ... )
    >>> graph = ocel | ia.ocel.discover_ocdfg()
    >>> graph
    OCDFG(2 object types · 3 activities · 4 edges)
    >>> graph.to_table().select("object_type", "source", "target", "frequency")
    object_type  source  target  frequency
    item         order   pack            2
    item         pack    ship            2
    order        order   pack            1
    order        pack    pack            1
    [4 rows × 4 columns]
    >>> graph.project("item") == ia.DFG.from_log(ia.ocel.flatten(ocel, object_type="item"))
    True
    """

    __slots__ = ("_activity_counts", "_event_counts", "_graphs", "_object_counts")

    def __init__(
        self,
        graphs: Mapping[str, DFG],
        *,
        activity_counts: Mapping[str, int] | None = None,
        event_counts: Mapping[Key, int] | None = None,
        object_counts: Mapping[Key, int] | None = None,
    ) -> None:
        for name, graph in graphs.items():
            if not isinstance(name, str) or not isinstance(graph, DFG):
                raise ModelError(
                    f"graphs must map object types (str) to DFG objects, got {name!r}: "
                    f"{type(graph).__name__}"
                )
        self._graphs = dict(sorted(graphs.items()))
        if activity_counts is None:
            best: dict[str, int] = {}
            for graph in self._graphs.values():
                for activity, count in graph.activity_counts.items():
                    best[activity] = max(best.get(activity, 0), count)
            activity_counts = best
        self._activity_counts = {a: int(c) for a, c in sorted(activity_counts.items())}
        for name, graph in self._graphs.items():
            unknown = set(graph.activities) - set(self._activity_counts)
            if unknown:
                raise ModelError(f"activity_counts lacks {sorted(unknown)} of type {name!r}")
        self._event_counts = self._per_type(event_counts, "event_counts")
        self._object_counts = self._per_type(object_counts, "object_counts")

    def _per_type(self, counts: Mapping[Key, int] | None, what: str) -> dict[Key, int]:
        out: dict[Key, int] = {}
        for key, count in sorted((counts or {}).items()):
            graph = self._graphs.get(key[0])
            if graph is None or key[1] not in graph.activity_counts:
                raise ModelError(f"{what}: {key!r} is not an (object type, activity) of the graph")
            out[key] = int(count)
        return out

    # ------------------------------------------------------------------ data

    @property
    def object_types(self) -> tuple[str, ...]:
        """The object types, sorted."""
        return tuple(self._graphs)

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities, sorted; also those of events without any object."""
        return tuple(self._activity_counts)

    @property
    def graphs(self) -> Mapping[str, DFG]:
        """``{object type: DFG}``."""
        return MappingProxyType(self._graphs)

    @property
    def activity_counts(self) -> Mapping[str, int]:
        """``{activity: number of events}``; every event counts once."""
        return MappingProxyType(self._activity_counts)

    @property
    def event_counts(self) -> Mapping[Key, int]:
        """``{(object type, activity): events with at least one object of the type}``."""
        return MappingProxyType(self._event_counts)

    @property
    def object_counts(self) -> Mapping[Key, int]:
        """``{(object type, activity): distinct objects of the type in such events}``."""
        return MappingProxyType(self._object_counts)

    @property
    def edges(self) -> Mapping[tuple[str, str, str], int]:
        """``{(object type, source, target): frequency}``."""
        return MappingProxyType(
            {(t, a, b): f for t, graph in self._graphs.items() for (a, b), f in graph.edges.items()}
        )

    @property
    def n_edges(self) -> int:
        """Number of edges over all types."""
        return sum(graph.n_edges for graph in self._graphs.values())

    @property
    def n_objects(self) -> Mapping[str, int]:
        """``{object type: number of objects with at least one event}``."""
        return MappingProxyType({t: graph.n_cases for t, graph in self._graphs.items()})

    def project(self, object_type: str, /) -> DFG:
        """The ordinary directly-follows graph of one type.

        It equals ``DFG.from_log(flatten(ocel, object_type=object_type))``.
        """
        if object_type not in self._graphs:
            raise SchemaError(
                f"no object type {object_type!r} in this graph; types: {list(self._graphs)}"
            )
        return self._graphs[object_type]

    # ------------------------------------------------------------------ filtering

    def filter(
        self,
        *,
        object_types: str | Collection[str] | None = None,
        activities: str | Collection[str] | None = None,
        min_events: int = 0,
        min_frequency: int = 0,
        min_share: float = 0.0,
    ) -> OCDFG:
        """A simpler graph with only the important parts.

        Parameters
        ----------
        object_types
            Types to keep.
        activities
            Activities to keep. A name that does not occur gives an
            `intarsia.MissingActivityWarning`.
        min_events
            Drop activities with fewer events.
        min_frequency
            Drop edges, starts and ends with a lower frequency.
        min_share
            Drop edges, starts and ends below this share of the most frequent edge *of the same
            type*, so that a type with many objects does not push out the others.

        Notes
        -----
        Edges are removed, not rerouted: this is a view on the graph, not the graph of a
        filtered log. Counts of the remaining parts do not change. An activity that no
        remaining type touches is dropped when ``object_types`` is given.
        """
        types = (
            list(self._graphs)
            if object_types is None
            else [object_types]
            if isinstance(object_types, str)
            else list(object_types)
        )
        for name in types:
            self.project(name)
        if activities is not None:
            activities = [activities] if isinstance(activities, str) else list(activities)
            warn_missing_activities(self, activities, where="OCDFG.filter()")
        allowed = {
            a
            for a, count in self._activity_counts.items()
            if count >= min_events and (activities is None or a in activities)
        }
        graphs = {}
        for name in types:
            graph = self._graphs[name]
            floor = max(min_frequency, min_share * max(graph.edges.values(), default=0))
            edges = {
                (a, b): f
                for (a, b), f in graph.edges.items()
                if f >= floor and a in allowed and b in allowed
            }
            graphs[name] = DFG(
                edges,
                activities=[a for a in graph.activities if a in allowed],
                start_activities=_at_least(graph.start_activities, allowed, floor),
                end_activities=_at_least(graph.end_activities, allowed, floor),
                activity_counts={a: c for a, c in graph.activity_counts.items() if a in allowed},
                n_cases=graph.n_cases,
                edge_metrics={
                    metric: {e: v for e, v in layer.items() if e in edges}
                    for metric, layer in graph.edge_metrics.items()
                },
                node_metrics={
                    metric: {a: v for a, v in layer.items() if a in allowed}
                    for metric, layer in graph.node_metrics.items()
                },
                meta=dict(graph.meta),
            )
        if object_types is not None:
            allowed &= {a for graph in graphs.values() for a in graph.activities}

        def cut(counts: Mapping[Key, int]) -> dict[Key, int]:
            return {k: c for k, c in counts.items() if k[0] in graphs and k[1] in allowed}

        return OCDFG(
            graphs,
            activity_counts={a: c for a, c in self._activity_counts.items() if a in allowed},
            event_counts=cut(self._event_counts),
            object_counts=cut(self._object_counts),
        )

    # ------------------------------------------------------------------ exports

    def to_table(self) -> Table:
        """The edges: ``object_type``, ``source``, ``target``, ``frequency`` and one column per
        duration statistic (seconds), sorted by type, source and target."""
        keys = list(self.edges)
        data: dict[str, Any] = {
            "object_type": np.array([k[0] for k in keys], dtype=str),
            "source": np.array([k[1] for k in keys], dtype=str),
            "target": np.array([k[2] for k in keys], dtype=str),
            "frequency": np.array(list(self.edges.values()), dtype=np.int64),
        }
        metrics = dict.fromkeys(m for g in self._graphs.values() for m in g.edge_metrics)
        for metric in metrics:
            data[metric] = np.array(
                [
                    self._graphs[t].edge_metrics.get(metric, {}).get((a, b), np.nan)
                    for t, a, b in keys
                ],
                dtype=np.float64,
            )
        return Table(data, units={"frequency": COUNT, **_seconds(metrics)})

    def activity_table(self) -> Table:
        """One row per activity and object type.

        Columns ``activity``, ``object_type``, ``events`` (with an object of the type),
        ``objects`` (distinct), ``pairs`` (event-object pairs), ``starts`` and ``ends`` (objects
        whose first or last event this is), and one column per node metric, such as the
        ``mean_service_time`` of logs with start times.
        """
        rows = [
            (activity, name)
            for activity in self._activity_counts
            for name, graph in self._graphs.items()
            if activity in graph.activity_counts
        ]

        def column(value: Any) -> NDArray[np.int64]:
            return np.array([value(a, t) for a, t in rows], dtype=np.int64)

        graphs = self._graphs
        data: dict[str, Any] = {
            "activity": np.array([a for a, _ in rows], dtype=str),
            "object_type": np.array([t for _, t in rows], dtype=str),
            "events": column(lambda a, t: self._event_counts.get((t, a), 0)),
            "objects": column(lambda a, t: self._object_counts.get((t, a), 0)),
            "pairs": column(lambda a, t: graphs[t].activity_counts[a]),
            "starts": column(lambda a, t: graphs[t].start_activities.get(a, 0)),
            "ends": column(lambda a, t: graphs[t].end_activities.get(a, 0)),
        }
        units = dict.fromkeys(("events", "objects", "pairs", "starts", "ends"), COUNT)
        metrics = dict.fromkeys(m for g in graphs.values() for m in g.node_metrics)
        for metric in metrics:
            data[metric] = np.array(
                [graphs[t].node_metrics.get(metric, {}).get(a, np.nan) for a, t in rows],
                dtype=np.float64,
            )
        return Table(data, units={**units, **_seconds(metrics)})

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable dict; inverse of :meth:`from_dict`."""
        return {
            "type": "OCDFG",
            "graphs": {name: graph.to_dict() for name, graph in self._graphs.items()},
            "activity_counts": dict(self._activity_counts),
            "event_counts": [[t, a, c] for (t, a), c in self._event_counts.items()],
            "object_counts": [[t, a, c] for (t, a), c in self._object_counts.items()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> OCDFG:
        """Rebuild a graph from :meth:`to_dict` output."""
        return cls(
            {name: DFG.from_dict(graph) for name, graph in data["graphs"].items()},
            activity_counts=data.get("activity_counts"),
            event_counts={(t, a): c for t, a, c in data.get("event_counts", [])},
            object_counts={(t, a): c for t, a, c in data.get("object_counts", [])},
        )

    # ------------------------------------------------------------------ identity, display

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OCDFG):
            return NotImplemented
        return all(getattr(self, name) == getattr(other, name) for name in self.__slots__)

    __hash__ = None  # type: ignore[assignment]

    def __getstate__(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            setattr(self, name, value)

    def __repr__(self) -> str:
        parts = [
            count_noun(len(self._graphs), "object type"),
            count_noun(len(self._activity_counts), "activity"),
            count_noun(self.n_edges, "edge"),
        ]
        return f"OCDFG({' · '.join(parts)})"

    def plot(self, **options: Any) -> Any:
        """Draw the graph; the options are those of `intarsia.ocel.plot_ocdfg`."""
        from intarsia.ocel._plot import plot_ocdfg

        return plot_ocdfg(self, **options)

    def _repr_svg_(self) -> str | None:
        """SVG for notebooks, or ``None`` (falling back to ``repr``) if it cannot be drawn."""
        try:
            svg: str = self.plot()._repr_svg_()
        except Exception:
            return None
        return svg


def _seconds(metrics: Iterable[str]) -> dict[str, str]:
    return {m: SECONDS for m in metrics if m.endswith(("_duration", "_service_time"))}


def _at_least(counts: Mapping[str, int], allowed: set[str], floor: float) -> dict[str, int]:
    return {a: c for a, c in counts.items() if a in allowed and c >= floor}


@piece
def discover_ocdfg(ocel: OCEL, /, *, object_types: str | Collection[str] | None = None) -> OCDFG:
    """Discover the object-centric directly-follows graph of a log.

    Per object type, consecutive events of the same object are counted and timed as in
    `DFG.from_log`: from the completion of the first event to the completion of the second or, if
    the log has an event attribute with start times (``start_timestamp``), to its start.

    Parameters
    ----------
    object_types
        Restrict the graph to these types; the activities are then those they take part in.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> graph = ocel | ia.ocel.discover_ocdfg(object_types=["order", "package"])
    >>> graph.object_types
    ('order', 'package')
    """
    if object_types is None:
        names = list(ocel.object_types)
    else:
        names = [object_types] if isinstance(object_types, str) else list(object_types)
    acts = ocel.event_types
    n = len(acts)
    graphs: dict[str, DFG] = {}
    event_counts: dict[Key, int] = {}
    object_counts: dict[Key, int] = {}
    stamps = ocel.timestamps.astype(np.int64)
    started = start_column(ocel, ocel.event_attributes)
    begin = None if started is None else to_datetime64(ocel.event_attr(started))
    for name in names:
        events, objects = _rows(ocel, ocel._type_code(name))
        codes = ocel.event_type_codes[events]
        graphs[name] = _graph(
            acts, codes, stamps[events], objects, None if begin is None else begin[events]
        )
        seen = np.bincount(ocel.event_type_codes[np.unique(events)], minlength=n)
        distinct = np.bincount(np.unique(objects * n + codes) % n, minlength=n) if n else seen
        for i in np.flatnonzero(seen).tolist():
            event_counts[name, acts[i]] = int(seen[i])
            object_counts[name, acts[i]] = int(distinct[i])
    totals = np.bincount(ocel.event_type_codes, minlength=n).tolist()
    counts = dict(zip(acts, totals, strict=True))
    if object_types is not None:
        shown = {a for graph in graphs.values() for a in graph.activities}
        counts = {a: c for a, c in counts.items() if a in shown}
    return OCDFG(
        graphs, activity_counts=counts, event_counts=event_counts, object_counts=object_counts
    )


def _graph(
    acts: tuple[str, ...],
    codes: Ints,
    stamps: Ints,
    objects: Ints,
    start: NDArray[np.datetime64] | None,
) -> DFG:
    """The DFG of one type from its flattened rows (sorted by object, then time)."""
    n, rows = len(acts), codes.shape[0]
    if not rows:
        return DFG({}, n_cases=0)
    same = objects[1:] == objects[:-1]
    pairs = (codes[:-1] * n + codes[1:])[same]
    begin = stamps
    names: list[str] = []
    node_metrics: dict[str, Any] = {}
    if start is not None:
        known = ~np.isnat(start)
        begin = np.where(known, np.minimum(stamps, start.astype(np.int64)), stamps)
        ids, _, node_metrics = _spread(codes[known], (stamps - begin)[known], "service_time")
        names = [acts[i] for i in ids]
    gaps = (begin[1:] - stamps[:-1])[same]
    overlapping = int((gaps < 0).sum())
    first = np.concatenate([[True], ~same])
    last = np.concatenate([~same, [True]])
    ids, freq, metrics = _spread(pairs, np.maximum(gaps, 0), "duration")
    keys = [(acts[p // n], acts[p % n]) for p in ids]

    def count(chosen: Ints) -> dict[str, int]:
        totals = np.bincount(chosen, minlength=n)
        return {acts[i]: int(totals[i]) for i in np.flatnonzero(totals).tolist()}

    return DFG(
        dict(zip(keys, freq, strict=True)),
        start_activities=count(codes[first]),
        end_activities=count(codes[last]),
        activity_counts=count(codes),
        n_cases=int(first.sum()),
        edge_metrics={m: dict(zip(keys, v, strict=True)) for m, v in metrics.items()},
        node_metrics={m: dict(zip(names, v, strict=True)) for m, v in node_metrics.items()},
        meta={"overlapping_pairs": overlapping} if overlapping else None,
    )


def _spread(keys: Ints, spans: Ints, suffix: str) -> tuple[list[int], list[int], dict[str, Any]]:
    """Distinct keys, their frequencies, and mean, median, min and max of the time spans
    (nanoseconds) of each in seconds."""
    if not keys.shape[0]:
        return [], [], {}
    seconds = spans / 1e9
    order = np.lexsort((seconds, keys))
    keys, seconds = keys[order], seconds[order]
    starts: Ints = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]]))
    freq: Ints = np.append(starts[1:], keys.shape[0]) - starts
    layers = (
        np.add.reduceat(seconds, starts) / freq,
        (seconds[starts + (freq - 1) // 2] + seconds[starts + freq // 2]) / 2,
        seconds[starts],
        seconds[starts + freq - 1],
    )
    metrics = {
        f"{name}_{suffix}": values.tolist()
        for name, values in zip(_STATISTICS, layers, strict=True)
    }
    return keys[starts].tolist(), freq.tolist(), metrics
