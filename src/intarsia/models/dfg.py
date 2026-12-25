"""``DFG``: the directly-follows graph."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from intarsia.core._arrays import read_only
from intarsia.core._meta import freeze_meta, thaw_meta
from intarsia.core.errors import ModelError
from intarsia.core.log import EventLog
from intarsia.core.table import COUNT, SECONDS, SHARE, Table
from intarsia.models._plot import Plottable

__all__ = ["DFG", "END", "START", "metric_unit"]

START = "▶"
"""Label of the artificial start node in :meth:`DFG.probabilities`."""
END = "■"
"""Label of the artificial end node in :meth:`DFG.probabilities`."""

Edge = tuple[str, str]


def _counts(values: Mapping[str, int] | None, what: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, value in (values or {}).items():
        if not isinstance(key, str):
            raise ModelError(f"{what}: activity labels must be str, got {key!r}")
        if isinstance(value, bool) or int(value) != value or value < 0:
            raise ModelError(f"{what}: frequency of {key!r} must be a non-negative int")
        if value:
            out[key] = int(value)
    return dict(sorted(out.items()))


def _freeze(value: Any, where: str) -> Any:
    """Deep-copy a JSON-like value into immutable containers (mappingproxy, tuple)."""
    return freeze_meta(value, where, ModelError)


def _thaw(value: Any) -> Any:
    """Inverse of :func:`_freeze`: plain dicts and lists, ready for ``json.dumps``."""
    return thaw_meta(value)


class DFG(Plottable):
    """A directly-follows graph: which activity follows which, and how often.

    A plain immutable data structure. Besides frequencies it carries open-ended *metric
    layers*, so later analyses can attach durations, case frequencies or A/B deltas without
    a new class: ``dfg.edge_metrics[name][(a, b)]`` and ``dfg.node_metrics[name][a]``.

    Parameters
    ----------
    edges
        ``{(source, target): frequency}``. Zero-frequency edges are dropped.
    activities
        All activities; defaults to (and always includes) every activity mentioned.
    start_activities, end_activities
        ``{activity: number of cases starting / ending with it}``.
    activity_counts
        ``{activity: number of events}``; defaults to incoming edges plus starts.
    n_cases
        Number of cases; defaults to the sum of the start activity counts.
    edge_metrics, node_metrics
        Named metric layers.
    meta
        Free-form, JSON-serializable notes about how the graph was made (see
        :attr:`meta`). Not part of equality.

    Examples
    --------
    >>> import intarsia as ia
    >>> dfg = ia.DFG.from_log(ia.EventLog.from_text("abcd*3, acbd*2, aed"))
    >>> dfg
    DFG(5 activities · 8 edges · 6 cases)
    >>> dfg.edges["a", "b"], dfg.start_activities, dfg.end_activities
    (3, mappingproxy({'a': 6}), mappingproxy({'d': 6}))
    >>> dfg.successors("a")
    ('b', 'c', 'e')
    >>> round(dfg.probabilities()["a", "b"], 2)
    0.5
    """

    __slots__ = (
        "_activities",
        "_counts",
        "_edge_metrics",
        "_edges",
        "_end",
        "_meta",
        "_n_cases",
        "_node_metrics",
        "_start",
    )
    _plot_function: ClassVar[str] = "process_map"
    START: ClassVar[str] = START
    END: ClassVar[str] = END

    def __init__(
        self,
        edges: Mapping[Edge, int] | None = None,
        *,
        activities: Iterable[str] | None = None,
        start_activities: Mapping[str, int] | None = None,
        end_activities: Mapping[str, int] | None = None,
        activity_counts: Mapping[str, int] | None = None,
        n_cases: int | None = None,
        edge_metrics: Mapping[str, Mapping[Edge, float]] | None = None,
        node_metrics: Mapping[str, Mapping[str, float]] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        if meta is not None and not isinstance(meta, Mapping):
            raise ModelError(f"meta must be a mapping with str keys, got {type(meta).__name__}")
        self._meta: Mapping[str, Any] = _freeze(meta or {}, "meta")
        clean: dict[Edge, int] = {}
        for edge, freq in (edges or {}).items():
            if not (
                isinstance(edge, tuple) and len(edge) == 2 and all(isinstance(x, str) for x in edge)
            ):
                raise ModelError(f"an edge must be a (source, target) pair of str, got {edge!r}")
            if isinstance(freq, bool) or int(freq) != freq or freq < 0:
                raise ModelError(f"frequency of edge {edge!r} must be a non-negative int")
            if freq:
                clean[edge] = int(freq)
        self._edges = dict(sorted(clean.items()))
        self._start = _counts(start_activities, "start_activities")
        self._end = _counts(end_activities, "end_activities")
        mentioned = {x for edge in self._edges for x in edge} | set(self._start) | set(self._end)
        given_counts = _counts(activity_counts, "activity_counts")
        self._activities = tuple(sorted(mentioned | set(given_counts) | set(activities or ())))
        if activity_counts is None:
            derived = dict.fromkeys(self._activities, 0)
            for (_, target), freq in self._edges.items():
                derived[target] += freq
            for activity, freq in self._start.items():
                derived[activity] += freq
            given_counts = derived
        self._counts = {a: given_counts.get(a, 0) for a in self._activities}
        self._n_cases = int(n_cases) if n_cases is not None else sum(self._start.values())
        if self._n_cases < 0:
            raise ModelError("n_cases must not be negative")
        known = set(self._activities)
        self._edge_metrics: dict[str, dict[Edge, float]] = {}
        for name, layer in (edge_metrics or {}).items():
            for edge in layer:
                if not (isinstance(edge, tuple) and len(edge) == 2 and set(edge) <= known):
                    raise ModelError(
                        f"edge metric {name!r}: {edge!r} is not a pair of known activities"
                    )
            self._edge_metrics[name] = {e: float(v) for e, v in sorted(layer.items())}
        self._node_metrics: dict[str, dict[str, float]] = {}
        for name, nodes in (node_metrics or {}).items():
            unknown = set(nodes) - known
            if unknown:
                raise ModelError(f"node metric {name!r}: unknown activities {sorted(unknown)}")
            self._node_metrics[name] = {a: float(v) for a, v in sorted(nodes.items())}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_log(cls, log: EventLog, /) -> DFG:
        """Count directly-follows relations in an event log.

        Vectorized: one ``bincount`` over pairs of consecutive activity codes.

        If the log has timestamps, the edge metric layers ``mean_duration``,
        ``median_duration``, ``min_duration`` and ``max_duration`` are attached, in float
        seconds. **The duration of an arrow is the time between its two activities**:

        * with start timestamps in the log, from the completion of the source event (its
          timestamp) to the start of the target event (its start timestamp), i.e. the
          waiting time, the handover between the two;
        * without start timestamps, from completion to completion, which is all that can
          be known and then includes the work on the target activity.

        A target event whose start is unknown (``NaT``) counts from completion to
        completion. If the target started before the source completed (overlapping
        activities), the time between them is negative and **counts as zero**; the number
        of such pairs is recorded in ``dfg.meta["overlapping_pairs"]`` when there are any.

        With start timestamps the log also says how long the activities themselves take.
        That **service time** (start to completion of an event) goes into the node layers
        ``mean_service_time``, ``median_service_time``, ``min_service_time`` and
        ``max_service_time``, over the events whose start is known. A map can thus show
        the time spent inside activities next to the time spent between them.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("ab*2, abb", start="2024-01-01", step="30min")
        >>> dfg = ia.DFG.from_log(log)
        >>> dict(dfg.edges), dfg.edge_metrics["mean_duration"]["a", "b"]
        ({('a', 'b'): 3, ('b', 'b'): 1}, 1800.0)

        With start timestamps, ten minutes of each half hour being work on the target:

        >>> import numpy as np
        >>> began = log.timestamps - np.timedelta64(10, "m")
        >>> timed = log.with_column("began", began).with_roles(start_timestamp="began")
        >>> dfg = ia.DFG.from_log(timed)
        >>> dfg.edge_metrics["mean_duration"]["a", "b"], dfg.node_metrics["mean_service_time"]["b"]
        (1200.0, 600.0)
        """
        acts = log.activities
        n = len(acts)
        codes = log.activity_codes.astype(np.int64)
        if log.n_events == 0:
            return cls({}, n_cases=0)
        same_case = log.case_index[1:] == log.case_index[:-1]
        pairs = (codes[:-1] * n + codes[1:])[same_case]
        ids, freq = _count(pairs, n * n)
        edges = {
            (acts[i // n], acts[i % n]): f for i, f in zip(ids.tolist(), freq.tolist(), strict=True)
        }
        first = np.bincount(codes[log.offsets[:-1]], minlength=n)
        last = np.bincount(codes[log.offsets[1:] - 1], minlength=n)
        totals = np.bincount(codes, minlength=n)
        metrics: dict[str, dict[Edge, float]] = {}
        node_metrics: dict[str, dict[str, float]] = {}
        meta: dict[str, Any] = {}
        if log.has_timestamps:
            ts = log.timestamps.view(np.int64)
            begin = ts
            known = None
            if log.has_start_timestamps:
                start = log.start_timestamps
                known = ~np.isnat(start)
                begin = np.where(known, np.minimum(ts, start.view(np.int64)), ts)
            if pairs.size:
                # Completion of the source to the beginning of the target; `begin` is the
                # timestamp itself when the log has no start timestamps.
                gap = (begin[1:] - ts[:-1])[same_case]
                overlapping = int(np.count_nonzero(gap < 0))
                if overlapping:
                    meta["overlapping_pairs"] = overlapping
                stats = _group_stats(pairs, np.maximum(gap, 0) / 1e9, freq, "duration")
                keys = list(edges)
                metrics = {
                    name: dict(zip(keys, values.tolist(), strict=True))
                    for name, values in stats.items()
                }
            if known is not None and known.any():
                served = codes[known]
                ids, events = _count(served, n)
                stats = _group_stats(served, (ts - begin)[known] / 1e9, events, "service_time")
                names = [acts[i] for i in ids.tolist()]
                node_metrics = {
                    name: dict(zip(names, values.tolist(), strict=True))
                    for name, values in stats.items()
                }
        return cls(
            edges,
            activities=acts,
            start_activities=dict(zip(acts, first.tolist(), strict=True)),
            end_activities=dict(zip(acts, last.tolist(), strict=True)),
            activity_counts=dict(zip(acts, totals.tolist(), strict=True)),
            n_cases=log.n_cases,
            edge_metrics=metrics,
            node_metrics=node_metrics,
            meta=meta,
        )

    # ------------------------------------------------------------------ data

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities, sorted."""
        return self._activities

    @property
    def edges(self) -> Mapping[Edge, int]:
        """``{(source, target): frequency}`` for every edge, sorted by key."""
        return MappingProxyType(self._edges)

    @property
    def start_activities(self) -> Mapping[str, int]:
        """``{activity: number of cases that start with it}``."""
        return MappingProxyType(self._start)

    @property
    def end_activities(self) -> Mapping[str, int]:
        """``{activity: number of cases that end with it}``."""
        return MappingProxyType(self._end)

    @property
    def activity_counts(self) -> Mapping[str, int]:
        """``{activity: number of events}`` for every activity."""
        return MappingProxyType(self._counts)

    @property
    def n_cases(self) -> int:
        """Number of cases the graph summarizes."""
        return self._n_cases

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return len(self._edges)

    @property
    def edge_metrics(self) -> Mapping[str, Mapping[Edge, float]]:
        """Named metric layers on edges: ``edge_metrics[name][(a, b)]``."""
        return MappingProxyType({k: MappingProxyType(v) for k, v in self._edge_metrics.items()})

    @property
    def node_metrics(self) -> Mapping[str, Mapping[str, float]]:
        """Named metric layers on activities: ``node_metrics[name][a]``."""
        return MappingProxyType({k: MappingProxyType(v) for k, v in self._node_metrics.items()})

    @property
    def meta(self) -> Mapping[str, Any]:
        """Notes about how the graph was made: an immutable, JSON-serializable mapping.

        Keys are ``str``; values are ``None``, ``bool``, ``int``, ``float`` (finite),
        ``str``, or nested sequences (stored as tuples) and str-keyed mappings (stored
        read-only) of those. Algorithms record what cannot be seen in the graph itself,
        e.g. the share of activities and paths a simplification removed.

        ``meta`` is carried through :meth:`with_edge_metric`, :meth:`with_node_metric`,
        :meth:`to_dict` / :meth:`from_dict` and pickling, and changed with
        :meth:`with_meta`. It describes the graph without being part of it: two graphs
        with the same content are equal whatever their ``meta``.

        Examples
        --------
        >>> import intarsia as ia
        >>> dfg = ia.DFG({("a", "b"): 3}).with_meta(simplified={"paths_kept": 0.8})
        >>> dfg.meta["simplified"]["paths_kept"]
        0.8
        >>> dfg == ia.DFG({("a", "b"): 3})
        True
        """
        return self._meta

    def with_meta(self, items: Mapping[str, Any] | None = None, /, **more: Any) -> DFG:
        """Return a copy with entries of :attr:`meta` added or replaced.

        Parameters
        ----------
        items
            Entries as a mapping, for keys that are not valid keyword names.
        **more
            Entries as keywords. A value of ``None`` is stored like any other; use
            :meth:`without_meta` to remove keys.

        Examples
        --------
        >>> import intarsia as ia
        >>> dfg = ia.DFG({("a", "b"): 3}).with_meta(source="orders", kept=[0.8, 0.5])
        >>> dict(dfg.with_meta({"source": "returns"}).meta)
        {'source': 'returns', 'kept': (0.8, 0.5)}
        """
        if items is not None and not isinstance(items, Mapping):
            raise ModelError(f"with_meta() takes a mapping or keywords, got {type(items).__name__}")
        return DFG(**self._parts(), meta={**self._meta, **(items or {}), **more})

    def without_meta(self, *keys: str) -> DFG:
        """Return a copy without the given :attr:`meta` keys (all of them if none is given)."""
        kept = {k: v for k, v in self._meta.items() if k not in keys} if keys else {}
        return DFG(**self._parts(), meta=kept)

    def _parts(self) -> dict[str, Any]:
        """Everything that defines the graph (and its equality); ``meta`` is not in it."""
        return {
            "edges": self._edges,
            "activities": self._activities,
            "start_activities": self._start,
            "end_activities": self._end,
            "activity_counts": self._counts,
            "n_cases": self._n_cases,
            "edge_metrics": self._edge_metrics,
            "node_metrics": self._node_metrics,
        }

    def with_edge_metric(self, name: str, values: Mapping[Edge, float], /) -> DFG:
        """Return a copy with the edge metric layer ``name`` added or replaced."""
        parts = self._parts()
        parts["edge_metrics"] = {**self._edge_metrics, name: values}
        return DFG(**parts, meta=self._meta)

    def with_node_metric(self, name: str, values: Mapping[str, float], /) -> DFG:
        """Return a copy with the node metric layer ``name`` added or replaced."""
        parts = self._parts()
        parts["node_metrics"] = {**self._node_metrics, name: values}
        return DFG(**parts, meta=self._meta)

    # ------------------------------------------------------------------ graph views

    def _check(self, activity: str) -> None:
        if activity not in self._counts:
            raise KeyError(f"no activity {activity!r} in this DFG; activities: {self._activities}")

    def successors(self, activity: str, /) -> tuple[str, ...]:
        """Activities that directly follow ``activity`` at least once (sorted)."""
        self._check(activity)
        return tuple(b for a, b in self._edges if a == activity)

    def predecessors(self, activity: str, /) -> tuple[str, ...]:
        """Activities that directly precede ``activity`` at least once (sorted)."""
        self._check(activity)
        return tuple(a for a, b in self._edges if b == activity)

    def matrix(self, metric: str = "frequency", /, *, fill: float | None = None) -> NDArray[Any]:
        """Return an ``(n, n)`` array aligned with :attr:`activities` (rows: sources).

        Parameters
        ----------
        metric
            ``"frequency"`` (``int64``, absent edges are 0) or the name of an edge metric
            layer (``float64``, absent edges are ``nan``).
        fill
            Value for absent edges, overriding the default.
        """
        index = {a: i for i, a in enumerate(self._activities)}
        n = len(index)
        if metric == "frequency":
            out: NDArray[Any] = np.full((n, n), 0 if fill is None else fill)
            values: Mapping[Edge, float] = self._edges
        else:
            if metric not in self._edge_metrics:
                raise KeyError(
                    f"no edge metric {metric!r}; available: frequency, "
                    f"{', '.join(self._edge_metrics) or '(none)'}"
                )
            out = np.full((n, n), np.nan if fill is None else fill, dtype=np.float64)
            values = self._edge_metrics[metric]
        for (a, b), value in values.items():
            out[index[a], index[b]] = value
        return read_only(out)

    def probabilities(self) -> dict[Edge, float]:
        """Return the DFG as a first-order Markov chain.

        Returns
        -------
        dict
            ``{(source, target): probability}``. Besides the activities there are two
            artificial nodes, ``DFG.START`` and ``DFG.END``: ``(START, a)`` is the
            probability that a case starts with ``a`` and ``(a, END)`` that it ends after
            ``a``. The probabilities leaving each node sum to 1.
        """
        out: dict[Edge, float] = {}
        starts = sum(self._start.values())
        for activity, freq in self._start.items():
            out[START, activity] = freq / starts
        leaving = {a: self._end.get(a, 0) for a in self._activities}
        for (a, _), freq in self._edges.items():
            leaving[a] += freq
        for (a, b), freq in self._edges.items():
            out[a, b] = freq / leaving[a]
        for activity, freq in self._end.items():
            out[activity, END] = freq / leaving[activity]
        return out

    # ------------------------------------------------------------------ exports

    def to_table(self) -> Table:
        """Return the edges as a :class:`Table`.

        Columns ``source``, ``target``, ``frequency`` and one column per edge metric layer
        (``nan`` where a layer has no value). Rows cover every edge plus any pair that only
        appears in a metric layer (frequency 0), sorted by source and target. Columns
        carry the unit that :func:`metric_unit` gives their name.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.EventLog.from_text("ab*2, ac", start="2024-01-01", step="90min")
        >>> ia.DFG.from_log(log).to_table().select("source", "target", "frequency", "mean_duration")
        source  target  frequency  mean_duration
        a       b               2         1h 30m
        a       c               1         1h 30m
        [2 rows × 4 columns]
        """
        pairs = sorted(set(self._edges).union(*self._edge_metrics.values()))
        data: dict[str, Any] = {
            "source": np.array([a for a, _ in pairs], dtype=str),
            "target": np.array([b for _, b in pairs], dtype=str),
            "frequency": np.array([self._edges.get(p, 0) for p in pairs], dtype=np.int64),
        }
        for name, layer in self._edge_metrics.items():
            data[name] = np.array([layer.get(p, np.nan) for p in pairs], dtype=np.float64)
        return Table(data, units=_units(data))

    def node_table(self) -> Table:
        """Return the activities as a :class:`Table`.

        Columns ``activity``, ``events`` (how often the activity occurs), ``starts`` and
        ``ends`` (cases that begin and end with it) and one column per node metric, with
        the units that :func:`metric_unit` gives their names.
        """
        acts = self._activities
        data: dict[str, Any] = {
            "activity": np.array(acts, dtype=str),
            "events": np.array([self._counts[a] for a in acts], dtype=np.int64),
            "starts": np.array([self._start.get(a, 0) for a in acts], dtype=np.int64),
            "ends": np.array([self._end.get(a, 0) for a in acts], dtype=np.int64),
        }
        for name, layer in self._node_metrics.items():
            data[name] = np.array([layer.get(a, np.nan) for a in acts], dtype=np.float64)
        return Table(data, units=_units(data))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`."""
        return {
            "type": "DFG",
            "activities": list(self._activities),
            "edges": [[a, b, f] for (a, b), f in self._edges.items()],
            "start_activities": dict(self._start),
            "end_activities": dict(self._end),
            "activity_counts": dict(self._counts),
            "n_cases": self._n_cases,
            "edge_metrics": {
                name: [[a, b, v] for (a, b), v in layer.items()]
                for name, layer in self._edge_metrics.items()
            },
            "node_metrics": {name: dict(layer) for name, layer in self._node_metrics.items()},
            "meta": _thaw(self._meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> DFG:
        """Rebuild a DFG from :meth:`to_dict` output."""
        return cls(
            {(a, b): f for a, b, f in data.get("edges", [])},
            activities=data.get("activities"),
            start_activities=data.get("start_activities"),
            end_activities=data.get("end_activities"),
            activity_counts=data.get("activity_counts"),
            n_cases=data.get("n_cases"),
            edge_metrics={
                name: {(a, b): v for a, b, v in layer}
                for name, layer in data.get("edge_metrics", {}).items()
            },
            node_metrics=data.get("node_metrics"),
            meta=data.get("meta"),
        )

    # ------------------------------------------------------------------ identity

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DFG):
            return NotImplemented
        return self._parts() == other._parts()

    __hash__ = None  # type: ignore[assignment]

    def __getstate__(self) -> dict[str, Any]:
        return {**self._parts(), "meta": _thaw(self._meta)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        DFG.__init__(self, **state)

    def __repr__(self) -> str:
        def plural(n: int, one: str, many: str) -> str:
            return f"{n:,} {one if n == 1 else many}"

        parts = [
            plural(len(self._activities), "activity", "activities"),
            plural(len(self._edges), "edge", "edges"),
            plural(self._n_cases, "case", "cases"),
        ]
        return f"DFG({' · '.join(parts)})"


def metric_unit(name: str, /) -> str | None:
    """Unit of a metric layer or table column, told from its name; ``None`` if unknown.

    The naming rule that makes tables and maps of the whole library print alike:

    * ``duration``, ``*_duration``, ``*_time`` hold float seconds: ``"seconds"``;
    * ``share``, ``*_share``, ``probability`` hold fractions of a whole: ``"share"``;
    * ``frequency``, ``*_frequency``, ``count``, ``*_count``, ``starts``, ``ends``,
      ``cases``, ``events`` hold numbers of things: ``"count"``.

    Examples
    --------
    >>> from intarsia.models import metric_unit
    >>> [metric_unit(n) for n in ("mean_duration", "max_service_time", "case_share", "frequency")]
    ['seconds', 'seconds', 'share', 'count']
    >>> metric_unit("dependency") is None
    True
    """
    if name == "duration" or name.endswith(("_duration", "_time")):
        return SECONDS
    if name in ("share", "probability") or name.endswith("_share"):
        return SHARE
    if name in ("frequency", "count", "starts", "ends", "cases", "events") or name.endswith(
        ("_frequency", "_count")
    ):
        return COUNT
    return None


def _units(data: Mapping[str, Any]) -> dict[str, str]:
    """Units of the columns of a model table, by :func:`metric_unit`."""
    return {name: unit for name in data if (unit := metric_unit(name)) is not None}


def _group_stats(
    keys: NDArray[np.int64], values: NDArray[np.float64], freq: NDArray[np.int64], suffix: str
) -> dict[str, NDArray[np.float64]]:
    """Mean, median, min and max of ``values`` per key, in the order of the sorted keys.

    ``freq`` holds the number of values of each distinct key (as ``_count`` returns it).
    The result maps ``"mean_<suffix>"``, ``"median_<suffix>"``... to one value per key.
    """
    ordered = values[np.lexsort((values, keys))]
    ends = np.cumsum(freq)
    starts = ends - freq
    return {
        f"mean_{suffix}": np.add.reduceat(ordered, starts) / freq,
        f"median_{suffix}": (ordered[starts + (freq - 1) // 2] + ordered[starts + freq // 2]) / 2,
        f"min_{suffix}": ordered[starts],
        f"max_{suffix}": ordered[ends - 1],
    }


def _count(keys: NDArray[np.int64], size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Distinct keys (sorted) and their frequencies; dense or sparse depending on ``size``."""
    if size <= 4_000_000:
        dense = np.bincount(keys, minlength=size)
        ids = np.flatnonzero(dense)
        return ids, dense[ids]
    ids, freq = np.unique(keys, return_counts=True)
    return ids, freq
