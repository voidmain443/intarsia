"""``HeuristicsNet``: a dependency graph, optionally with input/output bindings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, ClassVar, NamedTuple, TypeAlias

import numpy as np

from intarsia.core.errors import ModelError
from intarsia.core.table import Table
from intarsia.models._plot import Plottable

__all__ = ["HeuristicsEdge", "HeuristicsNet"]

Edge: TypeAlias = tuple[str, str]
Bindings: TypeAlias = Mapping[str, Mapping[frozenset[str], int]]


class HeuristicsEdge(NamedTuple):
    """A dependency between two activities.

    Attributes
    ----------
    frequency
        How often the target directly follows the source.
    dependency
        Dependency measure in ``[-1, 1]``; close to 1 means a strong causal relation.

    Examples
    --------
    >>> from intarsia.models import HeuristicsEdge
    >>> edge = HeuristicsEdge(frequency=6, dependency=0.857)
    >>> edge.frequency, edge.dependency
    (6, 0.857)
    """

    frequency: int
    dependency: float


def _counts(values: Mapping[str, int] | None) -> dict[str, int]:
    return {k: int(v) for k, v in sorted((values or {}).items()) if v}


def _bindings(
    values: Bindings | None, known: set[str], what: str
) -> dict[str, dict[frozenset[str], int]]:
    out: dict[str, dict[frozenset[str], int]] = {}
    for activity, table in sorted((values or {}).items()):
        if activity not in known:
            raise ModelError(f"{what}: unknown activity {activity!r}")
        row: dict[frozenset[str], int] = {}
        for members, count in table.items():
            key = frozenset(members)
            if not key <= known:
                raise ModelError(
                    f"{what} of {activity!r}: unknown activities {sorted(key - known)}"
                )
            row[key] = row.get(key, 0) + int(count)
        out[activity] = dict(sorted(row.items(), key=lambda kv: sorted(kv[0])))
    return out


class HeuristicsNet(Plottable):
    """The result of heuristics-style mining: a dependency graph over activities.

    A plain immutable data structure; the mining algorithm lives elsewhere.

    Parameters
    ----------
    edges
        ``{(source, target): (frequency, dependency)}``.
    activities
        All activities; defaults to (and always includes) every activity mentioned.
    activity_counts
        ``{activity: number of events}``.
    start_activities, end_activities
        ``{activity: number of cases starting / ending with it}``.
    input_bindings, output_bindings
        Optional. ``output_bindings[a][frozenset({b, c})] = n`` says that ``n`` times,
        ``a`` was followed by exactly the set ``{b, c}`` of its successors (an AND-split);
        ``input_bindings`` is the mirror image for joins.
    n_cases
        Number of cases; defaults to the sum of the start activity counts.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.HeuristicsNet(
    ...     {("a", "b"): (9, 0.9), ("b", "c"): (8, 0.89)},
    ...     start_activities={"a": 10},
    ...     end_activities={"c": 10},
    ... )
    >>> net
    HeuristicsNet(3 activities · 2 dependencies · 10 cases)
    >>> net.edges["a", "b"].dependency, net.successors("a")
    (0.9, ('b',))
    """

    __slots__ = (
        "_activities",
        "_counts",
        "_edges",
        "_end",
        "_inputs",
        "_n_cases",
        "_outputs",
        "_start",
    )
    _plot_function: ClassVar[str] = "process_map"

    def __init__(
        self,
        edges: Mapping[Edge, tuple[int, float]] | None = None,
        *,
        activities: Iterable[str] | None = None,
        activity_counts: Mapping[str, int] | None = None,
        start_activities: Mapping[str, int] | None = None,
        end_activities: Mapping[str, int] | None = None,
        input_bindings: Bindings | None = None,
        output_bindings: Bindings | None = None,
        n_cases: int | None = None,
    ) -> None:
        clean: dict[Edge, HeuristicsEdge] = {}
        for edge, value in (edges or {}).items():
            if not (
                isinstance(edge, tuple) and len(edge) == 2 and all(isinstance(x, str) for x in edge)
            ):
                raise ModelError(f"an edge must be a (source, target) pair of str, got {edge!r}")
            try:
                frequency, dependency = value
            except (TypeError, ValueError):
                raise ModelError(
                    f"edge {edge!r} needs a (frequency, dependency) pair, got {value!r}"
                ) from None
            if int(frequency) != frequency or frequency < 0 or not -1.0 <= dependency <= 1.0:
                raise ModelError(
                    f"edge {edge!r}: frequency must be a non-negative int and dependency lie "
                    f"in [-1, 1], got {value!r}"
                )
            clean[edge] = HeuristicsEdge(int(frequency), float(dependency))
        self._edges = dict(sorted(clean.items()))
        self._start = _counts(start_activities)
        self._end = _counts(end_activities)
        counts = _counts(activity_counts)
        mentioned = {x for edge in self._edges for x in edge} | set(self._start) | set(self._end)
        self._activities = tuple(sorted(mentioned | set(counts) | set(activities or ())))
        self._counts = {a: counts.get(a, 0) for a in self._activities}
        known = set(self._activities)
        self._inputs = _bindings(input_bindings, known, "input_bindings")
        self._outputs = _bindings(output_bindings, known, "output_bindings")
        self._n_cases = int(n_cases) if n_cases is not None else sum(self._start.values())

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities, sorted."""
        return self._activities

    @property
    def edges(self) -> Mapping[Edge, HeuristicsEdge]:
        """``{(source, target): HeuristicsEdge(frequency, dependency)}``, sorted by key."""
        return MappingProxyType(self._edges)

    @property
    def activity_counts(self) -> Mapping[str, int]:
        """``{activity: number of events}`` for every activity."""
        return MappingProxyType(self._counts)

    @property
    def start_activities(self) -> Mapping[str, int]:
        """``{activity: number of cases that start with it}``."""
        return MappingProxyType(self._start)

    @property
    def end_activities(self) -> Mapping[str, int]:
        """``{activity: number of cases that end with it}``."""
        return MappingProxyType(self._end)

    @property
    def input_bindings(self) -> Bindings:
        """``{activity: {frozenset of predecessors: count}}``; empty if not computed."""
        return MappingProxyType({k: MappingProxyType(v) for k, v in self._inputs.items()})

    @property
    def output_bindings(self) -> Bindings:
        """``{activity: {frozenset of successors: count}}``; empty if not computed."""
        return MappingProxyType({k: MappingProxyType(v) for k, v in self._outputs.items()})

    @property
    def has_bindings(self) -> bool:
        """Whether input or output bindings are present."""
        return bool(self._inputs or self._outputs)

    @property
    def n_cases(self) -> int:
        """Number of cases the net summarizes."""
        return self._n_cases

    def successors(self, activity: str, /) -> tuple[str, ...]:
        """Activities that depend on ``activity`` (sorted)."""
        self._check(activity)
        return tuple(b for a, b in self._edges if a == activity)

    def predecessors(self, activity: str, /) -> tuple[str, ...]:
        """Activities that ``activity`` depends on (sorted)."""
        self._check(activity)
        return tuple(a for a, b in self._edges if b == activity)

    def _check(self, activity: str) -> None:
        if activity not in self._counts:
            raise KeyError(f"no activity {activity!r} in this net; activities: {self._activities}")

    def to_table(self) -> Table:
        """Return the edges as a :class:`Table` (``source, target, frequency, dependency``)."""
        pairs = list(self._edges)
        return Table(
            {
                "source": np.array([a for a, _ in pairs], dtype=str),
                "target": np.array([b for _, b in pairs], dtype=str),
                "frequency": np.array([self._edges[p].frequency for p in pairs], dtype=np.int64),
                "dependency": np.array(
                    [self._edges[p].dependency for p in pairs], dtype=np.float64
                ),
            },
            units={"frequency": "count"},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`."""

        def dump(bindings: dict[str, dict[frozenset[str], int]]) -> dict[str, list[list[Any]]]:
            return {a: [[sorted(k), n] for k, n in rows.items()] for a, rows in bindings.items()}

        return {
            "type": "HeuristicsNet",
            "activities": list(self._activities),
            "edges": [[a, b, e.frequency, e.dependency] for (a, b), e in self._edges.items()],
            "activity_counts": dict(self._counts),
            "start_activities": dict(self._start),
            "end_activities": dict(self._end),
            "input_bindings": dump(self._inputs),
            "output_bindings": dump(self._outputs),
            "n_cases": self._n_cases,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> HeuristicsNet:
        """Rebuild a net from :meth:`to_dict` output."""

        def load(raw: Mapping[str, Any] | None) -> dict[str, dict[frozenset[str], int]]:
            return {a: {frozenset(k): n for k, n in rows} for a, rows in (raw or {}).items()}

        return cls(
            {(a, b): (f, d) for a, b, f, d in data.get("edges", [])},
            activities=data.get("activities"),
            activity_counts=data.get("activity_counts"),
            start_activities=data.get("start_activities"),
            end_activities=data.get("end_activities"),
            input_bindings=load(data.get("input_bindings")),
            output_bindings=load(data.get("output_bindings")),
            n_cases=data.get("n_cases"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HeuristicsNet):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    __hash__ = None  # type: ignore[assignment]

    def __getstate__(self) -> dict[str, Any]:
        return self.to_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        other = HeuristicsNet.from_dict(state)
        for slot in self.__slots__:
            setattr(self, slot, getattr(other, slot))

    def __repr__(self) -> str:
        def plural(n: int, one: str, many: str) -> str:
            return f"{n:,} {one if n == 1 else many}"

        parts = [
            plural(len(self._activities), "activity", "activities"),
            plural(len(self._edges), "dependency", "dependencies"),
            plural(self._n_cases, "case", "cases"),
        ]
        return f"HeuristicsNet({' · '.join(parts)})"
