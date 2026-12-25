"""Footprints: the ordering relations between every pair of activities."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.convert import to_dfg
from intarsia.core._text import format_grid
from intarsia.core.errors import ModelError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.core.table import Table
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet
from intarsia.models.tree import ProcessTree

__all__ = ["CAUSES", "CHOICE", "FOLLOWS", "PARALLEL", "Footprints", "footprints"]

CAUSES = "→"
"""``a → b``: ``b`` directly follows ``a``, never the other way round (causality)."""
FOLLOWS = "←"
"""``a ← b``: ``a`` directly follows ``b``, never the other way round (reverse causality)."""
PARALLEL = "∥"
"""``a ∥ b``: each directly follows the other."""
CHOICE = "#"
"""``a # b``: neither directly follows the other."""

Pair = tuple[str, str]


class Footprints:
    """The footprint matrix of a log or model.

    For every pair of activities exactly one relation holds, read off the directly-follows
    pairs:

    ======  =====================================================  ====================
    symbol  meaning                                                constant
    ======  =====================================================  ====================
    ``→``   ``b`` directly follows ``a`` but not the reverse       :data:`CAUSES`
    ``←``   ``a`` directly follows ``b`` but not the reverse       :data:`FOLLOWS`
    ``∥``   both directions occur                                  :data:`PARALLEL`
    ``#``   neither direction occurs                               :data:`CHOICE`
    ======  =====================================================  ====================

    Two logs, two models, or a log and a model can be compared by comparing their
    footprints: ``==`` tells whether they agree on every pair.

    Parameters
    ----------
    activities
        All activities; activities mentioned elsewhere are added.
    directly_follows
        The pairs ``(a, b)`` such that ``b`` directly follows ``a``.
    start_activities, end_activities
        Activities a case may start or end with.

    Examples
    --------
    >>> import intarsia as ia
    >>> fp = ia.discover.footprints(ia.datasets.simple("L1"))
    >>> fp
       a  b  c  d  e
    a  #  →  →  #  →
    b  ←  #  ∥  →  #
    c  ←  ∥  #  →  #
    d  #  ←  ←  #  ←
    e  ←  #  #  →  #
    start: a · end: d
    >>> fp.relation("b", "c"), fp.relation("a", "b"), fp.relation("b", "a")
    ('∥', '→', '←')
    >>> sorted(fp.causality)
    [('a', 'b'), ('a', 'c'), ('a', 'e'), ('b', 'd'), ('c', 'd'), ('e', 'd')]
    >>> fp == ia.discover.footprints(ia.ProcessTree.parse("->('a', X(+('b', 'c'), 'e'), 'd')"))
    True
    """

    __slots__ = ("_activities", "_end", "_follows", "_index", "_start")
    __array_ufunc__ = None

    def __init__(
        self,
        activities: Iterable[str] = (),
        directly_follows: Iterable[Pair] = (),
        *,
        start_activities: Iterable[str] = (),
        end_activities: Iterable[str] = (),
    ) -> None:
        pairs = set()
        for pair in directly_follows:
            if not (
                isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(x, str) for x in pair)
            ):
                raise ModelError(
                    f"a directly-follows pair must be a (source, target) pair of str, got {pair!r}"
                )
            pairs.add(pair)
        self._start = tuple(sorted(set(start_activities)))
        self._end = tuple(sorted(set(end_activities)))
        mentioned = {x for pair in pairs for x in pair} | set(self._start) | set(self._end)
        self._activities = tuple(sorted(mentioned | set(activities)))
        if any(not isinstance(a, str) for a in self._activities):
            raise ModelError("activity labels must be str")
        self._index = {a: i for i, a in enumerate(self._activities)}
        n = len(self._activities)
        follows = np.zeros((n, n), dtype=bool)
        for a, b in pairs:
            follows[self._index[a], self._index[b]] = True
        follows.flags.writeable = False
        self._follows = follows

    # ------------------------------------------------------------------ data

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities, sorted."""
        return self._activities

    @property
    def start_activities(self) -> tuple[str, ...]:
        """Activities a case may start with, sorted."""
        return self._start

    @property
    def end_activities(self) -> tuple[str, ...]:
        """Activities a case may end with, sorted."""
        return self._end

    def _pairs(self, mask: NDArray[np.bool_]) -> frozenset[Pair]:
        acts = self._activities
        rows, cols = np.nonzero(mask)
        return frozenset(
            (acts[i], acts[j]) for i, j in zip(rows.tolist(), cols.tolist(), strict=True)
        )

    @property
    def directly_follows(self) -> frozenset[Pair]:
        """Pairs ``(a, b)`` such that ``b`` directly follows ``a``."""
        return self._pairs(self._follows)

    @property
    def causality(self) -> frozenset[Pair]:
        """Pairs with ``a → b``."""
        return self._pairs(self._follows & ~self._follows.T)

    @property
    def parallel(self) -> frozenset[Pair]:
        """Pairs with ``a ∥ b`` (each pair appears in both orders)."""
        return self._pairs(self._follows & self._follows.T)

    @property
    def choice(self) -> frozenset[Pair]:
        """Pairs with ``a # b`` (both orders; ``(a, a)`` unless ``a`` follows itself)."""
        return self._pairs(~self._follows & ~self._follows.T)

    def relation(self, a: str, b: str, /) -> str:
        """Return the relation between ``a`` and ``b``: ``→``, ``←``, ``∥`` or ``#``."""
        for activity in (a, b):
            if activity not in self._index:
                raise KeyError(
                    f"no activity {activity!r} in these footprints; activities: {self._activities}"
                )
        i, j = self._index[a], self._index[b]
        forward, backward = bool(self._follows[i, j]), bool(self._follows[j, i])
        if forward and backward:
            return PARALLEL
        if forward:
            return CAUSES
        return FOLLOWS if backward else CHOICE

    def matrix(self) -> NDArray[np.str_]:
        """Return the relations as an ``(n, n)`` array of symbols aligned with ``activities``.

        Row ``a``, column ``b`` holds the relation of ``a`` to ``b``.
        """
        forward, backward = self._follows, self._follows.T
        out = np.full(forward.shape, CHOICE, dtype="<U1")
        out[forward & ~backward] = CAUSES
        out[backward & ~forward] = FOLLOWS
        out[forward & backward] = PARALLEL
        out.flags.writeable = False
        return out

    # ------------------------------------------------------------------ exports

    def to_table(self) -> Table:
        """Return the matrix as a :class:`Table`: one row and one column per activity.

        The first column, ``activity``, names the row (``_activity`` if an activity is
        itself called "activity").
        """
        key = "activity"
        while key in self._index:
            key = "_" + key
        matrix = self.matrix()
        data: dict[str, Any] = {key: np.array(self._activities, dtype=str)}
        for j, activity in enumerate(self._activities):
            data[activity] = matrix[:, j]
        return Table(data)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`."""
        return {
            "type": "Footprints",
            "activities": list(self._activities),
            "directly_follows": [list(pair) for pair in sorted(self.directly_follows)],
            "start_activities": list(self._start),
            "end_activities": list(self._end),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> Footprints:
        """Rebuild footprints from :meth:`to_dict` output."""
        return cls(
            data.get("activities", ()),
            [(a, b) for a, b in data.get("directly_follows", ())],
            start_activities=data.get("start_activities", ()),
            end_activities=data.get("end_activities", ()),
        )

    # ------------------------------------------------------------------ identity

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Footprints):
            return NotImplemented
        return (
            self._activities == other._activities
            and self._start == other._start
            and self._end == other._end
            and bool(np.array_equal(self._follows, other._follows))
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (Footprints.from_dict, (self.to_dict(),))

    def __repr__(self) -> str:
        acts = self._activities
        if not acts:
            return "Footprints(0 activities)"
        matrix = self.matrix().tolist()
        rows = [[a, *matrix[i]] for i, a in enumerate(acts)]
        lines = format_grid(["", *acts], rows, [False] * (len(acts) + 1))
        lines.append(f"start: {', '.join(self._start)} · end: {', '.join(self._end)}")
        return "\n".join(lines)


@piece
def footprints(subject: EventLog | DFG | ProcessTree | PetriNet | HeuristicsNet, /) -> Footprints:
    """Compute the footprint matrix of an event log or of a process model.

    Parameters
    ----------
    subject
        An event log (its observed directly-follows pairs are used) or a model: a
        :class:`~intarsia.models.DFG`, a :class:`~intarsia.models.ProcessTree`, a bounded
        :class:`~intarsia.models.PetriNet` or a :class:`~intarsia.models.HeuristicsNet`, whose
        possible directly-follows pairs are derived with :func:`intarsia.convert.to_dfg`.

    Returns
    -------
    Footprints
        The relations between all pairs of activities. An empty log gives empty
        footprints.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb")
    >>> log | ia.discover.footprints()
       a  b  c
    a  #  →  →
    b  ←  #  ∥
    c  ←  ∥  #
    start: a · end: b, c
    >>> model = ia.discover.footprints(ia.seq("a", ia.xor("b", "c")))
    >>> model == ia.discover.footprints(log), model.relation("b", "c")
    (False, '#')
    """
    if isinstance(subject, EventLog):
        graph = DFG.from_log(subject) if subject.n_events else DFG()
    elif isinstance(subject, DFG | ProcessTree | PetriNet | HeuristicsNet):
        graph = to_dfg(subject)
    else:
        raise ModelError(
            "footprints expects an EventLog, DFG, ProcessTree, PetriNet or HeuristicsNet, got "
            f"{type(subject).__name__}"
        )
    return Footprints(
        graph.activities,
        graph.edges,
        start_activities=graph.start_activities,
        end_activities=graph.end_activities,
    )
