"""``Markov``: a Markov chain over activities, of first or higher order."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from intarsia.core.errors import EmptyLogError, ModelError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.table import SHARE, Table
from intarsia.models.dfg import DFG, END, START
from intarsia.simulate._spec import as_mapping

__all__ = ["Markov"]

Segments = tuple[tuple[str, float], ...]
History = tuple[str, ...]


class Markov:
    """A Markov chain over activities: the next activity depends on the last ``order``.

    The chain starts in the empty history; a case ends when the artificial target
    ``Markov.END`` is drawn. A first-order chain is a directly-follows graph with
    probabilities.

    Parameters
    ----------
    transitions
        Either ``{(source, target): probability}`` for a first-order chain, with
        ``Markov.START`` as the source of first activities and ``Markov.END`` as the
        target that ends a case (the format of :meth:`intarsia.DFG.probabilities`); or, for
        any order, ``{history: {target: probability}}`` where ``history`` is the tuple of
        the most recent activities, oldest first (``()`` at the start of a case).
        Probabilities leaving a history are normalized.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> chain = sim.Markov(
    ...     {
    ...         (sim.START, "open"): 1.0,
    ...         ("open", "work"): 1.0,
    ...         ("work", "work"): 0.25,
    ...         ("work", "close"): 0.75,
    ...         ("close", sim.END): 1.0,
    ...     }
    ... )
    >>> chain
    Markov(order 1 · 3 activities · 5 transitions)
    >>> sim.play_out(chain, n_cases=1000, seed=1).variants().head(2)
    variant                    cases  share
    ⟨open, work, close⟩          755  75.5%
    ⟨open, work, work, close⟩    184  18.4%
    [2 rows × 3 columns]
    """

    __slots__ = ("_layout", "_order", "_table")
    START = START
    END = END

    def __init__(
        self,
        transitions: Mapping[Any, Any],
        /,
    ) -> None:
        transitions = as_mapping(
            transitions,
            "the transitions of a Markov chain",
            "{('a', 'b'): 0.7, ('a', Markov.END): 0.3}",
        )
        rows: dict[History, dict[str, float]] = {}
        for key, value in transitions.items():
            if isinstance(value, Mapping):
                if not isinstance(key, tuple) or any(not isinstance(a, str) for a in key):
                    raise ModelError(f"a history must be a tuple of activity labels, got {key!r}")
                history: History = key
                row = dict(value)
            else:
                if not (isinstance(key, tuple) and len(key) == 2):
                    raise ModelError(
                        f"a transition must be a (source, target) pair, got {key!r}; for "
                        "higher orders pass {history: {target: probability}}"
                    )
                history = () if key[0] == START else (key[0],)
                row = {key[1]: value}
            for target, p in row.items():
                if not isinstance(target, str) or target == START:
                    raise ModelError(f"invalid transition target {target!r}")
                p = float(p)
                if not np.isfinite(p) or p < 0:
                    raise ModelError(f"probability of {history!r} -> {target!r} must be >= 0")
                if p > 0:
                    rows.setdefault(history, {})
                    rows[history][target] = rows[history].get(target, 0.0) + p
        if () not in rows:
            raise ModelError(
                "a Markov chain needs first activities: transitions from Markov.START (or "
                "the empty history ())"
            )
        order = max(1, max(len(h) for h in rows))
        table: dict[History, dict[str, float]] = {}
        for history in sorted(rows, key=lambda h: (len(h), h)):
            row = rows[history]
            total = math.fsum(row.values())
            table[history] = {t: p / total for t, p in sorted(row.items())}
        for history, row in table.items():
            for target in row:
                following = (*history, target)[-order:]
                if target != END and following not in table:
                    raise ModelError(
                        f"after {following!r} the chain has no transitions; add at least "
                        f"{{{following!r}: {{Markov.END: 1.0}}}}"
                    )
        self._order = order
        self._table = table
        # Where a row was changed by a modifier: how its targets share the unit interval
        # (see _recoupled). Rows without an entry are laid out target by target, sorted.
        self._layout: dict[History, Segments] = {}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_dfg(cls, dfg: DFG, /, *, uniform: bool = False) -> Markov:
        """Read a directly-follows graph as a first-order chain.

        Parameters
        ----------
        dfg
            The graph. Its frequencies become probabilities.
        uniform
            Ignore the frequencies: every outgoing edge of an activity (and ending the
            case, if it is an end activity) is equally likely.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> dfg = ia.DFG.from_log(ia.EventLog.from_text("ab*3, ac"))
        >>> sim.Markov.from_dfg(dfg).probabilities()["a", "b"]
        0.75
        """
        if not dfg.start_activities or not dfg.end_activities:
            raise ModelError("a DFG needs start and end activities to be played out")
        if not uniform:
            return cls(dfg.probabilities())
        edges: dict[tuple[str, str], float] = {(START, a): 1.0 for a in dfg.start_activities}
        edges.update(dict.fromkeys(dfg.edges, 1.0))
        edges.update({(a, END): 1.0 for a in dfg.end_activities})
        return cls(edges)

    @classmethod
    def from_log(cls, log: EventLog, /, *, order: int = 1) -> Markov:
        """Estimate a chain of the given order from an event log (vectorized).

        A chain of order ``k`` reproduces the frequencies of all runs of ``k + 1``
        consecutive activities of the log.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia import simulate as sim
        >>> log = ia.EventLog.from_text("abab, ab")
        >>> sim.Markov.from_log(log).probabilities()["b", "a"]
        0.3333333333333333
        >>> sim.Markov.from_log(log, order=2).transitions["a", "b"]
        {'a': 0.3333333333333333, '■': 0.6666666666666666}
        """
        if order < 1:
            raise OptionError("order must be at least 1")
        if log.n_cases == 0:
            raise EmptyLogError("cannot estimate a Markov chain from an empty log")
        n = log.n_activities
        acts = log.activities
        # One row per event plus one per case end: the target (n stands for END) and the
        # `order` codes before it (-1 before the start of the case).
        lengths = log.case_lengths + 1
        total = int(lengths.sum())
        offsets = np.cumsum(lengths) - lengths
        target = np.full(total, n, dtype=np.int64)
        position = np.arange(total, dtype=np.int64) - np.repeat(offsets, lengths)
        is_event = position < np.repeat(log.case_lengths, lengths)
        target[is_event] = log.activity_codes
        columns = [target]
        for back in range(1, order + 1):
            previous = np.full(total, -1, dtype=np.int64)
            ok = position >= back
            previous[ok] = target[np.flatnonzero(ok) - back]
            columns.append(previous)
        stacked = np.stack(columns[::-1], axis=1)  # oldest history first, target last
        rows, counts = np.unique(stacked, axis=0, return_counts=True)
        table: dict[History, dict[str, float]] = {}
        for row, count in zip(rows.tolist(), counts.tolist(), strict=True):
            history = tuple(acts[c] for c in row[:-1] if c >= 0)
            table.setdefault(history, {})[END if row[-1] == n else acts[row[-1]]] = float(count)
        return cls(table)

    # ------------------------------------------------------------------ data

    @property
    def order(self) -> int:
        """How many previous activities the next one depends on."""
        return self._order

    @property
    def activities(self) -> tuple[str, ...]:
        """All activities, sorted."""
        return tuple(sorted({t for row in self._table.values() for t in row if t != END}))

    @property
    def transitions(self) -> dict[History, dict[str, float]]:
        """``{history: {target: probability}}`` (a copy)."""
        return {history: dict(row) for history, row in self._table.items()}

    def probabilities(self) -> dict[tuple[Any, str], float]:
        """Return ``{(source, target): probability}``.

        For a first-order chain the source is an activity or ``Markov.START``, as in
        :meth:`intarsia.DFG.probabilities`; for higher orders it is the history tuple.
        """
        out: dict[tuple[Any, str], float] = {}
        for history, row in self._table.items():
            source: Any = history
            if self._order == 1:
                source = history[0] if history else START
            for target, p in row.items():
                out[source, target] = p
        return out

    def to_table(self) -> Table:
        """Return the transitions as a :class:`~intarsia.Table`.

        The columns are ``history, target, probability``.
        """
        items = [(h, t, p) for h, row in self._table.items() for t, p in row.items()]
        return Table(
            {
                "history": np.fromiter((h for h, _, _ in items), dtype=object, count=len(items)),
                "target": np.array([t for _, t, _ in items], dtype=str),
                "probability": np.array([p for _, _, p in items], dtype=np.float64),
            },
            units={"probability": SHARE},
        )

    # ------------------------------------------------------------------ modifiers

    def _histories(self, source: Any) -> list[History]:
        if isinstance(source, tuple):
            found = [source] if source in self._table else []
        elif source == START:
            found = [()]
        else:
            found = [h for h in self._table if h and h[-1] == source]
        if not found:
            raise ModelError(f"the chain has no transitions from {source!r}")
        return found

    def segments(self, history: History, /) -> Segments:
        """How the targets after ``history`` share the unit interval of the random draw."""
        found = self._layout.get(history)
        return found if found is not None else tuple(self._table[history].items())

    def _replaced(self, rows: Mapping[History, Mapping[str, float]]) -> Markov:
        """A chain with other probabilities in some rows, coupled to this one."""
        table = self.transitions
        layout = dict(self._layout)
        for history, row in rows.items():
            total = math.fsum(row.values())
            wanted = {t: p / total for t, p in sorted(row.items()) if p > 0}
            layout[history] = _recoupled(self.segments(history), wanted)
            table[history] = wanted
        new = Markov(table)
        new._layout = {h: seg for h, seg in layout.items() if h in new._table}
        return new

    def into(self, activity: str, /) -> list[History]:
        """The histories from which ``activity`` can follow directly."""
        return [h for h, row in self._table.items() if activity in row]

    def with_activity(
        self, activity: str, /, *, probability: float | None = None, scale: float | None = None
    ) -> Markov:
        """Return a chain in which every transition into ``activity`` is rescaled.

        Parameters
        ----------
        activity
            The activity that becomes rarer, more frequent, or disappears.
        probability
            ``0.0`` removes every transition into the activity. Another value is only
            meaningful when a single transition leads to the activity.
        scale
            Multiply the probability of every transition into the activity.

        The other transitions of each source keep their proportions.

        Examples
        --------
        >>> from intarsia import simulate as sim
        >>> chain = sim.Markov(
        ...     {
        ...         (sim.START, "a"): 1,
        ...         ("a", "b"): 0.5,
        ...         ("a", "c"): 0.25,
        ...         ("a", sim.END): 0.25,
        ...         ("b", sim.END): 1,
        ...         ("c", "b"): 0.5,
        ...         ("c", sim.END): 0.5,
        ...     }
        ... )
        >>> chain.with_activity("b", probability=0.0).probabilities()["a", "c"]
        0.5
        >>> chain.with_activity("b", scale=0.5).probabilities()["c", "b"]
        0.25
        """
        if (probability is None) == (scale is None):
            raise OptionError("give either probability= or scale=")
        sources = self.into(activity)
        if not sources:
            raise ModelError(
                f"the chain has no transition into {activity!r}; activities are "
                f"{list(self.activities)}"
            )
        if scale is not None and not scale >= 0:
            raise OptionError(f"scale must not be negative, got {scale!r}")
        if probability is not None and not 0.0 <= probability <= 1.0:
            raise OptionError(f"a probability must lie in [0, 1], got {probability!r}")
        if probability not in (None, 0.0) and len(sources) > 1:
            raise ModelError(
                f"{activity!r} can follow {len(sources)} different histories, so one "
                "probability for it is ambiguous; name the transition (source, target)"
            )
        rows: dict[History, dict[str, float]] = {}
        for history in sources:
            row = dict(self._table[history])
            old = row[activity]
            new = old * scale if scale is not None else float(probability)  # type: ignore[arg-type]
            if new > 1.0 + 1e-12:
                raise ModelError(
                    f"scale={scale!r} would give {history!r} -> {activity!r} the "
                    f"probability {new:g}"
                )
            new = min(new, 1.0)
            rest = 1.0 - old
            if rest <= 0 and new < 1:
                raise ModelError(
                    f"{activity!r} is the only transition from {history!r}; it cannot "
                    "become less likely there. Remove the activity with without(...)"
                )
            rows[history] = {
                t: new if t == activity else q * (1.0 - new) / rest for t, q in row.items()
            }
        return self._replaced(rows)

    def with_probability(self, source: Any, target: str, probability: float, /) -> Markov:
        """Return a chain in which ``source -> target`` has the given probability.

        The other transitions leaving ``source`` keep their proportions. ``source`` is an
        activity (all histories ending with it), ``Markov.START`` or a history tuple.

        The new chain is *coupled* to the old one: played out with the same seed, a case
        takes the same step as before wherever the probabilities allow it. Lowering a
        probability only moves cases away from that target; raising it only moves cases
        to it.

        Examples
        --------
        >>> from intarsia import simulate as sim
        >>> chain = sim.Markov(
        ...     {(sim.START, "a"): 1, ("a", "b"): 1, ("a", sim.END): 1, ("b", sim.END): 1}
        ... )
        >>> chain.with_probability("a", "b", 0.9).probabilities()["a", sim.END]
        0.09999999999999998
        """
        p = float(probability)
        if not 0.0 <= p <= 1.0:
            raise OptionError(f"a probability must lie in [0, 1], got {probability!r}")
        rows: dict[History, dict[str, float]] = {}
        for history in self._histories(source):
            row = self._table[history]
            rest = math.fsum(q for t, q in row.items() if t != target)
            if rest == 0 and p < 1:
                raise ModelError(
                    f"{target!r} is the only transition from {history!r}; its probability "
                    "cannot be lowered"
                )
            new = {t: q * (1.0 - p) / rest for t, q in row.items() if t != target}
            new[target] = p
            rows[history] = new
        return self._replaced(rows)

    def without(self, activity: str, /) -> Markov:
        """Return a first-order chain that skips ``activity``.

        Whatever led to the activity now leads to what followed it, with the combined
        probabilities.
        """
        if self._order != 1:
            raise ModelError(
                "removing an activity is only defined for a first-order chain; fit the "
                "chain again on a log without the activity"
            )
        if (activity,) not in self._table:
            raise ModelError(f"the chain has no activity {activity!r}")
        table = self.transitions
        row = table.pop((activity,))
        again = row.pop(activity, 0.0)
        if again >= 1.0:
            raise ModelError(f"{activity!r} only leads to itself; it cannot be removed")
        onward = {t: p / (1.0 - again) for t, p in row.items()}
        for other in table.values():
            through = other.pop(activity, 0.0)
            for target, p in onward.items():
                other[target] = other.get(target, 0.0) + through * p
        reachable: dict[History, dict[str, float]] = {}
        stack: list[History] = [()]
        while stack:
            history = stack.pop()
            if history in reachable:
                continue
            reachable[history] = table[history]
            stack.extend((t,) for t in table[history] if t != END)
        return Markov(reachable)

    # ------------------------------------------------------------------ identity

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Markov):
            return NotImplemented
        return self._table == other._table and self._layout == other._layout

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (_restore, (self._table, self._layout))

    def __repr__(self) -> str:
        n = len(self.activities)
        arcs = sum(len(row) for row in self._table.values())
        return (
            f"Markov(order {self._order} · {n} {'activity' if n == 1 else 'activities'} · "
            f"{arcs} transitions)"
        )


def _restore(table: dict[History, dict[str, float]], layout: dict[History, Segments]) -> Markov:
    chain = Markov(table)
    chain._layout = dict(layout)
    return chain


def _recoupled(old: Segments, wanted: Mapping[str, float]) -> Segments:
    """Lay out new probabilities over the unit interval, moving as little as possible.

    ``old`` is a sequence of ``(target, length)`` pieces that fill ``[0, 1)``; the next
    activity of a case is the target of the piece its random number falls into. Each
    target keeps the front part of its pieces, as much as its new probability allows.
    What targets with a lower probability give up goes to the targets with a higher one,
    in proportion to what they gain. A random number that pointed at a target therefore
    still points at it unless that target lost probability: the smallest possible change
    (a maximal coupling), which is what makes what-if runs comparable case by case.
    """
    before: dict[str, float] = {}
    for target, length in old:
        before[target] = before.get(target, 0.0) + length
    keep = {t: min(1.0, wanted.get(t, 0.0) / p) if p > 0 else 0.0 for t, p in before.items()}
    gain = {t: q - before.get(t, 0.0) for t, q in wanted.items() if q > before.get(t, 0.0)}
    total_gain = math.fsum(gain.values())
    out: list[tuple[str, float]] = []

    def put(target: str, length: float) -> None:
        if length <= 0:
            return
        if out and out[-1][0] == target:
            out[-1] = (target, out[-1][1] + length)
        else:
            out.append((target, length))

    for target, length in old:
        kept = length * keep[target]
        put(target, kept)
        freed = length - kept
        if freed > 0 and total_gain > 0:
            for other, extra in gain.items():
                put(other, freed * extra / total_gain)
    if not out:  # nothing to start from: plain layout
        return tuple(wanted.items())
    return tuple(out)
