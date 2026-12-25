"""The reachability graph of a Petri net as a small transition system."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

import numpy as np

from intarsia.core._text import count_noun
from intarsia.core.errors import ModelError, OptionError, SearchBudgetError
from intarsia.core.piece import piece
from intarsia.core.table import Table
from intarsia.models.dfg import DFG
from intarsia.models.petri import Marking, PetriNet, Transition

__all__ = ["StateBudgetError", "TransitionSystem", "net_to_dfg", "reachability_graph"]


class StateBudgetError(SearchBudgetError, ModelError):
    """Exploring the behaviour of a net exceeded the budget it was given.

    A :class:`~intarsia.core.SearchBudgetError`: raise ``max_states`` (or ``limit``), or use a
    smaller or bounded net. It is a :class:`~intarsia.core.ModelError` as well, which is what
    these functions raised for this before the budget error existed, so
    ``except ModelError`` keeps working.
    """


Step = tuple[Transition, int]


class TransitionSystem:
    """A finite transition system: states connected by labeled steps.

    Produced by :func:`reachability_graph`, where every state is a reachable
    :class:`~intarsia.models.Marking` of a Petri net and every step is the firing of a
    transition. States are numbered in breadth-first order from the initial state, which
    is always state ``0``. The object is immutable.

    Parameters
    ----------
    states
        The markings; the position of a marking is its state number.
    edges
        ``(source state, transition, target state)`` triples.
    final_states
        Numbers of the accepting states.
    initial
        Number of the initial state.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.convert.to_petri(ia.seq("a", ia.xor("b", "c")))
    >>> ts = ia.convert.reachability_graph(net)
    >>> ts
    TransitionSystem(3 states · 3 steps · 1 final)
    >>> [(t.label, target) for t, target in ts.successors(1)]
    [('b', 2), ('c', 2)]
    >>> sorted(ts.traces(max_length=5))
    [('a', 'b'), ('a', 'c')]
    """

    __slots__ = ("_edges", "_final", "_index", "_initial", "_pred", "_states", "_succ")
    __array_ufunc__ = None

    def __init__(
        self,
        states: tuple[Marking, ...],
        edges: tuple[tuple[int, Transition, int], ...],
        *,
        final_states: frozenset[int] = frozenset(),
        initial: int = 0,
    ) -> None:
        self._states = tuple(states)
        self._edges = tuple(edges)
        self._final = frozenset(final_states)
        self._initial = int(initial)
        n = len(self._states)
        if n and not 0 <= self._initial < n:
            raise ModelError(f"initial state {initial!r} is not one of the {n} states")
        succ: list[list[Step]] = [[] for _ in range(n)]
        pred: list[list[Step]] = [[] for _ in range(n)]
        for source, transition, target in self._edges:
            if not (0 <= source < n and 0 <= target < n):
                raise ModelError(f"step ({source}, {transition!r}, {target}) leaves the state set")
            succ[source].append((transition, target))
            pred[target].append((transition, source))
        self._succ = tuple(tuple(steps) for steps in succ)
        self._pred = tuple(tuple(steps) for steps in pred)
        self._index: dict[Marking, int] | None = None

    # ------------------------------------------------------------------ data

    @property
    def states(self) -> tuple[Marking, ...]:
        """The markings, in state order."""
        return self._states

    @property
    def edges(self) -> tuple[tuple[int, Transition, int], ...]:
        """All steps as ``(source state, transition, target state)``."""
        return self._edges

    @property
    def initial(self) -> int:
        """Number of the initial state."""
        return self._initial

    @property
    def final_states(self) -> frozenset[int]:
        """Numbers of the accepting states (reachable states equal to the final marking)."""
        return self._final

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self._states)

    @property
    def n_edges(self) -> int:
        """Number of steps."""
        return len(self._edges)

    def __len__(self) -> int:
        return len(self._states)

    def __iter__(self) -> Iterator[Marking]:
        return iter(self._states)

    def index(self, marking: Marking, /) -> int:
        """Return the state number of ``marking``.

        Raises
        ------
        KeyError
            If the marking is not a state (it is not reachable).
        """
        if self._index is None:
            self._index = {state: i for i, state in enumerate(self._states)}
        try:
            return self._index[marking]
        except KeyError:
            raise KeyError(f"{marking!r} is not a state of this transition system") from None

    def successors(self, state: int, /) -> tuple[Step, ...]:
        """Steps leaving ``state`` as ``(transition, target state)`` pairs."""
        return self._succ[state]

    def predecessors(self, state: int, /) -> tuple[Step, ...]:
        """Steps entering ``state`` as ``(transition, source state)`` pairs."""
        return self._pred[state]

    @property
    def deadlocks(self) -> tuple[int, ...]:
        """States without a successor that are not final."""
        return tuple(i for i, steps in enumerate(self._succ) if not steps and i not in self._final)

    def can_finish(self) -> frozenset[int]:
        """Return the states from which some final state is reachable."""
        seen = set(self._final)
        stack = list(seen)
        while stack:
            for _, source in self._pred[stack.pop()]:
                if source not in seen:
                    seen.add(source)
                    stack.append(source)
        return frozenset(seen)

    # ------------------------------------------------------------------ language

    def traces(self, *, max_length: int, limit: int | None = 100_000) -> frozenset[tuple[str, ...]]:
        """Enumerate the accepted traces with at most ``max_length`` events.

        A trace is the sequence of labels along a path from the initial state to a final
        state; silent steps leave no label.

        Parameters
        ----------
        max_length
            Longest trace to report. A bound is needed because loops make the language
            infinite.
        limit
            Safety bound on the number of (state, prefix) pairs explored; ``None``
            disables it.

        Raises
        ------
        SearchBudgetError
            If more than ``limit`` pairs would have to be explored (a
            :class:`StateBudgetError`, which is also a ``ModelError``).
        """
        if max_length < 0:
            raise OptionError(f"max_length must not be negative, got {max_length!r}")
        if not self._states:
            return frozenset()
        alive = self.can_finish()
        if self._initial not in alive:
            return frozenset()
        start: tuple[int, tuple[str, ...]] = (self._initial, ())
        seen = {start}
        stack = [start]
        accepted: set[tuple[str, ...]] = set()
        while stack:
            state, prefix = stack.pop()
            if state in self._final:
                accepted.add(prefix)
            for transition, target in self._succ[state]:
                if target not in alive:
                    continue
                if transition.label is None:
                    item = (target, prefix)
                elif len(prefix) < max_length:
                    item = (target, (*prefix, transition.label))
                else:
                    continue
                if item not in seen:
                    seen.add(item)
                    stack.append(item)
                    if limit is not None and len(seen) > limit:
                        raise StateBudgetError(
                            f"more than {limit:,} (state, prefix) pairs while enumerating "
                            f"traces up to length {max_length}; lower max_length or raise "
                            "limit"
                        )
        return frozenset(accepted)

    # ------------------------------------------------------------------ exports

    def to_table(self) -> Table:
        """Return the steps as a :class:`Table`.

        Columns ``source`` and ``target`` (state numbers), ``transition`` (name) and
        ``label`` (``None`` for a silent transition).
        """
        return Table(
            {
                "source": np.array([s for s, _, _ in self._edges], dtype=np.int64),
                "transition": np.array([t.name for _, t, _ in self._edges], dtype=str),
                "label": np.fromiter(
                    (t.label for _, t, _ in self._edges), dtype=object, count=len(self._edges)
                ),
                "target": np.array([d for _, _, d in self._edges], dtype=np.int64),
            }
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransitionSystem):
            return NotImplemented
        return (
            self._states == other._states
            and self._edges == other._edges
            and self._final == other._final
            and self._initial == other._initial
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[object, ...]:
        return (_rebuild, (self._states, self._edges, self._final, self._initial))

    def __repr__(self) -> str:
        return (
            f"TransitionSystem({count_noun(len(self._states), 'state')} · "
            f"{count_noun(len(self._edges), 'step')} · {len(self._final)} final)"
        )


def _rebuild(
    states: tuple[Marking, ...],
    edges: tuple[tuple[int, Transition, int], ...],
    final: frozenset[int],
    initial: int,
) -> TransitionSystem:
    return TransitionSystem(states, edges, final_states=final, initial=initial)


@piece
def reachability_graph(net: PetriNet, /, *, max_states: int = 100_000) -> TransitionSystem:
    """Explore every marking reachable from the initial marking of a Petri net.

    Parameters
    ----------
    net
        The net; its :attr:`~intarsia.models.PetriNet.initial_marking` is state ``0`` and a
        reachable marking equal to its ``final_marking`` is the final state.
    max_states
        Upper bound on the number of markings. An unbounded net has infinitely many, and
        concurrency makes the graph grow exponentially, so exploration must be capped.

    Returns
    -------
    TransitionSystem
        States in breadth-first order; the steps leaving a state are ordered by
        transition name.

    Raises
    ------
    SearchBudgetError
        If more than ``max_states`` markings are reachable (a :class:`StateBudgetError`,
        which is also a ``ModelError``).

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.convert.to_petri(ia.par("a", "b"))
    >>> ts = net | ia.convert.reachability_graph()
    >>> ts.n_states, ts.n_edges, ts.deadlocks
    (6, 6, ())
    >>> sorted(ts.traces(max_length=2))
    [('a', 'b'), ('b', 'a')]
    >>> grow = ia.PetriNet(["p"], ["a"], [("a", "p")])  # a fires forever: unbounded
    >>> ia.convert.reachability_graph(grow, max_states=50)
    Traceback (most recent call last):
        ...
    intarsia.convert._reach.StateBudgetError: the net has more than 50 reachable markings ...
    """
    if not isinstance(net, PetriNet):
        raise ModelError(f"reachability_graph expects a PetriNet, got {type(net).__name__}")
    if max_states < 1:
        raise OptionError(f"max_states must be at least 1, got {max_states!r}")
    places = net.places
    position = {place: i for i, place in enumerate(places)}
    transitions = net.transitions
    consume = [[(position[p], w) for p, w in net.preset(t).items()] for t in transitions]
    produce = [[(position[p], w) for p, w in net.postset(t).items()] for t in transitions]

    def encode(marking: Marking) -> tuple[int, ...]:
        vector = [0] * len(places)
        for place, tokens in marking.items():
            vector[position[place]] = tokens
        return tuple(vector)

    first = encode(net.initial_marking)
    numbers = {first: 0}
    vectors = [first]
    edges: list[tuple[int, Transition, int]] = []
    queue = deque([first])
    while queue:
        current = queue.popleft()
        source = numbers[current]
        for k, transition in enumerate(transitions):
            if any(current[i] < w for i, w in consume[k]):
                continue
            tokens = list(current)
            for i, w in consume[k]:
                tokens[i] -= w
            for i, w in produce[k]:
                tokens[i] += w
            following = tuple(tokens)
            target = numbers.get(following)
            if target is None:
                if len(vectors) >= max_states:
                    raise StateBudgetError(
                        f"the net has more than {max_states:,} reachable markings (it may be "
                        "unbounded); raise the bound with reachability_graph(net, "
                        "max_states=...) if the net is merely large"
                    )
                target = numbers[following] = len(vectors)
                vectors.append(following)
                queue.append(following)
            edges.append((source, transition, target))
    final = numbers.get(encode(net.final_marking))
    states = tuple(
        Marking({places[i]: tokens for i, tokens in enumerate(vector) if tokens})
        for vector in vectors
    )
    return TransitionSystem(
        states, tuple(edges), final_states=frozenset() if final is None else frozenset({final})
    )


def net_to_dfg(net: PetriNet, max_states: int) -> DFG:
    """Directly-follows graph of the accepted language of a bounded net."""
    system = reachability_graph(net, max_states=max_states)
    alive = system.can_finish()
    if system.initial not in alive:
        raise ModelError(
            "the final marking of the net is not reachable from its initial marking, so the "
            "net accepts no trace and has no directly-follows graph"
        )
    # nxt[s]: labels that can occur next from s (through silent steps);
    # done[s]: a final state is reachable from s through silent steps only.
    nxt: list[set[str]] = [set() for _ in system.states]
    done = [state in system.final_states for state in range(system.n_states)]
    silent_into: list[list[int]] = [[] for _ in system.states]
    for source, transition, target in system.edges:
        if source not in alive or target not in alive:
            continue
        if transition.label is None:
            silent_into[target].append(source)
        else:
            nxt[source].add(transition.label)
    work = [state for state in range(system.n_states) if nxt[state] or done[state]]
    while work:
        state = work.pop()
        for source in silent_into[state]:
            grown = not nxt[state] <= nxt[source] or (done[state] and not done[source])
            if grown:
                nxt[source] |= nxt[state]
                done[source] = done[source] or done[state]
                work.append(source)
    edges: set[tuple[str, str]] = set()
    end: set[str] = set()
    for source, transition, target in system.edges:
        if transition.label is None or source not in alive or target not in alive:
            continue
        edges.update((transition.label, label) for label in nxt[target])
        if done[target]:
            end.add(transition.label)
    start = nxt[system.initial]
    activities = sorted(start | end | {x for edge in edges for x in edge})
    return DFG(
        dict.fromkeys(sorted(edges), 1),
        activities=activities,
        start_activities=dict.fromkeys(sorted(start), 1),
        end_activities=dict.fromkeys(sorted(end), 1),
        activity_counts=dict.fromkeys(activities, 1),
        n_cases=0,
    )
