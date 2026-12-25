"""``PetriNet``: places, transitions, weighted arcs and markings, with firing semantics."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, TypeAlias

from intarsia.core.errors import ModelError
from intarsia.models._plot import Plottable

__all__ = ["Marking", "PetriNet", "Place", "Transition"]

_SAME: Any = object()


@dataclass(frozen=True, slots=True)
class Place:
    """A place of a Petri net, identified by its name.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.Place("p1"), ia.Place("p1") == ia.Place("p1")
    (Place('p1'), True)
    """

    name: str

    def __repr__(self) -> str:
        return f"Place({self.name!r})"


@dataclass(frozen=True, slots=True)
class Transition:
    """A transition of a Petri net.

    Attributes
    ----------
    name
        Unique identifier inside the net.
    label
        The activity the transition stands for; ``None`` means the transition is *silent*
        (a tau step that leaves no event in the log).

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.Transition("t1", "pay"), ia.Transition("skip").label is None
    (Transition('t1', label='pay'), True)
    """

    name: str
    label: str | None = None

    @property
    def is_silent(self) -> bool:
        """Whether the transition has no label."""
        return self.label is None

    def __repr__(self) -> str:
        if self.label == self.name:
            return f"Transition({self.name!r})"
        return f"Transition({self.name!r}, label={self.label!r})"


Node: TypeAlias = Place | Transition
MarkingLike: TypeAlias = "Marking | Mapping[Place | str, int] | Iterable[Place | str]"


class Marking(Mapping[Place, int]):
    """An immutable multiset of places: how many tokens each place holds.

    Build it from a mapping ``{place: tokens}`` or from an iterable of places (repeats
    add tokens). Place names may be given instead of :class:`Place` objects. Places with
    zero tokens are not stored; looking one up returns ``0``.

    Examples
    --------
    >>> import intarsia as ia
    >>> m = ia.Marking(["p1", "p1", "p2"])
    >>> m, m["p1"], m["elsewhere"], m.total
    (Marking({p1: 2, p2: 1}), 2, 0, 3)
    >>> m - ia.Marking(["p1"]) + ia.Marking({"p3": 1})
    Marking({p1: 1, p2: 1, p3: 1})
    >>> ia.Marking(["p1"]) <= m, m == ia.Marking({"p2": 1, "p1": 2})
    (True, True)
    """

    __slots__ = ("_hash", "_tokens")

    def __init__(self, tokens: MarkingLike | None = None, /) -> None:
        counts: dict[Place, int] = {}
        if tokens is None:
            pass
        elif isinstance(tokens, Mapping):
            for key, value in tokens.items():
                if isinstance(value, bool) or int(value) != value or value < 0:
                    raise ModelError(f"token count of {key!r} must be a non-negative int")
                if value:
                    counts[_place(key)] = counts.get(_place(key), 0) + int(value)
        elif isinstance(tokens, str | Place):
            raise ModelError(
                f"Marking expects a mapping or an iterable of places; for one place write "
                f"Marking([{tokens!r}])"
            )
        else:
            for key in tokens:
                place = _place(key)
                counts[place] = counts.get(place, 0) + 1
        self._tokens = dict(sorted(counts.items(), key=lambda kv: kv[0].name))
        self._hash: int | None = None

    def __getitem__(self, place: Place | str) -> int:
        return self._tokens.get(_place(place), 0)

    def __iter__(self) -> Iterator[Place]:
        return iter(self._tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def __contains__(self, place: object) -> bool:
        return isinstance(place, Place | str) and _place(place) in self._tokens

    @property
    def total(self) -> int:
        """Total number of tokens."""
        return sum(self._tokens.values())

    def __add__(self, other: Marking) -> Marking:
        if not isinstance(other, Marking):
            return NotImplemented
        merged = dict(self._tokens)
        for place, n in other._tokens.items():
            merged[place] = merged.get(place, 0) + n
        return Marking(merged)

    def __sub__(self, other: Marking) -> Marking:
        if not isinstance(other, Marking):
            return NotImplemented
        if not other <= self:
            raise ModelError(f"cannot remove {other} from {self}: not enough tokens")
        return Marking({p: n - other[p] for p, n in self._tokens.items()})

    def __le__(self, other: Marking) -> bool:
        if not isinstance(other, Marking):
            return NotImplemented
        return all(other[p] >= n for p, n in self._tokens.items())

    def __ge__(self, other: Marking) -> bool:
        if not isinstance(other, Marking):
            return NotImplemented
        return other <= self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Marking):
            return NotImplemented
        return self._tokens == other._tokens

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._tokens.items()))
        return self._hash

    def __repr__(self) -> str:
        return "Marking({" + ", ".join(f"{p.name}: {n}" for p, n in self._tokens.items()) + "})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (Marking, (dict(self._tokens),))

    def to_dict(self) -> dict[str, int]:
        """Return ``{place name: tokens}``."""
        return {p.name: n for p, n in self._tokens.items()}


def _place(value: Place | str) -> Place:
    if isinstance(value, Place):
        return value
    if isinstance(value, str):
        return Place(value)
    raise ModelError(f"expected a Place or a place name, got {value!r}")


class PetriNet(Plottable):
    """A labeled Petri net with its initial and final marking (an *accepting* net).

    Unlike the rest of intarsia, a ``PetriNet`` is **mutable**: algorithms build and reduce
    nets step by step with :meth:`add_place`, :meth:`add_transition`, :meth:`add_arc` and
    the ``remove_*`` methods. Use :meth:`copy` before changing a net you were given.

    Node names are unique across places and transitions, so every method accepts a name
    in place of a :class:`Place` or :class:`Transition` object.

    Parameters
    ----------
    places
        Places or place names.
    transitions
        Each a :class:`Transition`, a name (the label equals the name), or a
        ``(name, label)`` pair; ``label=None`` makes a silent transition.
    arcs
        ``(source, target)`` or ``(source, target, weight)`` triples.
    initial_marking, final_marking
        Markings, or anything :class:`Marking` accepts.
    name
        Optional name of the net.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.PetriNet(
    ...     places=["start", "p", "end"],
    ...     transitions=["a", "b", ("skip", None)],
    ...     arcs=[
    ...         ("start", "a"),
    ...         ("a", "p"),
    ...         ("p", "b"),
    ...         ("p", "skip"),
    ...         ("b", "end"),
    ...         ("skip", "end"),
    ...     ],
    ...     initial_marking=["start"],
    ...     final_marking=["end"],
    ... )
    >>> net
    PetriNet(3 places · 3 transitions (1 silent) · 6 arcs)
    >>> net.enabled()
    (Transition('a'),)
    >>> m = net.fire(net.initial_marking, "a")
    >>> m, [t.name for t in net.enabled(m)]
    (Marking({p: 1}), ['b', 'skip'])
    >>> net.is_final(net.fire(m, "skip")), net.is_workflow_net()
    (True, True)
    """

    __slots__ = ("_final", "_in", "_initial", "_out", "_places", "_transitions", "name")
    _plot_function: ClassVar[str] = "petri_net"

    def __init__(
        self,
        places: Iterable[Place | str] = (),
        transitions: Iterable[Transition | str | tuple[str, str | None]] = (),
        arcs: Iterable[tuple[Any, ...]] = (),
        *,
        initial_marking: MarkingLike | None = None,
        final_marking: MarkingLike | None = None,
        name: str = "",
    ) -> None:
        self.name = name
        self._places: dict[str, Place] = {}
        self._transitions: dict[str, Transition] = {}
        self._in: dict[str, dict[str, int]] = {}
        self._out: dict[str, dict[str, int]] = {}
        self._initial = Marking()
        self._final = Marking()
        for place in places:
            self.add_place(place)
        for item in transitions:
            if isinstance(item, tuple):
                self.add_transition(item[0], label=item[1])
            else:
                self.add_transition(item)
        for arc in arcs:
            self.add_arc(*arc)
        self.initial_marking = Marking(initial_marking)
        self.final_marking = Marking(final_marking)

    # ------------------------------------------------------------------ building

    def _new_name(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ModelError(f"node names must be non-empty str, got {name!r}")
        if name in self._places or name in self._transitions:
            raise ModelError(f"the net already has a node named {name!r}")
        self._in[name] = {}
        self._out[name] = {}

    def add_place(self, place: Place | str, /) -> Place:
        """Add a place and return it."""
        new = _place(place)
        self._new_name(new.name)
        self._places[new.name] = new
        return new

    def add_transition(
        self, transition: Transition | str, /, *, label: str | None = _SAME
    ) -> Transition:
        """Add a transition and return it.

        Parameters
        ----------
        transition
            A :class:`Transition`, or the name of a new one.
        label
            Label for a transition given by name. Defaults to the name itself; pass
            ``label=None`` for a silent transition.
        """
        if isinstance(transition, Transition):
            new = transition
        else:
            new = Transition(transition, transition if label is _SAME else label)
        self._new_name(new.name)
        self._transitions[new.name] = new
        return new

    def add_arc(self, source: Node | str, target: Node | str, weight: int = 1, /) -> None:
        """Add an arc from a place to a transition or from a transition to a place.

        Adding an existing arc again replaces its weight.
        """
        src, dst = self._name(source), self._name(target)
        if (src in self._places) == (dst in self._places):
            raise ModelError(
                f"an arc must connect a place and a transition, got {src!r} -> {dst!r}"
            )
        if isinstance(weight, bool) or int(weight) != weight or weight < 1:
            raise ModelError(f"arc weight must be a positive int, got {weight!r}")
        self._out[src][dst] = int(weight)
        self._in[dst][src] = int(weight)

    def remove_arc(self, source: Node | str, target: Node | str, /) -> None:
        """Remove an arc."""
        src, dst = self._name(source), self._name(target)
        if dst not in self._out[src]:
            raise ModelError(f"the net has no arc {src!r} -> {dst!r}")
        del self._out[src][dst]
        del self._in[dst][src]

    def _remove_node(self, name: str) -> None:
        for other in list(self._in[name]):
            del self._out[other][name]
        for other in list(self._out[name]):
            del self._in[other][name]
        del self._in[name], self._out[name]

    def remove_place(self, place: Place | str, /) -> None:
        """Remove a place, its arcs and its tokens in the initial and final marking."""
        name = self.place(place).name
        self._remove_node(name)
        gone = self._places.pop(name)
        self._initial = Marking({p: n for p, n in self._initial.items() if p != gone})
        self._final = Marking({p: n for p, n in self._final.items() if p != gone})

    def remove_transition(self, transition: Transition | str, /) -> None:
        """Remove a transition and its arcs."""
        name = self.transition(transition).name
        self._remove_node(name)
        del self._transitions[name]

    # ------------------------------------------------------------------ structure

    def _name(self, node: Node | str) -> str:
        name = node if isinstance(node, str) else getattr(node, "name", None)
        if name in self._places:
            known: Node = self._places[name]
        elif name in self._transitions:
            known = self._transitions[name]
        else:
            raise ModelError(f"the net has no node {node!r}")
        if not isinstance(node, str) and node != known:
            raise ModelError(f"{node!r} is not part of this net (it has {known!r})")
        assert isinstance(name, str)
        return name

    def place(self, place: Place | str, /) -> Place:
        """Return the place with this name."""
        name = self._name(place)
        if name not in self._places:
            raise ModelError(f"{name!r} is a transition, not a place")
        return self._places[name]

    def transition(self, transition: Transition | str, /) -> Transition:
        """Return the transition with this name."""
        name = self._name(transition)
        if name not in self._transitions:
            raise ModelError(f"{name!r} is a place, not a transition")
        return self._transitions[name]

    def _node(self, name: str) -> Node:
        return self._places[name] if name in self._places else self._transitions[name]

    @property
    def places(self) -> tuple[Place, ...]:
        """All places, sorted by name."""
        return tuple(self._places[k] for k in sorted(self._places))

    @property
    def transitions(self) -> tuple[Transition, ...]:
        """All transitions, sorted by name."""
        return tuple(self._transitions[k] for k in sorted(self._transitions))

    @property
    def visible_transitions(self) -> tuple[Transition, ...]:
        """Transitions with a label, sorted by name."""
        return tuple(t for t in self.transitions if t.label is not None)

    @property
    def silent_transitions(self) -> tuple[Transition, ...]:
        """Transitions without a label, sorted by name."""
        return tuple(t for t in self.transitions if t.label is None)

    @property
    def labels(self) -> tuple[str, ...]:
        """Distinct labels of the visible transitions, sorted."""
        return tuple(sorted({t.label for t in self._transitions.values() if t.label is not None}))

    @property
    def arcs(self) -> Mapping[tuple[Node, Node], int]:
        """``{(source, target): weight}`` for every arc, sorted by node names."""
        return MappingProxyType(
            {
                (self._node(src), self._node(dst)): weight
                for src in sorted(self._out)
                for dst, weight in sorted(self._out[src].items())
            }
        )

    def preset(self, node: Node | str, /) -> dict[Any, int]:
        """Return ``{input node: arc weight}``: places for a transition and vice versa."""
        return {self._node(k): w for k, w in sorted(self._in[self._name(node)].items())}

    def postset(self, node: Node | str, /) -> dict[Any, int]:
        """Return ``{output node: arc weight}``: places for a transition and vice versa."""
        return {self._node(k): w for k, w in sorted(self._out[self._name(node)].items())}

    @property
    def initial_marking(self) -> Marking:
        """The initial marking."""
        return self._initial

    @initial_marking.setter
    def initial_marking(self, marking: MarkingLike) -> None:
        self._initial = self._marking(marking)

    @property
    def final_marking(self) -> Marking:
        """The final (accepting) marking."""
        return self._final

    @final_marking.setter
    def final_marking(self, marking: MarkingLike) -> None:
        self._final = self._marking(marking)

    def _marking(self, marking: MarkingLike | None) -> Marking:
        result = marking if isinstance(marking, Marking) else Marking(marking)
        for place in result:
            if place.name not in self._places:
                raise ModelError(f"marking refers to {place!r}, which is not in the net")
        return result

    # ------------------------------------------------------------------ semantics

    def is_enabled(
        self, transition: Transition | str, marking: MarkingLike | None = None, /
    ) -> bool:
        """Whether ``transition`` may fire in ``marking`` (default: the initial marking).

        A transition is enabled when each input place holds at least as many tokens as the
        weight of the arc from it.
        """
        current = self._initial if marking is None else self._marking(marking)
        name = self.transition(transition).name
        return all(current[src] >= weight for src, weight in self._in[name].items())

    def enabled(self, marking: MarkingLike | None = None, /) -> tuple[Transition, ...]:
        """Return the transitions enabled in ``marking`` (default: initial), sorted by name."""
        current = self._initial if marking is None else self._marking(marking)
        return tuple(
            self._transitions[name]
            for name in sorted(self._transitions)
            if all(current[src] >= weight for src, weight in self._in[name].items())
        )

    def fire(self, marking: MarkingLike, transition: Transition | str, /) -> Marking:
        """Fire ``transition`` in ``marking`` and return the new marking.

        Firing consumes ``weight`` tokens from every input place and produces ``weight``
        tokens in every output place.

        Raises
        ------
        ModelError
            If the transition is not enabled.
        """
        current = self._marking(marking)
        name = self.transition(transition).name
        tokens = dict(current)
        for src, weight in self._in[name].items():
            place = self._places[src]
            if tokens.get(place, 0) < weight:
                raise ModelError(
                    f"transition {name!r} is not enabled in {current}: place {src!r} holds "
                    f"{tokens.get(place, 0)} of the {weight} tokens it needs"
                )
            tokens[place] -= weight
        for dst, weight in self._out[name].items():
            place = self._places[dst]
            tokens[place] = tokens.get(place, 0) + weight
        return Marking(tokens)

    def is_final(self, marking: MarkingLike, /) -> bool:
        """Whether ``marking`` equals the final marking."""
        return self._marking(marking) == self._final

    def is_workflow_net(self) -> bool:
        """Whether the net is a workflow net.

        That is: exactly one source place (no incoming arcs), exactly one sink place (no
        outgoing arcs), and every node lies on a path from the source to the sink.
        """
        sources = [p for p in self._places if not self._in[p]]
        sinks = [p for p in self._places if not self._out[p]]
        if len(sources) != 1 or len(sinks) != 1:
            return False
        everything = set(self._places) | set(self._transitions)
        return (
            self._reach(sources[0], self._out) == everything
            and self._reach(sinks[0], self._in) == everything
        )

    @staticmethod
    def _reach(start: str, edges: dict[str, dict[str, int]]) -> set[str]:
        seen = {start}
        stack = [start]
        while stack:
            for nxt in edges[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    # ------------------------------------------------------------------ identity

    def copy(self) -> PetriNet:
        """Return an independent copy of the net."""
        return PetriNet.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`."""
        return {
            "type": "PetriNet",
            "name": self.name,
            "places": sorted(self._places),
            "transitions": [[t.name, t.label] for t in self.transitions],
            "arcs": [
                [src, dst, weight]
                for src in sorted(self._out)
                for dst, weight in sorted(self._out[src].items())
            ],
            "initial_marking": self._initial.to_dict(),
            "final_marking": self._final.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> PetriNet:
        """Rebuild a net from :meth:`to_dict` output."""
        return cls(
            places=data.get("places", ()),
            transitions=[(name, label) for name, label in data.get("transitions", ())],
            arcs=[tuple(arc) for arc in data.get("arcs", ())],
            initial_marking=data.get("initial_marking"),
            final_marking=data.get("final_marking"),
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        """Structural equality: same node names, labels, arcs, weights and markings."""
        if not isinstance(other, PetriNet):
            return NotImplemented
        mine, theirs = self.to_dict(), other.to_dict()
        mine.pop("name"), theirs.pop("name")
        return mine == theirs

    __hash__ = None  # type: ignore[assignment]

    def __getstate__(self) -> dict[str, Any]:
        return self.to_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        other = PetriNet.from_dict(state)
        for slot in self.__slots__:
            setattr(self, slot, getattr(other, slot))

    def __repr__(self) -> str:
        def plural(n: int, word: str) -> str:
            return f"{n:,} {word}{'' if n == 1 else 's'}"

        silent = len(self.silent_transitions)
        n_arcs = sum(len(v) for v in self._out.values())
        transitions = plural(len(self._transitions), "transition")
        if silent:
            transitions += f" ({silent} silent)"
        label = f"{self.name!r}: " if self.name else ""
        return (
            f"PetriNet({label}{plural(len(self._places), 'place')} · {transitions} · "
            f"{plural(n_arcs, 'arc')})"
        )
