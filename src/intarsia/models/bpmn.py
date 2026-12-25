"""``BPMN``: the control-flow core of a BPMN 2.0 process diagram."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeAlias, get_args

from intarsia.core._text import count_noun
from intarsia.core.errors import ModelError
from intarsia.core.table import Table
from intarsia.models._plot import Plottable

__all__ = ["BPMN", "BPMNFlow", "BPMNNode"]

Kind: TypeAlias = Literal[
    "start", "end", "task", "exclusive", "parallel", "inclusive", "event_based", "intermediate"
]
KINDS: tuple[str, ...] = get_args(Kind)
GATEWAYS = frozenset({"exclusive", "parallel", "inclusive", "event_based"})
EVENTS = frozenset({"start", "end", "intermediate"})

_WORDS = {
    "start": "start event",
    "end": "end event",
    "task": "task",
    "exclusive": "exclusive gateway",
    "parallel": "parallel gateway",
    "inclusive": "inclusive gateway",
    "event_based": "event-based gateway",
    "intermediate": "intermediate event",
}


@dataclass(frozen=True, slots=True)
class BPMNNode:
    """A flow node of a BPMN process: an event, a task or a gateway.

    Attributes
    ----------
    id
        Unique identifier inside the model (the ``id`` attribute of BPMN 2.0 XML).
    kind
        ``"start"`` or ``"end"`` (events), ``"task"``, ``"exclusive"`` (XOR gateway),
        ``"parallel"`` (AND gateway), ``"inclusive"`` (OR gateway), ``"event_based"``
        (event-based gateway) or ``"intermediate"`` (intermediate event).
    name
        The text shown in the diagram. For a task it is the **activity**; a task without
        a name is a silent step.
    subtype
        Detail that intarsia carries through without giving it a meaning: for a task the
        BPMN element it was read from (``"userTask"``, ``"serviceTask"``,
        ``"callActivity"``, ...), for an event its trigger (``"message"``, ``"timer"``,
        ...), for an intermediate event ``"catch"`` or ``"throw"``, optionally followed by
        the trigger (``"catch:timer"``).
    lane
        Name of the lane the node sits in, or ``""``.

    Examples
    --------
    >>> from intarsia.models import BPMNNode
    >>> BPMNNode("t1", "task", "Check ticket")
    BPMNNode('t1', 'task', 'Check ticket')
    >>> BPMNNode("g1", "exclusive").is_gateway
    True
    """

    id: str
    kind: Kind
    name: str = ""
    subtype: str = ""
    lane: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ModelError(f"a BPMN node id must be a non-empty str, got {self.id!r}")
        if self.kind not in KINDS:
            raise ModelError(
                f"node {self.id!r}: kind must be one of {', '.join(map(repr, KINDS))}, got "
                f"{self.kind!r}"
            )
        for field in ("name", "subtype", "lane"):
            if not isinstance(getattr(self, field), str):
                raise ModelError(
                    f"node {self.id!r}: {field} must be a str, got {getattr(self, field)!r}"
                )

    @property
    def is_gateway(self) -> bool:
        """Whether the node is a gateway of any kind."""
        return self.kind in GATEWAYS

    @property
    def is_event(self) -> bool:
        """Whether the node is a start, end or intermediate event."""
        return self.kind in EVENTS

    @property
    def is_task(self) -> bool:
        """Whether the node is a task (named or silent)."""
        return self.kind == "task"

    @property
    def label(self) -> str | None:
        """The activity a task stands for; ``None`` for silent tasks and other nodes."""
        return self.name if self.kind == "task" and self.name else None

    def __repr__(self) -> str:
        parts = [repr(self.id), repr(self.kind)]
        if self.name:
            parts.append(repr(self.name))
        if self.subtype:
            parts.append(f"subtype={self.subtype!r}")
        if self.lane:
            parts.append(f"lane={self.lane!r}")
        return f"BPMNNode({', '.join(parts)})"


@dataclass(frozen=True, slots=True)
class BPMNFlow:
    """A sequence flow: the arrow from one flow node to the next.

    Attributes
    ----------
    id
        Unique identifier inside the model (shared namespace with the nodes).
    source, target
        Node ids.
    name
        Text shown on the arrow, such as the condition ``"approved"``. intarsia does not
        evaluate conditions.

    Examples
    --------
    >>> from intarsia.models import BPMNFlow
    >>> BPMNFlow("f1", "start", "t1")
    BPMNFlow('f1', 'start' -> 't1')
    """

    id: str
    source: str
    target: str
    name: str = ""

    def __post_init__(self) -> None:
        for field in ("id", "source", "target"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value:
                raise ModelError(f"a BPMN flow needs a non-empty str {field}, got {value!r}")
        if not isinstance(self.name, str):
            raise ModelError(f"flow {self.id!r}: name must be a str, got {self.name!r}")

    def __repr__(self) -> str:
        name = f", {self.name!r}" if self.name else ""
        return f"BPMNFlow({self.id!r}, {self.source!r} -> {self.target!r}{name})"


NodeLike: TypeAlias = "BPMNNode | tuple[str, str] | tuple[str, str, str]"
FlowLike: TypeAlias = "BPMNFlow | tuple[str, str] | tuple[str, str, str]"


class BPMN(Plottable):
    """A BPMN process: events, tasks and gateways connected by sequence flows.

    The model covers the control flow of one process, which is what process mining
    discovers and checks. It is **immutable** and hashable, like a process tree: a
    diagram is a value that conversions produce in one go, and the methods that change
    something (:meth:`with_name`, :meth:`map_labels`) return a new model.

    Meaning of the elements (the token game of BPMN 2.0, as implemented by
    ``intarsia.convert.to_petri``):

    =================  ===============================================================
    ``start``          where a case begins; several start events are alternatives
    ``end``            consumes the token that reaches it; several are alternatives
    ``task``           the activity ``name``; without a name a silent step
    ``exclusive``      XOR: one incoming flow is enough, exactly one outgoing is taken
    ``parallel``       AND: waits for all incoming flows, takes all outgoing ones
    ``event_based``    a choice made by what happens next: behaves like ``exclusive``
    ``intermediate``   a silent step
    ``inclusive``      OR: carried through and drawn, but not executable in intarsia
    =================  ===============================================================

    A task or event with several incoming flows accepts any one of them; with several
    outgoing flows it takes all of them (the implicit merge and split of BPMN).

    Parameters
    ----------
    nodes
        :class:`BPMNNode` objects, or ``(id, kind)`` / ``(id, kind, name)`` tuples.
    flows
        :class:`BPMNFlow` objects, or ``(source, target)`` / ``(source, target, name)``
        tuples, which get the ids ``flow1``, ``flow2``, ...
    name
        Name of the process.

    Raises
    ------
    ModelError
        For duplicate ids, a flow that names an unknown node, a flow into a start event
        or out of an end event.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.BPMN(
    ...     nodes=[
    ...         ("start", "start"),
    ...         ("check", "task", "Check"),
    ...         ("split", "exclusive"),
    ...         ("pay", "task", "Pay"),
    ...         ("reject", "task", "Reject"),
    ...         ("join", "exclusive"),
    ...         ("end", "end"),
    ...     ],
    ...     flows=[
    ...         ("start", "check"),
    ...         ("check", "split"),
    ...         ("split", "pay", "ok"),
    ...         ("split", "reject", "not ok"),
    ...         ("pay", "join"),
    ...         ("reject", "join"),
    ...         ("join", "end"),
    ...     ],
    ... )
    >>> model
    BPMN(3 tasks · 2 gateways · 7 flows)
    >>> model.activities
    ('Check', 'Pay', 'Reject')
    >>> [flow.name for flow in model.outgoing("split")]
    ['ok', 'not ok']
    >>> model.problems()
    ()
    """

    __slots__ = ("_flows", "_hash", "_in", "_name", "_nodes", "_out")
    _plot_function: ClassVar[str] = "bpmn"
    __array_ufunc__ = None

    def __init__(
        self,
        nodes: Iterable[NodeLike] = (),
        flows: Iterable[FlowLike] = (),
        *,
        name: str = "",
    ) -> None:
        if not isinstance(name, str):
            raise ModelError(f"the name of a BPMN model must be a str, got {name!r}")
        self._name = name
        self._nodes: dict[str, BPMNNode] = {}
        for entry in nodes:
            node = _node(entry)
            if node.id in self._nodes:
                raise ModelError(f"the model already has a node with the id {node.id!r}")
            self._nodes[node.id] = node
        given = list(flows)
        taken = set(self._nodes) | {item.id for item in given if isinstance(item, BPMNFlow)}
        self._flows: dict[str, BPMNFlow] = {}
        incoming: dict[str, list[BPMNFlow]] = {key: [] for key in self._nodes}
        outgoing: dict[str, list[BPMNFlow]] = {key: [] for key in self._nodes}
        number = 0
        for item in given:
            if isinstance(item, BPMNFlow):
                flow = item
            elif isinstance(item, tuple) and len(item) in (2, 3):
                number += 1
                while f"flow{number}" in taken:
                    number += 1
                taken.add(f"flow{number}")
                flow = BPMNFlow(f"flow{number}", *item)
            else:
                raise ModelError(
                    f"a flow is a BPMNFlow or a (source, target[, name]) tuple, got {item!r}"
                )
            if flow.id in self._flows or flow.id in self._nodes:
                raise ModelError(f"the model already has an element with the id {flow.id!r}")
            for end in (flow.source, flow.target):
                if end not in self._nodes:
                    raise ModelError(
                        f"flow {flow.id!r} ({flow.source!r} -> {flow.target!r}) names the "
                        f"unknown node {end!r}; add a node with that id"
                    )
            if self._nodes[flow.target].kind == "start":
                raise ModelError(
                    f"flow {flow.id!r} leads into the start event {flow.target!r}; a start "
                    "event has no incoming flow"
                )
            if self._nodes[flow.source].kind == "end":
                raise ModelError(
                    f"flow {flow.id!r} leaves the end event {flow.source!r}; an end event has "
                    "no outgoing flow"
                )
            self._flows[flow.id] = flow
            outgoing[flow.source].append(flow)
            incoming[flow.target].append(flow)
        self._in = {key: tuple(value) for key, value in incoming.items()}
        self._out = {key: tuple(value) for key, value in outgoing.items()}
        self._hash: int | None = None

    # ------------------------------------------------------------------ structure

    @property
    def name(self) -> str:
        """Name of the process; ``""`` if it has none. Not part of equality."""
        return self._name

    @property
    def nodes(self) -> tuple[BPMNNode, ...]:
        """All flow nodes, in the order they were given."""
        return tuple(self._nodes.values())

    @property
    def flows(self) -> tuple[BPMNFlow, ...]:
        """All sequence flows, in the order they were given."""
        return tuple(self._flows.values())

    @property
    def n_nodes(self) -> int:
        """Number of flow nodes."""
        return len(self._nodes)

    @property
    def n_flows(self) -> int:
        """Number of sequence flows."""
        return len(self._flows)

    def _of(self, *kinds: str) -> tuple[BPMNNode, ...]:
        return tuple(node for node in self._nodes.values() if node.kind in kinds)

    @property
    def tasks(self) -> tuple[BPMNNode, ...]:
        """The tasks, silent ones included."""
        return self._of("task")

    @property
    def gateways(self) -> tuple[BPMNNode, ...]:
        """The gateways of every kind."""
        return self._of(*GATEWAYS)

    @property
    def start_events(self) -> tuple[BPMNNode, ...]:
        """The start events."""
        return self._of("start")

    @property
    def end_events(self) -> tuple[BPMNNode, ...]:
        """The end events."""
        return self._of("end")

    @property
    def activities(self) -> tuple[str, ...]:
        """Distinct names of the tasks, sorted (silent tasks have none)."""
        return tuple(sorted({node.name for node in self._nodes.values() if node.label}))

    @property
    def lanes(self) -> tuple[str, ...]:
        """Names of the lanes that hold a node, in order of first appearance."""
        return tuple(dict.fromkeys(node.lane for node in self._nodes.values() if node.lane))

    def _id(self, node: BPMNNode | str) -> str:
        key = node if isinstance(node, str) else getattr(node, "id", None)
        if key not in self._nodes:
            raise ModelError(f"the model has no node {node!r}")
        if not isinstance(node, str) and self._nodes[key] != node:
            raise ModelError(f"{node!r} is not part of this model (it has {self._nodes[key]!r})")
        assert isinstance(key, str)
        return key

    def node(self, id: str, /) -> BPMNNode:
        """Return the node with this id."""
        return self._nodes[self._id(id)]

    def flow(self, id: str, /) -> BPMNFlow:
        """Return the sequence flow with this id."""
        if id not in self._flows:
            raise ModelError(f"the model has no flow {id!r}")
        return self._flows[id]

    def __contains__(self, id: object) -> bool:
        return id in self._nodes or id in self._flows

    def __iter__(self) -> Iterator[BPMNNode]:
        return iter(self._nodes.values())

    def __len__(self) -> int:
        return len(self._nodes)

    def incoming(self, node: BPMNNode | str, /) -> tuple[BPMNFlow, ...]:
        """The flows that lead into a node."""
        return self._in[self._id(node)]

    def outgoing(self, node: BPMNNode | str, /) -> tuple[BPMNFlow, ...]:
        """The flows that leave a node."""
        return self._out[self._id(node)]

    def predecessors(self, node: BPMNNode | str, /) -> tuple[BPMNNode, ...]:
        """The nodes one flow before a node (without repeats)."""
        keys = dict.fromkeys(flow.source for flow in self._in[self._id(node)])
        return tuple(self._nodes[key] for key in keys)

    def successors(self, node: BPMNNode | str, /) -> tuple[BPMNNode, ...]:
        """The nodes one flow after a node (without repeats)."""
        keys = dict.fromkeys(flow.target for flow in self._out[self._id(node)])
        return tuple(self._nodes[key] for key in keys)

    # ------------------------------------------------------------------ checks

    def problems(self) -> tuple[str, ...]:
        """What keeps the diagram from being a well-formed, executable process.

        An empty tuple means: there is a start and an end event, every node lies on a path
        from a start event to an end event, every gateway splits or joins, and no element
        is beyond what intarsia can execute. The constructor does not demand any of this, so
        that half-drawn and foreign diagrams can still be loaded, inspected and drawn.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.BPMN([("s", "start"), ("a", "task", "A")], [("s", "a")]).problems()
        ('the model has no end event', "task 'a' has no outgoing flow")
        """
        found: list[str] = []
        starts = [node.id for node in self.start_events]
        ends = [node.id for node in self.end_events]
        if not starts:
            found.append("the model has no start event")
        if not ends:
            found.append("the model has no end event")
        forward = self._reach(starts, self._out, "target")
        backward = self._reach(ends, self._in, "source")
        for node in self._nodes.values():
            what = f"{_WORDS[node.kind]} {node.id!r}"
            n_in, n_out = len(self._in[node.id]), len(self._out[node.id])
            if node.kind != "start" and n_in == 0:
                found.append(f"{what} has no incoming flow")
            elif starts and node.id not in forward:
                found.append(f"{what} cannot be reached from a start event")
            if node.kind != "end" and n_out == 0:
                found.append(f"{what} has no outgoing flow")
            elif ends and node.id not in backward:
                found.append(f"{what} cannot reach an end event")
            if node.is_gateway and n_in == 1 and n_out == 1:
                found.append(f"{what} neither splits nor joins (one flow in, one flow out)")
            if node.kind == "inclusive":
                found.append(
                    f"{what} cannot be executed by intarsia (see intarsia.convert.to_petri)"
                )
        return tuple(found)

    @staticmethod
    def _reach(
        roots: Iterable[str], edges: Mapping[str, tuple[BPMNFlow, ...]], end: str
    ) -> set[str]:
        seen = set(roots)
        stack = list(seen)
        while stack:
            for flow in edges[stack.pop()]:
                nxt: str = getattr(flow, end)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    # ------------------------------------------------------------------ new models

    def with_name(self, name: str, /) -> BPMN:
        """Return the same process under another name."""
        return BPMN(self._nodes.values(), self._flows.values(), name=name)

    def map_labels(self, mapping: Mapping[str, str] | Callable[[str], str], /) -> BPMN:
        """Return a model with renamed activities (task names).

        Parameters
        ----------
        mapping
            ``{old: new}`` (names that are not keys stay) or a function. Mapping a name to
            ``""`` makes the task silent.

        Examples
        --------
        >>> import intarsia as ia
        >>> model = ia.BPMN(
        ...     [("s", "start"), ("a", "task", "a"), ("e", "end")], [("s", "a"), ("a", "e")]
        ... )
        >>> model.map_labels({"a": "Approve"}).activities
        ('Approve',)
        """
        rename = (lambda name: mapping.get(name, name)) if isinstance(mapping, Mapping) else mapping
        nodes = []
        for node in self._nodes.values():
            if node.label is None:
                nodes.append(node)
                continue
            new = rename(node.name)
            if not isinstance(new, str):
                raise ModelError(f"map_labels: {node.name!r} was mapped to {new!r}, not a str")
            nodes.append(BPMNNode(node.id, node.kind, new, node.subtype, node.lane))
        return BPMN(nodes, self._flows.values(), name=self.name)

    def copy(self) -> BPMN:
        """Return the model itself: it is immutable, so a copy is never needed."""
        return self

    # ------------------------------------------------------------------ tables

    def node_table(self) -> Table:
        """One row per node: ``id``, ``kind``, ``name``, ``subtype``, ``lane``, ``incoming``,
        ``outgoing`` (numbers of flows)."""
        nodes = list(self._nodes.values())
        return Table(
            {
                "id": [node.id for node in nodes],
                "kind": [node.kind for node in nodes],
                "name": [node.name for node in nodes],
                "subtype": [node.subtype for node in nodes],
                "lane": [node.lane for node in nodes],
                "incoming": [len(self._in[node.id]) for node in nodes],
                "outgoing": [len(self._out[node.id]) for node in nodes],
            }
        )

    def to_table(self) -> Table:
        """One row per sequence flow: ``id``, ``source``, ``target``, ``name``."""
        flows = list(self._flows.values())
        return Table(
            {
                "id": [flow.id for flow in flows],
                "source": [flow.source for flow in flows],
                "target": [flow.target for flow in flows],
                "name": [flow.name for flow in flows],
            }
        )

    # ------------------------------------------------------------------ identity

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`."""
        return {
            "type": "BPMN",
            "name": self.name,
            "nodes": [
                [node.id, node.kind, node.name, node.subtype, node.lane]
                for node in self._nodes.values()
            ],
            "flows": [
                [flow.id, flow.source, flow.target, flow.name] for flow in self._flows.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> BPMN:
        """Rebuild a model from :meth:`to_dict` output."""
        return cls(
            [BPMNNode(*item) for item in data.get("nodes", ())],
            [BPMNFlow(*item) for item in data.get("flows", ())],
            name=data.get("name", ""),
        )

    def __eq__(self, other: object) -> bool:
        """Same nodes and flows (ids, kinds, names), whatever their order and the name."""
        if not isinstance(other, BPMN):
            return NotImplemented
        return self._nodes == other._nodes and self._flows == other._flows

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash((frozenset(self._nodes.values()), frozenset(self._flows.values())))
        return self._hash

    def __reduce__(self) -> tuple[Any, ...]:
        return (BPMN.from_dict, (self.to_dict(),))

    def __repr__(self) -> str:
        label = f"{self.name!r}: " if self.name else ""
        return (
            f"BPMN({label}{count_noun(len(self.tasks), 'task')} · "
            f"{count_noun(len(self.gateways), 'gateway')} · {count_noun(len(self._flows), 'flow')})"
        )


def _node(item: Any) -> BPMNNode:
    if isinstance(item, BPMNNode):
        return item
    if isinstance(item, tuple) and len(item) in (2, 3):
        return BPMNNode(*item)
    raise ModelError(f"a node is a BPMNNode or an (id, kind[, name]) tuple, got {item!r}")
