"""Building Petri nets from other models, and reducing their silent transitions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from intarsia.core.errors import ModelError
from intarsia.core.piece import piece
from intarsia.models.dfg import DFG
from intarsia.models.heuristics import HeuristicsNet
from intarsia.models.petri import PetriNet, Transition
from intarsia.models.tree import Operator, ProcessTree

__all__ = ["Names", "dfg_to_petri", "heuristics_to_petri", "reduce_petri", "tree_to_petri"]


class Names:
    """Hands out node names that never clash with each other or with an activity label."""

    def __init__(self, labels: Iterable[str]) -> None:
        self._reserved = set(labels)
        self._used: set[str] = set()
        self._next: dict[str, int] = {}

    def label(self, label: str) -> str:
        """Name for a transition showing ``label``: the label itself, then ``label#2``..."""
        if label not in self._used:
            self._used.add(label)
            return label
        return self._number(label + "#", 2)

    def new(self, prefix: str) -> str:
        """The next free name ``prefix1``, ``prefix2``, ..."""
        return self._number(prefix, 1)

    def fixed(self, name: str) -> str:
        """``name`` if it is free, otherwise ``name#2``, ``name#3``, ..."""
        if name not in self._used and name not in self._reserved:
            self._used.add(name)
            return name
        return self._number(name + "#", 2)

    def _number(self, prefix: str, start: int) -> str:
        k = self._next.get(prefix, start)
        while f"{prefix}{k}" in self._used or f"{prefix}{k}" in self._reserved:
            k += 1
        self._next[prefix] = k + 1
        name = f"{prefix}{k}"
        self._used.add(name)
        return name


def tree_to_petri(tree: ProcessTree) -> PetriNet:
    """Translate a process tree block by block (no reduction, no recursion)."""
    net = PetriNet()
    names = Names(tree.activities)
    source = net.add_place(names.fixed("source")).name
    sink = net.add_place(names.fixed("sink")).name
    net.initial_marking, net.final_marking = [source], [sink]

    def silent(inputs: Iterable[str], outputs: Iterable[str]) -> None:
        name = net.add_transition(names.new("tau"), label=None).name
        for place in inputs:
            net.add_arc(place, name)
        for place in outputs:
            net.add_arc(name, place)

    stack = [(tree, source, sink)]
    while stack:
        node, entry, exit_ = stack.pop()
        operator = node.operator
        if operator is None:
            if node.label is None:
                silent([entry], [exit_])
            else:
                name = net.add_transition(names.label(node.label), label=node.label).name
                net.add_arc(entry, name)
                net.add_arc(name, exit_)
            continue
        jobs: list[tuple[ProcessTree, str, str]] = []
        if operator is Operator.XOR:
            jobs = [(child, entry, exit_) for child in node.children]
        elif operator is Operator.SEQUENCE:
            at = entry
            for child in node.children[:-1]:
                after = net.add_place(names.new("p")).name
                jobs.append((child, at, after))
                at = after
            jobs.append((node.children[-1], at, exit_))
        elif operator is Operator.PARALLEL:
            starts = [net.add_place(names.new("p")).name for _ in node.children]
            ends = [net.add_place(names.new("p")).name for _ in node.children]
            silent([entry], starts)
            silent(ends, [exit_])
            jobs = list(zip(node.children, starts, ends, strict=True))
        else:
            ready = net.add_place(names.new("p")).name  # before the body
            done = net.add_place(names.new("p")).name  # after the body
            silent([entry], [ready])
            silent([done], [exit_])
            jobs = [(node.children[0], ready, done)]
            jobs.extend((child, done, ready) for child in node.children[1:])
        stack.extend(reversed(jobs))
    return net


def _graph_to_petri(
    activities: Iterable[str],
    edges: Iterable[tuple[str, str]],
    start: Iterable[str],
    end: Iterable[str],
    outputs: Mapping[str, Iterable[frozenset[str]]],
    inputs: Mapping[str, Iterable[frozenset[str]]],
    what: str,
) -> PetriNet:
    """Net of a graph whose nodes split and join according to binding sets.

    An activity ``a`` gets a place before and a place after its transition. A binding of
    one edge is a silent transition between such places; a binding of several edges (an
    AND-split or AND-join) goes through one place per edge.
    """
    activities = sorted(activities)
    known = set(activities)
    if not known:
        raise ModelError(f"cannot convert an empty {what} (no activities) to a Petri net")
    start, end = sorted(set(start)), sorted(set(end))
    if not start or not end:
        raise ModelError(
            f"cannot convert this {what} to a Petri net: it needs at least one start and one "
            "end activity"
        )
    edge_set = set(edges)
    successors: dict[str, list[str]] = {a: [] for a in activities}
    predecessors: dict[str, list[str]] = {a: [] for a in activities}
    for a, b in sorted(edge_set):
        successors[a].append(b)
        predecessors[b].append(a)

    def bindings(
        given: Mapping[str, Iterable[frozenset[str]]], neighbours: dict[str, list[str]]
    ) -> dict[str, list[tuple[str, ...]]]:
        out: dict[str, list[tuple[str, ...]]] = {}
        for activity in activities:
            allowed = set(neighbours[activity])
            sets = {tuple(sorted(set(members) & allowed)) for members in given.get(activity, ())}
            sets.discard(())
            covered = {member for members in sets for member in members}
            # an edge no binding mentions still has to be usable: alone
            sets.update((other,) for other in neighbours[activity] if other not in covered)
            out[activity] = sorted(sets)
        return out

    out_sets = bindings(outputs, successors)
    in_sets = bindings(inputs, predecessors)
    joint = {
        (a, b) for a in activities for members in out_sets[a] if len(members) > 1 for b in members
    }
    joint |= {
        (a, b) for b in activities for members in in_sets[b] if len(members) > 1 for a in members
    }

    net = PetriNet()
    names = Names(known)
    source = net.add_place(names.fixed("source")).name
    sink = net.add_place(names.fixed("sink")).name
    net.initial_marking, net.final_marking = [source], [sink]
    before: dict[str, str] = {}
    after: dict[str, str] = {}
    for activity in activities:
        before[activity] = net.add_place(names.new("p")).name
        after[activity] = net.add_place(names.new("p")).name
        name = net.add_transition(names.label(activity), label=activity).name
        net.add_arc(before[activity], name)
        net.add_arc(name, after[activity])
    between = {edge: net.add_place(names.new("p")).name for edge in sorted(joint)}

    def silent(inputs_: Iterable[str], outputs_: Iterable[str]) -> None:
        name = net.add_transition(names.new("tau"), label=None).name
        for place in inputs_:
            net.add_arc(place, name)
        for place in outputs_:
            net.add_arc(name, place)

    for activity in start:
        silent([source], [before[activity]])
    for a in activities:
        for members in out_sets[a]:
            if len(members) == 1 and (a, members[0]) not in joint:
                silent([after[a]], [before[members[0]]])
            else:
                silent([after[a]], [between[a, b] for b in members])
    for b in activities:
        for members in in_sets[b]:
            if len(members) > 1 or (members[0], b) in joint:
                silent([between[a, b] for a in members], [before[b]])
    for activity in end:
        silent([after[activity]], [sink])
    return net


def dfg_to_petri(dfg: DFG) -> PetriNet:
    """Net whose runs are the paths of the graph from a start to an end activity."""
    return _graph_to_petri(
        dfg.activities, dfg.edges, dfg.start_activities, dfg.end_activities, {}, {}, "DFG"
    )


def heuristics_to_petri(net: HeuristicsNet) -> PetriNet:
    """Net of a heuristics net; bindings become AND/XOR splits and joins."""
    return _graph_to_petri(
        net.activities,
        net.edges,
        net.start_activities,
        net.end_activities,
        net.output_bindings,
        net.input_bindings,
        "HeuristicsNet",
    )


# ---------------------------------------------------------------------- reduction


def _forward(net: PetriNet, t: Transition) -> bool:
    """Fuse ``producers -> p -> t -> outputs`` when only ``t`` can take the token of ``p``."""
    pre, post = net.preset(t), net.postset(t)
    if len(pre) != 1 or not post:
        return False
    ((p, weight),) = pre.items()
    if weight != 1 or p in post or net.postset(p) != {t: 1}:
        return False
    if p in net.initial_marking or p in net.final_marking:
        return False
    for producer, made in net.preset(p).items():
        current = net.postset(producer)
        for place, w in post.items():
            net.add_arc(producer, place, current.get(place, 0) + made * w)
    net.remove_transition(t)
    net.remove_place(p)
    return True


def _backward(net: PetriNet, t: Transition) -> bool:
    """Fuse ``inputs -> t -> q -> consumers`` when the tokens of ``q`` come from ``t`` only."""
    pre, post = net.preset(t), net.postset(t)
    if len(post) != 1 or not pre:
        return False
    ((q, weight),) = post.items()
    if weight != 1 or q in pre or net.preset(q) != {t: 1}:
        return False
    if q in net.initial_marking or q in net.final_marking:
        return False
    for consumer, taken in net.postset(q).items():
        current = net.preset(consumer)
        for place, w in pre.items():
            net.add_arc(place, consumer, current.get(place, 0) + taken * w)
    net.remove_transition(t)
    net.remove_place(q)
    return True


@piece
def reduce_petri(net: PetriNet, /) -> PetriNet:
    """Remove silent transitions that are structurally redundant; the language stays.

    Applied until nothing changes:

    * **forward fusion**: a silent transition whose only input place has no other consumer
      (and no initial or final token) disappears together with that place; whatever
      filled the place now fills the transition's output places directly;
    * **backward fusion**: a silent transition whose only output place has no other
      producer (and no initial or final token) disappears together with that place;
      whatever emptied the place now takes the transition's input tokens directly;
    * a silent transition that returns exactly the tokens it takes is removed;
    * of several silent transitions with identical input and output arcs, one is kept;
    * of several places with identical arcs and identical initial and final tokens, one
      is kept.

    Every rule preserves the set of accepted traces (firing sequences from the initial to
    the final marking, silent transitions hidden), and none removes a place that holds
    initial or final tokens unless an identical twin remains, so a workflow net stays a
    workflow net.

    Parameters
    ----------
    net
        The net to reduce. It is not modified.

    Returns
    -------
    PetriNet
        A reduced copy.

    Examples
    --------
    >>> import intarsia as ia
    >>> tree = ia.seq("a", ia.par("b", "c"), "d")
    >>> raw = ia.convert.to_petri(tree, reduce=False)
    >>> raw, ia.convert.reduce_petri(raw)
    (PetriNet(8 places · 6 transitions (2 silent) · 14 arcs),
     PetriNet(6 places · 4 transitions · 10 arcs))
    """
    if not isinstance(net, PetriNet):
        raise ModelError(f"reduce_petri expects a PetriNet, got {type(net).__name__}")
    net = net.copy()
    while _reduce_once(net):
        pass
    return net


def _reduce_once(net: PetriNet) -> bool:
    """One pass over all rules; ``True`` if the net changed."""
    changed = False
    seen: set[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]] = set()
    for t in net.silent_transitions:
        pre, post = net.preset(t), net.postset(t)
        shape = (
            tuple((p.name, w) for p, w in pre.items()),
            tuple((p.name, w) for p, w in post.items()),
        )
        if pre == post or shape in seen:
            net.remove_transition(t)
            changed = True
        elif _forward(net, t) or _backward(net, t):
            changed = True
            seen.clear()  # a fusion rewires other transitions: recorded shapes are stale
        else:
            seen.add(shape)
    twins: set[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...], int, int]] = set()
    for p in net.places:
        key = (
            tuple((t.name, w) for t, w in net.preset(p).items()),
            tuple((t.name, w) for t, w in net.postset(p).items()),
            net.initial_marking[p],
            net.final_marking[p],
        )
        if key in twins and (key[0] or key[1]):
            net.remove_place(p)
            changed = True
        else:
            twins.add(key)
    return changed
