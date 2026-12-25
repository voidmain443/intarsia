"""BPMN from and to the other models (internal; the pieces live in ``intarsia.convert``)."""

from __future__ import annotations

from collections.abc import Iterable

from intarsia.convert._petri import Names
from intarsia.core.errors import ModelError
from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode, Kind
from intarsia.models.dfg import DFG
from intarsia.models.petri import PetriNet
from intarsia.models.tree import Operator, ProcessTree, loop, par, seq, tau, xor

__all__ = [
    "bpmn_to_petri",
    "bpmn_to_tree",
    "dfg_to_bpmn",
    "not_free_choice",
    "petri_to_bpmn",
    "tree_to_bpmn",
]

_LINK = "link"  # a point between two fragments; always contracted away
_ROUTING = ("exclusive", "parallel")


class _Draft:
    """A diagram under construction: integer nodes, ordered flows, local simplification."""

    def __init__(self) -> None:
        self.kind: list[str] = []
        self.name: list[str] = []
        self.succ: dict[int, list[int]] = {}
        self.pred: dict[int, list[int]] = {}

    def add(self, kind: str, name: str = "") -> int:
        node = len(self.kind)
        self.kind.append(kind)
        self.name.append(name)
        self.succ[node] = []
        self.pred[node] = []
        return node

    def flow(self, source: int, target: int) -> None:
        self.succ[source].append(target)
        self.pred[target].append(source)

    # ---------------------------------------------------------------- simplification

    def _dedupe(self, source: int) -> None:
        """Drop repeated flows out of ``source`` where one of the two ends is a choice."""
        targets = self.succ[source]
        if len(set(targets)) == len(targets):
            return
        kept: list[int] = []
        for target in targets:
            repeated = target in kept
            if repeated and "exclusive" in (self.kind[source], self.kind[target]):
                self.pred[target].remove(source)
            else:
                kept.append(target)
        self.succ[source] = kept

    def _drop(self, node: int) -> None:
        del self.succ[node], self.pred[node]

    def simplify(self) -> None:
        """Remove what routes nothing and merge gateways that do the same job twice.

        * a link, or a gateway with one flow in and one flow out, becomes a plain flow;
        * a join that feeds only a join of the same kind is merged into it, and so is a
          split that is fed only by a split of the same kind.

        Each step keeps the language. Joins are never merged with splits: a gateway that
        does both at once is legal BPMN but hard to read.
        """
        for node in list(self.succ):
            self._dedupe(node)
        work = list(self.succ)
        while work:
            node = work.pop()
            if node not in self.succ:
                continue
            kind = self.kind[node]
            ins, outs = self.pred[node], self.succ[node]
            if kind not in _ROUTING and kind != _LINK:
                continue
            if len(ins) == 1 and len(outs) == 1 and ins[0] != node:
                before, after = ins[0], outs[0]
                self.succ[before][self.succ[before].index(node)] = after
                self.pred[after][self.pred[after].index(node)] = before
                self._drop(node)
                self._dedupe(before)
                work.extend((before, after))
                continue
            if kind == _LINK:
                continue
            if len(outs) == 1 and len(ins) > 1:  # a join
                after = outs[0]
                if (
                    after != node
                    and self.kind[after] == kind
                    and len(self.succ[after]) == 1
                    and (kind == "exclusive" or not set(ins) & set(self.pred[after]))
                ):
                    at = self.pred[after].index(node)
                    self.pred[after][at : at + 1] = ins
                    for before in dict.fromkeys(ins):
                        self.succ[before] = [after if x == node else x for x in self.succ[before]]
                    self._drop(node)
                    for before in dict.fromkeys(ins):
                        self._dedupe(before)
                    work.append(after)
                    continue
            if len(ins) == 1 and len(outs) > 1:  # a split
                before = ins[0]
                if (
                    before != node
                    and self.kind[before] == kind
                    and len(self.pred[before]) == 1
                    and (kind == "exclusive" or not set(outs) & set(self.succ[before]))
                ):
                    at = self.succ[before].index(node)
                    self.succ[before][at : at + 1] = outs
                    for after in dict.fromkeys(outs):
                        self.pred[after] = [before if x == node else x for x in self.pred[after]]
                    self._drop(node)
                    self._dedupe(before)
                    work.append(before)

    # ---------------------------------------------------------------- result

    def build(self, name: str = "") -> BPMN:
        """The finished model, with ids numbered in the order the nodes were made."""
        order = [n for n in self.succ if self.kind[n] != "end"]
        order += [n for n in self.succ if self.kind[n] == "end"]
        counters: dict[str, int] = {}
        ids: dict[int, str] = {}
        single = {
            kind: sum(1 for n in order if self.kind[n] == kind) == 1 for kind in ("start", "end")
        }
        for node in order:
            kind = self.kind[node]
            word = "gateway" if kind in ("exclusive", "parallel") else kind
            if single.get(kind, False):
                ids[node] = word
                continue
            counters[word] = counters.get(word, 0) + 1
            ids[node] = f"{word}{counters[word]}"
        nodes = [BPMNNode(ids[n], _kind(self.kind[n]), self.name[n]) for n in order]
        flows: list[BPMNFlow] = []
        for node in order:
            for target in self.succ[node]:
                flows.append(BPMNFlow(f"flow{len(flows) + 1}", ids[node], ids[target]))
        return BPMN(nodes, flows, name=name)


def _kind(kind: str) -> Kind:
    if kind == "start":
        return "start"
    if kind == "end":
        return "end"
    if kind == "task":
        return "task"
    if kind == "exclusive":
        return "exclusive"
    if kind == "parallel":
        return "parallel"
    raise AssertionError(f"a {kind} node was left in the diagram")  # pragma: no cover


# ---------------------------------------------------------------------- from a tree


def tree_to_bpmn(tree: ProcessTree) -> BPMN:
    """Translate a process tree block by block, without recursion.

    A fragment connects two existing nodes: an activity is a task between them, a silent
    leaf a plain flow. A sequence chains its parts through links, a choice and a
    parallel block open and close a gateway pair, and a loop is a join, the body, a
    split, and the redo parts on the flows back.
    """
    draft = _Draft()
    start, end = draft.add("start"), draft.add("end")
    stack = [(tree, start, end)]
    while stack:
        node, entry, exit_ = stack.pop()
        operator = node.operator
        if operator is None:
            if node.label is None:
                draft.flow(entry, exit_)
            else:
                task = draft.add("task", node.label)
                draft.flow(entry, task)
                draft.flow(task, exit_)
            continue
        jobs: list[tuple[ProcessTree, int, int]] = []
        if operator is Operator.SEQUENCE:
            points = [entry, *(draft.add(_LINK) for _ in node.children[1:]), exit_]
            jobs = [(child, points[i], points[i + 1]) for i, child in enumerate(node.children)]
        elif operator is Operator.LOOP:
            join, split = draft.add("exclusive"), draft.add("exclusive")
            draft.flow(entry, join)
            jobs = [(node.children[0], join, split)]
            draft.flow(split, exit_)
            jobs += [(child, split, join) for child in node.children[1:]]
        else:
            children = list(node.children)
            if operator is Operator.PARALLEL:  # doing nothing in parallel changes nothing
                children = [child for child in children if not child.is_tau] or children[:1]
            if len(children) == 1:
                jobs = [(children[0], entry, exit_)]
            else:
                kind = "exclusive" if operator is Operator.XOR else "parallel"
                split, join = draft.add(kind), draft.add(kind)
                draft.flow(entry, split)
                jobs = [(child, split, join) for child in children]
                draft.flow(join, exit_)
        # Flows are created when a job runs; running the jobs in order keeps the flows of
        # a gateway in the order of the children.
        stack.extend(reversed(jobs))
    draft.simplify()
    return draft.build()


# ---------------------------------------------------------------------- from a graph


def dfg_to_bpmn(dfg: DFG) -> BPMN:
    """Read a directly-follows graph as a model: one task per activity, choices between."""
    if not dfg.activities:
        raise ModelError("cannot convert a DFG without activities to BPMN")
    if not dfg.start_activities or not dfg.end_activities:
        raise ModelError(
            "the DFG needs at least one start activity and one end activity to become a "
            "process with a start and an end event"
        )
    draft = _Draft()
    start = draft.add("start")
    after: dict[str, int] = {}
    before: dict[str, int] = {}
    for activity in dfg.activities:
        task = draft.add("task", activity)
        n_in = len(dfg.predecessors(activity)) + (activity in dfg.start_activities)
        n_out = len(dfg.successors(activity)) + (activity in dfg.end_activities)
        before[activity] = after[activity] = task
        if n_in > 1:
            before[activity] = draft.add("exclusive")
            draft.flow(before[activity], task)
        if n_out > 1:
            after[activity] = draft.add("exclusive")
            draft.flow(task, after[activity])
    end = draft.add("end")
    first, last = start, end
    if len(dfg.start_activities) > 1:
        first = draft.add("exclusive")
        draft.flow(start, first)
    if len(dfg.end_activities) > 1:
        last = draft.add("exclusive")
        draft.flow(last, end)
    for activity in dfg.activities:
        if activity in dfg.start_activities:
            draft.flow(first, before[activity])
    for activity in dfg.activities:
        for target in sorted(dfg.successors(activity)):
            draft.flow(after[activity], before[target])
        if activity in dfg.end_activities:
            draft.flow(after[activity], last)
    return draft.build()


# ---------------------------------------------------------------------- from a net


def not_free_choice(net: PetriNet) -> str | None:
    """Why the net is not free-choice, or ``None`` if it is.

    Free-choice (in the extended sense): where a place offers a choice, all alternatives
    wait for exactly the same places. Transitions with the same input places count as one
    alternative, and for the final place the end of the process is an alternative too.
    """
    final = {place.name for place in net.final_marking}
    for place in net.places:
        presets = {frozenset(p.name for p in net.preset(t)) for t in net.postset(place)}
        if len(presets) + (place.name in final) < 2:
            continue
        for transition in net.postset(place):
            others = sorted(p.name for p in net.preset(transition) if p != place)
            if others:
                return (
                    f"place {place.name!r} offers a choice, but its transition "
                    f"{transition.name!r} also waits for {', '.join(map(repr, others))}"
                )
    return None


def petri_to_bpmn(net: PetriNet) -> BPMN:
    """Translate a net with one start place and one end place.

    The accepted traces are the same for every net this function takes. Whether the
    diagram can also get stuck where the net cannot is for the caller to decide: see
    :func:`not_free_choice`.

    Places become flows (with an exclusive gateway where a place has several producers or
    several consumers), transitions become tasks (with a parallel gateway where a
    transition has several input or output places); silent transitions leave only their
    gateways behind.
    """
    where = "to_bpmn(PetriNet)"
    initial, final = net.initial_marking, net.final_marking
    if initial.total != 1 or final.total != 1:
        raise ModelError(
            f"{where} needs a net that starts with one token in one place and ends with one "
            f"token in one place; this net has the initial marking {initial} and the final "
            f"marking {final}"
        )
    source, sink = next(iter(initial)).name, next(iter(final)).name
    for (a, b), weight in net.arcs.items():
        if weight != 1:
            raise ModelError(
                f"{where}: the arc {a.name!r} -> {b.name!r} has weight {weight}; BPMN sequence "
                "flows carry one token, so only arc weights of 1 can be translated"
            )
    for transition in net.transitions:
        if not net.preset(transition) or not net.postset(transition):
            side = "input" if not net.preset(transition) else "output"
            raise ModelError(
                f"{where}: transition {transition.name!r} has no {side} place; every "
                "transition must take a token and pass one on"
            )
    consumers = {p.name: [t.name for t in net.postset(p)] for p in net.places}
    producers = {p.name: [t.name for t in net.preset(p)] for p in net.places}
    for place in net.places:
        name = place.name
        if not consumers[name] and name != sink:
            raise ModelError(
                f"{where}: place {name!r} has no outgoing arc and is not the final place, so "
                "a token there could never leave the process"
            )
        if not producers[name] and name != source:
            raise ModelError(
                f"{where}: place {name!r} has no incoming arc and is not the initial place, "
                "so nothing after it can ever happen; remove the dead part of the net first"
            )
    draft = _Draft()
    start = draft.add("start")
    # Where the flow of a place arrives at a transition, and where it leaves. Transitions
    # that wait for the same places share one parallel join (then choose), and those that
    # feed the same places share one parallel split.
    entry: dict[str, int] = {}
    leave: dict[str, int] = {}
    joins: dict[frozenset[str], tuple[int, list[int]]] = {}
    splits: dict[frozenset[str], tuple[int, list[int]]] = {}
    for transition in net.transitions:
        key = transition.name
        body = draft.add(_LINK) if transition.label is None else draft.add("task", transition.label)
        entry[key] = leave[key] = body
        before = frozenset(p.name for p in net.preset(transition))
        after = frozenset(p.name for p in net.postset(transition))
        if len(before) > 1:
            if before not in joins:
                joins[before] = (draft.add("parallel"), [])
            joins[before][1].append(body)
            entry[key] = joins[before][0]
        if len(after) > 1:
            if after not in splits:
                splits[after] = (draft.add("parallel"), [])
            splits[after][1].append(body)
            leave[key] = splits[after][0]
    for join, bodies in joins.values():
        choose = join
        if len(bodies) > 1:
            choose = draft.add("exclusive")
            draft.flow(join, choose)
        for body in bodies:
            draft.flow(choose, body)
    for split, bodies in splits.values():
        merge = split
        if len(bodies) > 1:
            merge = draft.add("exclusive")
            draft.flow(merge, split)
        for body in bodies:
            draft.flow(body, merge)
    end = draft.add("end")
    arrive: dict[str, list[int]] = {}
    depart: dict[str, list[int]] = {}
    for place in net.places:
        name = place.name
        arrive[name] = list(dict.fromkeys(leave[t] for t in producers[name]))
        depart[name] = list(dict.fromkeys(entry[t] for t in consumers[name]))
        n_in = len(arrive[name]) + (name == source)
        n_out = len(depart[name]) + (name == sink)
        point = draft.add(_LINK)
        entry[name] = leave[name] = point
        if n_in > 1:
            entry[name] = draft.add("exclusive")
            draft.flow(entry[name], point)
        if n_out > 1:
            leave[name] = draft.add("exclusive")
            draft.flow(point, leave[name])
    draft.flow(start, entry[source])
    for place in net.places:
        for node in arrive[place.name]:
            draft.flow(node, entry[place.name])
        for node in depart[place.name]:
            draft.flow(leave[place.name], node)
    draft.flow(leave[sink], end)
    draft.simplify()
    return draft.build(net.name)


# ---------------------------------------------------------------------- to a net


def bpmn_to_petri(model: BPMN) -> PetriNet:
    """The token game of a BPMN diagram as a Petri net (no reduction).

    One place per sequence flow, named after the flow, plus ``source`` and ``sink``. One
    transition per node, named after the node; a gateway that needs several transitions
    gets ``<id>#1``, ``<id>#2``, ...
    """
    _executable(model, "to_petri")
    net = PetriNet(name=model.name)
    names = Names([node.id for node in model.nodes] + [flow.id for flow in model.flows])
    source = net.add_place(names.fixed("source")).name
    sink = net.add_place(names.fixed("sink")).name
    net.initial_marking, net.final_marking = [source], [sink]
    for flow in model.flows:
        net.add_place(flow.id)

    def step(name: str, label: str | None, ins: Iterable[str], outs: Iterable[str]) -> None:
        net.add_transition(name, label=label)
        for place in ins:
            net.add_arc(place, name)
        for place in outs:
            net.add_arc(name, place)

    for node in model.nodes:
        key = node.id
        ins = [flow.id for flow in model.incoming(key)]
        outs = [flow.id for flow in model.outgoing(key)]
        if node.kind == "start":
            ins = [source]
        if node.kind == "end":
            outs = [sink]
        if node.kind == "parallel":
            step(key, None, ins, outs)
        elif node.kind in ("exclusive", "event_based"):
            if len(ins) > 1 and len(outs) > 1:
                middle = net.add_place(names.fixed(f"{key}:in")).name
                for place in ins:
                    step(names.new(f"{key}#"), None, [place], [middle])
                ins = [middle]
            if len(ins) == 1 and len(outs) == 1:
                step(key, None, ins, outs)
            else:
                for place in ins if len(outs) == 1 else outs:
                    pair = ([place], outs) if len(outs) == 1 else (ins, [place])
                    step(names.new(f"{key}#"), None, *pair)
        else:  # a task or an event: any one incoming flow, then all outgoing flows
            if len(ins) > 1:
                ready = net.add_place(names.fixed(f"{key}:in")).name
                for place in ins:
                    step(names.new(f"{key}#"), None, [place], [ready])
                ins = [ready]
            step(key, node.label, ins, outs)
    return net


def _executable(model: BPMN, where: str) -> None:
    """Raise unless the diagram can be played: events at both ends, no loose nodes, no OR."""
    if not model.start_events or not model.end_events:
        missing = "start" if not model.start_events else "end"
        raise ModelError(
            f"{where}: the BPMN model has no {missing} event, so intarsia cannot tell where a "
            f"case {'begins' if missing == 'start' else 'ends'}"
        )
    for node in model.nodes:
        if node.kind == "inclusive":
            raise ModelError(
                f"{where}: the inclusive gateway {node.id!r} cannot be executed. An OR-join "
                "waits for exactly the branches that were started, which no local rule of a "
                "Petri net or a process tree can express. Replace it with exclusive and "
                "parallel gateways that spell out the allowed combinations."
            )
        if node.kind != "start" and not model.incoming(node):
            raise ModelError(
                f"{where}: {node.kind} node {node.id!r} has no incoming flow; see "
                "BPMN.problems() for everything that is not connected"
            )
        if node.kind != "end" and not model.outgoing(node):
            raise ModelError(
                f"{where}: {node.kind} node {node.id!r} has no outgoing flow; see "
                "BPMN.problems() for everything that is not connected"
            )


# ---------------------------------------------------------------------- to a tree


class _Net:
    """A multigraph whose edges carry process trees (``None``: nothing happens)."""

    def __init__(self) -> None:
        self.kind: dict[int, str] = {}
        self.edges: dict[int, tuple[int, int, ProcessTree | None]] = {}
        self.out: dict[int, list[int]] = {}
        self.inn: dict[int, list[int]] = {}
        self._next = 0

    def node(self, kind: str) -> int:
        key = len(self.kind)
        self.kind[key] = kind
        self.out[key] = []
        self.inn[key] = []
        return key

    def edge(self, source: int, target: int, tree: ProcessTree | None) -> int:
        key = self._next
        self._next += 1
        self.edges[key] = (source, target, tree)
        self.out[source].append(key)
        self.inn[target].append(key)
        return key

    def cut(self, key: int) -> ProcessTree | None:
        source, target, tree = self.edges.pop(key)
        self.out[source].remove(key)
        self.inn[target].remove(key)
        return tree


def _then(*parts: ProcessTree | None) -> ProcessTree | None:
    real = [part for part in parts if part is not None]
    if not real:
        return None
    return real[0] if len(real) == 1 else seq(*real)


def _or_tau(tree: ProcessTree | None) -> ProcessTree:
    return tau() if tree is None else tree


def bpmn_to_tree(model: BPMN) -> ProcessTree:
    """Fold a block-structured diagram into a process tree.

    Every flow starts as an edge that does nothing. Four rules shrink the graph until one
    edge from the start to the end is left: a node with one way in and one way out joins
    its two edges into a sequence; edges that run side by side between two exclusive
    gateways become a choice, between two parallel gateways a parallel block; and an
    exclusive join that leads only to an exclusive split, with edges coming back, is a
    loop. If no rule applies any more, the diagram is not block-structured.
    """
    where = "to_tree"
    _executable(model, where)
    graph = _Net()
    start, end = graph.node("start"), graph.node("end")
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for node in model.nodes:
        n_in, n_out = len(model.incoming(node)), len(model.outgoing(node))
        if node.kind == "start":
            first[node.id] = last[node.id] = start
            continue
        if node.kind == "end":
            first[node.id] = last[node.id] = end
            continue
        if node.kind in ("exclusive", "event_based", "parallel"):
            kind = "parallel" if node.kind == "parallel" else "exclusive"
            first[node.id] = last[node.id] = graph.node(kind)
            if n_in > 1 and n_out > 1:  # a gateway that joins and splits: take it apart
                last[node.id] = graph.node(kind)
                graph.edge(first[node.id], last[node.id], None)
            continue
        # a task or an intermediate event; several flows in merge, several out fork
        label = None if node.label is None else ProcessTree.leaf(node.label)
        first[node.id] = graph.node("exclusive" if n_in > 1 else "task")
        last[node.id] = graph.node("parallel" if n_out > 1 else "task")
        graph.edge(first[node.id], last[node.id], label)
    if len(model.start_events) > 1:
        fork = graph.node("exclusive")
        graph.edge(start, fork, None)
        for node in model.start_events:
            first[node.id] = last[node.id] = fork
    if len(model.end_events) > 1:
        merge = graph.node("exclusive")
        graph.edge(merge, end, None)
        for node in model.end_events:
            first[node.id] = last[node.id] = merge
    for flow in model.flows:
        graph.edge(last[flow.source], first[flow.target], None)

    work = list(graph.kind)
    while work:
        here = work.pop()
        if here not in graph.kind:
            continue
        kind = graph.kind[here]
        ins, outs = graph.inn[here], graph.out[here]
        # a self-loop of a choice: something that may be repeated on the way through
        own = [key for key in outs if graph.edges[key][1] == here]
        if own and kind == "exclusive":
            redo = [_or_tau(graph.cut(key)) for key in own]
            rest = graph.node("exclusive")
            for key in list(graph.out[here]):
                _, target, tree = graph.edges[key]
                graph.cut(key)
                graph.edge(rest, target, tree)
            graph.edge(here, rest, loop(tau(), *redo))
            work.extend((here, rest))
            continue
        # sequence
        if here not in (start, end) and len(ins) == 1 and len(outs) == 1 and not own:
            before, _, head = graph.edges[ins[0]]
            _, after, tail = graph.edges[outs[0]]
            graph.cut(ins[0])
            graph.cut(outs[0])
            del graph.kind[here], graph.inn[here], graph.out[here]
            graph.edge(before, after, _then(head, tail))
            work.extend((before, after))
            continue
        if kind not in ("exclusive", "parallel"):
            continue
        # side by side
        groups: dict[int, list[int]] = {}
        for key in outs:
            groups.setdefault(graph.edges[key][1], []).append(key)
        merged = False
        for target, keys in groups.items():
            if len(keys) > 1 and target != here and graph.kind[target] == kind:
                trees = [graph.cut(key) for key in keys]
                if kind == "exclusive":
                    graph.edge(here, target, xor(*map(_or_tau, trees)))
                else:
                    real = [tree for tree in trees if tree is not None]
                    graph.edge(here, target, par(*real) if len(real) > 1 else _then(*real))
                work.extend((here, target))
                merged = True
        if merged:
            continue
        # loop: this join leads only to a split that is reached only from here
        if kind == "exclusive" and len(outs) == 1:
            _, split, body = graph.edges[outs[0]]
            back = [key for key in graph.out.get(split, ()) if graph.edges[key][1] == here]
            if (
                split != here
                and back
                and graph.kind[split] == "exclusive"
                and len(graph.inn[split]) == 1
            ):
                redo = [_or_tau(graph.cut(key)) for key in back]
                graph.cut(outs[0])
                graph.edge(here, split, loop(_or_tau(body), *redo))
                work.extend((here, split))
                continue
        # a split that is reached only from a join it leads back to: the same loop
        if kind == "exclusive" and len(ins) == 1:
            join = graph.edges[ins[0]][0]
            if (
                join != here
                and graph.kind[join] == "exclusive"
                and len(graph.out[join]) == 1
                and any(graph.edges[key][1] == join for key in outs)
            ):
                work.append(join)
    if len(graph.edges) == 1 and set(graph.kind) == {start, end}:
        ((source, target, tree),) = graph.edges.values()
        if (source, target) == (start, end):
            return _or_tau(tree)
    stuck = sorted(
        node.id
        for node in model.nodes
        if node.is_gateway and (first[node.id] in graph.kind or last[node.id] in graph.kind)
    )
    raise ModelError(
        f"{where}: the BPMN model is not block-structured, so no process tree describes it "
        f"exactly. The part around {', '.join(map(repr, stuck[:6])) or 'the start and end events'}"
        f"{' ...' if len(stuck) > 6 else ''} could not be folded into sequence, choice, parallel "
        "and loop blocks. Convert it with intarsia.convert.to_petri instead: every executable "
        "diagram has a Petri net."
    )
