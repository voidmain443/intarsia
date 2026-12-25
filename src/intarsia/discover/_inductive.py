"""The inductive miner family: IM, IMf (infrequent behaviour) and IMd (directly-follows)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import pairwise
from typing import Literal, TypeVar

import numpy as np

from intarsia.convert._tree import reduce_tree
from intarsia.core.errors import EmptyLogError, ModelError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.discover._cuts import find_cut
from intarsia.models.dfg import DFG
from intarsia.models.tree import Operator, ProcessTree

__all__ = ["inductive"]

Trace = tuple[str, ...]
Log = dict[Trace, int]  # a multiset of traces; unlike an EventLog it may hold empty traces
Edges = dict[tuple[str, str], int]
Parts = list[list[str]]
W = TypeVar("W")

_TAU = ProcessTree()
_VARIANTS = ("im", "imf", "imd")


def _leaf(activity: str) -> ProcessTree:
    return ProcessTree(label=activity)


def _flower(activities: Iterable[str]) -> ProcessTree:
    return ProcessTree(Operator.LOOP, None, (_TAU, *map(_leaf, activities)))


# ---------------------------------------------------------------------- driver


class _Frame:
    __slots__ = ("children", "operator", "parent", "pending", "slot")

    def __init__(self, operator: Operator | None, size: int, parent: _Frame | None, slot: int):
        self.operator = operator
        self.children: list[ProcessTree | None] = [None] * size
        self.pending = size
        self.parent = parent
        self.slot = slot


def _grow(
    work: W, step: Callable[[W], ProcessTree | tuple[Operator, list[W | ProcessTree]]]
) -> ProcessTree:
    """Run ``step`` over the work items with an explicit stack and assemble the tree.

    ``step`` either answers with a finished subtree or with an operator and its children,
    each a finished subtree or more work. Nothing recurses, so the depth of the result is
    not limited by Python's recursion limit.
    """
    root = _Frame(None, 1, None, 0)
    todo: list[tuple[W, _Frame, int]] = [(work, root, 0)]
    while todo:
        item, frame, slot = todo.pop()
        answer = step(item)
        if isinstance(answer, tuple):
            operator, parts = answer
            below = _Frame(operator, len(parts), frame, slot)
            for i, part in enumerate(parts):
                if isinstance(part, ProcessTree):
                    below.children[i] = part
                    below.pending -= 1
                else:
                    todo.append((part, below, i))
            if below.pending:
                continue
            answer = ProcessTree(operator, None, tuple(c for c in below.children if c is not None))
        current: _Frame | None = frame
        done = answer
        while current is not None:  # hand finished subtrees upwards
            current.children[slot] = done
            current.pending -= 1
            if current.pending or current.operator is None:
                break
            done = ProcessTree(
                current.operator, None, tuple(c for c in current.children if c is not None)
            )
            slot, current = current.slot, current.parent
    result = root.children[0]
    assert result is not None
    return result


# ---------------------------------------------------------------------- graphs


class _Graph:
    """Directly-follows counts of a (sub)log; ``skips`` counts empty traces (IMd only)."""

    __slots__ = ("edges", "end", "nodes", "skips", "start")

    def __init__(
        self,
        nodes: list[str],
        edges: Edges,
        start: dict[str, int],
        end: dict[str, int],
        skips: int = 0,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self.start = start
        self.end = end
        self.skips = skips

    def cut(self) -> tuple[Operator, Parts] | None:
        return find_cut(self.nodes, self.edges, self.start, self.end)

    def filtered(self, noise: float) -> _Graph:
        """Drop what is infrequent next to the most frequent thing that follows the same
        activity (for start activities: next to the most frequent start activity)."""
        strongest = dict(self.end)
        for (a, _), count in self.edges.items():
            if count > strongest.get(a, 0):
                strongest[a] = count
        edges = {e: c for e, c in self.edges.items() if c >= noise * strongest[e[0]]}
        end = {a: c for a, c in self.end.items() if c >= noise * strongest[a]}
        top = max(self.start.values(), default=0)
        start = {a: c for a, c in self.start.items() if c >= noise * top}
        return _Graph(self.nodes, edges, start, end, self.skips)


def _graph_of(log: Log) -> _Graph:
    edges: Edges = {}
    start: dict[str, int] = {}
    end: dict[str, int] = {}
    nodes: set[str] = set()
    for trace, count in log.items():
        if not trace:
            continue
        nodes.update(trace)
        start[trace[0]] = start.get(trace[0], 0) + count
        end[trace[-1]] = end.get(trace[-1], 0) + count
        for pair in pairwise(trace):
            edges[pair] = edges.get(pair, 0) + count
    return _Graph(sorted(nodes), edges, start, end)


def _add(log: Log, trace: Trace, count: int) -> None:
    log[trace] = log.get(trace, 0) + count


# ---------------------------------------------------------------------- log splitting


def _split_xor(log: Log, parts: Parts) -> list[Log]:
    part = {a: i for i, members in enumerate(parts) for a in members}
    subs: list[Log] = [{} for _ in parts]
    for trace, count in log.items():
        seen = {part[a] for a in trace}
        if len(seen) == 1:
            _add(subs[seen.pop()], trace, count)
            continue
        # Only with filtering: keep the events of the part that owns most of the trace.
        sizes = [0] * len(parts)
        for a in trace:
            sizes[part[a]] += 1
        keep = sizes.index(max(sizes))
        _add(subs[keep], tuple(a for a in trace if part[a] == keep), count)
    return subs


def _best_sequence_split(trace: Trace, part: dict[str, int], k: int) -> list[Trace]:
    """Assign each event to a part, parts in order, deleting as few events as possible."""
    cost = [0] * k
    choices: list[list[int]] = []
    for a in trace:
        own = part[a]
        new_cost = [0] * k
        choice = [0] * k
        best, best_at = cost[0], 0
        for j in range(k):
            if cost[j] < best:
                best, best_at = cost[j], j
            new_cost[j] = best + (own != j)
            choice[j] = best_at
        cost = new_cost
        choices.append(choice)
    at = cost.index(min(cost))
    kept: list[list[str]] = [[] for _ in range(k)]
    for pos in range(len(trace) - 1, -1, -1):
        if part[trace[pos]] == at:
            kept[at].append(trace[pos])
        at = choices[pos][at]
    return [tuple(reversed(events)) for events in kept]


def _split_sequence(log: Log, parts: Parts) -> list[Log]:
    part = {a: i for i, members in enumerate(parts) for a in members}
    k = len(parts)
    subs: list[Log] = [{} for _ in parts]
    for trace, count in log.items():
        pieces: list[Trace] = []
        begin = 0
        current = 0
        for pos, a in enumerate(trace):
            own = part[a]
            if own < current:  # only with filtering: the trace does not respect the order
                pieces = _best_sequence_split(trace, part, k)
                break
            while current < own:
                pieces.append(trace[begin:pos])
                begin = pos
                current += 1
        else:
            pieces.append(trace[begin:])
            pieces.extend(() for _ in range(k - len(pieces)))
        for i, piece_ in enumerate(pieces):
            _add(subs[i], piece_, count)
    return subs


def _split_parallel(log: Log, parts: Parts) -> list[Log]:
    part = {a: i for i, members in enumerate(parts) for a in members}
    subs: list[Log] = [{} for _ in parts]
    for trace, count in log.items():
        projected: list[list[str]] = [[] for _ in parts]
        for a in trace:
            projected[part[a]].append(a)
        for i, events in enumerate(projected):
            _add(subs[i], tuple(events), count)
    return subs


def _split_loop(log: Log, parts: Parts) -> list[Log]:
    part = {a: i for i, members in enumerate(parts) for a in members}
    subs: list[Log] = [{} for _ in parts]
    body = subs[0]
    for trace, count in log.items():
        if not trace:
            _add(body, trace, count)
            continue
        begin = 0
        current = part[trace[0]]
        if current:  # only with filtering: the trace starts in a redo part
            _add(body, (), count)
        for pos, a in enumerate(trace):
            own = part[a]
            if own != current:
                _add(subs[current], trace[begin:pos], count)
                if current and own:  # only with filtering: redo part directly after another
                    _add(body, (), count)
                begin, current = pos, own
        _add(subs[current], trace[begin:], count)
        if current:  # only with filtering: the trace ends in a redo part
            _add(body, (), count)
    return subs


_SPLIT: dict[Operator, Callable[[Log, Parts], list[Log]]] = {
    Operator.XOR: _split_xor,
    Operator.SEQUENCE: _split_sequence,
    Operator.PARALLEL: _split_parallel,
    Operator.LOOP: _split_loop,
}


# ---------------------------------------------------------------------- IM and IMf


def _without(log: Log, activity: str) -> Log:
    out: Log = {}
    for trace, count in log.items():
        _add(out, tuple(a for a in trace if a != activity), count)
    return out


def _cut_at(log: Log, should_cut: Callable[[str, str], bool]) -> Log | None:
    """Cut traces between two events where ``should_cut(left, right)``; ``None`` if never."""
    out: Log = {}
    changed = False
    for trace, count in log.items():
        begin = 0
        for pos in range(1, len(trace)):
            if should_cut(trace[pos - 1], trace[pos]):
                _add(out, trace[begin:pos], count)
                begin = pos
                changed = True
        _add(out, trace[begin:], count)
    return out if changed else None


def _fall_through(
    log: Log, graph: _Graph
) -> ProcessTree | tuple[Operator, list[Log | ProcessTree]]:
    """No cut applies: generalize, as little as the fitness guarantee allows.

    ``log`` has no empty trace here.
    """
    nodes = graph.nodes
    if len(nodes) > 1:
        # Activity once per trace: it runs in parallel with whatever the rest does.
        for a in nodes:
            if all(trace.count(a) == 1 for trace in log):
                return Operator.PARALLEL, [_leaf(a), _without(log, a)]
        # Activity concurrent: leaving one activity out makes a cut appear.
        for a in nodes:
            rest = _without(log, a)
            rest.pop((), None)
            if rest and _graph_of(rest).cut() is not None:
                only: Log = {}
                for trace, count in log.items():
                    _add(only, tuple(x for x in trace if x == a), count)
                return Operator.PARALLEL, [only, _without(log, a)]
    start, end = graph.start, graph.end
    # Strict tau loop: an end activity directly followed by a start activity is a restart.
    cut = _cut_at(log, lambda left, right: left in end and right in start)
    if cut is None:
        # Tau loop: every start activity inside a trace is a restart.
        cut = _cut_at(log, lambda left, right: right in start)
    if cut is not None:
        return Operator.LOOP, [cut, _TAU]
    return _flower(nodes)


def _im_step(
    noise: float,
) -> Callable[[Log], ProcessTree | tuple[Operator, list[Log | ProcessTree]]]:
    def step(log: Log) -> ProcessTree | tuple[Operator, list[Log | ProcessTree]]:
        total = sum(log.values())
        empty = log.get((), 0)
        if empty == total:  # no traces at all, or empty traces only
            return _TAU
        if empty:
            rest = {trace: count for trace, count in log.items() if trace}
            if empty >= noise * total or noise == 0:
                return Operator.XOR, [_TAU, rest]
            log, total = rest, total - empty  # infrequent empty traces are dropped
        graph = _graph_of(log)
        if len(graph.nodes) == 1:
            a = graph.nodes[0]
            once = log.get((a,), 0)
            if once == total or (noise > 0 and once >= (1 - noise) * total):
                return _leaf(a)
        else:
            found = graph.filtered(noise).cut() if noise > 0 else None
            if found is None:
                found = graph.cut()
            if found is not None:
                operator, parts = found
                subs = _SPLIT[operator](log, parts)
                if operator is Operator.XOR:
                    # only with filtering: a branch whose traces were all repaired away
                    subs = [sub for sub in subs if sub]
                return operator, list(subs)
        return _fall_through(log, graph)

    return step


# ---------------------------------------------------------------------- IMd


def _split_graph(graph: _Graph, operator: Operator, parts: Parts) -> list[_Graph]:
    """Project a directly-follows graph onto the parts of a cut (no log needed)."""
    part = {a: i for i, members in enumerate(parts) for a in members}
    k = len(parts)
    edges: list[Edges] = [{} for _ in parts]
    start: list[dict[str, int]] = [{} for _ in parts]
    end: list[dict[str, int]] = [{} for _ in parts]
    skips = [0] * k

    def bump(counts: dict[str, int], a: str, count: int) -> None:
        counts[a] = counts.get(a, 0) + count

    sequence = operator is Operator.SEQUENCE
    for a, count in graph.start.items():
        bump(start[part[a]], a, count)
        if sequence:  # a case that starts in part i skipped the parts before it
            for i in range(part[a]):
                skips[i] += count
    for a, count in graph.end.items():
        bump(end[part[a]], a, count)
        if sequence:
            for i in range(part[a] + 1, k):
                skips[i] += count
    for (a, b), count in graph.edges.items():
        i, j = part[a], part[b]
        if i == j:
            edges[i][a, b] = count
        elif sequence:
            if i < j:  # leaving part i, entering part j, skipping the parts in between
                bump(end[i], a, count)
                bump(start[j], b, count)
                for m in range(i + 1, j):
                    skips[m] += count
        elif operator is Operator.LOOP and (i == 0 or j == 0):
            # body -> redo ends the body and starts the redo part; redo -> body likewise
            bump(end[i], a, count)
            bump(start[j], b, count)
    return [_Graph(sorted(parts[i]), edges[i], start[i], end[i], skips[i]) for i in range(k)]


def _imd_step(
    noise: float,
) -> Callable[[_Graph], ProcessTree | tuple[Operator, list[_Graph | ProcessTree]]]:
    def step(graph: _Graph) -> ProcessTree | tuple[Operator, list[_Graph | ProcessTree]]:
        nodes = graph.nodes
        if not nodes:
            return _TAU
        start = graph.start or dict.fromkeys(nodes, 1)
        end = graph.end or dict.fromkeys(nodes, 1)
        if graph.skips:
            rest = _Graph(nodes, graph.edges, start, end)
            total = graph.skips + sum(start.values())
            if graph.skips >= noise * total or noise == 0:
                return Operator.XOR, [_TAU, rest]
        graph = _Graph(nodes, graph.edges, start, end)
        if len(nodes) == 1:
            a = nodes[0]
            again = graph.edges.get((a, a), 0)
            if again and again >= noise * max(again, end.get(a, 0)):
                return ProcessTree(Operator.LOOP, None, (_leaf(a), _TAU))
            return _leaf(a)
        found = graph.filtered(noise).cut() if noise > 0 else None
        if found is None:
            found = graph.cut()
        if found is not None:
            operator, parts = found
            graphs = _split_graph(graph, operator, parts)
            if operator is Operator.XOR:
                # Only with filtering: a branch that is entered from another branch (a
                # step the filter ignored) but that no case ever starts in is noise.
                owner = {a: i for i, members in enumerate(parts) for a in members}
                if any(owner[a] != owner[b] for a, b in graph.edges):
                    graphs = [sub for sub in graphs if sub.start] or graphs
            return operator, list(graphs)
        # Fall through. Steps from an end activity to a start activity are restarts:
        # take them out and wrap the rest in a loop.
        restarts = {e: c for e, c in graph.edges.items() if e[0] in end and e[1] in start}
        if restarts:
            start, end = dict(start), dict(end)
            for (a, b), count in restarts.items():
                end[a] += count
                start[b] += count
            edges = {e: c for e, c in graph.edges.items() if e not in restarts}
            return Operator.LOOP, [_Graph(nodes, edges, start, end), _TAU]
        return _flower(nodes)

    return step


def _count_graph(log: EventLog) -> _Graph:
    """Directly-follows counts of an event log, vectorized (no durations)."""
    acts = log.activities
    n = len(acts)
    codes = log.activity_codes.astype(np.int64)
    same_case = log.case_index[1:] == log.case_index[:-1]
    keys, counts = np.unique((codes[:-1] * n + codes[1:])[same_case], return_counts=True)
    edges = {
        (acts[key // n], acts[key % n]): count
        for key, count in zip(keys.tolist(), counts.tolist(), strict=True)
    }
    first = np.bincount(codes[log.offsets[:-1]], minlength=n).tolist()
    last = np.bincount(codes[log.offsets[1:] - 1], minlength=n).tolist()
    return _Graph(
        list(acts),
        edges,
        {a: c for a, c in zip(acts, first, strict=True) if c},
        {a: c for a, c in zip(acts, last, strict=True) if c},
    )


@piece
def inductive(
    log: EventLog | DFG,
    /,
    *,
    noise: float = 0.0,
    variant: Literal["im", "imf", "imd"] = "im",
) -> ProcessTree:
    """Discover a process tree with the inductive miner.

    The miner looks for the most important split of the activities (a *cut*: exclusive
    choice, sequence, parallel or loop), splits the log accordingly and continues on each
    part. When no cut exists it *falls through* to a more general construct, in this
    order: optional behaviour for empty traces, an activity that occurs once per trace,
    an activity that is concurrent to the rest, a restart loop between end and start
    activities, a restart loop at every start activity and finally the flower model that
    allows everything.

    Parameters
    ----------
    log
        An event log, or a :class:`~intarsia.models.DFG` (which is always mined with the
        directly-follows variant, whatever ``variant`` says).
    noise
        Share in ``[0, 1)`` below which behaviour counts as infrequent. With ``0`` nothing
        is filtered. With ``noise > 0``, cuts are searched in a filtered graph: a
        directly-follows step is ignored if it occurs less than ``noise`` times as often
        as the most frequent step leaving the same activity (likewise for start
        activities and for empty traces). Traces that deviate from the cut found that way
        are repaired by dropping as few events as possible. Only if the filtered graph
        has no cut is the unfiltered graph tried.
    variant
        ``"im"`` / ``"imf"``
            The log-splitting miner. IMf is IM with ``noise > 0``, so the two names run
            the same algorithm and ``noise`` alone decides whether filtering happens.
        ``"imd"``
            The directly-follows miner: the log is reduced to its directly-follows graph
            once, and the recursion splits that graph instead of the log. Time and memory
            after the first pass depend only on the number of activities, so it scales to
            logs of any size, at the price of the fitness guarantee below.

    Returns
    -------
    ProcessTree
        A reduced tree (see :func:`intarsia.convert.reduce_tree`). With ``noise=0`` every
        activity of the log occurs in it exactly once. With ``noise > 0`` an activity
        occurs at most once: one that only ever shows up as infrequent behaviour is left
        out.

    Raises
    ------
    EmptyLogError
        If the log has no cases.

    Notes
    -----
    Guarantees, all checked by property-based tests:

    * **Fitness** (``im`` / ``imf`` with ``noise=0``): every trace of the log is in the
      language of the tree.
    * **Rediscoverability** (``noise=0``, all variants): if the log comes from a process
      tree without duplicate activities and without silent steps, in which no loop body
      can both start and end with the same activity, and the log shows every
      directly-follows step of that tree, the result is language-equivalent to it.
    * **Determinism**: the result depends only on the multiset of traces, not on case
      order, case ids or timestamps.

    The miner never recurses, so a deeply nested result cannot hit Python's recursion
    limit.

    Compared with the published algorithms: the sequence cut additionally merges
    neighbouring parts that are only ever skipped together (so ``{abcd, ad}`` gives
    ``->('a', X(tau, ->('b', 'c')), 'd')``, not two independent options); with ``noise > 0`` the
    filtered directly-follows graph is consulted *before* the unfiltered one (so that
    infrequent behaviour cannot hide the main structure) and no eventually-follows graph
    is used; IMd falls through to a
    restart loop or the flower model.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.simple("L1")  # abcd*3, acbd*2, aed
    >>> print(ia.discover.inductive(log))
    ->('a', X(+('b', 'c'), 'e'), 'd')
    >>> noisy = ia.EventLog.from_text("abc*98, acb*2")
    >>> print(noisy | ia.discover.inductive())
    ->('a', +('b', 'c'))
    >>> print(noisy | ia.discover.inductive(noise=0.2))
    ->('a', 'b', 'c')
    >>> print(ia.discover.inductive(ia.EventLog.from_text("ab, abab, ababab"), variant="imd"))
    *(->('a', 'b'), tau)
    """
    if variant not in _VARIANTS:
        raise OptionError(f"variant must be one of {_VARIANTS}, got {variant!r}")
    noise = float(noise)
    if not 0.0 <= noise < 1.0:
        raise OptionError(f"noise must lie in [0, 1), got {noise!r}")
    tree: ProcessTree
    if isinstance(log, DFG):
        if not log.activities:
            raise EmptyLogError("cannot discover a process tree from a DFG without activities")
        nodes = list(log.activities)
        # A hand-made graph may not say where cases start and end: use sources and sinks.
        targets = {b for a, b in log.edges if a != b}
        sources = {a for a, b in log.edges if a != b}
        graph = _Graph(
            nodes,
            dict(log.edges),
            dict(log.start_activities)
            or dict.fromkeys([a for a in nodes if a not in targets] or nodes, 1),
            dict(log.end_activities)
            or dict.fromkeys([a for a in nodes if a not in sources] or nodes, 1),
        )
        tree = _grow(graph, _imd_step(noise))
    elif isinstance(log, EventLog):
        if log.n_cases == 0:
            raise EmptyLogError(
                "cannot discover a process tree from an empty log (0 cases); check the "
                "filters applied before inductive()"
            )
        if variant == "imd":
            tree = _grow(_count_graph(log), _imd_step(noise))
        else:
            tree = _grow(dict(log.to_variants()), _im_step(noise))
    else:
        raise ModelError(f"inductive expects an EventLog or a DFG, got {type(log).__name__}")
    return reduce_tree(tree)
