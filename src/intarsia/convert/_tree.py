"""Process tree normal form and the tree's directly-follows abstraction.

Everything here walks the tree with an explicit stack, so trees thousands of levels deep
are handled without touching Python's recursion limit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from intarsia.core.errors import ModelError
from intarsia.core.piece import piece
from intarsia.models.dfg import DFG
from intarsia.models.tree import Operator, ProcessTree

__all__ = ["fold_tree", "reduce_tree", "tree_to_dfg"]

T = TypeVar("T")

_TAU = ProcessTree()


def fold_tree(tree: ProcessTree, visit: Callable[[ProcessTree, list[T]], T], /) -> T:
    """Evaluate ``visit(node, results of its children)`` bottom-up, without recursion."""
    order: list[ProcessTree] = []
    stack = [tree]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(node.children)
    results: dict[int, T] = {}
    for node in reversed(order):  # every node comes after all of its descendants
        results[id(node)] = visit(node, [results[id(child)] for child in node.children])
    return results[id(tree)]


class _Reduced:
    """A reduced subtree with what its parent needs to know about it."""

    __slots__ = ("first", "ident", "kids", "nullable", "size", "tree")

    def __init__(
        self,
        tree: ProcessTree,
        nullable: bool,
        ident: int,
        kids: list[_Reduced],
        first: str,
        size: int,
    ) -> None:
        self.tree = tree
        self.nullable = nullable  # can the subtree finish without a visible activity?
        self.ident = ident  # equal subtrees share an identifier (structural interning)
        self.kids = kids
        self.first = first  # smallest activity label below, "" if none
        self.size = size


class _Reducer:
    def __init__(self, sort: bool) -> None:
        self.sort = sort
        self.table: dict[tuple[Operator | None, str | None, tuple[int, ...]], int] = {}
        self.tau = self.make(None, None, [])

    def make(self, operator: Operator | None, label: str | None, kids: list[_Reduced]) -> _Reduced:
        key = (operator, label, tuple(kid.ident for kid in kids))
        ident = self.table.setdefault(key, len(self.table))
        if operator is None:
            return _Reduced(ProcessTree(label=label), label is None, ident, [], label or "", 1)
        if operator is Operator.XOR:
            nullable = any(kid.nullable for kid in kids)
        elif operator is Operator.LOOP:
            nullable = kids[0].nullable
        else:
            nullable = all(kid.nullable for kid in kids)
        labels = [kid.first for kid in kids if kid.first]
        return _Reduced(
            ProcessTree(operator, None, tuple(kid.tree for kid in kids)),
            nullable,
            ident,
            kids,
            min(labels) if labels else "",
            1 + sum(kid.size for kid in kids),
        )

    def ordered(self, kids: list[_Reduced]) -> list[_Reduced]:
        if not self.sort:
            return kids
        keys = [(kid.first, kid.size) for kid in kids]
        if len(set(keys)) == len(keys):
            return [kid for _, kid in sorted(zip(keys, kids, strict=True), key=lambda kv: kv[0])]
        return sorted(kids, key=lambda kid: (kid.first, kid.size, str(kid.tree)))

    @staticmethod
    def distinct(kids: list[_Reduced]) -> list[_Reduced]:
        seen: set[int] = set()
        out = []
        for kid in kids:
            if kid.ident not in seen:
                seen.add(kid.ident)
                out.append(kid)
        return out

    def visit(self, node: ProcessTree, kids: list[_Reduced]) -> _Reduced:
        operator = node.operator
        if operator is None:
            return self.make(None, node.label, [])
        if operator is Operator.SEQUENCE or operator is Operator.PARALLEL:
            flat: list[_Reduced] = []
            for kid in kids:
                if kid.tree.operator is operator:
                    flat.extend(kid.kids)
                elif not kid.tree.is_tau:
                    flat.append(kid)
            if not flat:
                return self.tau
            if len(flat) == 1:
                return flat[0]
            if operator is Operator.PARALLEL:
                flat = self.ordered(flat)
            return self.make(operator, None, flat)
        if operator is Operator.XOR:
            return self.choice(kids)
        return self.loop(kids)

    def options(self, kids: list[_Reduced]) -> list[_Reduced]:
        """Flatten nested choices, drop duplicates and a tau that another option covers."""
        flat: list[_Reduced] = []
        for kid in kids:
            if kid.tree.operator is Operator.XOR:
                flat.extend(kid.kids)
            else:
                flat.append(kid)
        flat = self.distinct(flat)
        if any(kid.nullable and not kid.tree.is_tau for kid in flat):
            flat = [kid for kid in flat if not kid.tree.is_tau]
        return flat

    def choice(self, kids: list[_Reduced]) -> _Reduced:
        flat = self.options(kids)
        if len(flat) == 1:
            return flat[0]
        return self.make(Operator.XOR, None, self.ordered(flat))

    def loop(self, kids: list[_Reduced]) -> _Reduced:
        body, redo = kids[0], kids[1:]
        if body.tree.operator is Operator.LOOP:
            # *(*(b, r1), r2) = b ((r1 | r2) b)* = *(b, r1, r2)
            body, redo = body.kids[0], [*body.kids[1:], *redo]
        redo = self.options(redo)
        if body.tree.is_tau:
            # with a silent body, a silent redo part repeats nothing
            redo = [kid for kid in redo if not kid.tree.is_tau]
            if not redo:
                return self.tau
        return self.make(Operator.LOOP, None, [body, *self.ordered(redo)])


@piece
def reduce_tree(tree: ProcessTree, /, *, sort: bool = False) -> ProcessTree:
    """Bring a process tree into normal form without changing its language.

    The rules, applied bottom-up until nothing changes:

    * nested ``->`` in ``->``, ``X`` in ``X`` and ``+`` in ``+`` are flattened;
    * ``tau`` children of ``->`` and ``+`` are dropped;
    * duplicate options of an ``X`` are dropped, and so is a ``tau`` option when another
      option can already be skipped;
    * an operator left with a single child becomes that child;
    * ``*(*(b, r1), r2)`` becomes ``*(b, r1, r2)``, a choice in a redo part is spread over
      redo parts (``*(b, X(r1, r2))`` becomes ``*(b, r1, r2)``), duplicate redo parts are
      dropped, a ``tau`` redo part is dropped when the body is ``tau`` or another redo
      part can be skipped, and ``*(tau, tau)`` becomes ``tau``.

    Parameters
    ----------
    tree
        The tree to reduce.
    sort
        Also order the children of the commutative constructs (``X``, ``+`` and the redo
        parts of a loop) canonically, by their smallest activity label. Two trees that
        differ only in such an order then reduce to the same tree.

    Returns
    -------
    ProcessTree
        A tree with the same language. Reducing it again changes nothing.

    Examples
    --------
    >>> import intarsia as ia
    >>> tree = ia.seq("a", ia.seq(ia.tau(), "b"), ia.xor("c", ia.xor("c", "d")))
    >>> print(ia.convert.reduce_tree(tree))
    ->('a', 'b', X('c', 'd'))
    >>> print(ia.convert.reduce_tree(ia.par("c", ia.xor("b", "a")), sort=True))
    +(X('a', 'b'), 'c')
    >>> print(ia.ProcessTree.parse("*(*('a', 'b'), X('c', tau))") | ia.convert.reduce_tree())
    *('a', 'b', 'c', tau)
    """
    if not isinstance(tree, ProcessTree):
        raise ModelError(f"reduce_tree expects a ProcessTree, got {type(tree).__name__}")
    reducer = _Reducer(bool(sort))
    return fold_tree(tree, reducer.visit).tree


class _Flow:
    """Directly-follows abstraction of a subtree."""

    __slots__ = ("activities", "edges", "end", "nullable", "start")

    def __init__(
        self,
        start: frozenset[str],
        end: frozenset[str],
        edges: set[tuple[str, str]],
        activities: frozenset[str],
        nullable: bool,
    ) -> None:
        self.start = start
        self.end = end
        self.edges = edges
        self.activities = activities
        self.nullable = nullable


def _cross(left: frozenset[str], right: frozenset[str]) -> set[tuple[str, str]]:
    return {(a, b) for a in left for b in right}


def _flow(node: ProcessTree, kids: list[_Flow]) -> _Flow:
    operator = node.operator
    empty: frozenset[str] = frozenset()
    if operator is None:
        if node.label is None:
            return _Flow(empty, empty, set(), empty, True)
        only = frozenset({node.label})
        return _Flow(only, only, set(), only, False)
    edges: set[tuple[str, str]] = set().union(*(kid.edges for kid in kids))
    activities = empty.union(*(kid.activities for kid in kids))
    if operator is Operator.XOR:
        return _Flow(
            empty.union(*(kid.start for kid in kids)),
            empty.union(*(kid.end for kid in kids)),
            edges,
            activities,
            any(kid.nullable for kid in kids),
        )
    if operator is Operator.PARALLEL:
        for i, kid in enumerate(kids):
            for other in kids[i + 1 :]:
                edges |= _cross(kid.activities, other.activities)
                edges |= _cross(other.activities, kid.activities)
        return _Flow(
            empty.union(*(kid.start for kid in kids)),
            empty.union(*(kid.end for kid in kids)),
            edges,
            activities,
            all(kid.nullable for kid in kids),
        )
    if operator is Operator.SEQUENCE:
        start, end = empty, empty
        open_ends = empty  # ends of the children that may be directly followed by the next
        prefix_nullable = True
        for kid in kids:
            edges |= _cross(open_ends, kid.start)
            if prefix_nullable:
                start |= kid.start
            open_ends = (open_ends | kid.end) if kid.nullable else kid.end
            prefix_nullable = prefix_nullable and kid.nullable
        suffix_nullable = True
        for kid in reversed(kids):
            if suffix_nullable:
                end |= kid.end
            suffix_nullable = suffix_nullable and kid.nullable
        return _Flow(start, end, edges, activities, prefix_nullable)
    body, redo = kids[0], kids[1:]
    redo_start = empty.union(*(kid.start for kid in redo))
    redo_end = empty.union(*(kid.end for kid in redo))
    edges |= _cross(body.end, redo_start) | _cross(redo_end, body.start)
    if any(kid.nullable for kid in redo):
        edges |= _cross(body.end, body.start)
    start, end = body.start, body.end
    if body.nullable:
        edges |= _cross(redo_end, redo_start)
        start, end = start | redo_start, end | redo_end
    return _Flow(start, end, edges, activities, body.nullable)


def tree_to_dfg(tree: ProcessTree) -> DFG:
    """The directly-follows graph of the tree's language (all frequencies are 1)."""
    flow = fold_tree(tree, _flow)
    return DFG(
        dict.fromkeys(sorted(flow.edges), 1),
        activities=sorted(flow.activities),
        start_activities=dict.fromkeys(sorted(flow.start), 1),
        end_activities=dict.fromkeys(sorted(flow.end), 1),
        activity_counts=dict.fromkeys(sorted(flow.activities), 1),
        n_cases=0,
    )
