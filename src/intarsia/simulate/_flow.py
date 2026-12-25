"""The process tree as the simulator sees it: nodes with stable identities (internal).

Every node carries a ``uid``. Random streams and probabilities are attached to uids, and
the modifiers of :class:`~intarsia.simulate.Process` keep the uids of the nodes they do not
touch. That is why a what-if variant shares its random numbers with the original.

All traversals are iterative, so deep trees are fine.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from intarsia.core.errors import ModelError, PieceError
from intarsia.models.tree import Operator, ProcessTree
from intarsia.simulate._spec import By, leaves

__all__ = [
    "Node",
    "Repeat",
    "apply_probabilities",
    "from_tree",
    "insert_leaf",
    "labels_of",
    "remove_label",
    "repeat",
    "signature",
    "to_tree",
    "walk",
]

_KIND = {
    Operator.SEQUENCE: "s",
    Operator.XOR: "x",
    Operator.PARALLEL: "p",
    Operator.LOOP: "l",
}

# Canonical probabilities: {xor uid: (entry per child,)}, {loop uid: (total, (entry per redo
# part,))}; an entry is a float, a By of floats, or None for "not specified".
Probabilities = dict[str, tuple[Any, ...]]


@dataclass(frozen=True, slots=True, eq=False)
class Node:
    """A tree node: operator node, activity leaf or tau, with a stable ``uid``."""

    uid: str
    op: Operator | None = None
    label: str | None = None
    children: tuple[Node, ...] = ()

    @property
    def is_tau(self) -> bool:
        return self.op is None and self.label is None


@dataclass(frozen=True, slots=True)
class Repeat:
    """Key for ``probabilities``: the chance that a loop goes around again.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.repeat("a")
    repeat('a')
    >>> process = sim.Process(ia.loop("a", "b"), probabilities={sim.repeat("a"): 0.25})
    >>> process.choices()["probability"].tolist()
    [0.25, 0.75]
    """

    target: str | ProcessTree

    def __repr__(self) -> str:
        return f"repeat({self.target!r})"


def repeat(target: str | ProcessTree, /) -> Repeat:
    """Name the loop around an activity, as a key of ``probabilities``.

    ``{repeat("browse"): 0.4}`` says: each time the body of the loop that contains
    ``browse`` has finished, the loop goes around again with probability 0.4. ``target``
    is an activity inside the loop body, or the loop (or its body) as a tree.

    Examples
    --------
    >>> import intarsia as ia
    <BLANKLINE>
    >>> from intarsia import simulate as sim
    >>> shop = sim.Process(ia.loop("browse"), probabilities={sim.repeat("browse"): 0.75})
    >>> round(float(shop.generate(4000, seed=1).case_lengths.mean()), 1)  # 1 / (1 - 0.75)
    3.9
    """
    if not isinstance(target, str | ProcessTree):
        raise PieceError(f"repeat() takes an activity label or a ProcessTree, got {target!r}")
    return Repeat(target)


# ---------------------------------------------------------------------- traversal


def walk(root: Node, /) -> Iterator[Node]:
    """Iterate over all nodes in pre-order."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def rebuild(root: Node, visit: Callable[[Node, tuple[Node, ...]], Node], /) -> Node:
    """Rebuild the tree bottom-up: ``visit(node, new children)`` returns the new node."""
    done: dict[int, Node] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if ready or not node.children:
            done[id(node)] = visit(node, tuple(done[id(c)] for c in node.children))
        else:
            stack.append((node, True))
            stack.extend((c, False) for c in node.children)
    return done[id(root)]


def from_tree(tree: ProcessTree, /, prefix: str = "") -> Node:
    """Convert a :class:`~intarsia.ProcessTree`, numbering the nodes of each kind in pre-order."""
    counters: dict[str, int] = {}
    uids: dict[int, str] = {}
    order: list[ProcessTree] = []
    stack = [tree]
    while stack:
        item = stack.pop()
        if item.operator is not None:
            kind = _KIND[item.operator]
        elif item.label is None:
            kind = "t"
        else:
            kind = f"a:{item.label}:"
        counters[kind] = counters.get(kind, 0) + 1
        uids[len(order)] = f"{prefix}{kind}{counters[kind] - 1}"
        order.append(item)
        stack.extend(reversed(item.children))
    # Children follow their parent in pre-order, so building backwards is bottom-up.
    built: list[Node | None] = [None] * len(order)
    pending: list[list[Node]] = [[] for _ in order]
    parent_of: list[int] = [-1] * len(order)
    path: list[tuple[int, int]] = []  # (index, children still to come)
    for i, item in enumerate(order):
        if path:
            parent_of[i] = path[-1][0]
            path[-1] = (path[-1][0], path[-1][1] - 1)
            while path and path[-1][1] == 0:
                path.pop()
        if item.children:
            path.append((i, len(item.children)))
    for i in range(len(order) - 1, -1, -1):
        item = order[i]
        node = Node(uids[i], item.operator, item.label, tuple(reversed(pending[i])))
        built[i] = node
        if parent_of[i] >= 0:
            pending[parent_of[i]].append(node)
    root = built[0]
    assert root is not None
    return root


def to_tree(root: Node, /) -> ProcessTree:
    """Convert back to a :class:`~intarsia.ProcessTree`."""
    return _trees(root)[root.uid]


def _trees(root: Node) -> dict[str, ProcessTree]:
    """The :class:`~intarsia.ProcessTree` of every node, by uid."""
    out: dict[str, ProcessTree] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if ready or not node.children:
            out[node.uid] = ProcessTree(
                node.op, node.label, tuple(out[c.uid] for c in node.children)
            )
        else:
            stack.append((node, True))
            stack.extend((c, False) for c in node.children)
    return out


def labels_of(root: Node, /) -> tuple[str, ...]:
    """Distinct activity labels, sorted."""
    return tuple(sorted({n.label for n in walk(root) if n.label is not None}))


def signature(root: Node, /) -> tuple[tuple[str, str, str | None, int], ...]:
    """A flat, comparable description of the tree."""
    return tuple((n.uid, n.op.value if n.op else "", n.label, len(n.children)) for n in walk(root))


def _parents(root: Node) -> dict[str, tuple[Node, int]]:
    return {child.uid: (node, k) for node in walk(root) for k, child in enumerate(node.children)}


def _show(node: Node, trees: Mapping[str, ProcessTree]) -> str:
    text = str(trees[node.uid])
    return text if len(text) <= 60 else text[:57] + "..."


# ---------------------------------------------------------------------- probabilities


def _check_probability(value: Any, what: str) -> Any:
    for leaf in leaves(value):
        if isinstance(leaf, bool) or not isinstance(leaf, int | float):
            raise ModelError(f"{what} must be a number in [0, 1] or a by(...) of numbers: {leaf!r}")
        if not 0.0 <= float(leaf) <= 1.0:
            raise ModelError(f"{what} must lie in [0, 1], got {leaf!r}")
    return value


def _matches(root: Node, target: str | ProcessTree, trees: Mapping[str, ProcessTree]) -> list[Node]:
    if isinstance(target, str):
        return [n for n in walk(root) if n.label == target]
    return [n for n in walk(root) if trees[n.uid] == target]


def _branch_of(node: Node, parents: Mapping[str, tuple[Node, int]]) -> tuple[Node, int] | None:
    """The nearest choice above ``node`` and the index of the branch that leads to it."""
    current = node
    while current.uid in parents:
        parent, k = parents[current.uid]
        if parent.op is Operator.XOR or (parent.op is Operator.LOOP and k >= 1):
            return parent, k
        current = parent
    return None


def _loop_of(node: Node, parents: Mapping[str, tuple[Node, int]]) -> Node | None:
    """The loop that ``node`` is, or the nearest loop whose body contains it."""
    if node.op is Operator.LOOP:
        return node
    current = node
    while current.uid in parents:
        parent, k = parents[current.uid]
        if parent.op is Operator.LOOP and k == 0:
            return parent
        current = parent
    return None


def default_entry(node: Node) -> tuple[Any, ...]:
    """The "nothing specified" probabilities of a choice node."""
    if node.op is Operator.XOR:
        return (None,) * len(node.children)
    return (None, (None,) * (len(node.children) - 1))


def apply_probabilities(
    root: Node, current: Probabilities, changes: Mapping[Any, Any], /, *, missing_ok: bool = False
) -> tuple[Probabilities, int]:
    """Translate user-facing probability keys and merge them into ``current``.

    Returns the new canonical probabilities and how many keys were understood. With
    ``missing_ok`` a key that names nothing in this tree is skipped (used when a process
    has several alternative flows).
    """
    trees = _trees(root)
    parents = _parents(root)
    out = dict(current)
    touched: dict[str, set[int]] = {}
    used = 0
    for key, value in changes.items():
        target = key.target if isinstance(key, Repeat) else key
        if not isinstance(target, str | ProcessTree):
            raise ModelError(
                f"a probability key must be an activity label, a ProcessTree or repeat(...), "
                f"got {key!r}"
            )
        found = _matches(root, target, trees)
        if not found:
            if missing_ok:
                continue
            raise ModelError(
                f"probabilities: {target!r} is not in the flow; activities are "
                f"{list(labels_of(root))}"
            )
        used += 1
        if isinstance(key, Repeat):
            loops = {loop.uid: loop for n in found if (loop := _loop_of(n, parents)) is not None}
            if len(loops) != 1:
                raise ModelError(
                    f"{key!r} must name exactly one loop, but {target!r} is inside "
                    f"{len(loops)} loop bodies; pass the loop itself as a tree"
                )
            (loop,) = loops.values()
            _, parts = out.get(loop.uid, default_entry(loop))
            out[loop.uid] = (_check_probability(value, f"the probability of {key!r}"), parts)
            continue
        if isinstance(value, list | tuple):
            if len(found) != 1 or found[0].op not in (Operator.XOR, Operator.LOOP):
                raise ModelError(
                    f"a list of probabilities needs a key that is one choice or loop of the "
                    f"flow, got {target!r}"
                )
            node = found[0]
            width = len(node.children) - (1 if node.op is Operator.LOOP else 0)
            if len(value) != width:
                raise ModelError(
                    f"{_show(node, trees)} has {width} branches, got {len(value)} probabilities"
                )
            entries = tuple(
                None if v is None else _check_probability(v, "a branch probability") for v in value
            )
            if node.op is Operator.XOR:
                out[node.uid] = entries
            else:
                out[node.uid] = (out.get(node.uid, default_entry(node))[0], entries)
            continue
        branches = {(b[0].uid, b[1]): b for n in found if (b := _branch_of(n, parents)) is not None}
        if not branches:
            raise ModelError(
                f"probabilities: {target!r} always happens: it is not inside a choice or the "
                "redo part of a loop. For the repetition of a loop use repeat(...)."
            )
        if len(branches) != 1:
            raise ModelError(
                f"probabilities: {target!r} occurs in {len(branches)} different branches; "
                "use the branch as a tree (e.g. ia.seq('a', 'b')) as the key instead"
            )
        ((choice, k),) = branches.values()
        _check_probability(value, f"the probability of {target!r}")
        if choice.op is Operator.XOR:
            entry = list(out.get(choice.uid, default_entry(choice)))
            entry[k] = value
            out[choice.uid] = tuple(entry)
            touched.setdefault(choice.uid, set()).add(k)
        else:
            total, parts = out.get(choice.uid, default_entry(choice))
            changed = list(parts)
            changed[k - 1] = value
            out[choice.uid] = (total, tuple(changed))
    for uid, mine in touched.items():
        out[uid] = _rebalance(out[uid], mine)
    return out, used


def check_sums(root: Node, probabilities: Probabilities, /) -> None:
    """Raise ``ModelError`` where plain numbers already cannot be probabilities of a choice.

    Entries that depend on attributes are checked per case when a log is generated.
    """
    trees = _trees(root)
    for node in walk(root):
        if node.uid not in probabilities:
            continue
        entry = probabilities[node.uid]
        parts = entry if node.op is Operator.XOR else entry[1]
        if any(isinstance(e, By) for e in parts):
            continue
        given = [float(e) for e in parts if e is not None]
        total = math.fsum(given)
        what = "choice" if node.op is Operator.XOR else "loop"
        if node.op is Operator.XOR and len(given) == len(parts) and abs(total - 1.0) > 1e-6:
            raise ModelError(
                f"the branch probabilities of the {what} {_show(node, trees)} must add up to "
                f"1, got {total:g}; leave one branch out to give it the remainder"
            )
        limit = 1.0 if node.op is Operator.XOR else 1.0 - 1e-9
        if total > limit + 1e-6:
            raise ModelError(
                f"the probabilities given for the {what} {_show(node, trees)} add up to "
                f"{total:g}"
                + (", more than 1" if node.op is Operator.XOR else ", so it would never end")
            )


def _rebalance(entry: tuple[Any, ...], touched: set[int]) -> tuple[Any, ...]:
    """Make room for the branches just set: the others keep their proportions.

    Only numbers can be rescaled. Branches without a number already take what is left.
    """
    others = [k for k in range(len(entry)) if k not in touched]
    if not others or any(entry[k] is None for k in others):
        return entry
    if any(isinstance(entry[k], By) for k in range(len(entry))):
        # no arithmetic on attribute-dependent values: a single other branch takes the rest
        if len(others) == 1 and not isinstance(entry[others[0]], By):
            return tuple(None if k == others[0] else e for k, e in enumerate(entry))
        return entry
    rest = 1.0 - math.fsum(float(entry[k]) for k in touched)
    before = math.fsum(float(entry[k]) for k in others)
    if rest < 0:
        return entry  # reported by the check of the sum
    if before <= 0:
        return tuple(None if k in others else e for k, e in enumerate(entry))
    return tuple(float(e) * rest / before if k in others else e for k, e in enumerate(entry))


def choice_rows(root: Node, probabilities: Probabilities, redo: float, /) -> list[dict[str, Any]]:
    """One row per branch of every choice, for :meth:`Process.choices`."""
    trees = _trees(root)
    rows: list[dict[str, Any]] = []
    for node in walk(root):
        if node.op is Operator.XOR:
            entries = probabilities.get(node.uid, default_entry(node))
            shown = [_implied(entries, k) for k in range(len(entries))]
            branches = [_show(c, trees) for c in node.children]
        elif node.op is Operator.LOOP:
            total, parts = probabilities.get(node.uid, default_entry(node))
            shown = [_implied_redo(total, parts, k, redo) for k in range(len(parts))]
            branches = ["redo " + _show(c, trees) for c in node.children[1:]]
            shown.append(
                1.0 - math.fsum(shown) if all(isinstance(p, float) for p in shown) else "(the rest)"
            )
            branches.append("(exit)")
        else:
            continue
        kind = "choice" if node.op is Operator.XOR else "loop"
        for branch, p in zip(branches, shown, strict=True):
            rows.append(
                {"at": _show(node, trees), "kind": kind, "branch": branch, "probability": p}
            )
    return rows


def _implied(entries: tuple[Any, ...], k: int) -> Any:
    if entries[k] is not None:
        return float(entries[k]) if not isinstance(entries[k], By) else entries[k]
    fixed = [e for e in entries if e is not None]
    if any(isinstance(e, By) for e in fixed):
        return "(share of the rest)"
    return (1.0 - math.fsum(fixed)) / (len(entries) - len(fixed))


def _implied_redo(total: Any, parts: tuple[Any, ...], k: int, redo: float) -> Any:
    if parts[k] is not None:
        return float(parts[k]) if not isinstance(parts[k], By) else parts[k]
    fixed = [e for e in parts if e is not None]
    if total is None:
        return redo / len(parts)
    if isinstance(total, By) or any(isinstance(e, By) for e in fixed):
        return total if len(parts) == 1 else "(share of the rest)"
    return (float(total) - math.fsum(fixed)) / (len(parts) - len(fixed))


def concrete(node: Node, entry: tuple[Any, ...], redo: float, /) -> tuple[Any, ...]:
    """Spell out the probability of every branch (every redo part, for a loop)."""
    if node.op is Operator.XOR:
        values = [_implied(entry, k) for k in range(len(entry))]
    else:
        total, parts = entry
        values = [_implied_redo(total, parts, k, redo) for k in range(len(parts))]
    if any(isinstance(v, str) for v in values):
        raise ModelError(
            f"the probabilities at {node.uid} depend on attributes for some branches only; "
            "give every branch its own probability before changing them for a segment"
        )
    return tuple(values)


# ---------------------------------------------------------------------- modifications


def remove_label(root: Node, label: str, /) -> Node:
    """Replace the leaves labeled ``label`` by silent steps and tidy sequences up."""

    def visit(node: Node, children: tuple[Node, ...]) -> Node:
        if node.label == label:
            return Node("t:" + node.uid)
        if node.op in (Operator.SEQUENCE, Operator.PARALLEL):
            kept = tuple(c for c in children if not (c.is_tau and c.uid.startswith("t:")))
            if not kept:
                return Node("t:" + node.uid)
            if len(kept) == 1:
                return kept[0]
            children = kept
        return Node(node.uid, node.op, node.label, children)

    return rebuild(root, visit)


def insert_leaf(
    root: Node, label: str, /, *, anchor: str | None, before: bool, optional: bool
) -> tuple[Node, str | None]:
    """Insert a new activity next to the leaf ``anchor`` (or around the whole flow).

    Returns the new tree and, if ``optional``, the uid of the new choice whose first
    branch is the new activity.
    """
    used = {n.uid for n in walk(root)}

    def fresh(kind: str) -> str:
        k = 0
        while f"{kind}{k}" in used:
            k += 1
        used.add(f"{kind}{k}")
        return f"{kind}{k}"

    new: Node = Node(fresh(f"a:{label}:"), None, label)
    choice: str | None = None
    if optional:
        choice = fresh("x")
        new = Node(choice, Operator.XOR, None, (new, Node(fresh("t"))))

    def pair(node: Node) -> Node:
        return Node(fresh("s"), Operator.SEQUENCE, None, (new, node) if before else (node, new))

    if anchor is None:
        return pair(root), choice
    hits = [n for n in walk(root) if n.label == anchor]
    if len(hits) != 1:
        raise ModelError(
            f"cannot insert next to {anchor!r}: it occurs {len(hits)} times in the flow"
        )

    def visit(node: Node, children: tuple[Node, ...]) -> Node:
        if node is hits[0]:
            return pair(node)
        return Node(node.uid, node.op, node.label, children)

    return rebuild(root, visit), choice
