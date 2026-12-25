"""Random process trees for benchmarking discovery algorithms."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise

from intarsia.core.errors import OptionError
from intarsia.core.rng import Seed, as_rng
from intarsia.models.tree import Operator, ProcessTree
from intarsia.simulate._spec import as_mapping

__all__ = ["random_tree"]

_OPERATORS = {
    "seq": Operator.SEQUENCE,
    "xor": Operator.XOR,
    "par": Operator.PARALLEL,
    "loop": Operator.LOOP,
}
_DEFAULT = {"seq": 0.45, "xor": 0.25, "par": 0.15, "loop": 0.15}


def _labels(n: int) -> list[str]:
    if n <= 26:
        return [chr(ord("a") + i) for i in range(n)]
    width = len(str(n))
    return [f"a{i + 1:0{width}d}" for i in range(n)]


def random_tree(
    n_activities: int,
    /,
    *,
    seed: Seed = None,
    weights: Mapping[str, float] | None = None,
    max_children: int = 3,
    silent: float = 0.15,
    labels: Sequence[str] | None = None,
) -> ProcessTree:
    """Generate a random process tree in which every activity occurs exactly once.

    The activities are split recursively: a block of several activities gets an operator
    drawn by ``weights`` and is divided among its children.

    Parameters
    ----------
    n_activities
        Number of activity leaves (at least 1).
    seed
        ``int`` for a reproducible tree, a ``numpy.random.Generator``, or ``None``.
    weights
        Relative weights of the operators ``"seq"``, ``"xor"``, ``"par"`` and ``"loop"``;
        operators left out get weight 0. Default: 0.45, 0.25, 0.15, 0.15.
    max_children
        Largest number of children of a sequence, choice or parallel block. A loop has a
        body and one redo part.
    silent
        Probability that a choice gets an additional silent branch (a skip), and that the
        redo part of a loop is silent (a plain repetition).
    labels
        Activity labels (``n_activities`` distinct strings). Default: ``a``, ``b``, ...
        (``a001``, ``a002``, ... for more than 26).

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> tree = sim.random_tree(6, seed=1)
    >>> print(tree)
    X('a', ->('b', 'c', 'd'), ->('e', 'f'))
    >>> tree.activities, sim.random_tree(6, seed=1) == tree
    (('a', 'b', 'c', 'd', 'e', 'f'), True)
    >>> print(sim.random_tree(4, seed=3, weights={"loop": 1, "xor": 1}))
    X('a', *(X('b', 'c', 'd'), tau))
    """
    if n_activities < 1:
        raise OptionError("n_activities must be at least 1")
    if max_children < 2:
        raise OptionError("max_children must be at least 2")
    if not 0.0 <= silent <= 1.0:
        raise OptionError("silent must lie in [0, 1]")
    if weights is not None:
        weights = as_mapping(weights, "weights", "{'seq': 2, 'xor': 1, 'par': 1, 'loop': 0.5}")
    table = dict(_DEFAULT if weights is None else weights)
    unknown = set(table) - set(_OPERATORS)
    if unknown:
        raise OptionError(f"unknown operators {sorted(unknown)}; use seq, xor, par and loop")
    names = [k for k in _OPERATORS if table.get(k, 0) > 0]
    total = math.fsum(table[k] for k in names)
    if any(w < 0 for w in table.values()) or total <= 0:
        raise OptionError("operator weights must be non-negative with a positive sum")
    chances = [table[k] / total for k in names]
    names_out = list(labels) if labels is not None else _labels(n_activities)
    if len(names_out) != n_activities or len(set(names_out)) != n_activities:
        raise OptionError(f"labels must be {n_activities} distinct strings")
    rng = as_rng(seed)

    # Top-down: decide the shape; nodes are (operator, children, first label, n labels).
    shape: list[tuple[Operator | None, list[int], int, int]] = [(None, [], 0, n_activities)]
    todo = [0]
    while todo:
        at = todo.pop()
        _, _, first, count = shape[at]
        if count <= 1:
            continue
        operator = _OPERATORS[names[int(rng.choice(len(names), p=chances))]]
        children: list[int] = []
        tau_redo = operator is Operator.LOOP and rng.random() < silent
        if tau_redo:
            parts = [count]
        else:
            width = (
                2
                if operator is Operator.LOOP
                else int(rng.integers(2, min(max_children, count) + 1))
            )
            cuts = sorted(rng.choice(count - 1, size=width - 1, replace=False).tolist())
            edges = [0, *(c + 1 for c in cuts), count]
            parts = [b - a for a, b in pairwise(edges)]
        offset = first
        for size in parts:
            children.append(len(shape))
            shape.append((None, [], offset, size))
            offset += size
        if tau_redo or (operator is Operator.XOR and rng.random() < silent):
            children.append(len(shape))
            shape.append((None, [], 0, 0))  # a silent leaf
        shape[at] = (operator, children, first, count)
        todo.extend(reversed(children))

    # Bottom-up: children always have larger indices than their parent.
    built: list[ProcessTree | None] = [None] * len(shape)
    for at in range(len(shape) - 1, -1, -1):
        kind, children, first, count = shape[at]
        if kind is None:
            built[at] = ProcessTree() if count == 0 else ProcessTree(label=names_out[first])
        else:
            built[at] = ProcessTree(kind, None, tuple(built[c] for c in children))  # type: ignore[misc]
    tree = built[0]
    assert tree is not None
    return tree
