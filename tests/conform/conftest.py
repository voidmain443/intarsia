"""Reference implementations used by the conformance tests.

Deliberately naive and independent of ``intarsia.conform``: they only use the public
``PetriNet`` / ``ProcessTree`` API.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from functools import cache
from itertools import product

import pytest

import intarsia as ia


def tree_accepts(tree: ia.ProcessTree, trace: tuple[str, ...]) -> bool:
    """Whether ``trace`` is in the language of ``tree`` (loops unbounded)."""

    @cache
    def accepts(node: ia.ProcessTree, word: tuple[str, ...]) -> bool:
        operator = node.operator
        if operator is None:
            return word == (() if node.label is None else (node.label,))
        children = node.children
        if operator is ia.Operator.XOR:
            return any(accepts(child, word) for child in children)
        if operator is ia.Operator.SEQUENCE:
            return sequence(children, word)
        if operator is ia.Operator.PARALLEL:
            for owners in product(range(len(children)), repeat=len(word)):
                parts = [
                    tuple(a for a, owner in zip(word, owners, strict=True) if owner == k)
                    for k in range(len(children))
                ]
                if all(accepts(child, part) for child, part in zip(children, parts, strict=True)):
                    return True
            return False
        body, redo = children[0], children[1:]
        if accepts(body, word):
            return True
        # body . redo . loop, where body . redo consumes at least one event
        for i in range(len(word) + 1):
            if not accepts(body, word[:i]):
                continue
            for j in range(max(i, 1), len(word) + 1):
                if any(accepts(r, word[i:j]) for r in redo) and accepts(node, word[j:]):
                    return True
        return False

    @cache
    def sequence(children: tuple[ia.ProcessTree, ...], word: tuple[str, ...]) -> bool:
        if len(children) == 1:
            return accepts(children[0], word)
        return any(
            accepts(children[0], word[:i]) and sequence(children[1:], word[i:])
            for i in range(len(word) + 1)
        )

    return accepts(tree, tuple(trace))


def brute_force_cost(
    net: ia.PetriNet,
    trace: tuple[str, ...],
    *,
    log_cost: Callable[[str], float] = lambda a: 1,
    model_cost: Callable[[str], float] = lambda a: 1,
    sync_cost: Callable[[str], float] = lambda a: 0,
    silent_cost: float = 0,
    limit: int = 200_000,
) -> float | None:
    """Optimal alignment cost by uniform-cost search without any heuristic.

    ``None`` when the state space is larger than ``limit`` (the caller should skip).
    """
    start = (net.initial_marking, 0)
    best: dict[tuple[ia.Marking, int], float] = {start: 0}
    heap: list[tuple[float, int, tuple[ia.Marking, int]]] = [(0, 0, start)]
    counter = 0
    final = net.final_marking
    while heap:
        cost, _, state = heapq.heappop(heap)
        if cost > best[state]:
            continue
        marking, position = state
        if position == len(trace) and marking == final:
            return cost
        if len(best) > limit:
            return None
        moves: list[tuple[float, tuple[ia.Marking, int]]] = []
        if position < len(trace):
            moves.append((log_cost(trace[position]), (marking, position + 1)))
        for transition in net.enabled(marking):
            after = net.fire(marking, transition)
            if transition.label is None:
                moves.append((silent_cost, (after, position)))
                continue
            moves.append((model_cost(transition.label), (after, position)))
            if position < len(trace) and transition.label == trace[position]:
                moves.append((sync_cost(transition.label), (after, position + 1)))
        for step, target in moves:
            if cost + step < best.get(target, float("inf")):
                best[target] = cost + step
                counter += 1
                heapq.heappush(heap, (cost + step, counter, target))
    raise AssertionError("the final marking is unreachable")


@pytest.fixture(scope="session")
def accepts() -> Callable[[ia.ProcessTree, tuple[str, ...]], bool]:
    """Membership test for the language of a process tree."""
    return tree_accepts


@pytest.fixture(scope="session")
def brute_force() -> Callable[..., float | None]:
    """Heuristic-free optimal alignment cost."""
    return brute_force_cost
