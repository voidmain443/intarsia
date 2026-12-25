"""Reference semantics of process trees, written independently of ``intarsia.convert``.

Deliberately naive and recursive: these functions are the yardstick the library code is
measured against, so they share nothing with it. Loaded by the ``oracle`` fixture.
"""

from __future__ import annotations

from intarsia.models import Operator, ProcessTree

Trace = tuple[str, ...]


def accepts(tree: ProcessTree, trace: Trace) -> bool:
    """Whether ``trace`` is in the language of ``tree`` (loops unbounded).

    Parallel nodes must have children over pairwise disjoint activities, which is what
    every discovery algorithm in intarsia produces.
    """
    memo: dict[tuple[int, Trace, int], bool] = {}

    def go(node: ProcessTree, t: Trace) -> bool:
        key = (id(node), t, -1)
        if key not in memo:
            memo[key] = compute(node, t)
        return memo[key]

    def sequence(node: ProcessTree, at: int, t: Trace) -> bool:
        if at == len(node.children) - 1:
            return go(node.children[at], t)
        key = (id(node), t, at)
        if key not in memo:
            memo[key] = any(
                go(node.children[at], t[:k]) and sequence(node, at + 1, t[k:])
                for k in range(len(t) + 1)
            )
        return memo[key]

    def loop(node: ProcessTree, t: Trace) -> bool:
        key = (id(node), t, -2)
        if key in memo:
            return memo[key]
        memo[key] = False  # a round that consumes nothing never helps
        body, redo = node.children[0], node.children[1:]
        found = go(body, t)
        for k in range(len(t) + 1):
            if found:
                break
            if not go(body, t[:k]):
                continue
            for m in range(max(k, 1), len(t) + 1):
                if any(go(r, t[k:m]) for r in redo) and loop(node, t[m:]):
                    found = True
                    break
        memo[key] = found
        return found

    def compute(node: ProcessTree, t: Trace) -> bool:
        if node.operator is None:
            return t == (() if node.label is None else (node.label,))
        if node.operator is Operator.XOR:
            return any(go(child, t) for child in node.children)
        if node.operator is Operator.SEQUENCE:
            return sequence(node, 0, t)
        if node.operator is Operator.LOOP:
            return loop(node, t)
        alphabets = [set(child.activities) for child in node.children]
        assert sum(map(len, alphabets)) == len(set().union(*alphabets)), "children overlap"
        if any(sum(a in alphabet for alphabet in alphabets) != 1 for a in t):
            return False
        return all(
            go(child, tuple(a for a in t if a in alphabet))
            for child, alphabet in zip(node.children, alphabets, strict=True)
        )

    return go(tree, tuple(trace))


def _shuffle(a: Trace, b: Trace) -> set[Trace]:
    if not a:
        return {b}
    if not b:
        return {a}
    return {a[:1] + rest for rest in _shuffle(a[1:], b)} | {
        b[:1] + rest for rest in _shuffle(a, b[1:])
    }


def bounded_language(tree: ProcessTree, max_length: int) -> frozenset[Trace]:
    """All traces of ``tree`` with at most ``max_length`` events (loops unbounded)."""
    n = max_length

    def go(node: ProcessTree) -> set[Trace]:
        if node.operator is None:
            if node.label is None:
                return {()}
            return {(node.label,)} if n >= 1 else set()
        parts = [go(child) for child in node.children]
        if node.operator is Operator.XOR:
            return set().union(*parts)
        if node.operator is Operator.SEQUENCE:
            result = parts[0]
            for part in parts[1:]:
                result = {a + b for a in result for b in part if len(a) + len(b) <= n}
            return result
        if node.operator is Operator.PARALLEL:
            result = parts[0]
            for part in parts[1:]:
                merged: set[Trace] = set()
                for a in result:
                    for b in part:
                        if len(a) + len(b) <= n:
                            merged |= _shuffle(a, b)
                result = merged
            return result
        body, redo = parts[0], set().union(*parts[1:])
        again = {r + b for r in redo for b in body if len(r) + len(b) <= n}
        result = set(body)
        frontier = set(body)
        while frontier:
            frontier = {a + b for a in frontier for b in again if len(a) + len(b) <= n} - result
            result |= frontier
        return result

    return frozenset(go(tree))


def directly_follows(traces: frozenset[Trace] | set[Trace]) -> tuple[set, set, set]:
    """``(pairs, start activities, end activities)`` of a set of traces."""
    pairs = {(t[i], t[i + 1]) for t in traces for i in range(len(t) - 1)}
    return pairs, {t[0] for t in traces if t}, {t[-1] for t in traces if t}
