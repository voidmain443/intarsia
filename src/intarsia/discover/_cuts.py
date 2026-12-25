"""Cut detection on a directly-follows graph, shared by all inductive miner variants.

A *cut* is an operator together with a partition of the activities. The four detectors
follow the definitions of Leemans, Fahland and van der Aalst; each returns the *finest*
partition that satisfies its definition, or ``None``. Nothing here recurses, and the
sequence cut needs no transitive closure matrix, so graphs with thousands of activities
are fine.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Sequence
from typing import TypeVar

import numpy as np

from intarsia.models.tree import Operator

__all__ = ["find_cut"]

N = TypeVar("N", bound=Hashable)
Groups = list[list[int]]


def find_cut(
    nodes: Sequence[N],
    edges: Iterable[tuple[N, N]],
    start: Collection[N],
    end: Collection[N],
) -> tuple[Operator, list[list[N]]] | None:
    """Find the first applicable cut: exclusive choice, sequence, parallel, then loop.

    Parameters
    ----------
    nodes
        The activities, in the order that decides how parts are listed (a part is placed
        by its first activity).
    edges
        Directly-follows pairs between ``nodes``.
    start, end
        Start and end activities.

    Returns
    -------
    tuple or None
        ``(operator, parts)``. For a sequence the parts are in execution order; for a
        loop the first part is the body and the others are the redo parts.
    """
    n = len(nodes)
    if n < 2:
        return None
    index = {node: i for i, node in enumerate(nodes)}
    pairs = sorted({(index[a], index[b]) for a, b in edges if a != b})
    succ: list[list[int]] = [[] for _ in range(n)]
    pred: list[list[int]] = [[] for _ in range(n)]
    for a, b in pairs:
        succ[a].append(b)
        pred[b].append(a)
    first = {index[a] for a in start}
    last = {index[a] for a in end}
    found: Groups | None = _xor(n, pairs)
    operator = Operator.XOR
    if found is None:
        found, operator = _sequence(n, succ, pairs, first, last), Operator.SEQUENCE
    if found is None:
        found, operator = _parallel(n, pairs, first, last), Operator.PARALLEL
    if found is None:
        found, operator = _loop(n, succ, pred, pairs, first, last), Operator.LOOP
    if found is None:
        return None
    return operator, [[nodes[i] for i in group] for group in found]


def _components(members: Iterable[int], pairs: Iterable[tuple[int, int]]) -> Groups:
    """Connected components (edges taken as undirected), each sorted, ordered by first."""
    parent = {v: v for v in members}

    def find(v: int) -> int:
        root = v
        while parent[root] != root:
            root = parent[root]
        while parent[v] != root:
            parent[v], v = root, parent[v]
        return root

    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for v in sorted(parent):
        groups.setdefault(find(v), []).append(v)
    return [groups[root] for root in sorted(groups)]


def _xor(n: int, pairs: list[tuple[int, int]]) -> Groups | None:
    groups = _components(range(n), pairs)
    return groups if len(groups) > 1 else None


def _strong_components(n: int, succ: list[list[int]]) -> tuple[list[int], int]:
    """Tarjan's algorithm, iteratively. Component numbers are in reverse topological order."""
    order = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    component = [-1] * n
    stack: list[int] = []
    counter = 0
    count = 0
    for root in range(n):
        if order[root] != -1:
            continue
        order[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        work = [(root, 0)]
        while work:
            v, i = work[-1]
            if i < len(succ[v]):
                work[-1] = (v, i + 1)
                w = succ[v][i]
                if order[w] == -1:
                    order[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, 0))
                elif on_stack[w]:
                    low[v] = min(low[v], order[w])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == order[v]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    component[w] = count
                    if w == v:
                        break
                count += 1
    return component, count


def _sequence(
    n: int, succ: list[list[int]], pairs: list[tuple[int, int]], first: set[int], last: set[int]
) -> Groups | None:
    component, count = _strong_components(n, succ)
    if count < 2:
        return None
    # Position of a strongly connected component in a topological order (sources first).
    position = [count - 1 - c for c in component]
    after: list[set[int]] = [set() for _ in range(count)]
    for a, b in pairs:
        if position[a] != position[b]:
            after[position[a]].add(position[b])
    reach = [0] * count  # bit q of reach[p]: position p reaches position q
    for p in range(count - 1, -1, -1):
        bits = 0
        for q in after[p]:
            bits |= (1 << q) | reach[q]
        reach[p] = bits
    # A boundary after position p is a sequence cut iff everything up to p reaches
    # everything behind p. All such boundaries together give the finest sequence cut.
    everything = (1 << count) - 1
    group_of_position = [0] * count
    furthest_missing = -1
    k = 0
    for p in range(count):
        group_of_position[p] = k
        missing = (everything >> (p + 1) << (p + 1)) & ~reach[p]
        furthest_missing = max(furthest_missing, missing.bit_length() - 1 if missing else p)
        if furthest_missing <= p:
            k += 1
    if k < 2:
        return None
    group = [group_of_position[position[v]] for v in range(n)]
    group, k = _merge_jointly_skipped(group, k, pairs, first, last)
    if k < 2:
        return None
    groups: Groups = [[] for _ in range(k)]
    for v in range(n):
        groups[group[v]].append(v)
    return groups


def _merge_jointly_skipped(
    group: list[int], k: int, pairs: list[tuple[int, int]], first: set[int], last: set[int]
) -> tuple[list[int], int]:
    """Merge neighbouring parts of a sequence cut that are skipped together, not apart.

    A *jump* is a directly-follows step (or a case start or end) that passes over at least
    one part. If the parts ``m`` and ``m + 1`` could be skipped independently, some jump
    would land on ``m + 1`` (``m`` skipped, ``m + 1`` executed) and some jump would leave
    from ``m`` (``m`` executed, ``m + 1`` skipped). When both parts are skippable but one
    of those jumps never happens, the two belong to one optional block; keeping them
    apart would yield ``->(X(tau, b), X(tau, c))`` for a log in which ``b`` and ``c`` only
    ever occur together. Merging parts keeps the cut valid, so fitness is unaffected.
    """
    jumps = {(group[a], group[b]) for a, b in pairs if group[b] > group[a] + 1}
    jumps |= {(-1, group[v]) for v in first if group[v] > 0}
    jumps |= {(group[v], k) for v in last if group[v] < k - 1}
    while jumps:
        skippable = [False] * k
        lands = [False] * (k + 1)
        leaves = [False] * k
        for p, q in jumps:
            for m in range(p + 1, q):
                skippable[m] = True
            lands[q] = True
            if p >= 0:
                leaves[p] = True
        # One pair at a time, leftmost first: merging changes what the other jumps mean.
        # Two parts are never merged into one (with two parts, "both skippable" already
        # implies both jumps), so a sequence cut always survives.
        pair = next(
            (
                m
                for m in range(1, k)
                if skippable[m - 1] and skippable[m] and not (lands[m] and leaves[m - 1])
            ),
            None,
        )
        if pair is None:
            break
        group = [g - 1 if g >= pair else g for g in group]
        jumps = {(p - 1 if p >= pair else p, q - 1 if q >= pair else q) for p, q in jumps}
        jumps = {(p, q) for p, q in jumps if q > p + 1}
        k -= 1
    return group, k


def _parallel(
    n: int, pairs: list[tuple[int, int]], first: set[int], last: set[int]
) -> Groups | None:
    # Every activity must be connected in both directions to all activities of the other
    # parts, so a parallel cut needs at least 2 (n - 1) edges.
    if len(pairs) < 2 * (n - 1):
        return None
    matrix = np.zeros((n, n), dtype=bool)
    rows, cols = np.array(pairs, dtype=np.intp).T
    matrix[rows, cols] = True
    apart = ~(matrix & matrix.T)  # pairs that are *not* interleaved must share a part
    np.fill_diagonal(apart, False)
    unassigned = np.ones(n, dtype=bool)
    groups: Groups = []
    for seed in range(n):
        if not unassigned[seed]:
            continue
        members = np.zeros(n, dtype=bool)
        members[seed] = True
        frontier = members
        while frontier.any():
            unassigned &= ~frontier
            frontier = apart[frontier].any(axis=0) & unassigned
            members |= frontier
        groups.append(np.flatnonzero(members).tolist())
    if len(groups) < 2:
        return None
    # Every part must contain a start and an end activity; parts that do not are merged.
    whole = [g for g in groups if first.intersection(g) and last.intersection(g)]
    partial = sorted(v for g in groups if g not in whole for v in g)
    if partial:
        if first.intersection(partial) and last.intersection(partial):
            whole.append(partial)
        elif whole:
            whole[0] = sorted(whole[0] + partial)
        else:
            return None
    whole.sort(key=lambda g: g[0])
    return whole if len(whole) > 1 else None


def _loop(
    n: int,
    succ: list[list[int]],
    pred: list[list[int]],
    pairs: list[tuple[int, int]],
    first: set[int],
    last: set[int],
) -> Groups | None:
    if not first or not last:
        return None
    body = first | last
    if len(body) == n:
        return None
    redo: Groups = []
    for candidate in _components((v for v in range(n) if v not in body), pairs):
        inside = set(candidate)
        valid = True
        for v in candidate:
            entering = {u for u in pred[v] if u not in inside}
            leaving = {w for w in succ[v] if w not in inside}
            # A redo part is entered from end activities only, and from all of them; it
            # is left towards start activities only, and towards all of them.
            if (entering and entering != last) or (leaving and leaving != first):
                valid = False
                break
        if valid:
            redo.append(candidate)
        else:
            body |= inside
    if not redo:
        return None
    return [sorted(body), *redo]
