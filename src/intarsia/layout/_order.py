"""Ordering inside ranks: layer-by-layer crossing minimization.

The weighted-median heuristic with adjacent transposition of Gansner, Koutsofios, North
and Vo, "A Technique for Drawing Directed Graphs" (1993), section 3, on a proper layered
graph (every edge joins neighboring ranks). Crossings are weighted by the product of the
two edge weights, so heavy edges are the last ones to be crossed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["count_crossings", "order_layers"]

Adjacency = Sequence[Sequence[tuple[int, float]]]

_EPS = 1e-9


def _gap_crossings(upper: list[int], lower: list[int], weights: list[float]) -> float:
    """Weighted number of crossings between segments ``(upper[i], lower[i])``."""
    k = len(upper)
    if k < 2:
        return 0.0
    if k <= 12:
        total = 0.0
        for i in range(k - 1):
            ui, li, wi = upper[i], lower[i], weights[i]
            for j in range(i + 1, k):
                if (ui - upper[j]) * (li - lower[j]) < 0:
                    total += wi * weights[j]
        return total
    up = np.asarray(upper, dtype=np.int64)
    lo = np.asarray(lower, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.lexsort((lo, up))
    lo, w = lo[order], w[order]
    total = 0.0
    step = 1024
    for start in range(0, k, step):
        block = lo[start : start + step]
        # pairs inside the block
        inside = np.triu(block[:, None] > block[None, :], 1)
        total += float(w[start : start + step] @ (inside @ w[start : start + step]))
        # pairs between the block and everything after it
        rest = lo[start + step :]
        if rest.size:
            order_rest = np.argsort(rest, kind="stable")
            cum = np.concatenate(([0.0], np.cumsum(w[start + step :][order_rest])))
            smaller = np.searchsorted(rest[order_rest], block, side="left")
            total += float(w[start : start + step] @ cum[smaller])
    return total


def count_crossings(layers: Sequence[Sequence[int]], down: Adjacency) -> float:
    """Weighted crossings of a layered order.

    Parameters
    ----------
    layers
        Node ids per rank, left to right.
    down
        ``down[v]`` lists ``(w, weight)`` for each segment from ``v`` to a node ``w`` of
        the next rank.

    Examples
    --------
    >>> from intarsia.layout._order import count_crossings
    >>> down = [[(3, 1.0)], [(2, 1.0)], [], []]
    >>> count_crossings([[0, 1], [2, 3]], down), count_crossings([[0, 1], [3, 2]], down)
    (1.0, 0.0)
    """
    pos: dict[int, int] = {}
    for layer in layers:
        for i, v in enumerate(layer):
            pos[v] = i
    total = 0.0
    for layer in layers[:-1]:
        upper: list[int] = []
        lower: list[int] = []
        weights: list[float] = []
        for v in layer:
            for w, weight in down[v]:
                upper.append(pos[v])
                lower.append(pos[w])
                weights.append(weight)
        total += _gap_crossings(upper, lower, weights)
    return total


def _initial(layers: Sequence[Sequence[int]], adj: Adjacency, n: int) -> list[list[int]]:
    """Depth-first initial order: nodes are appended to their rank when first reached."""
    rank_of = [0] * n
    for r, layer in enumerate(layers):
        for v in layer:
            rank_of[v] = r
    out: list[list[int]] = [[] for _ in layers]
    seen = [False] * n
    for layer in layers:
        for root in layer:
            if seen[root]:
                continue
            seen[root] = True
            stack = [root]
            while stack:
                v = stack.pop()
                out[rank_of[v]].append(v)
                for w, _ in reversed(adj[v]):
                    if not seen[w]:
                        seen[w] = True
                        stack.append(w)
    return out


def _median(values: list[int]) -> float:
    k = len(values)
    if k == 0:
        return -1.0
    values.sort()
    m = k // 2
    if k % 2 == 1:
        return float(values[m])
    if k == 2:
        return (values[0] + values[1]) / 2
    left = values[m - 1] - values[0]
    right = values[-1] - values[m]
    if left + right == 0:
        return (values[m - 1] + values[m]) / 2
    return (values[m - 1] * right + values[m] * left) / (left + right)


def _sweep(
    layers: list[list[int]], pos: list[int], adj: Adjacency, ranks: range, flip_ties: bool
) -> None:
    """Reorder each rank in ``ranks`` by the median position of its ``adj`` neighbors."""
    for r in ranks:
        layer = layers[r]
        keyed: list[tuple[float, int, int]] = []
        free: list[int] = []
        for i, v in enumerate(layer):
            med = _median([pos[u] for u, _ in adj[v]])
            if med < 0:
                continue  # no neighbors: the node keeps its slot
            keyed.append((med, -i if flip_ties else i, v))
            free.append(i)
        keyed.sort()
        for i, (_, _, v) in zip(free, keyed, strict=True):
            layer[i] = v
            pos[v] = i


def _pair_cost(
    v: int, w: int, pos: list[int], up: Adjacency, down: Adjacency
) -> tuple[float, float]:
    """Crossings among the edges of ``v`` and ``w`` with ``v`` left of ``w``, and swapped."""
    keep = swap = 0.0
    for adj in (up, down):
        av, aw = adj[v], adj[w]
        if not av or not aw:
            continue
        for p, wp in av:
            pp = pos[p]
            for q, wq in aw:
                pq = pos[q]
                if pp > pq:
                    keep += wp * wq
                elif pp < pq:
                    swap += wp * wq
    return keep, swap


def _transpose(
    layers: list[list[int]], pos: list[int], up: Adjacency, down: Adjacency, passes: int
) -> None:
    """Swap neighbors in a rank while that removes crossings."""
    dirty = [True] * len(layers)
    for _ in range(passes):
        improved = False
        for r, layer in enumerate(layers):
            if not dirty[r]:
                continue
            dirty[r] = False
            for i in range(len(layer) - 1):
                v, w = layer[i], layer[i + 1]
                keep, swap = _pair_cost(v, w, pos, up, down)
                if keep > swap + _EPS:
                    layer[i], layer[i + 1] = w, v
                    pos[v], pos[w] = i + 1, i
                    improved = True
                    dirty[r] = True
                    if r > 0:
                        dirty[r - 1] = True
                    if r + 1 < len(layers):
                        dirty[r + 1] = True
        if not improved:
            break


def order_layers(
    layers: Sequence[Sequence[int]],
    up: Adjacency,
    down: Adjacency,
    *,
    max_iter: int = 24,
    patience: int = 4,
) -> list[list[int]]:
    """Order the nodes of every rank so that few (weighted) edges cross.

    Parameters
    ----------
    layers
        Node ids ``0 .. n-1`` per rank, in any order; the given order only breaks ties.
    up, down
        ``up[v]`` / ``down[v]`` list ``(neighbor, weight)`` in the previous / next rank,
        once per segment (parallel segments appear repeatedly).
    max_iter
        Upper bound on the number of sweeps per starting order.
    patience
        Stop after this many sweeps without improvement.

    Returns
    -------
    list of list of int
        The ranks, each ordered left to right.

    Examples
    --------
    >>> from intarsia.layout._order import order_layers
    >>> up = [[], [], [(1, 1.0)], [(0, 1.0)]]
    >>> down = [[(3, 1.0)], [(2, 1.0)], [], []]
    >>> order_layers([[0, 1], [2, 3]], up, down)
    [[0, 1], [3, 2]]
    """
    n = sum(len(layer) for layer in layers)
    n_ranks = len(layers)
    if n_ranks == 0:
        return []
    n_segments = sum(len(a) for a in down)
    # effort shrinks for very large inputs
    if n_segments > 20000:
        max_iter, patience, passes = min(max_iter, 6), min(patience, 2), 2
    elif n_segments > 5000:
        max_iter, patience, passes = min(max_iter, 12), min(patience, 3), 4
    else:
        passes = 50
    best: list[list[int]] | None = None
    best_cost = float("inf")
    starts = [_initial(layers, down, n)]
    if n_segments <= 20000:
        starts.append(_initial(layers[::-1], up, n)[::-1])
    if n_segments <= 300:  # small graphs can afford more starting points
        starts.append([list(layer) for layer in layers])
        starts.append(
            [list(layer[::-1]) if r % 2 else list(layer) for r, layer in enumerate(layers)]
        )
    for current in starts:
        pos = [0] * n
        for layer in current:
            for i, v in enumerate(layer):
                pos[v] = i
        _transpose(current, pos, up, down, passes)
        cost = count_crossings(current, down)
        if cost < best_cost - _EPS:
            best, best_cost = [list(layer) for layer in current], cost
        stall = 0
        for it in range(max_iter):
            if best_cost <= _EPS:
                break
            if it % 2 == 0:
                _sweep(current, pos, up, range(1, n_ranks), it % 4 >= 2)
            else:
                _sweep(current, pos, down, range(n_ranks - 2, -1, -1), it % 4 >= 2)
            _transpose(current, pos, up, down, passes)
            cost = count_crossings(current, down)
            if cost < best_cost - _EPS:
                best, best_cost = [list(layer) for layer in current], cost
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    break
        if best_cost <= _EPS:
            break
    assert best is not None
    return best
