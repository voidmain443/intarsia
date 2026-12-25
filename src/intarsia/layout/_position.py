"""Coordinates inside ranks.

The alignment scheme of Brandes and Köpf, "Fast and Simple Horizontal Coordinate
Assignment" (Graph Drawing 2001): four greedy alignments to median neighbors (up or down,
leftmost or rightmost), each compacted, then balanced. Long edges become vertical runs
because segments between two dummy nodes win every conflict.

Differences from the paper: nodes have their own extents to the left and to the right of
their coordinate; medians are weighted by edge weight, so the heaviest flow through a node
is the one that runs straight; and blocks are compacted by two longest-path passes over
the block graph.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence

__all__ = ["assign_coordinates"]

Adjacency = Sequence[Sequence[tuple[int, float]]]

_EPS = 1e-9


def _forced(
    layers: Sequence[Sequence[int]], pos: Sequence[int], up: Adjacency, down: Adjacency, n: int
) -> tuple[list[int], list[int]]:
    """The segments that are aligned whatever else happens.

    A segment is forced when it is the single heaviest one at both of its ends: the
    middle of a long edge always is, and so is every step of a path that carries more
    than anything that joins or leaves it. Where two forced segments cross, the heavier
    one stays. Returns the forced upper neighbor and the forced lower neighbor of every
    node (-1: none).
    """

    def best(adj: Sequence[tuple[int, float]]) -> int:
        if len(adj) == 1:
            return adj[0][0]
        top = -1.0
        node = -1
        for u, w in adj:
            if w > top + _EPS:
                top, node = w, u
            elif w > top - _EPS:
                node = -1
        return node

    best_up = [best(up[v]) if up[v] else -1 for v in range(n)]
    best_down = [best(down[v]) if down[v] else -1 for v in range(n)]
    forced_up = [-1] * n
    forced_down = [-1] * n
    for i in range(1, len(layers)):
        found: list[tuple[float, int, int]] = []  # (-weight, lower position, lower node)
        for v in layers[i]:
            u = best_up[v]
            if u >= 0 and best_down[u] == v:
                weight = next(w for x, w in up[v] if x == u)
                found.append((-weight, pos[v], v))
        if len(found) > 1:
            found.sort()
        lower_pos: list[int] = []
        upper_pos: list[int] = []
        for _, pv, v in found:
            u = best_up[v]
            at = bisect.bisect_left(lower_pos, pv)
            if (at > 0 and upper_pos[at - 1] >= pos[u]) or (
                at < len(lower_pos) and upper_pos[at] <= pos[u]
            ):
                continue  # crosses a heavier forced segment
            lower_pos.insert(at, pv)
            upper_pos.insert(at, pos[u])
            forced_up[v] = u
            forced_down[u] = v
    return forced_up, forced_down


def _mark_conflicts(
    layers: Sequence[Sequence[int]], pos: Sequence[int], up: Adjacency, forced_up: Sequence[int]
) -> set[tuple[int, int]]:
    """Segments that cross a forced segment and must not be aligned."""
    marked: set[tuple[int, int]] = set()
    for i in range(1, len(layers)):
        upper, lower = layers[i - 1], layers[i]
        k0 = 0
        start = 0
        last = len(lower) - 1
        for l1, v in enumerate(lower):
            inner = forced_up[v]
            if l1 != last and inner < 0:
                continue
            k1 = pos[inner] if inner >= 0 else len(upper) - 1
            for j in range(start, l1 + 1):
                w = lower[j]
                keep = forced_up[w]
                for u, _ in up[w]:
                    if (pos[u] < k0 or pos[u] > k1) and u != keep:
                        marked.add((u, w))
                        marked.add((w, u))
            start = l1 + 1
            k0 = k1
    return marked


def _align(
    layers: Sequence[Sequence[int]],
    pos: Sequence[int],
    nbrs: Adjacency,
    marked: set[tuple[int, int]],
    forced: Sequence[int],
    n: int,
) -> tuple[list[int], list[int]]:
    """Align every node with a median neighbor of the previous layer where possible.

    When several nodes want the same neighbor, the one on the heaviest edge gets it.
    """
    root = list(range(n))
    align = list(range(n))
    for layer in layers[1:]:
        # the medians of every node of the layer, and the heaviest claim on each target
        wanted: list[list[tuple[int, float]]] = []
        claim: dict[int, float] = {}
        for v in layer:
            adj = nbrs[v]
            if not adj:
                wanted.append([])
                continue
            if forced[v] >= 0:
                medians = [(forced[v], math.inf)]
            elif len(adj) == 1:
                medians = [adj[0]]
            else:
                ordered = sorted((pos[u], w, u) for u, w in adj)
                total = sum(item[1] for item in ordered)
                if total <= _EPS:
                    ordered = [(p, 1.0, u) for p, _, u in ordered]
                    total = float(len(ordered))
                half = total / 2
                acc = 0.0
                lower: tuple[int, float] | None = None
                upper: tuple[int, float] | None = None
                for _, w, u in ordered:
                    acc += w
                    if lower is None and acc >= half - _EPS:
                        lower = (u, w)
                    if acc > half + _EPS:
                        upper = (u, w)
                        break
                assert lower is not None
                medians = [lower] if upper is None or upper[0] == lower[0] else [lower, upper]
            wanted.append(medians)
            for u, w in medians:
                if (u, v) not in marked and w > claim.get(u, -1.0):
                    claim[u] = w
        r = -1
        for v, medians in zip(layer, wanted, strict=True):
            for u, w in medians:
                if align[v] == v and (u, v) not in marked and r < pos[u] and w >= claim[u] - _EPS:
                    align[u] = v
                    root[v] = root[u]
                    align[v] = root[v]
                    r = pos[u]
    return root, align


def _compact(
    layers: Sequence[Sequence[int]],
    root: Sequence[int],
    left: Sequence[float],
    right: Sequence[float],
    gap: Sequence[float],
    n: int,
) -> list[float]:
    """Coordinates of the blocks: as far left as possible, then closed up to the right."""
    succ: dict[int, dict[int, float]] = {}
    indeg = [0] * n
    for layer in layers:
        for i in range(1, len(layer)):
            p, w = layer[i - 1], layer[i]
            a, b = root[p], root[w]
            dist = right[p] + gap[p] + gap[w] + left[w]
            targets = succ.setdefault(a, {})
            old = targets.get(b)
            if old is None:
                targets[b] = dist
                indeg[b] += 1
            elif dist > old:
                targets[b] = dist
    blocks = [v for v in range(n) if root[v] == v]
    queue = [b for b in blocks if indeg[b] == 0]
    x = [0.0] * n
    qi = 0
    while qi < len(queue):
        a = queue[qi]
        qi += 1
        for b, dist in succ.get(a, {}).items():
            if x[a] + dist > x[b]:
                x[b] = x[a] + dist
            indeg[b] -= 1
            if indeg[b] == 0:
                queue.append(b)
    if len(queue) != len(blocks):  # pragma: no cover - alignments never cross
        raise AssertionError("cyclic block graph")
    for a in reversed(queue):
        ahead = succ.get(a)
        if ahead:
            limit = min(x[b] - dist for b, dist in ahead.items())
            if limit > x[a]:
                x[a] = limit
    return [x[root[v]] for v in range(n)]


def assign_coordinates(
    layers: Sequence[Sequence[int]],
    up: Adjacency,
    down: Adjacency,
    left: Sequence[float],
    right: Sequence[float],
    dummy: Sequence[bool],
    *,
    node_sep: float,
    edge_sep: float,
) -> list[float]:
    """The coordinate of every node along its rank.

    Parameters
    ----------
    layers
        Node ids ``0 .. n-1`` per rank, in their final order.
    up, down
        ``(neighbor, weight)`` lists toward the previous / next rank.
    left, right
        Extent of each node to the left and to the right of its coordinate.
    dummy
        ``True`` for the dummy nodes of long edges.
    node_sep, edge_sep
        Free space between two real nodes / two dummies (the mean for a mixed pair).

    Returns
    -------
    list of float
        Coordinates with the leftmost extent at 0.

    Examples
    --------
    A diamond: the source and the sink are centered over the two branches.

    >>> from intarsia.layout._position import assign_coordinates
    >>> up = [[], [(0, 1.0)], [(0, 1.0)], [(1, 1.0), (2, 1.0)]]
    >>> down = [[(1, 1.0), (2, 1.0)], [(3, 1.0)], [(3, 1.0)], []]
    >>> assign_coordinates(
    ...     [[0], [1, 2], [3]], up, down, [5.0] * 4, [5.0] * 4, [False] * 4, node_sep=10, edge_sep=5
    ... )
    [15.0, 5.0, 25.0, 15.0]
    """
    n = sum(len(layer) for layer in layers)
    if n == 0:
        return []
    pos = [0] * n
    for layer in layers:
        for i, v in enumerate(layer):
            pos[v] = i
    gap = [(edge_sep if dummy[v] else node_sep) / 2 for v in range(n)]
    forced_up, forced_down = _forced(layers, pos, up, down, n)
    marked = _mark_conflicts(layers, pos, up, forced_up)
    mirrored_layers = [layer[::-1] for layer in layers]
    mirrored_pos = [0] * n
    for layer in mirrored_layers:
        for i, v in enumerate(layer):
            mirrored_pos[v] = i
    results: list[tuple[list[float], bool]] = []
    for upward in (False, True):
        nbrs = down if upward else up
        for mirror in (False, True):
            ls = mirrored_layers if mirror else layers
            if upward:
                ls = ls[::-1]
            root, _ = _align(
                ls,
                mirrored_pos if mirror else pos,
                nbrs,
                marked,
                forced_down if upward else forced_up,
                n,
            )
            if mirror:
                xs = [-x for x in _compact(ls, root, right, left, gap, n)]
            else:
                xs = _compact(ls, root, left, right, gap, n)
            results.append((xs, mirror))
    # shift all four onto the narrowest one, then take the mean of the two medians
    spans = []
    for xs, _ in results:
        lo = min(xs[v] - left[v] for v in range(n))
        hi = max(xs[v] + right[v] for v in range(n))
        spans.append((lo, hi))
    best = min(range(4), key=lambda i: (spans[i][1] - spans[i][0], i))
    shifts = [
        (spans[best][1] - hi) if mirror else (spans[best][0] - lo)
        for (lo, hi), (_, mirror) in zip(spans, results, strict=True)
    ]
    out = [0.0] * n
    for v in range(n):
        values = sorted(results[i][0][v] + shifts[i] for i in range(4))
        out[v] = (values[1] + values[2]) / 2
    lo = min(out[v] - left[v] for v in range(n))
    return [x - lo for x in out]
