"""Tidy tree layout for process trees and other forests."""

from __future__ import annotations

import itertools
from collections.abc import Iterable

from intarsia.layout._geometry import border_point, finish, line
from intarsia.layout._types import (
    Direction,
    EdgeSpec,
    Layout,
    LayoutError,
    NodeSpec,
    Point,
    check_direction,
    check_graph,
    check_spacing,
)

__all__ = ["tree"]


_EVEN = 0.35  # neighbors are at least this fraction of the widest sibling gap apart
_MAX_SLOPE = 4.5  # a level gap grows until its widest edge is no flatter than this ...
_GAP_LIMIT = 1.0  # ... by at most this many rank_sep


def _offsets(
    kids: list[int], lc: list[list[float]], rc: list[list[float]], sep: float, even: bool = True
) -> list[float]:
    """Positions of sibling subtrees: as close as their contours allow, spread evenly."""
    count = len(kids)
    if count == 1:
        return [0.0]
    spacing = 0.0
    if even and count > 2:
        # a leaf next to a wide sibling would otherwise hide behind that sibling's edge
        tight = _offsets(kids, lc, rc, sep, even=False)
        spacing = _EVEN * max(b - a for a, b in itertools.pairwise(tight))
    # packed to the left
    packed_left = [0.0] * count
    reach = list(rc[kids[0]])
    for i in range(1, count):
        contour = lc[kids[i]]
        shift = max(reach[d] - contour[d] + sep for d in range(min(len(reach), len(contour))))
        shift = max(shift, packed_left[i - 1] + spacing)
        packed_left[i] = shift
        other = rc[kids[i]]
        for d, value in enumerate(other):
            if d < len(reach):
                if shift + value > reach[d]:
                    reach[d] = shift + value
            else:
                reach.append(shift + value)
    # packed to the right
    packed_right = [0.0] * count
    reach = list(lc[kids[-1]])
    for i in range(count - 2, -1, -1):
        contour = rc[kids[i]]
        shift = min(reach[d] - contour[d] - sep for d in range(min(len(reach), len(contour))))
        shift = min(shift, packed_right[i + 1] - spacing)
        packed_right[i] = shift
        other = lc[kids[i]]
        for d, value in enumerate(other):
            if d < len(reach):
                if shift + value < reach[d]:
                    reach[d] = shift + value
            else:
                reach.append(shift + value)
    # both are valid and have the same total width; their mean is valid and symmetric
    total = packed_left[-1]
    return [(a + b + total) / 2 for a, b in zip(packed_left, packed_right, strict=True)]


def tree(
    nodes: Iterable[NodeSpec],
    edges: Iterable[EdgeSpec],
    *,
    direction: Direction = "TB",
    node_sep: float = 20.0,
    rank_sep: float = 40.0,
    margin: float = 12.0,
) -> Layout:
    """Tidy layout of a tree or forest with nodes of any size.

    In the tradition of Reingold and Tilford ("Tidier Drawings of Trees", 1981) and
    Buchheim, Jünger and Leipert ("Improving Walker's Algorithm to Run in Linear Time",
    2002): a parent is centered over its children, subtrees are drawn the same wherever
    they occur, they are pushed together until their contours touch, and small subtrees
    between large ones are spread evenly. Children keep the order of ``edges``. The
    drawing of a mirrored tree is the mirror image.

    Parameters
    ----------
    nodes
        The nodes with their sizes (``rank`` pins are ignored).
    edges
        Parent to child. Every node has at most one parent and there is no cycle.
    direction
        ``"TB"`` puts roots at the top; ``"LR"``, ``"BT"``, ``"RL"`` likewise.
    node_sep
        Free space between neighboring subtrees.
    rank_sep
        Free space between two levels.
    margin
        Empty border around the drawing.

    Returns
    -------
    Layout
        Edges are straight lines from border to border.

    Raises
    ------
    LayoutError
        If the edges do not form a forest.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, tree
    >>> nodes = [NodeSpec(name, 20, 20) for name in ("seq", "a", "xor", "b", "c")]
    >>> edges = [
    ...     EdgeSpec("seq", "a"),
    ...     EdgeSpec("seq", "xor"),
    ...     EdgeSpec("xor", "b"),
    ...     EdgeSpec("xor", "c"),
    ... ]
    >>> result = tree(nodes, edges, node_sep=10, rank_sep=20, margin=0)
    >>> [(name, box.x, box.y) for name, box in result.nodes.items()]
    [('seq', 25.0, 10.0), ('a', 10.0, 50.0), ('xor', 40.0, 50.0), ('b', 25.0, 90.0), ('c', 55.0, 90.0)]
    """  # noqa: E501
    node_tuple, edge_tuple, index = check_graph(nodes, edges)
    check_direction(direction)
    check_spacing(node_sep=node_sep, rank_sep=rank_sep, margin=margin)
    horizontal = direction in ("LR", "RL")
    n = len(node_tuple)
    width = [float(v.height if horizontal else v.width) for v in node_tuple]
    height = [float(v.width if horizontal else v.height) for v in node_tuple]
    children: list[list[int]] = [[] for _ in range(n)]
    parent = [-1] * n
    for edge in edge_tuple:
        s, t = index[edge.source], index[edge.target]
        if s == t:
            raise LayoutError(f"tree(): the self-loop on {edge.source!r} is not part of a tree")
        if parent[t] >= 0:
            raise LayoutError(
                f"tree(): node {edge.target!r} has two parents ({node_tuple[parent[t]].id!r} and "
                f"{edge.source!r}); use layered() for graphs that are not forests"
            )
        parent[t] = s
        children[s].append(t)
    roots = [v for v in range(n) if parent[v] < 0]
    depth = [0] * n
    preorder: list[int] = []
    stack = roots[::-1]
    while stack:
        v = stack.pop()
        preorder.append(v)
        for c in reversed(children[v]):
            depth[c] = depth[v] + 1
            stack.append(c)
    if len(preorder) != n:
        cyclic = sorted(set(range(n)) - set(preorder))
        raise LayoutError(
            f"tree(): the edges form a cycle through {node_tuple[cyclic[0]].id!r}; "
            "use layered() for graphs that are not forests"
        )

    # contours relative to each subtree root, per level below it
    lc: list[list[float]] = [[] for _ in range(n)]
    rc: list[list[float]] = [[] for _ in range(n)]
    rel = [0.0] * n  # offset of a node from its parent

    def merge(kids: list[int], offsets: list[float]) -> tuple[list[float], list[float]]:
        low: list[float] = []
        high: list[float] = []
        for c, off in zip(kids, offsets, strict=True):
            for d, value in enumerate(lc[c]):
                if d < len(low):
                    low[d] = min(low[d], off + value)
                else:
                    low.append(off + value)
            for d, value in enumerate(rc[c]):
                if d < len(high):
                    high[d] = max(high[d], off + value)
                else:
                    high.append(off + value)
        return low, high

    for v in reversed(preorder):
        kids = children[v]
        half = width[v] / 2
        if not kids:
            lc[v], rc[v] = [-half], [half]
            continue
        offsets = _offsets(kids, lc, rc, node_sep)
        middle = (offsets[0] + offsets[-1]) / 2
        offsets = [off - middle for off in offsets]
        for c, off in zip(kids, offsets, strict=True):
            rel[c] = off
        low, high = merge(kids, offsets)
        lc[v], rc[v] = [-half, *low], [half, *high]
    root_offsets = _offsets(roots, lc, rc, node_sep) if roots else []
    xs = [0.0] * n
    for r, off in zip(roots, root_offsets, strict=True):
        xs[r] = off
    for v in preorder:
        if parent[v] >= 0:
            xs[v] = xs[parent[v]] + rel[v]

    levels = max(depth, default=-1) + 1
    level_height = [0.0] * levels
    widest = [0.0] * levels  # sideways travel of the widest edge leaving each level
    for v in range(n):
        level_height[depth[v]] = max(level_height[depth[v]], height[v])
        if parent[v] >= 0:
            widest[depth[v] - 1] = max(widest[depth[v] - 1], abs(rel[v]))
    level_y = [0.0] * levels
    cursor = 0.0
    for d in range(levels):
        level_y[d] = cursor + level_height[d] / 2
        cursor += level_height[d] + rank_sep
        cursor += min(max(0.0, widest[d] / _MAX_SLOPE - rank_sep), _GAP_LIMIT * rank_sep)
    ys = [level_y[depth[v]] for v in range(n)]

    routes: list[tuple[list[Point], Point | None]] = []
    for edge in edge_tuple:
        s, t = index[edge.source], index[edge.target]
        dx, dy = xs[t] - xs[s], ys[t] - ys[s]
        p = border_point(node_tuple[s].shape, xs[s], ys[s], width[s], height[s], dx, dy)
        q = border_point(node_tuple[t].shape, xs[t], ys[t], width[t], height[t], -dx, -dy)
        label = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) if edge.has_label else None
        routes.append((line(p, q), label))
    return finish(
        node_tuple, edge_tuple, xs, ys, routes, [False] * len(edge_tuple), margin, direction
    )
