"""Two small layouts for undirected-looking networks: a circle and a force model."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from intarsia.core.rng import Seed, as_rng
from intarsia.layout._geometry import finish, route_straight
from intarsia.layout._types import (
    EdgeSpec,
    Layout,
    LayoutError,
    NodeSpec,
    check_graph,
    check_spacing,
)

__all__ = ["circular", "force"]


def circular(
    nodes: Iterable[NodeSpec],
    edges: Iterable[EdgeSpec],
    *,
    node_sep: float = 30.0,
    margin: float = 12.0,
) -> Layout:
    """Place the nodes on a circle, in input order, clockwise from the top.

    Edges are straight chords; the two edges of a pair ``a -> b``, ``b -> a`` (and
    parallel edges) bow apart, and self-loops point outward.

    Parameters
    ----------
    nodes, edges
        The graph; ``rank`` pins, weights and ``min_len`` are ignored.
    node_sep
        Free space between neighbors on the circle.
    margin
        Empty border around the drawing.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, circular
    >>> nodes = [NodeSpec(name, 20, 20, shape="ellipse") for name in "abcd"]
    >>> result = circular(nodes, [EdgeSpec("a", "c")], node_sep=20, margin=0)
    >>> [(round(box.x, 1), round(box.y, 1)) for box in result.nodes.values()]
    [(44.1, 10.0), (78.3, 44.1), (44.1, 78.3), (10.0, 44.1)]
    """
    node_tuple, edge_tuple, index = check_graph(nodes, edges)
    check_spacing(node_sep=node_sep, margin=margin)
    n = len(node_tuple)
    size = max((math.hypot(v.width, v.height) for v in node_tuple), default=0.0)
    radius = (size + node_sep) / (2 * math.sin(math.pi / n)) if n > 1 else 0.0
    xs = [radius * math.sin(2 * math.pi * i / n) for i in range(n)]
    ys = [-radius * math.cos(2 * math.pi * i / n) for i in range(n)]
    routes = route_straight(
        node_tuple, edge_tuple, index, xs, ys, bow=max(20.0, node_sep * 0.6), loop_size=18.0
    )
    return finish(node_tuple, edge_tuple, xs, ys, routes, [False] * len(edge_tuple), margin)


def force(
    nodes: Iterable[NodeSpec],
    edges: Iterable[EdgeSpec],
    *,
    seed: Seed = 0,
    iterations: int = 200,
    node_sep: float = 30.0,
    margin: float = 12.0,
) -> Layout:
    """Force-directed placement (Fruchterman and Reingold, 1991) without node overlaps.

    Connected nodes attract, all nodes repel, and a final pass pushes overlapping boxes
    apart. Meant for small undirected-looking networks such as handover-of-work graphs.

    Parameters
    ----------
    nodes, edges
        The graph; ``rank`` pins and ``min_len`` are ignored, heavier edges pull harder.
    seed
        Seed of the random start positions. The default ``0`` makes the result
        reproducible; pass ``None`` for a different drawing on every call.
    iterations
        Number of simulation steps.
    node_sep
        Minimum free space between two nodes.
    margin
        Empty border around the drawing.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, force
    >>> nodes = [NodeSpec(name, 30, 20) for name in "abc"]
    >>> edges = [EdgeSpec("a", "b"), EdgeSpec("b", "c")]
    >>> force(nodes, edges, seed=1) == force(nodes, edges, seed=1)
    True
    """
    node_tuple, edge_tuple, index = check_graph(nodes, edges)
    check_spacing(node_sep=node_sep, margin=margin)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise LayoutError(f"iterations must be an int >= 0, got {iterations!r}")
    rng = as_rng(seed)
    n = len(node_tuple)
    w = np.array([v.width for v in node_tuple], dtype=np.float64)
    h = np.array([v.height for v in node_tuple], dtype=np.float64)
    if n == 0:
        return finish(node_tuple, edge_tuple, [], [], [], [], margin)
    ideal = float(np.mean(np.hypot(w, h))) + 2.0 * node_sep + 1.0
    side = ideal * math.sqrt(n)
    pos = rng.random((n, 2)) * side
    pull = np.zeros((n, n))
    for edge in edge_tuple:
        s, t = index[edge.source], index[edge.target]
        if s != t:
            pull[s, t] += edge.weight
            pull[t, s] += edge.weight
    if float(np.max(pull)) > 0:
        pull = np.log1p(pull / float(np.min(pull[pull > 0]))) + (pull > 0)
        pull = pull / float(np.max(pull))
    for step in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(delta[..., 0], delta[..., 1])
        np.fill_diagonal(dist, 1.0)
        dist = np.maximum(dist, 1e-3)
        unit = delta / dist[..., None]
        repel = (ideal * ideal / dist)[..., None] * unit
        attract = (pull * dist * dist / ideal)[..., None] * unit
        move = (repel - attract).sum(axis=1) - 0.05 * (pos - pos.mean(axis=0))
        length = np.maximum(np.hypot(move[:, 0], move[:, 1]), 1e-9)
        temperature = side / 8 * (1 - step / iterations) + 0.01
        pos += move / length[:, None] * np.minimum(length, temperature)[:, None]
    # remove overlaps: push overlapping boxes apart along the cheaper axis
    need_x = (w[:, None] + w[None, :]) / 2 + node_sep
    need_y = (h[:, None] + h[None, :]) / 2 + node_sep
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    for _ in range(300):
        dx = pos[:, None, 0] - pos[None, :, 0]
        dy = pos[:, None, 1] - pos[None, :, 1]
        over_x = need_x - np.abs(dx)
        over_y = need_y - np.abs(dy)
        clash = (over_x > 1e-9) & (over_y > 1e-9) & upper
        if not clash.any():
            break
        along_x = clash & (over_x <= over_y)
        along_y = clash & ~along_x
        sign_x = np.where(dx >= 0, 1.0, -1.0)
        sign_y = np.where(dy >= 0, 1.0, -1.0)
        push_x = np.where(along_x, over_x * sign_x / 2, 0.0)
        push_y = np.where(along_y, over_y * sign_y / 2, 0.0)
        pos[:, 0] += (push_x.sum(axis=1) - push_x.sum(axis=0)) * 0.55
        pos[:, 1] += (push_y.sum(axis=1) - push_y.sum(axis=0)) * 0.55
    else:
        # guarantee: scale the drawing until nothing overlaps
        dx = np.abs(pos[:, None, 0] - pos[None, :, 0])
        dy = np.abs(pos[:, None, 1] - pos[None, :, 1])
        with np.errstate(divide="ignore"):
            factor = np.minimum(need_x / dx, need_y / dy)
        factor = factor[upper & ((need_x - dx > 1e-9) & (need_y - dy > 1e-9))]
        if factor.size:
            if not np.isfinite(factor).all():
                pos += np.arange(n)[:, None] * 1e-3  # coincident centers
                factor = factor[np.isfinite(factor)]
            pos *= max(1.0, float(np.max(factor))) * (1 + 1e-9)
    xs = [float(x) for x in pos[:, 0]]
    ys = [float(y) for y in pos[:, 1]]
    routes = route_straight(
        node_tuple, edge_tuple, index, xs, ys, bow=max(20.0, node_sep * 0.6), loop_size=18.0
    )
    return finish(node_tuple, edge_tuple, xs, ys, routes, [False] * len(edge_tuple), margin)
