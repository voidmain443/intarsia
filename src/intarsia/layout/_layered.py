"""The layered (Sugiyama) layout: ranks, orders, coordinates and edge routes."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

from intarsia.layout._geometry import finish, loop_points
from intarsia.layout._order import order_layers
from intarsia.layout._position import assign_coordinates
from intarsia.layout._rank import assign_ranks
from intarsia.layout._types import (
    Direction,
    EdgeSpec,
    Layout,
    NodeSpec,
    Point,
    check_direction,
    check_graph,
    check_spacing,
)

__all__ = ["layered"]

_EPS = 1e-9
_PORT_PULL = 0.18  # how far a port moves toward the other end of its edge
_END_SLOPE = 0.35  # 0: edges leave nodes perpendicular (S curves); 1: straight chords
_MAX_SLOPE = 4.5  # a rank gap grows until its widest edge is no flatter than this ...
_GAP_LIMIT = 0.7  # ... by at most this many rank_sep
_LOOP_SIZE = 18.0
_LOOP_STEP = 9.0
_LABEL_GAP = 4.0
_FLAT_CLEARANCE = 12.0
_MIN_CROSS_WEIGHT = 1e-3

Route = tuple[list[Point], Point | None]


@dataclass(slots=True)
class _Graph:
    """The whole input in the internal top-to-bottom frame (global indices)."""

    n: int
    width: list[float]
    height: list[float]
    shape: list[str]
    pins: list[str | None]
    order: list[float | None]
    source: list[int]
    target: list[int]
    weight: list[float]
    min_len: list[int]
    label_w: list[float]
    label_h: list[float]
    labelled: bool
    node_sep: float
    rank_sep: float
    edge_sep: float


@dataclass(slots=True)
class _Placed:
    """One laid-out component, in its own coordinates."""

    nodes: list[int]
    xs: list[float]
    ys: list[float]
    edges: list[int]
    routes: list[Route]
    reversed: list[bool]
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def layered(
    nodes: Iterable[NodeSpec],
    edges: Iterable[EdgeSpec],
    *,
    direction: Direction = "TB",
    node_sep: float = 30.0,
    rank_sep: float = 50.0,
    edge_sep: float = 12.0,
    margin: float = 12.0,
) -> Layout:
    """Lay out a directed graph in ranks (the Sugiyama method), without Graphviz.

    The pipeline: break cycles (weighted greedy feedback arc set), assign ranks (network
    simplex: minimal total weighted edge length), order each rank (weighted median with
    transposition), assign coordinates (Brandes and Köpf, balanced) and route the edges
    as smooth cubic Bezier curves through their reserved lanes. Disconnected parts are
    laid out separately and packed. The result is deterministic.

    Parameters
    ----------
    nodes
        The nodes with their sizes; see :class:`NodeSpec` for rank pins.
    edges
        The edges; self-loops, cycles and parallel edges are welcome. See
        :class:`EdgeSpec` for weights and label boxes.
    direction
        ``"TB"`` (top to bottom), ``"LR"``, ``"BT"`` or ``"RL"``: where the flow points.
    node_sep
        Free space between neighboring nodes of one rank.
    rank_sep
        Free space between neighboring ranks.
    edge_sep
        Free space around the lane of a long edge.
    margin
        Empty border around the drawing.

    Returns
    -------
    Layout
        Node boxes (``x``, ``y`` are centers), one route per edge in input order, and the
        size of the drawing.

    Raises
    ------
    LayoutError
        For duplicate node ids, edges naming unknown nodes or invalid options.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, layered
    >>> nodes = [NodeSpec(name, 60, 30) for name in "abcd"]
    >>> edges = [EdgeSpec("a", "b"), EdgeSpec("a", "c"), EdgeSpec("b", "d"), EdgeSpec("c", "d")]
    >>> result = layered(nodes, edges, node_sep=20, rank_sep=40, margin=0)
    >>> [(name, box.x, box.y) for name, box in result.nodes.items()]
    [('a', 70.0, 15.0), ('b', 30.0, 85.0), ('c', 110.0, 85.0), ('d', 70.0, 155.0)]
    >>> result.width, result.height
    (140.0, 170.0)

    A cycle: the lightest edge is the one drawn against the flow.

    >>> loop = [EdgeSpec("a", "b", weight=9), EdgeSpec("b", "c", weight=9), EdgeSpec("c", "a")]
    >>> [route.reversed for route in layered(nodes[:3], loop).edges]
    [False, False, True]
    """
    node_tuple, edge_tuple, index = check_graph(nodes, edges)
    check_direction(direction)
    check_spacing(node_sep=node_sep, rank_sep=rank_sep, edge_sep=edge_sep, margin=margin)
    horizontal = direction in ("LR", "RL")
    n = len(node_tuple)
    graph = _Graph(
        n=n,
        width=[float(v.height if horizontal else v.width) for v in node_tuple],
        height=[float(v.width if horizontal else v.height) for v in node_tuple],
        shape=[v.shape for v in node_tuple],
        pins=[v.rank for v in node_tuple],
        order=[None if v.order is None else float(v.order) for v in node_tuple],
        source=[index[e.source] for e in edge_tuple],
        target=[index[e.target] for e in edge_tuple],
        weight=[float(e.weight) for e in edge_tuple],
        min_len=[e.min_len for e in edge_tuple],
        label_w=[
            float(e.label_height if horizontal else e.label_width) if e.has_label else 0.0
            for e in edge_tuple
        ],
        label_h=[
            float(e.label_width if horizontal else e.label_height) if e.has_label else 0.0
            for e in edge_tuple
        ],
        labelled=any(e.has_label and e.source != e.target for e in edge_tuple),
        node_sep=float(node_sep),
        rank_sep=float(rank_sep),
        edge_sep=float(edge_sep),
    )

    # connected components (nodes pinned to the same rank group belong together)
    parent = list(range(n))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for s, t in zip(graph.source, graph.target, strict=True):
        union(s, t)
    groups: dict[str, int] = {}
    for v, pin in enumerate(graph.pins):
        if pin is not None and pin.startswith("same:"):
            union(v, groups.setdefault(pin, v))
    members: dict[int, list[int]] = {}
    for v in range(n):
        members.setdefault(find(v), []).append(v)
    member_edges: dict[int, list[int]] = {root: [] for root in members}
    for k, s in enumerate(graph.source):
        member_edges[find(s)].append(k)

    placed = [_layout_component(graph, members[root], member_edges[root]) for root in members]
    _pack(placed, max(graph.node_sep, graph.rank_sep * 0.6))

    xs = [0.0] * n
    ys = [0.0] * n
    routes: list[Route] = [([], None)] * len(edge_tuple)
    reversed_flags = [False] * len(edge_tuple)
    for part in placed:
        for v, x, y in zip(part.nodes, part.xs, part.ys, strict=True):
            xs[v], ys[v] = x, y
        for k, route, rev in zip(part.edges, part.routes, part.reversed, strict=True):
            routes[k] = route
            reversed_flags[k] = rev
    return finish(node_tuple, edge_tuple, xs, ys, routes, reversed_flags, margin, direction)


# --------------------------------------------------------------------------- packing


def _pack(parts: list[_Placed], gap: float) -> None:
    """Place the components in rows, tallest first; small ones stack in columns."""
    if not parts:
        return
    sizes = [(p.box[2] - p.box[0], p.box[3] - p.box[1]) for p in parts]
    order = sorted(range(len(parts)), key=lambda i: (-sizes[i][1], -sizes[i][0], i))
    area = sum((w + gap) * (h + gap) for w, h in sizes)
    limit = max(max(w for w, _ in sizes), math.sqrt(area * 1.6))
    x = y = 0.0  # corner of the current column
    row_height = column_width = column_fill = 0.0
    fresh = True  # nothing in the current row yet
    for i in order:
        w, h = sizes[i]
        if not fresh and column_fill + h > row_height + _EPS:
            # the column is full: open the next one, or the next row
            x += column_width + gap
            column_width = column_fill = 0.0
            if x + w > limit + _EPS:
                x = 0.0
                y += row_height + gap
                fresh = True
        if fresh:
            row_height = h
            fresh = False
        part = parts[i]
        dx, dy = x - part.box[0], y + column_fill - part.box[1]
        part.xs = [v + dx for v in part.xs]
        part.ys = [v + dy for v in part.ys]
        part.routes = [
            (
                [(px + dx, py + dy) for px, py in pts],
                None if lab is None else (lab[0] + dx, lab[1] + dy),
            )
            for pts, lab in part.routes
        ]
        column_fill += h + gap
        column_width = max(column_width, w)


# --------------------------------------------------------------------------- one component


def _border_y(shape: str, half_w: float, half_h: float, dx: float, sign: float) -> float:
    """Offset in y of the border point at horizontal offset ``dx`` (top: -1, bottom: +1)."""
    if shape == "ellipse" and half_w > _EPS:
        return sign * half_h * math.sqrt(max(0.0, 1.0 - (dx / half_w) ** 2))
    return sign * half_h


def _spread(wanted: list[float], gap: float, span: float) -> list[float]:
    """Sorted port offsets close to ``wanted``, at least ``gap`` apart, inside ``span``."""
    k = len(wanted)
    if k == 1:
        return [min(max(wanted[0], -span / 2), span / 2)]
    gap = min(gap, span / (k - 1))
    # isotonic regression (pool adjacent violators) on wanted[i] - i * gap
    blocks: list[list[float]] = []  # [sum, count]
    for i, value in enumerate(wanted):
        blocks.append([value - i * gap, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    out: list[float] = []
    for total, count in blocks:
        out.extend([total / count] * int(count))
    out = [value + i * gap for i, value in enumerate(out)]
    half = span / 2

    def clamp(values: list[float]) -> list[float]:
        return [
            max(min(value, half - (k - 1 - i) * gap), -half + i * gap)
            for i, value in enumerate(values)
        ]

    out = clamp(out)
    # an edge that runs straight on keeps its port exactly where it wants it: a small
    # sideways step would show as a kink in an otherwise straight line. The others share
    # what is left on either side of it.
    straight = [i for i, value in enumerate(wanted) if abs(value) < _EPS]
    if len(straight) == 1 and abs(out[straight[0]]) > _EPS:
        at = straight[0]
        sides: list[list[float]] = []
        for part, sign in ((wanted[:at], -1.0), (wanted[at + 1 :], 1.0)):
            if not part:
                sides.append([])
                continue
            room = min(gap, half / len(part))
            center = sign * (half + room) / 2
            sides.append(
                [center + v for v in _spread([w - center for w in part], gap, half - room)]
            )
        out = [*sides[0], 0.0, *sides[1]]
    return out


def _spline(points: list[Point]) -> list[Point]:
    """A smooth curve through waypoints with increasing ``y``.

    ``x`` as a function of ``y`` is a monotone piecewise cubic (Fritsch and Carlson,
    "Monotone Piecewise Cubic Interpolation", 1980): it passes through every waypoint,
    never overshoots, and vertical runs stay exactly vertical.
    """
    # drop waypoints inside a vertical run
    pts = [points[0]]
    for i in range(1, len(points) - 1):
        if not (
            abs(points[i][0] - pts[-1][0]) < _EPS and abs(points[i + 1][0] - points[i][0]) < _EPS
        ):
            pts.append(points[i])
    pts.append(points[-1])
    count = len(pts)
    hs = [pts[i + 1][1] - pts[i][1] for i in range(count - 1)]
    ds = [(pts[i + 1][0] - pts[i][0]) / hs[i] if hs[i] > _EPS else 0.0 for i in range(count - 1)]
    slopes = [0.0] * count
    slopes[0] = _END_SLOPE * ds[0]
    slopes[-1] = _END_SLOPE * ds[-1]
    for i in range(1, count - 1):
        if ds[i - 1] * ds[i] > 0:
            w1 = 2 * hs[i] + hs[i - 1]
            w2 = hs[i] + 2 * hs[i - 1]
            slopes[i] = (w1 + w2) / (w1 / ds[i - 1] + w2 / ds[i])
    out = [pts[0]]
    for i in range(count - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        third = hs[i] / 3
        out.append((x0 + slopes[i] * third, y0 + third))
        out.append((x1 - slopes[i + 1] * third, y1 - third))
        out.append((x1, y1))
    return out


def _layout_component(graph: _Graph, nodes: list[int], edge_ids: list[int]) -> _Placed:
    n = len(nodes)
    local = {v: i for i, v in enumerate(nodes)}
    scale = 2 if graph.labelled else 1

    # ---- ranks
    loops: dict[int, list[int]] = {}
    rank_edges: list[tuple[int, int, int, float]] = []
    rank_ids: list[int] = []
    for k in edge_ids:
        s, t = local[graph.source[k]], local[graph.target[k]]
        if s == t:
            loops.setdefault(s, []).append(k)
        else:
            rank_edges.append((s, t, graph.min_len[k], graph.weight[k]))
            rank_ids.append(k)
    ranks, flips = assign_ranks(
        n, rank_edges, [graph.pins[v] for v in nodes], [graph.order[v] for v in nodes]
    )
    rank = [r * scale for r in ranks]
    n_ranks = max(rank) + 1

    # ---- entities: real nodes, then dummies
    left = [graph.width[v] / 2 for v in nodes]
    right = list(left)
    height = [graph.height[v] for v in nodes]
    dummy = [False] * n
    loop_routes: dict[int, Route] = {}
    for i, ids in loops.items():
        v = nodes[i]
        reach = 0.0
        tall = 0.0
        for j, k in enumerate(ids):
            pts, _ = loop_points(
                graph.shape[v], 0.0, 0.0, graph.width[v], graph.height[v], 0.0,
                _LOOP_SIZE + _LOOP_STEP * j, 7.0 + 5.0 * j,
            )  # fmt: skip
            loop_routes[k] = (pts, None)
            reach = max(reach, max(p[0] for p in pts))
            tall = max(tall, max(abs(p[1]) for p in pts))
        labelled = [k for k in ids if graph.label_w[k] > 0]
        stack = sum(graph.label_h[k] for k in labelled) + 2.0 * max(0, len(labelled) - 1)
        cursor = -stack / 2
        widest = 0.0
        for k in labelled:
            lw, lh = graph.label_w[k], graph.label_h[k]
            loop_routes[k] = (loop_routes[k][0], (reach + _LABEL_GAP + lw / 2, cursor + lh / 2))
            cursor += lh + 2.0
            widest = max(widest, lw)
        right[i] = reach + (_LABEL_GAP + widest if labelled else 0.0)
        height[i] = max(height[i], 2 * tall, stack)

    up: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    down: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    ent_rank = list(rank)
    chains: list[tuple[int, list[int], int]] = []  # (edge id, path of entities, label entity)
    flats: list[int] = []
    reversed_of: dict[int, bool] = {}
    for k, (s, t, _, _), flip in zip(rank_ids, rank_edges, flips, strict=True):
        a, b = (t, s) if flip else (s, t)
        if rank[a] == rank[b]:
            flats.append(k)
            reversed_of[k] = False
            continue
        reversed_of[k] = flip
        path = [a]
        label_at = (rank[a] + rank[b]) // 2 if graph.label_w[k] > 0 else -1
        label_entity = -1
        for r in range(rank[a] + 1, rank[b]):
            d = len(left)
            ent_rank.append(r)
            dummy.append(True)
            up.append([])
            down.append([])
            if r == label_at:
                left.append(graph.label_w[k] / 2)
                right.append(graph.label_w[k] / 2)
                height.append(graph.label_h[k])
                label_entity = d
            else:
                left.append(0.0)
                right.append(0.0)
                height.append(0.0)
            path.append(d)
        path.append(b)
        weight = max(graph.weight[k], _MIN_CROSS_WEIGHT)
        for p, q in itertools.pairwise(path):
            down[p].append((q, weight))
            up[q].append((p, weight))
        chains.append((k, path, label_entity))

    # ---- order and coordinates
    layers: list[list[int]] = [[] for _ in range(n_ranks)]
    for e, r in enumerate(ent_rank):
        layers[r].append(e)
    layers = order_layers(layers, up, down)
    xs = assign_coordinates(
        layers, up, down, left, right, dummy, node_sep=graph.node_sep, edge_sep=graph.edge_sep
    )
    pos = [0] * len(xs)
    for layer in layers:
        for i, e in enumerate(layer):
            pos[e] = i

    # ---- vertical placement: one band per rank, room above a rank for its flat edges
    band = [max((height[e] for e in layer), default=0.0) for layer in layers]
    flat_slots: dict[int, float] = {}  # edge id -> distance of its label center above the rank
    flat_room = [0.0] * n_ranks
    by_rank: dict[int, list[int]] = {}
    for k in flats:
        by_rank.setdefault(rank[local[graph.source[k]]], []).append(k)
    for r, ids in by_rank.items():
        ids.sort(key=lambda k: (abs(pos[local[graph.source[k]]] - pos[local[graph.target[k]]]), k))
        cursor = _FLAT_CLEARANCE
        for k in ids:
            slot = max(graph.label_h[k], 10.0)
            flat_slots[k] = cursor + slot / 2
            cursor += slot + _LABEL_GAP
        flat_room[r] = cursor
    gap = graph.rank_sep / scale
    # a gap that edges cross far sideways gets more room, so that they do not run flat
    room = [gap] * n_ranks
    for _, path, _ in chains:
        for p, q in itertools.pairwise(path):
            r = ent_rank[p]
            wide = min(abs(xs[q] - xs[p]) / _MAX_SLOPE, gap + _GAP_LIMIT * graph.rank_sep)
            if wide > room[r]:
                room[r] = wide
    top = [0.0] * n_ranks
    cursor = 0.0
    for r in range(n_ranks):
        cursor += flat_room[r]
        top[r] = cursor
        cursor += band[r] + room[r]
    center = [top[r] + band[r] / 2 for r in range(n_ranks)]
    ys = [center[rank[i]] for i in range(n)]

    # ---- ports: spread the edges of a node along its border
    outs: list[list[tuple[float, int, int]]] = [[] for _ in range(n)]
    ins: list[list[tuple[float, int, int]]] = [[] for _ in range(n)]
    for c, (k, path, _) in enumerate(chains):
        outs[path[0]].append((xs[path[1]], k, c))
        ins[path[-1]].append((xs[path[-2]], k, c))
    start_x = [0.0] * len(chains)
    end_x = [0.0] * len(chains)
    for i in range(n):
        v = nodes[i]
        w = graph.width[v]
        span = w * 0.6 if graph.shape[v] == "ellipse" else max(0.0, w - 2 * min(10.0, w * 0.2))
        for items, store in ((outs[i], start_x), (ins[i], end_x)):
            if not items:
                continue
            items.sort()
            wanted = [
                min(max(_PORT_PULL * (other - xs[i]), -span / 2), span / 2) for other, _, _ in items
            ]
            for (_, _, c), offset in zip(items, _spread(wanted, graph.edge_sep, span), strict=True):
                store[c] = offset

    # ---- routes
    part = _Placed(nodes=nodes, xs=xs[:n], ys=ys, edges=[], routes=[], reversed=[])
    twins: dict[tuple[int, int], list[int]] = {}
    for c, (_, path, _) in enumerate(chains):
        if len(path) == 2:
            twins.setdefault((path[0], path[1]), []).append(c)
    bow: dict[int, float] = {}
    for group in twins.values():
        if len(group) > 1:
            group.sort(key=lambda c: (start_x[c], chains[c][0]))
            for j, c in enumerate(group):
                bow[c] = (j - (len(group) - 1) / 2) * max(graph.edge_sep, 8.0) * 0.8
    for c, (k, path, label_entity) in enumerate(chains):
        a, b = path[0], path[-1]
        va, vb = nodes[a], nodes[b]
        p0 = (
            xs[a] + start_x[c],
            ys[a]
            + _border_y(
                graph.shape[va], graph.width[va] / 2, graph.height[va] / 2, start_x[c], 1.0
            ),
        )
        p1 = (
            xs[b] + end_x[c],
            ys[b]
            + _border_y(graph.shape[vb], graph.width[vb] / 2, graph.height[vb] / 2, end_x[c], -1.0),
        )
        waypoints = [p0]
        # a node shorter than its rank: run straight to the edge of the rank first, so
        # that the curve cannot touch a taller neighbor
        ra, rb = ent_rank[a], ent_rank[b]
        if top[ra] + band[ra] - p0[1] > _EPS:
            waypoints.append((p0[0], top[ra] + band[ra]))
        for d in path[1:-1]:
            r = ent_rank[d]
            if band[r] > _EPS:
                waypoints.append((xs[d], top[r]))
                waypoints.append((xs[d], top[r] + band[r]))
            else:
                waypoints.append((xs[d], center[r]))
        if c in bow:
            waypoints.append(((p0[0] + p1[0]) / 2 + bow[c], (p0[1] + p1[1]) / 2))
        if p1[1] - top[rb] > _EPS:
            waypoints.append((p1[0], top[rb]))
        waypoints.append(p1)
        pts = _spline(waypoints)
        label = (xs[label_entity], center[ent_rank[label_entity]]) if label_entity >= 0 else None
        part.edges.append(k)
        part.routes.append((pts[::-1] if reversed_of[k] else pts, label))
        part.reversed.append(reversed_of[k])
    for k in flats:
        s, t = local[graph.source[k]], local[graph.target[k]]
        vs, vt = nodes[s], nodes[t]
        r = rank[s]
        side = 1.0 if (pos[t], t) > (pos[s], s) else -1.0
        dxs = side * graph.width[vs] * 0.25
        dxt = -side * graph.width[vt] * 0.25
        p0 = (
            xs[s] + dxs,
            ys[s]
            + _border_y(graph.shape[vs], graph.width[vs] / 2, graph.height[vs] / 2, dxs, -1.0),
        )
        p3 = (
            xs[t] + dxt,
            ys[t]
            + _border_y(graph.shape[vt], graph.width[vt] / 2, graph.height[vt] / 2, dxt, -1.0),
        )
        mid_y = top[r] - flat_slots[k]
        control_y = (8 * mid_y - p0[1] - p3[1]) / 6
        label = ((p0[0] + p3[0]) / 2, mid_y) if graph.label_w[k] > 0 else None
        part.edges.append(k)
        part.routes.append(([p0, (p0[0], control_y), (p3[0], control_y), p3], label))
        part.reversed.append(False)
    for i, ids in loops.items():
        for k in ids:
            pts, label = loop_routes[k]
            part.edges.append(k)
            part.routes.append(
                (
                    [(x + xs[i], y + ys[i]) for x, y in pts],
                    None if label is None else (label[0] + xs[i], label[1] + ys[i]),
                )
            )
            part.reversed.append(False)

    part.box = _bounds(graph, part)
    return part


def _bounds(graph: _Graph, part: _Placed) -> tuple[float, float, float, float]:
    lo_x = lo_y = math.inf
    hi_x = hi_y = -math.inf

    def grow(x0: float, y0: float, x1: float, y1: float) -> None:
        nonlocal lo_x, lo_y, hi_x, hi_y
        lo_x, lo_y, hi_x, hi_y = min(lo_x, x0), min(lo_y, y0), max(hi_x, x1), max(hi_y, y1)

    for v, x, y in zip(part.nodes, part.xs, part.ys, strict=True):
        w, h = graph.width[v] / 2, graph.height[v] / 2
        grow(x - w, y - h, x + w, y + h)
    for k, (pts, label) in zip(part.edges, part.routes, strict=True):
        for x, y in pts:
            grow(x, y, x, y)
        if label is not None:
            w, h = graph.label_w[k] / 2, graph.label_h[k] / 2
            grow(label[0] - w, label[1] - h, label[0] + w, label[1] + h)
    return (lo_x, lo_y, hi_x, hi_y)
