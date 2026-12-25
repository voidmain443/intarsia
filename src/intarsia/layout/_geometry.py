"""Small geometric helpers shared by the layout engines."""

from __future__ import annotations

import math
from collections.abc import Sequence

from intarsia.layout._types import EdgeRoute, EdgeSpec, Layout, NodeBox, NodeSpec, Point

__all__ = [
    "border_point",
    "finish",
    "line",
    "loop_points",
    "route_straight",
]

_EPS = 1e-9


def border_point(
    shape: str, cx: float, cy: float, w: float, h: float, dx: float, dy: float
) -> Point:
    """Point where the ray from the center in direction ``(dx, dy)`` leaves the shape."""
    a, b = w / 2, h / 2
    norm = math.hypot(dx, dy)
    if norm < _EPS or a <= 0 or b <= 0:
        if norm < _EPS:
            return (cx, cy + b)
        # degenerate (flat) box: project on the segment
        if a <= 0 and b <= 0:
            return (cx, cy)
        if a <= 0:
            return (cx, cy + (b if dy >= 0 else -b))
        return (cx + (a if dx >= 0 else -a), cy)
    if shape == "ellipse":
        t = 1.0 / math.sqrt((dx / a) ** 2 + (dy / b) ** 2)
    else:
        t = min(
            a / abs(dx) if abs(dx) > _EPS else math.inf, b / abs(dy) if abs(dy) > _EPS else math.inf
        )
    return (cx + dx * t, cy + dy * t)


def line(p: Point, q: Point) -> list[Point]:
    """A straight line as one cubic Bezier segment."""
    (x0, y0), (x1, y1) = p, q
    return [
        p,
        (x0 + (x1 - x0) / 3, y0 + (y1 - y0) / 3),
        (x0 + 2 * (x1 - x0) / 3, y0 + 2 * (y1 - y0) / 3),
        q,
    ]


def loop_points(
    shape: str,
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle: float,
    size: float,
    foot: float = 7.0,
) -> tuple[list[Point], Point]:
    """A petal-shaped self-loop leaving the node in direction ``angle``.

    ``size`` is how far the loop reaches beyond the border, ``foot`` half the distance
    between its two ends on the border. Returns the 7 control points (two cubic
    segments, start and end on the border) and the apex, the point of the loop farthest
    from the node.
    """
    ux, uy = math.cos(angle), math.sin(angle)
    nx, ny = -uy, ux
    reach = math.hypot(*border_point(shape, 0.0, 0.0, w, h, ux, uy))
    side = (w / 2) * abs(uy) + (h / 2) * abs(ux)  # half-extent of the side facing ``angle``
    foot = min(foot, 0.8 * side)
    spread = math.atan2(foot, reach) if reach > _EPS else 0.0
    d1 = (math.cos(angle - spread), math.sin(angle - spread))
    d2 = (math.cos(angle + spread), math.sin(angle + spread))
    p0 = border_point(shape, cx, cy, w, h, *d1)
    p6 = border_point(shape, cx, cy, w, h, *d2)
    tip = border_point(shape, cx, cy, w, h, ux, uy)
    apex = (tip[0] + ux * size, tip[1] + uy * size)
    foot = 0.5 * math.hypot(p6[0] - p0[0], p6[1] - p0[1])
    r = max(foot * 1.15, size * 0.5)
    reach1 = max(0.0, (apex[0] - p0[0]) * ux + (apex[1] - p0[1]) * uy)
    reach2 = max(0.0, (apex[0] - p6[0]) * ux + (apex[1] - p6[1]) * uy)
    c1 = (
        p0[0] + ux * reach1 * 0.55 - nx * (r - foot) * 0.9,
        p0[1] + uy * reach1 * 0.55 - ny * (r - foot) * 0.9,
    )
    c2 = (apex[0] - nx * r * 0.62, apex[1] - ny * r * 0.62)
    c3 = (apex[0] + nx * r * 0.62, apex[1] + ny * r * 0.62)
    c4 = (
        p6[0] + ux * reach2 * 0.55 + nx * (r - foot) * 0.9,
        p6[1] + uy * reach2 * 0.55 + ny * (r - foot) * 0.9,
    )
    return [p0, c1, c2, apex, c3, c4, p6], apex


def route_straight(
    nodes: Sequence[NodeSpec],
    edges: Sequence[EdgeSpec],
    index: dict[str, int],
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    bow: float,
    loop_size: float,
) -> list[tuple[list[Point], Point | None]]:
    """Direct routes for layouts without edge routing of their own.

    A single edge between two nodes is a straight line clipped at both borders. Parallel
    and antiparallel edges bow apart, self-loops point away from the centroid of the
    drawing. A label sits on the middle of its curve.
    """
    n = len(nodes)
    mx = sum(xs) / n if n else 0.0
    my = sum(ys) / n if n else 0.0
    groups: dict[tuple[int, int], list[int]] = {}
    for k, edge in enumerate(edges):
        s, t = index[edge.source], index[edge.target]
        groups.setdefault((min(s, t), max(s, t)), []).append(k)
    out: list[tuple[list[Point], Point | None]] = [([], None)] * len(edges)
    for (a, b), members in groups.items():
        na, nb = nodes[a], nodes[b]
        if a == b:
            angle = (
                math.atan2(ys[a] - my, xs[a] - mx)
                if math.hypot(xs[a] - mx, ys[a] - my) > _EPS
                else 0.0
            )
            for i, k in enumerate(members):
                pts, apex = loop_points(
                    na.shape,
                    xs[a],
                    ys[a],
                    na.width,
                    na.height,
                    angle,
                    loop_size * (1 + 0.5 * i),
                    7.0 + 5.0 * i,
                )
                edge = edges[k]
                label = None
                if edge.has_label:
                    ux, uy = math.cos(angle), math.sin(angle)
                    off = 3 + abs(ux) * edge.label_width / 2 + abs(uy) * edge.label_height / 2
                    label = (apex[0] + ux * off, apex[1] + uy * off)
                out[k] = (pts, label)
            continue
        dx, dy = xs[b] - xs[a], ys[b] - ys[a]
        dist = math.hypot(dx, dy)
        if dist < _EPS:
            dx, dy, dist = 1.0, 0.0, 1.0
        px, py = -dy / dist, dx / dist
        count = len(members)
        for i, k in enumerate(members):
            edge = edges[k]
            forward = index[edge.source] == a
            offset = (i - (count - 1) / 2) * bow
            if count % 2 == 1 and i == count // 2:
                offset = 0.0
            # control point of the bow, in the frame of the unordered pair
            qx = (xs[a] + xs[b]) / 2 + px * offset * 4 / 3
            qy = (ys[a] + ys[b]) / 2 + py * offset * 4 / 3
            pa = border_point(na.shape, xs[a], ys[a], na.width, na.height, qx - xs[a], qy - ys[a])
            pb = border_point(nb.shape, xs[b], ys[b], nb.width, nb.height, qx - xs[b], qy - ys[b])
            if abs(offset) < _EPS:
                pts = line(pa, pb)
            else:
                c1 = (pa[0] + (qx - pa[0]) * 2 / 3, pa[1] + (qy - pa[1]) * 2 / 3)
                c2 = (pb[0] + (qx - pb[0]) * 2 / 3, pb[1] + (qy - pb[1]) * 2 / 3)
                pts = [pa, c1, c2, pb]
            label = None
            if edge.has_label:
                (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
                label = ((x0 + 3 * x1 + 3 * x2 + x3) / 8, (y0 + 3 * y1 + 3 * y2 + y3) / 8)
            out[k] = (pts if forward else pts[::-1], label)
    return out


def finish(
    nodes: Sequence[NodeSpec],
    edges: Sequence[EdgeSpec],
    xs: Sequence[float],
    ys: Sequence[float],
    routes: Sequence[tuple[list[Point], Point | None]],
    reversed_flags: Sequence[bool],
    margin: float,
    direction: str = "TB",
) -> Layout:
    """Build the :class:`Layout`: shift into the margin box and apply the direction.

    ``xs``, ``ys``, the routes and the sizes are in the internal top-to-bottom frame; for
    ``LR`` / ``RL`` the frame is transposed (so node and label sizes are swapped there).
    """
    horizontal = direction in ("LR", "RL")
    lo_x = lo_y = math.inf
    hi_x = hi_y = -math.inf
    for i, node in enumerate(nodes):
        w, h = (node.height, node.width) if horizontal else (node.width, node.height)
        lo_x, hi_x = min(lo_x, xs[i] - w / 2), max(hi_x, xs[i] + w / 2)
        lo_y, hi_y = min(lo_y, ys[i] - h / 2), max(hi_y, ys[i] + h / 2)
    for edge, (pts, label) in zip(edges, routes, strict=True):
        for x, y in pts:
            lo_x, hi_x = min(lo_x, x), max(hi_x, x)
            lo_y, hi_y = min(lo_y, y), max(hi_y, y)
        if label is not None:
            w, h = (
                (edge.label_height, edge.label_width)
                if horizontal
                else (edge.label_width, edge.label_height)
            )
            lo_x, hi_x = min(lo_x, label[0] - w / 2), max(hi_x, label[0] + w / 2)
            lo_y, hi_y = min(lo_y, label[1] - h / 2), max(hi_y, label[1] + h / 2)
    if not nodes:
        lo_x = lo_y = hi_x = hi_y = 0.0
    width = hi_x - lo_x + 2 * margin
    height = hi_y - lo_y + 2 * margin
    sx, sy = margin - lo_x, margin - lo_y

    def place(x: float, y: float) -> Point:
        x, y = x + sx, y + sy
        if direction == "BT":
            y = height - y
        elif direction == "LR":
            x, y = y, x
        elif direction == "RL":
            x, y = height - y, x
        return (float(x), float(y))

    boxes: dict[str, NodeBox] = {}
    for i, node in enumerate(nodes):
        x, y = place(xs[i], ys[i])
        boxes[node.id] = NodeBox(x, y, float(node.width), float(node.height))
    out: list[EdgeRoute] = []
    for edge, (pts, label), rev in zip(edges, routes, reversed_flags, strict=True):
        out.append(
            EdgeRoute(
                source=edge.source,
                target=edge.target,
                key=edge.key,
                points=tuple(place(x, y) for x, y in pts),
                label=None if label is None else place(*label),
                reversed=bool(rev),
                self_loop=edge.source == edge.target,
            )
        )
    if horizontal:
        width, height = height, width
    return Layout(nodes=boxes, edges=tuple(out), width=float(width), height=float(height))
