"""BPMN diagrams: events, tasks, gateways and right-angled sequence flows."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, Unpack, overload

from intarsia.layout import Direction, EdgeSpec, NodeBox, NodeSpec, Point, layered
from intarsia.models.bpmn import BPMN, BPMNFlow, BPMNNode
from intarsia.plot._common import (
    assemble,
    check_option,
    diagram_piece,
    fit_label,
    formatter_for,
    tip_meta,
)
from intarsia.plot._map import color_scale
from intarsia.viz import (
    Arrow,
    Circle,
    Diagram,
    Element,
    Group,
    Path,
    Polygon,
    Rect,
    RenderError,
    Text,
    Theme,
    color_legend,
    get_theme,
    measure_text,
    mix,
    readable_text_color,
)
from intarsia.viz import theme as use_theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from intarsia.core import Piece

__all__ = ["BPMNLayout", "bpmn", "bpmn_layout"]

Key = str | BPMNNode | BPMNFlow
Size = tuple[float, float]

_EVENT = 30.0
_GATEWAY = 38.0
_TASK_HEIGHT = 44.0
_TASK_MIN = 76.0
_TASK_MAX = 150.0
_SILENT = (26.0, 22.0)
_DIM = 0.25
_EPS = 1e-6
_CLEAR = 5.0  # free space a flow keeps from a node it passes
_SNAP = 14.0  # a lane this close to the previous stretch continues it without a jog
_UNDER = 16.0  # how far below two neighbours a flow back between them runs
_CORNER = 6.0  # radius of a rounded bend
_STRAIGHTEN = 30.0  # how far a node is moved to continue the line of its neighbours
_STUB = 10.0  # the least a flow runs straight into or out of a corner
_INSET = 7.0  # how close to the corner of a task a flow may touch its side


# ---------------------------------------------------------------------- layout


@dataclass(frozen=True, slots=True)
class BPMNLayout:
    """Where the shapes of a BPMN diagram are and how its flows run.

    Attributes
    ----------
    nodes
        ``{node id: box of the shape}``; ``x``, ``y`` are the center.
    flows
        ``{flow id: waypoints}``: the corners of a right-angled line from the border of
        the source shape to the border of the target shape.
    width, height
        Size of the drawing; everything lies inside ``(0, 0, width, height)``.
    """

    nodes: Mapping[str, NodeBox]
    flows: Mapping[str, tuple[Point, ...]]
    width: float
    height: float


@dataclass(slots=True)
class _Track:
    """A vertical stretch of a flow between two ranks, waiting for its place in the gap."""

    gap: int
    low: float
    high: float
    key: tuple[str, str]
    points: tuple[list[float], list[float]]


def _flow_order(model: BPMN) -> dict[str, float]:
    """A position along the flow for every node: loops go back, everything else forward.

    The flows that close a cycle are found by a depth-first walk from the start events;
    the remaining flows form an acyclic graph, whose topological order is the answer.
    """
    ids = [node.id for node in model.nodes]
    roots = [node.id for node in model.start_events] + ids
    state: dict[str, int] = {}  # 1: on the walk, 2: done
    back: set[str] = set()
    for root in roots:
        if root in state:
            continue
        state[root] = 1
        stack = [(root, iter(model.outgoing(root)))]
        while stack:
            here, flows = stack[-1]
            flow = next(flows, None)
            if flow is None:
                state[here] = 2
                stack.pop()
            elif state.get(flow.target) == 1:
                back.add(flow.id)
            elif flow.target not in state:
                state[flow.target] = 1
                stack.append((flow.target, iter(model.outgoing(flow.target))))
    waiting = {key: sum(1 for flow in model.incoming(key) if flow.id not in back) for key in ids}
    ready = [key for key in ids if waiting[key] == 0][::-1]
    order: dict[str, float] = {}
    while ready:
        here = ready.pop()
        order[here] = float(len(order))
        fresh = []
        for flow in model.outgoing(here):
            if flow.id in back:
                continue
            waiting[flow.target] -= 1
            if waiting[flow.target] == 0:
                fresh.append(flow.target)
        ready.extend(reversed(fresh))
    return order


def _polyline(points: list[Point]) -> tuple[Point, ...]:
    """Drop repeated points and points in the middle of a straight stretch."""
    out: list[Point] = []
    for u, v in points:
        point = (float(u), float(v))
        if out and abs(out[-1][0] - point[0]) < _EPS and abs(out[-1][1] - point[1]) < _EPS:
            continue
        while len(out) >= 2:
            (a, b), (c, d) = out[-2], out[-1]
            straight = (abs(a - c) < _EPS and abs(c - point[0]) < _EPS) or (
                abs(b - d) < _EPS and abs(d - point[1]) < _EPS
            )
            forward = (c - a) * (point[0] - c) + (d - b) * (point[1] - d) >= 0
            if not (straight and forward):
                break
            out.pop()
        out.append(point)
    return tuple(out)


def bpmn_layout(
    model: BPMN,
    /,
    *,
    shapes: Mapping[str, Size],
    boxes: Mapping[str, Size] | None = None,
    direction: Direction = "LR",
    node_sep: float = 26.0,
    rank_sep: float = 46.0,
) -> BPMNLayout:
    """Place the nodes of a BPMN model and route its flows at right angles.

    The nodes are ranked and ordered by :func:`intarsia.layout.layered`. The flows are then
    drawn the way BPMN readers expect: out of the side of a task that faces the flow,
    out of a splitting gateway at the corner that points to the branch, into a joining
    gateway at the corner the branch comes from, and back (in a loop) below or above the
    nodes it passes. A flow never crosses a node.

    Parameters
    ----------
    model
        The diagram.
    shapes
        ``{node id: (width, height)}`` of every shape.
    boxes
        The room to reserve for each node when it needs more than its shape (a label
        under an event); the shape sits in the middle. Defaults to ``shapes``.
    direction
        ``"LR"``, ``"TB"``, ``"RL"`` or ``"BT"``.
    node_sep, rank_sep
        Free space between neighbours across and along the flow.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot._bpmn import bpmn_layout
    >>> model = ia.convert.to_bpmn(ia.seq("a", "b"))
    >>> sizes = {node.id: (80.0, 40.0) if node.is_task else (30.0, 30.0) for node in model.nodes}
    >>> layout = bpmn_layout(model, shapes=sizes)
    >>> layout.flows["flow2"]
    ((156.0, 20.0), (202.0, 20.0))
    """
    check_option(direction, ("LR", "TB", "RL", "BT"), "direction", "bpmn()")
    horizontal = direction in ("LR", "RL")
    room = dict(shapes if boxes is None else boxes)

    def along(size: Size) -> Size:
        return (float(size[0]), float(size[1])) if horizontal else (float(size[1]), float(size[0]))

    order = _flow_order(model)
    specs = []
    for node in model.nodes:
        pin = None
        if node.kind == "start":
            pin = "min"
        elif node.kind == "end" and model.incoming(node):
            pin = "max"
        specs.append(NodeSpec(node.id, *along(room[node.id]), "rect", pin, order.get(node.id)))
    flows = list(model.flows)
    placed = layered(
        specs,
        [EdgeSpec(flow.source, flow.target, key=flow.id) for flow in flows],
        direction="LR",
        node_sep=node_sep,
        rank_sep=rank_sep,
        edge_sep=14.0,
        margin=0.0,
    )
    center = {key: (box.x, box.y) for key, box in placed.nodes.items()}
    half = {key: (along(shapes[key])[0] / 2, along(shapes[key])[1] / 2) for key in center}
    reserve = {key: (placed.nodes[key].width / 2, placed.nodes[key].height / 2) for key in center}

    # ranks: the columns of the layered layout, with the band each one occupies
    columns = sorted({round(u, 3) for u, _ in center.values()})
    rank = {key: columns.index(round(u, 3)) for key, (u, _) in center.items()}
    members: list[list[str]] = [[] for _ in columns]
    for key, r in rank.items():
        members[r].append(key)
    band = [
        (
            min(center[k][0] - reserve[k][0] for k in keys),
            max(center[k][0] + reserve[k][0] for k in keys),
        )
        for keys in members
    ]

    def clear(r: int, a: float, b: float, *skip: str) -> bool:
        """Whether no node of rank ``r`` lies between ``a`` and ``b`` across the flow."""
        low, high = min(a, b) - _CLEAR, max(a, b) + _CLEAR
        return not any(
            key not in skip
            and center[key][1] - reserve[key][1] < high
            and center[key][1] + reserve[key][1] > low
            for key in members[r]
        )

    tracks: list[_Track] = []
    routes: dict[str, list[list[float]]] = {}

    def gap_route(
        out: list[list[float]],
        a: tuple[float, float],
        b: tuple[float, float],
        r_a: int,
        r_b: int,
        key: tuple[str, str],
    ) -> None:
        """From ``a`` to ``b`` with the turn in the gap between their (neighbouring) ranks."""
        if abs(a[1] - b[1]) < _EPS:
            return
        turn = ([0.0, a[1]], [0.0, b[1]])
        out.extend(turn)
        tracks.append(_Track(min(r_a, r_b), min(a[1], b[1]), max(a[1], b[1]), key, turn))

    level_lines: list[tuple[float, float, float]] = []  # stretches along the flow: from, to, at

    def free(low: float, high: float, at: float) -> bool:
        """Whether no flow already runs along the stretch ``low..high`` at ``at``."""
        return not any(
            abs(v - at) < 9.0 and a < high + _CLEAR and b > low - _CLEAR for a, b, v in level_lines
        )

    # the lanes the layered layout kept free for each flow in the ranks it passes
    kept: dict[str, list[tuple[int, float]]] = {}
    for flow, route in zip(flows, placed.edges, strict=True):
        s, t = flow.source, flow.target
        d = 1 if rank[t] > rank[s] else -1
        knots = sorted(route.points[::3])
        kept[flow.id] = lanes = []
        for r in range(rank[s] + d, rank[t], d) if s != t else ():
            middle = (band[r][0] + band[r][1]) / 2
            before = max((k for k in knots if k[0] <= middle), default=knots[0])
            after = min((k for k in knots if k[0] >= middle), default=knots[-1])
            span = after[0] - before[0]
            share = (middle - before[0]) / span if span > _EPS else 0.0
            lanes.append((r, before[1] + share * (after[1] - before[1])))

    # A node between two neighbours that sit on one line joins that line if it is close
    # and nothing is in the way: a straight flow instead of two small steps.
    passing: list[list[tuple[float, str]]] = [[] for _ in columns]
    for flow in flows:
        if rank[flow.target] > rank[flow.source]:  # flows back find their own way later
            for r, v in kept[flow.id]:
                passing[r].append((v, flow.id))
    for node in model.nodes:
        key = node.id
        around = [flow.source for flow in model.incoming(key)]
        around += [flow.target for flow in model.outgoing(key)]
        if not around or len(around) > 2 or key in around:
            continue
        levels = {round(center[other][1], 3) for other in around}
        if len(levels) != 1 or any(abs(rank[other] - rank[key]) != 1 for other in around):
            continue
        level = center[around[0]][1]
        u, v = center[key]
        r = rank[key]
        if abs(level - v) < _EPS or abs(level - v) > _STRAIGHTEN:
            continue
        reach = reserve[key][1] + node_sep / 2
        if any(
            other != key and abs(center[other][1] - level) < reach + reserve[other][1]
            for other in members[r]
        ):
            continue
        # A flow that skips this node (from the same neighbour to the same neighbour) may
        # be in the way: it moves aside, to run around the node.
        moved: dict[str, float] = {}
        blocked = False
        for lane, owner in passing[r]:
            if abs(lane - level) >= reserve[key][1] + _CLEAR:
                continue
            ends = {model.flow(owner).source, model.flow(owner).target}
            aside = level + (reserve[key][1] + _UNDER) * (1.0 if lane > v else -1.0)
            if (
                ends != set(around)
                or not clear(r, aside, aside, key)
                or any(abs(other - aside) < 9.0 for other, name in passing[r] if name != owner)
            ):
                blocked = True
                break
            moved[owner] = aside
        if blocked:
            continue
        for owner, aside in moved.items():
            kept[owner] = [(q, aside if q == r else w) for q, w in kept[owner]]
            passing[r] = [(aside if name == owner else w, name) for w, name in passing[r]]
        center[key] = (u, level)

    pairs = list(zip(flows, placed.edges, strict=True))
    pairs.sort(key=lambda pair: rank[pair[0].target] < rank[pair[0].source])  # loops last
    for flow, _route in pairs:
        s, t = flow.source, flow.target
        (su, sv), (tu, tv) = center[s], center[t]
        (shu, shv), (thu, thv) = half[s], half[t]
        if s == t:  # a flow from a node to itself: a small loop under it
            reach = min(shu / 2, 14.0) if model.node(s).is_task else 4.0
            under_v = sv + shv + _UNDER - 4.0
            routes[flow.id] = [
                [su + reach, sv + shv],
                [su + reach, under_v],
                [su - reach, under_v],
                [su - reach, sv + shv],
            ]
            continue
        if rank[s] == rank[t]:  # rare: two nodes of one rank, one above the other
            side = 1.0 if tv > sv else -1.0
            if clear(rank[s], sv, tv, s, t):
                routes[flow.id] = [[su, sv + side * shv], [tu, tv - side * thv]]
            else:  # around the nodes between them
                edge = max(center[key][0] + reserve[key][0] for key in members[rank[s]])
                routes[flow.id] = [
                    [su + shu, sv],
                    [edge + 10.0, sv],
                    [edge + 10.0, tv],
                    [tu + thu, tv],
                ]
            continue
        d = 1 if rank[t] > rank[s] else -1
        splits = model.node(s).is_gateway and len(model.outgoing(s)) > 1
        joins = model.node(t).is_gateway and len(model.incoming(t)) > 1
        source_key = ("s", s) if len(model.outgoing(s)) > 1 else ("t", t)
        target_key = ("t", t) if len(model.incoming(t)) > 1 else ("s", s)
        lanes = list(kept[flow.id])
        previous = sv
        for i, (r, v) in enumerate(lanes):  # no small jogs
            if abs(v - previous) <= _SNAP and clear(r, previous, previous):
                lanes[i] = (r, previous)
            previous = lanes[i][1]
        for i in range(len(lanes) - 1, -1, -1):
            r, v = lanes[i]
            if abs(v - tv) > _SNAP or not clear(r, tv, tv):
                break
            lanes[i] = (r, tv)
        under = None
        if d < 0 and (
            not lanes
            or abs(lanes[0][1] - sv) <= shv + _STUB
            or abs(lanes[-1][1] - tv) <= thv + _STUB
            or not all(clear(r, v, v) for r, v in lanes)
        ):
            # A flow back whose lane does not let it leave and arrive at a corner: pass
            # below (or above) everything between its two ends instead.
            between = range(rank[t] + 1, rank[s])
            floor = max(sv + reserve[s][1], tv + reserve[t][1]) + _UNDER
            roof = min(sv - reserve[s][1], tv - reserve[t][1]) - _UNDER
            tight = _UNDER - 8.0
            tries = (floor, roof, floor - tight, roof + tight, floor + 12, roof - 12, floor + 24)
            for level in (*tries, roof - 24, floor + 36):
                if (
                    clear(rank[s], sv, level, s)
                    and clear(rank[t], tv, level, t)
                    and all(clear(r, level, level) for r in between)
                    and free(tu, su, level)
                ):
                    under = level
                    lanes = []
                    break
        out: list[list[float]] = []
        # ---- leaving the source
        first = under if under is not None else (lanes[0][1] if lanes else tv)
        side = 1.0 if first > sv else -1.0
        corner = under is not None or (
            (splits or d < 0)
            and abs(first - sv) > shv + _STUB
            and clear(rank[s], sv, first, s)
            and (under is not None or bool(lanes) or not (d < 0))
        )
        if corner:
            out.extend(([su, sv + side * shv], [su, first]))
            here, here_rank = (su, first), rank[s]
        else:
            leave_v = sv
            if model.node(s).is_task and abs(first - sv) <= shv - _INSET and under is None:
                leave_v = first  # a small step: move along the side of the box instead
            if d < 0 and model.node(s).is_task and model.incoming(s):
                # Leaving on the side where the flows arrive: keep a little apart from them.
                leave_v = sv + min(10.0, shv - _INSET) * (1.0 if tv <= sv else -1.0)
                lanes = [
                    (r, leave_v) if abs(v - sv) < _EPS and clear(r, leave_v, leave_v) else (r, v)
                    for r, v in lanes
                ]
            out.append([su + d * shu, leave_v])
            here, here_rank = (su + d * shu, leave_v), rank[s]
        # ---- through the ranks in between
        for r, v in lanes:
            arrive = band[r][0] if d > 0 else band[r][1]
            leave = band[r][1] if d > 0 else band[r][0]
            if abs(here[1] - v) > _EPS:
                group = source_key if len(out) == 1 else ("f", flow.id)
                gap_route(out, here, (arrive, v), here_rank, r, group)
            out.extend(([arrive, v], [leave, v]))
            here, here_rank = (leave, v), r
        # ---- arriving at the target
        side = 1.0 if here[1] > tv else -1.0
        if under is not None:
            side = 1.0 if under > tv else -1.0
            out.extend(([tu, under], [tu, tv + side * thv]))
        elif (
            (joins or d < 0)
            and not (corner and not lanes)
            and abs(here[1] - tv) > thv + _STUB
            and clear(rank[t], here[1], tv, t)
        ):
            out.extend(([tu, here[1]], [tu, tv + side * thv]))
        else:
            port = (tu - d * thu, tv)
            if model.node(t).is_task and abs(here[1] - tv) <= thv - _INSET:
                port = (port[0], here[1])
            if not (corner and not lanes):
                direct = not lanes
                gap_route(out, here, port, here_rank, rank[t], source_key if direct else target_key)
            out.append([port[0], port[1]])
        routes[flow.id] = out
        turning = {id(point) for track in tracks for point in track.points}
        for a, b in itertools.pairwise(out):
            if abs(a[1] - b[1]) < _EPS and id(a) not in turning and id(b) not in turning:
                level_lines.append((min(a[0], b[0]), max(a[0], b[0]), a[1]))

    # ---- every turn inside a gap gets a track of its own
    by_gap: dict[int, dict[tuple[str, str], list[_Track]]] = {}
    for track in tracks:
        by_gap.setdefault(track.gap, {}).setdefault(track.key, []).append(track)
    for gap, groups in by_gap.items():
        low_u, high_u = band[gap][1], band[gap + 1][0]
        spans = sorted(
            (min(t.low for t in members_), max(t.high for t in members_), group)
            for group, members_ in groups.items()
        )
        rows: list[list[tuple[float, float]]] = []
        row_of: dict[tuple[str, str], int] = {}
        for low, high, group in spans:
            for i, taken in enumerate(rows):
                if all(high + _CLEAR <= a or low - _CLEAR >= b for a, b in taken):
                    taken.append((low, high))
                    row_of[group] = i
                    break
            else:
                rows.append([(low, high)])
                row_of[group] = len(rows) - 1
        for group, members_ in groups.items():
            u = low_u + (row_of[group] + 1) * (high_u - low_u) / (len(rows) + 1)
            for track in members_:
                track.points[0][0] = track.points[1][0] = u

    # ---- to the page: bounds, then the requested direction
    lines = {key: _polyline([(u, v) for u, v in points]) for key, points in routes.items()}
    us = [u for line in lines.values() for u, _ in line]
    vs = [v for line in lines.values() for _, v in line]
    for key, (u, v) in center.items():
        us += [u - reserve[key][0], u + reserve[key][0]]
        vs += [v - reserve[key][1], v + reserve[key][1]]
    low_u, high_u = min(us, default=0.0), max(us, default=0.0)
    low_v, high_v = min(vs, default=0.0), max(vs, default=0.0)
    size_u, size_v = high_u - low_u, high_v - low_v

    def page(u: float, v: float) -> Point:
        u, v = u - low_u, v - low_v
        if direction in ("RL", "BT"):
            u = size_u - u
        return (u, v) if horizontal else (v, u)

    nodes = {
        key: NodeBox(*page(*center[key]), float(shapes[key][0]), float(shapes[key][1]))
        for key in center
    }
    return BPMNLayout(
        nodes,
        {key: tuple(page(u, v) for u, v in line) for key, line in lines.items()},
        size_u if horizontal else size_v,
        size_v if horizontal else size_u,
    )


# ---------------------------------------------------------------------- drawing


def _resolve(model: BPMN, mapping: Mapping[Any, Any] | None, option: str) -> dict[str, Any]:
    """Values by element id; keys may be nodes, flows, ids or task names."""
    if mapping is None:
        return {}
    by_name: dict[str, list[str]] = {}
    for node in model.nodes:
        if node.name:
            by_name.setdefault(node.name, []).append(node.id)
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = key if isinstance(key, str) else getattr(key, "id", None)
        if isinstance(name, str) and name in model:
            out[name] = value
        elif name in by_name:
            for target in by_name[name]:
                out[target] = value
        else:
            raise RenderError(
                f"{option} names {key!r}, which is neither an id nor a task name of this "
                "BPMN model."
            )
    return out


def _rounded(
    points: tuple[Point, ...], radius: float
) -> tuple[Point, tuple[tuple[Point, ...], ...]]:
    """Path segments for a polyline whose bends are quarter circles."""
    if len(points) < 3:
        return points[0], tuple((p,) for p in points[1:])
    segments: list[tuple[Point, ...]] = []
    for before, here, after in zip(points, points[1:], points[2:], strict=False):
        to_here = math.dist(before, here)
        onward = math.dist(here, after)
        r = min(radius, to_here / 2, onward / 2)
        if r < 0.5:
            segments.append((here,))
            continue
        a = (
            here[0] + (before[0] - here[0]) * r / to_here,
            here[1] + (before[1] - here[1]) * r / to_here,
        )
        b = (
            here[0] + (after[0] - here[0]) * r / onward,
            here[1] + (after[1] - here[1]) * r / onward,
        )
        k = 0.5523  # control distance of a quarter circle
        segments.append((a,))
        segments.append(
            (
                (a[0] + (here[0] - a[0]) * k, a[1] + (here[1] - a[1]) * k),
                (b[0] + (here[0] - b[0]) * k, b[1] + (here[1] - b[1]) * k),
                b,
            )
        )
    segments.append((points[-1],))
    return points[0], tuple(segments)


def _marker(kind: str, ink: str, background: str) -> list[Element]:
    """What is drawn inside the diamond of a gateway."""
    if kind == "exclusive":
        r = 5.6
        return [
            Path.line([(-r, -r), (r, r)], stroke=ink, stroke_width=2.6, cap="butt"),
            Path.line([(-r, r), (r, -r)], stroke=ink, stroke_width=2.6, cap="butt"),
        ]
    if kind == "parallel":
        r = 8.2
        return [
            Path.line([(-r, 0), (r, 0)], stroke=ink, stroke_width=2.6, cap="butt"),
            Path.line([(0, -r), (0, r)], stroke=ink, stroke_width=2.6, cap="butt"),
        ]
    if kind == "inclusive":
        return [Circle(0, 0, 7.4, fill=None, stroke=ink, stroke_width=2.4)]
    pentagon = [
        (4.6 * math.sin(2 * math.pi * i / 5), -4.6 * math.cos(2 * math.pi * i / 5))
        for i in range(5)
    ]
    return [  # event-based
        Circle(0, 0, 9.4, fill=None, stroke=ink, stroke_width=1.0),
        Circle(0, 0, 7.4, fill=None, stroke=ink, stroke_width=1.0),
        Polygon(tuple(pentagon), fill=None, stroke=ink, stroke_width=1.0),
    ]


_KIND_TITLE = {
    "start": "Start event",
    "end": "End event",
    "task": "Task",
    "exclusive": "Exclusive gateway",
    "parallel": "Parallel gateway",
    "inclusive": "Inclusive gateway",
    "event_based": "Event-based gateway",
    "intermediate": "Intermediate event",
}


class _BpmnOptions(TypedDict, total=False):
    direction: Literal["LR", "TB", "RL", "BT"]
    node_values: Mapping[Key, float] | None
    node_labels: Mapping[Key, str] | None
    highlight: Collection[Key] | None
    flow_labels: bool
    legend: bool
    value_title: str
    format: Callable[[float], str] | None
    title: str | None
    theme: str | Theme | None
    max_nodes: int | None


class _Bpmn(Protocol):
    """How ``bpmn`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self, subject: Any, /, *, ax: None = None, **options: Unpack[_BpmnOptions]
    ) -> Diagram: ...
    @overload
    def __call__(self, subject: Any, /, *, ax: Axes, **options: Unpack[_BpmnOptions]) -> Axes: ...
    @overload
    def __call__(
        self, /, *, ax: None = None, **options: Unpack[_BpmnOptions]
    ) -> Piece[Any, Diagram]: ...
    @overload
    def __call__(self, /, *, ax: Axes, **options: Unpack[_BpmnOptions]) -> Piece[Any, Axes]: ...


@diagram_piece(_Bpmn)
def bpmn(
    model: BPMN | Any,
    /,
    *,
    direction: Literal["LR", "TB", "RL", "BT"] = "LR",
    node_values: Mapping[Key, float] | None = None,
    node_labels: Mapping[Key, str] | None = None,
    highlight: Collection[Key] | None = None,
    flow_labels: bool = True,
    legend: bool = True,
    value_title: str = "Value",
    format: Callable[[float], str] | None = None,
    title: str | None = None,
    theme: str | Theme | None = None,
    max_nodes: int | None = 200,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw a BPMN diagram in BPMN notation.

    A start event is a thin ring, an end event a thick one, an intermediate event a
    double ring. Tasks are rounded boxes. Gateways are diamonds: ``×`` exclusive, ``+``
    parallel, ``○`` inclusive, a pentagon in a double ring event-based. Sequence flows are
    right-angled lines with filled arrowheads; they leave a splitting gateway at the
    corner that points to the branch and enter a joining gateway at the corner the branch
    comes from.

    Parameters
    ----------
    model
        A `BPMN` model. A process tree, a DFG or a Petri net is converted first with
        `intarsia.convert.to_bpmn`.
    direction
        ``"LR"`` flows to the right (the BPMN habit), ``"TB"`` downward (also ``"RL"``,
        ``"BT"``).
    node_values
        Numbers shown as fill color: for example how often each task ran or how long it
        took. Keys are task names, node ids or nodes.
    node_labels
        An extra line of text, keyed like ``node_values``: inside a task under its name,
        under an event or a gateway.
    highlight
        Nodes (names, ids) and flows (ids) to emphasize; everything else is dimmed. A
        flow between two highlighted nodes is emphasized with them.
    flow_labels
        Write the names of the flows (conditions such as "approved") next to them.
    legend, value_title
        Show a color legend for ``node_values``, under this heading.
    format
        How the numbers of ``node_values`` are written in the legend and the tooltips;
        chosen from the values by default.
    title, theme, ax
        As in `process_map`.
    max_nodes
        Refuse to draw more nodes than this (``None``: no limit).

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram`, or ``ax``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> model = log | ia.discover.inductive() | ia.convert.to_bpmn()
    >>> counts = ia.DFG.from_log(log).activity_counts
    >>> diagram = ia.plot.bpmn(model, node_values=counts, value_title="Events")
    >>> diagram.to_svg().count("<polygon") >= 4  # the gateways
    True
    """
    if not isinstance(model, BPMN):
        from intarsia.convert import to_bpmn
        from intarsia.core.errors import IntarsiaError

        try:
            model = to_bpmn(model)
        except IntarsiaError as exc:
            raise RenderError(f"bpmn() cannot draw a {type(model).__name__}: {exc}") from None
    check_option(direction, ("LR", "TB", "RL", "BT"), "direction", "bpmn()")
    if max_nodes is not None and model.n_nodes > max_nodes:
        raise RenderError(
            f"bpmn(): {model.n_nodes} nodes are more than max_nodes={max_nodes}. Discover the "
            "model from a filtered log or with more noise filtering, or pass max_nodes=None "
            "to draw everything."
        )
    t = get_theme(theme)
    with use_theme(t):
        return _draw(
            model,
            t,
            direction,
            node_values,
            node_labels,
            highlight,
            flow_labels,
            legend,
            value_title,
            format,
            title,
            ax,
        )


def _draw(
    model: BPMN,
    t: Theme,
    direction: Direction,
    node_values: Mapping[Key, float] | None,
    node_labels: Mapping[Key, str] | None,
    highlight: Collection[Key] | None,
    flow_labels: bool,
    legend: bool,
    value_title: str,
    format: Callable[[float], str] | None,
    title: str | None,
    ax: Axes | None,
) -> Diagram | Axes:
    if not model.nodes:
        message = "Empty BPMN model"
        extent = measure_text(message, size=t.font_size)
        empty = Text(0, 0, message, t.font_size, fill=t.muted, baseline="top")
        return assemble([empty], (extent.width, extent.height), theme=t, title=title, ax=ax)
    values = {k: float(v) for k, v in _resolve(model, node_values, "node_values").items()}
    extra = {k: str(v) for k, v in _resolve(model, node_labels, "node_labels").items()}
    chosen = (
        None
        if highlight is None
        else set(_resolve(model, dict.fromkeys(highlight, True), "highlight"))
    )
    scale = color_scale(list(values.values()), t.node_sequential, t.diverging)
    show = format or formatter_for("value", values.values())
    small = t.small_font_size

    # ---- sizes: the shape, and the room it needs with the text under it
    shapes: dict[str, Size] = {}
    boxes: dict[str, Size] = {}
    texts: dict[str, tuple[str, str]] = {}  # main text, second line
    for node in model.nodes:
        note = extra.get(node.id, "")
        if node.kind == "task":
            if not node.name and not note:
                shapes[node.id] = boxes[node.id] = _SILENT
                texts[node.id] = ("", "")
                continue
            label = fit_label(
                node.name or "τ", size=t.font_size, max_width=_TASK_MAX - 22, max_lines=3
            )
            width, height = measure_text(label, size=t.font_size)
            if note:
                note = fit_label(note, size=small, max_width=_TASK_MAX - 22, max_lines=1)
                extent = measure_text(note, size=small)
                width, height = max(width, extent.width), height + extent.height + 1.0
            size = (min(max(width + 24.0, _TASK_MIN), _TASK_MAX), max(height + 16.0, _TASK_HEIGHT))
            shapes[node.id] = boxes[node.id] = size
            texts[node.id] = (label, note)
            continue
        side = _GATEWAY if node.is_gateway else _EVENT
        shapes[node.id] = (side, side)
        lines = [
            fit_label(s, size=small, max_width=96.0, max_lines=2) for s in (node.name, note) if s
        ]
        below = "\n".join(lines)
        texts[node.id] = (below, "")
        if below:
            extent = measure_text(below, size=small)
            # under an event; beside the lower corner of a gateway, where a flow may leave
            wide = 2 * (extent.width + 6.0) if node.is_gateway else extent.width
            boxes[node.id] = (max(side, wide), side + 2 * (extent.height + 4.0))
        else:
            boxes[node.id] = (side, side)
    layout = bpmn_layout(model, shapes=shapes, boxes=boxes, direction=direction)

    def dim(key: str) -> float:
        return 1.0 if chosen is None or key in chosen else _DIM

    elements: list[Element] = []
    captions: list[Element] = []
    outline = mix(t.ink, t.background, 0.25)
    for flow in model.flows:
        points = layout.flows[flow.id]
        lit = chosen is None or flow.id in chosen or {flow.source, flow.target} <= chosen
        picked = chosen is not None and flow.id in chosen
        start, segments = _rounded(points, _CORNER)
        line = Path(
            start,
            segments,
            stroke=t.accent if picked else mix(t.ink, t.background, 0.42),
            stroke_width=t.edge_stroke_width * (1.5 if picked else 1.0),
            end_arrow=Arrow("triangle", 1.0),
            join="round",
        )
        source, target = model.node(flow.source), model.node(flow.target)
        tip = f"{source.name or source.id} \u2192 {target.name or target.id}"
        if flow.name:
            tip += f"\nCondition: {flow.name}"
        elements.append(
            Group(
                (line,),
                opacity=1.0 if lit else _DIM,
                classes=("flow",),
                data={"id": flow.id, "source": flow.source, "target": flow.target},
                meta=tip_meta("edge", tip, source=flow.source, target=flow.target),
            )
        )
        if flow_labels and flow.name and len(points) >= 2:
            (x0, y0), (x1, y1) = points[0], points[1]
            text = fit_label(flow.name, size=small, max_width=90.0, max_lines=1)
            if abs(y1 - y0) < _EPS:  # leaves sideways: write above the line
                right = x1 > x0
                captions.append(
                    Text(
                        x0 + (7 if right else -7),
                        y0 - 4,
                        text,
                        small,
                        fill=t.muted,
                        anchor="start" if right else "end",
                        baseline="bottom",
                        halo=t.background,
                        opacity=1.0 if lit else _DIM,
                    )
                )
            else:  # leaves up or down: write beside the line
                down = y1 > y0
                captions.append(
                    Text(
                        x0 + 6,
                        y0 + (9 if down else -9),
                        text,
                        small,
                        fill=t.muted,
                        baseline="middle",
                        halo=t.background,
                        opacity=1.0 if lit else _DIM,
                    )
                )
    for node in model.nodes:
        box = layout.nodes[node.id]
        value = values.get(node.id)
        picked = chosen is not None and node.id in chosen
        main, note = texts[node.id]
        shapes_here: list[Element] = []
        if node.kind == "task":
            width, height = shapes[node.id]
            base = t.node_fill if main or note else t.surface
            fill = scale(value) if scale is not None and value is not None else base
            ink = readable_text_color(fill, dark=t.ink, light=t.background)
            shapes_here.append(
                Rect(
                    -width / 2,
                    -height / 2,
                    width,
                    height,
                    9.0 if main or note else 6.0,
                    fill=fill,
                    stroke=t.accent if picked else mix(fill, t.ink, 0.38),
                    stroke_width=2.2 if picked else 1.2,
                    shadow=t.shadow,
                )
            )
            main_height = measure_text(main, size=t.font_size).height if main else 0.0
            note_height = measure_text(note, size=small).height + 1.0 if note else 0.0
            top = -(main_height + note_height) / 2
            if main:
                shapes_here.append(
                    Text(
                        0,
                        top,
                        main,
                        t.font_size,
                        fill=ink,
                        anchor="middle",
                        baseline="top",
                        italic=not node.name,
                    )
                )
            if note:
                shapes_here.append(
                    Text(
                        0,
                        top + main_height + 1.0,
                        note,
                        small,
                        fill=mix(ink, fill, 0.3),
                        anchor="middle",
                        baseline="top",
                    )
                )
            reach = height / 2
        elif node.is_gateway:
            r = _GATEWAY / 2
            fill = scale(value) if scale is not None and value is not None else t.background
            ink = readable_text_color(fill, dark=t.ink, light=t.background)
            shapes_here.append(
                Polygon(
                    ((0.0, -r), (r, 0.0), (0.0, r), (-r, 0.0)),
                    fill=fill,
                    stroke=t.accent if picked else outline,
                    stroke_width=2.2 if picked else 1.4,
                    join="round",
                )
            )
            shapes_here.extend(_marker(node.kind, ink, fill))
            reach = r
        else:
            r = _EVENT / 2
            color = {"start": t.start, "end": t.end}.get(node.kind, outline)
            base = mix(color, t.background, 0.9) if node.kind in ("start", "end") else t.background
            fill = scale(value) if scale is not None and value is not None else base
            width = {"start": 1.6, "end": 3.6}.get(node.kind, 1.2)
            if picked:
                color = t.accent
            shapes_here.append(
                Circle(0, 0, r - width / 2, fill=fill, stroke=color, stroke_width=width)
            )
            if node.kind == "intermediate":
                shapes_here.append(Circle(0, 0, r - 3.6, fill=None, stroke=color, stroke_width=1.2))
            reach = r
        if not node.is_task and main:
            shapes_here.append(
                Text(
                    -6.0 if node.is_gateway else 0,
                    reach + (0.0 if node.is_gateway else 4.0),
                    main,
                    small,
                    fill=t.muted,
                    anchor="end" if node.is_gateway else "middle",
                    baseline="top",
                    halo=t.background,
                )
            )
        tip = _KIND_TITLE[node.kind] + (f" {node.name}" if node.name else "")
        if node.subtype:
            tip += f"\nType: {node.subtype}"
        if node.lane:
            tip += f"\nLane: {node.lane}"
        if value is not None:
            tip += f"\n{value_title}: {show(value)}"
        if extra.get(node.id):
            tip += f"\nNote: {extra[node.id]}"
        elements.append(
            Group(
                tuple(shapes_here),
                translate=(box.x, box.y),
                opacity=dim(node.id),
                title=tip,
                classes=("bpmn-" + node.kind.replace("_", "-"),),
                data={"id": node.id},
                meta=tip_meta("node", tip, key=node.id),
            )
        )
    elements.extend(captions)
    legends: list[Group] = []
    if legend and scale is not None:
        legends.append(color_legend(scale, title=value_title, format=show, theme=t, length=130.0))
    name = f" {model.name}" if model.name else ""
    description = (
        f"BPMN diagram{name}: {len(model.tasks)} tasks, {len(model.gateways)} gateways, "
        f"{model.n_flows} flows"
    )
    return assemble(
        elements,
        (layout.width, layout.height),
        theme=t,
        title=title,
        legends=legends,
        description=description,
        ax=ax,
    )
