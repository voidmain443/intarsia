"""Input and result types of the layout engines: plain, frozen, JSON-friendly."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

from intarsia.core.errors import IntarsiaError

__all__ = [
    "Direction",
    "EdgeRoute",
    "EdgeSpec",
    "Layout",
    "LayoutError",
    "NodeBox",
    "NodeSpec",
    "Point",
    "Shape",
]

Point: TypeAlias = tuple[float, float]
"""An ``(x, y)`` pair in abstract pixels; ``y`` grows downward."""

Shape: TypeAlias = Literal["rect", "ellipse"]
Direction: TypeAlias = Literal["TB", "LR", "BT", "RL"]

_SHAPES = ("rect", "ellipse")
_DIRECTIONS = ("TB", "LR", "BT", "RL")


class LayoutError(IntarsiaError, ValueError):
    """The input of a layout function is malformed.

    Raised for duplicate node ids, edges that name unknown nodes, negative or non-finite
    sizes, unknown directions and, for :func:`~intarsia.layout.tree`, graphs that are not a
    forest.
    """


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """A node to lay out: an identifier and the size of its box.

    Parameters
    ----------
    id
        Unique identifier of the node.
    width, height
        Size of the bounding box in abstract pixels.
    shape
        ``"rect"`` or ``"ellipse"`` (a circle is an ellipse with equal sides). The shape
        decides where edges touch the border.
    rank
        Rank pin for :func:`~intarsia.layout.layered`: ``"min"`` puts the node on the first
        rank (start markers), ``"max"`` on the last rank (end markers), and all nodes
        with the same ``"same:<group>"`` share one rank. ``None`` leaves it free.
    order
        Optional hint for :func:`~intarsia.layout.layered`: where the node belongs along the
        flow (any number; smaller is earlier). On a cycle, the edges from a later to an
        earlier node are then the ones drawn against the flow, whatever their weight,
        instead of leaving the choice to the cycle-breaking heuristic. Edges that lie on
        no cycle keep their direction, and cycles through nodes without a hint or with
        equal hints are broken as usual.

    Examples
    --------
    >>> from intarsia.layout import NodeSpec
    >>> NodeSpec("start", 24, 24, shape="ellipse", rank="min")
    NodeSpec(id='start', width=24, height=24, shape='ellipse', rank='min', order=None)
    """

    id: str
    width: float
    height: float
    shape: Shape = "rect"
    rank: str | None = None
    order: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise LayoutError(f"a node id must be a str, got {self.id!r}")
        if self.order is not None and not _finite(self.order):
            raise LayoutError(
                f"node {self.id!r}: order must be a finite number or None, got {self.order!r}"
            )
        for name in ("width", "height"):
            value = getattr(self, name)
            if not _finite(value) or value < 0:
                raise LayoutError(
                    f"node {self.id!r}: {name} must be a finite number >= 0, got {value!r}"
                )
        if self.shape not in _SHAPES:
            raise LayoutError(
                f"node {self.id!r}: shape must be 'rect' or 'ellipse', got {self.shape!r}"
            )
        rank = self.rank
        if rank is not None and not (
            rank in ("min", "max")
            or (isinstance(rank, str) and rank.startswith("same:") and len(rank) > 5)
        ):
            raise LayoutError(
                f"node {self.id!r}: rank must be None, 'min', 'max' or 'same:<group>', got {rank!r}"
            )


@dataclass(frozen=True, slots=True)
class EdgeSpec:
    """A directed edge to route.

    Parameters
    ----------
    source, target
        Node ids. ``source == target`` is a self-loop.
    key
        Free identifier that tells parallel edges apart; copied to the route.
    weight
        Importance (for a process map: the frequency, possibly rescaled). Heavy edges are
        kept short and straight, are the last to be reversed when a cycle must be broken,
        and are the last to be crossed.
    min_len
        Minimum number of ranks between source and target in a layered layout. ``0``
        allows both on the same rank.
    label_width, label_height
        Size of the label box to reserve on the edge; ``0`` for no label.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec
    >>> EdgeSpec("a", "b", weight=12, label_width=30, label_height=14).weight
    12
    """

    source: str
    target: str
    key: str | None = None
    weight: float = 1.0
    min_len: int = 1
    label_width: float = 0.0
    label_height: float = 0.0

    def __post_init__(self) -> None:
        name = f"edge {self.source!r} -> {self.target!r}"
        if not isinstance(self.source, str) or not isinstance(self.target, str):
            raise LayoutError(f"{name}: source and target must be node ids (str)")
        if not _finite(self.weight) or self.weight < 0:
            raise LayoutError(f"{name}: weight must be a finite number >= 0, got {self.weight!r}")
        if isinstance(self.min_len, bool) or not isinstance(self.min_len, int) or self.min_len < 0:
            raise LayoutError(f"{name}: min_len must be an int >= 0, got {self.min_len!r}")
        for attr in ("label_width", "label_height"):
            value = getattr(self, attr)
            if not _finite(value) or value < 0:
                raise LayoutError(f"{name}: {attr} must be a finite number >= 0, got {value!r}")

    @property
    def has_label(self) -> bool:
        """Whether a label box is reserved (both label sides are positive)."""
        return self.label_width > 0 and self.label_height > 0


@dataclass(frozen=True, slots=True)
class NodeBox:
    """The placed box of a node: ``x``, ``y`` are the **center**.

    Examples
    --------
    >>> from intarsia.layout import NodeBox
    >>> box = NodeBox(50.0, 20.0, 40.0, 10.0)
    >>> box.left, box.top, box.right, box.bottom
    (30.0, 15.0, 70.0, 25.0)
    """

    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> float:
        """Smallest x of the box."""
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        """Largest x of the box."""
        return self.x + self.width / 2

    @property
    def top(self) -> float:
        """Smallest y of the box (y grows downward)."""
        return self.y - self.height / 2

    @property
    def bottom(self) -> float:
        """Largest y of the box."""
        return self.y + self.height / 2


@dataclass(frozen=True, slots=True)
class EdgeRoute:
    """The route of one edge.

    Attributes
    ----------
    source, target, key
        Copied from the :class:`EdgeSpec`.
    points
        Control polygon of a piecewise cubic Bezier curve: ``3n + 1`` points for ``n``
        segments, running from the border of ``source`` to the border of ``target``
        (the edge's real direction, also when ``reversed`` is true).
    label
        Center of the reserved label box, or ``None`` when the edge has no label.
    reversed
        ``True`` when the layered layout treated the edge as pointing against the layout
        direction (to break a cycle or to honor a rank pin).
    self_loop
        ``True`` when ``source == target``.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, layered
    >>> result = layered([NodeSpec("a", 40, 20), NodeSpec("b", 40, 20)], [EdgeSpec("a", "b")])
    >>> route = result.edges[0]
    >>> route.n_segments, route.start, route.end
    (1, (32.0, 32.0), (32.0, 82.0))
    """

    source: str
    target: str
    key: str | None
    points: tuple[Point, ...]
    label: Point | None
    reversed: bool
    self_loop: bool

    @property
    def n_segments(self) -> int:
        """Number of cubic Bezier segments."""
        return (len(self.points) - 1) // 3

    @property
    def start(self) -> Point:
        """First point, on the border of the source node."""
        return self.points[0]

    @property
    def end(self) -> Point:
        """Last point, on the border of the target node."""
        return self.points[-1]

    def sample(self, per_segment: int = 16) -> tuple[Point, ...]:
        """Points on the curve, ``per_segment`` steps for each Bezier segment.

        Useful for backends without Bezier primitives and for geometric tests.

        Examples
        --------
        >>> from intarsia.layout import EdgeRoute
        >>> route = EdgeRoute("a", "b", None, ((0, 0), (0, 4), (0, 8), (0, 12)), None, False, False)
        >>> route.sample(2)
        ((0.0, 0.0), (0.0, 6.0), (0.0, 12.0))
        """
        if per_segment < 1:
            raise LayoutError(f"per_segment must be >= 1, got {per_segment!r}")
        pts = self.points
        out: list[Point] = [(float(pts[0][0]), float(pts[0][1]))]
        for i in range(0, len(pts) - 3, 3):
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts[i : i + 4]
            for step in range(1, per_segment + 1):
                t = step / per_segment
                s = 1.0 - t
                a, b, c, d = s * s * s, 3 * s * s * t, 3 * s * t * t, t * t * t
                out.append((a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3))
        return tuple(out)


@dataclass(frozen=True, slots=True)
class Layout:
    """The result of a layout function: geometry only, no styling.

    Attributes
    ----------
    nodes
        ``{node id: NodeBox}`` in input order.
    edges
        One :class:`EdgeRoute` per input edge, in input order.
    width, height
        Size of the drawing. The origin is the top-left corner and ``y`` grows downward
        (the SVG convention); all geometry lies inside ``(0, 0, width, height)``.

    Examples
    --------
    >>> from intarsia.layout import EdgeSpec, NodeSpec, layered
    >>> nodes = [NodeSpec("a", 40, 20), NodeSpec("b", 40, 20)]
    >>> result = layered(nodes, [EdgeSpec("a", "b")], margin=10)
    >>> result.nodes["b"]
    NodeBox(x=30.0, y=90.0, width=40.0, height=20.0)
    >>> result.width, result.height
    (60.0, 110.0)
    """

    nodes: Mapping[str, NodeBox]
    edges: tuple[EdgeRoute, ...]
    width: float
    height: float

    def to_dict(self) -> dict[str, object]:
        """Plain ``dict`` / ``list`` / number form, ready for ``json.dumps``.

        Examples
        --------
        >>> from intarsia.layout import NodeSpec, layered
        >>> layered([NodeSpec("a", 40, 20)], [], margin=0).to_dict()
        {'width': 40.0, 'height': 20.0, 'nodes': {'a': {'x': 20.0, 'y': 10.0, 'width': 40.0, 'height': 20.0}}, 'edges': []}
        """  # noqa: E501
        return {
            "width": self.width,
            "height": self.height,
            "nodes": {
                key: {"x": box.x, "y": box.y, "width": box.width, "height": box.height}
                for key, box in self.nodes.items()
            },
            "edges": [
                {
                    "source": route.source,
                    "target": route.target,
                    "key": route.key,
                    "points": [[x, y] for x, y in route.points],
                    "label": None if route.label is None else [route.label[0], route.label[1]],
                    "reversed": route.reversed,
                    "self_loop": route.self_loop,
                }
                for route in self.edges
            ],
        }


def check_graph(
    nodes: Iterable[NodeSpec], edges: Iterable[EdgeSpec]
) -> tuple[tuple[NodeSpec, ...], tuple[EdgeSpec, ...], dict[str, int]]:
    """Validate the input of a layout function; return tuples and ``{id: position}``."""
    node_tuple = tuple(nodes)
    edge_tuple = tuple(edges)
    index: dict[str, int] = {}
    for i, node in enumerate(node_tuple):
        if not isinstance(node, NodeSpec):
            raise LayoutError(f"nodes must be NodeSpec objects, got {node!r}")
        if node.id in index:
            raise LayoutError(f"duplicate node id {node.id!r}: node ids must be unique")
        index[node.id] = i
    for edge in edge_tuple:
        if not isinstance(edge, EdgeSpec):
            raise LayoutError(f"edges must be EdgeSpec objects, got {edge!r}")
        for end in (edge.source, edge.target):
            if end not in index:
                raise LayoutError(
                    f"edge {edge.source!r} -> {edge.target!r} names the unknown node {end!r}; "
                    "add a NodeSpec for it"
                )
    return node_tuple, edge_tuple, index


def check_direction(direction: str) -> None:
    """Raise :class:`LayoutError` for an unknown ``direction``."""
    if direction not in _DIRECTIONS:
        raise LayoutError(f"direction must be one of 'TB', 'LR', 'BT', 'RL', got {direction!r}")


def check_spacing(**values: float) -> None:
    """Raise :class:`LayoutError` unless every spacing is a finite number >= 0."""
    for name, value in values.items():
        if not _finite(value) or value < 0:
            raise LayoutError(f"{name} must be a finite number >= 0, got {value!r}")
