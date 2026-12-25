"""Process maps: a directly-follows graph drawn as boxes and arrows."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack, overload

from intarsia.core import EventLog, OptionError, check_choice
from intarsia.core._lazy import resolve_feature
from intarsia.layout import Direction, EdgeSpec, Layout, NodeSpec, layered
from intarsia.models import DFG, HeuristicsNet
from intarsia.plot._common import (
    Formatter,
    assemble,
    check_option,
    chip,
    chip_size,
    diagram_piece,
    edge_path,
    fit_label,
    flow_legend,
    formatter_for,
    metric_rank,
    metric_title,
    signed,
    with_hint,
)
from intarsia.plot._order import order_from_graph, order_from_log
from intarsia.viz import (
    Circle,
    Diagram,
    DivergingScale,
    Element,
    Group,
    Meta,
    Rect,
    RenderError,
    SequentialScale,
    Text,
    Theme,
    WidthScale,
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

__all__ = ["process_map"]

Edge = tuple[str, str]
Highlight = Sequence[str] | Collection[str] | Collection[Edge]

START = "\x00start"
END = "\x00end"

_LABEL_WIDTH = 150.0
_PAD_X = 10.0
_PAD_Y = 5.0
_MARKER = 15.0
_DIM = 0.22
_LABEL_RUN = 26.0  # extra length reserved for an edge label in left-to-right maps


# ---------------------------------------------------------------------- styled graph


@dataclass(slots=True)
class NodeStyle:
    """How one node of a map is drawn."""

    label: str
    value: str | None = None
    fill: str = ""
    stroke: str = ""
    ink: str = ""
    muted: str = ""
    stroke_width: float = 0.0
    dash: tuple[float, ...] = ()
    opacity: float = 1.0
    tooltip: str = ""
    kind: Literal["activity", "start", "end"] = "activity"
    info: tuple[tuple[str, str], ...] = ()


@dataclass(slots=True)
class EdgeStyle:
    """How one edge of a map is drawn."""

    source: str
    target: str
    weight: float = 1.0
    width: float = 1.25
    color: str = ""
    label: str | None = None
    dash: tuple[float, ...] = ()
    opacity: float = 1.0
    tooltip: str = ""
    terminal: bool = False
    ink: str = ""
    info: tuple[tuple[str, str], ...] = ()


Overlay = Callable[["MapGeometry", tuple[float, float]], tuple[Sequence[Element], float]]
"""Adds elements below a laid-out map: returns them and the height they need."""


@dataclass(slots=True)
class MapGeometry:
    """The laid-out map: where everything is, for overlays such as animations."""

    layout: Layout
    node_ids: dict[str, str]
    elements: list[Element] = field(default_factory=list)


def _node_box(style: NodeStyle, theme: Theme) -> tuple[float, float, str]:
    """Width, height and wrapped label of an activity box."""
    label = fit_label(style.label, size=theme.font_size, bold=True, max_width=_LABEL_WIDTH)
    width, height = measure_text(label, size=theme.font_size, weight="bold")
    if style.value:
        value_width, value_height = measure_text(style.value, size=theme.small_font_size)
        width = max(width, value_width)
        height += value_height
    return max(width + 2 * _PAD_X, 52.0), height + 2 * _PAD_Y, label


def draw_map(
    nodes: Mapping[str, NodeStyle],
    edges: Sequence[EdgeStyle],
    *,
    theme: Theme,
    direction: Direction = "TB",
    quiet_back: bool = True,
    order: Mapping[str, float] | None = None,
) -> tuple[list[Element], tuple[float, float], MapGeometry]:
    """Lay out and draw a styled graph. Returns the elements, their extent and the geometry."""
    ids = {key: f"n{i}" for i, key in enumerate(nodes)}
    label_size = theme.small_font_size
    specs: list[NodeSpec] = []
    boxes: dict[str, tuple[float, float, str]] = {}
    for key, style in nodes.items():
        if style.kind == "activity":
            width, height, label = _node_box(style, theme)
            boxes[key] = (width, height, label)
            hint = None if order is None else order.get(key)
            specs.append(NodeSpec(ids[key], width, height, order=hint))
        else:
            pin = "min" if style.kind == "start" else "max"
            specs.append(NodeSpec(ids[key], _MARKER, _MARKER, "ellipse", pin))
    edge_specs: list[EdgeSpec] = []
    for i, edge in enumerate(edges):
        label_w, label_h = chip_size(edge.label, label_size) if edge.label else (0.0, 0.0)
        if edge.label and direction in ("LR", "RL"):
            # A label lies along its edge here: leave the edge room to bend on both sides.
            label_w += _LABEL_RUN
        edge_specs.append(
            EdgeSpec(
                ids[edge.source],
                ids[edge.target],
                key=str(i),
                weight=max(edge.weight, 0.0),
                label_width=label_w,
                label_height=label_h,
            )
        )
    layout = layered(
        specs,
        edge_specs,
        direction=direction,
        node_sep=18.0,
        rank_sep=22.0,
        edge_sep=8.0,
        margin=0.0,
    )

    below: list[Element] = []
    labels: list[Element] = []
    for edge, route in zip(edges, layout.edges, strict=True):
        back = quiet_back and route.reversed and not edge.terminal and not edge.dash
        parts: list[Element] = [
            edge_path(
                route,
                stroke=mix(edge.color, theme.background, 0.25) if back else edge.color,
                width=max(1.0, edge.width * 0.75) if back else edge.width,
                dash=edge.dash or ((5.0, 3.0) if back else ()),
            )
        ]
        classes = ("edge", "terminal") if edge.terminal else ("edge",)
        data = {
            "source": "" if edge.source == START else edge.source,
            "target": "" if edge.target == END else edge.target,
        }
        heading = (
            f"{nodes[edge.source].label} \u2192 {nodes[edge.target].label}"
            if not edge.terminal
            else f"Start \u2192 {nodes[edge.target].label}"
            if edge.source == START
            else f"{nodes[edge.source].label} \u2192 End"
        )
        below.append(
            Group(
                tuple(parts),
                opacity=edge.opacity,
                title=edge.tooltip or None,
                classes=classes,
                data=data,
                meta=Meta(
                    "edge",
                    source=ids[edge.source],
                    target=ids[edge.target],
                    label=heading,
                    info=edge.info,
                ),
            )
        )
        if edge.label and route.label is not None:
            labels.append(
                Group(
                    tuple(
                        chip(
                            route.label[0],
                            route.label[1],
                            edge.label,
                            size=label_size,
                            ink=edge.ink or theme.muted,
                            background=theme.background,
                        )
                    ),
                    opacity=max(edge.opacity, 0.45) if edge.opacity < 1 else 1.0,
                    classes=("edge-label",),
                    meta=Meta(
                        "label",
                        source=ids[edge.source],
                        target=ids[edge.target],
                        label=heading,
                        info=edge.info,
                    ),
                )
            )
    drawn: list[Element] = []
    for key, style in nodes.items():
        box = layout.nodes[ids[key]]
        if style.kind == "start":
            shapes: list[Element] = [Circle(0, 0, _MARKER / 2 - 1.5, fill=theme.start)]
        elif style.kind == "end":
            shapes = [
                Circle(0, 0, _MARKER / 2 - 0.75, stroke=theme.end, stroke_width=1.5),
                Circle(0, 0, _MARKER / 2 - 4.0, fill=theme.end),
            ]
        else:
            width, height, label = boxes[key]
            shapes = [
                Rect(
                    -width / 2,
                    -height / 2,
                    width,
                    height,
                    theme.radius,
                    fill=style.fill,
                    stroke=style.stroke,
                    stroke_width=style.stroke_width,
                    dash=style.dash,
                    shadow=theme.shadow if style.opacity >= 1 else None,
                )
            ]
            label_height = measure_text(label, size=theme.font_size, weight="bold").height
            top = -height / 2 + _PAD_Y
            if not style.value:
                top = -label_height / 2
            shapes.append(
                Text(
                    0,
                    top,
                    label,
                    theme.font_size,
                    fill=style.ink,
                    anchor="middle",
                    baseline="top",
                    weight="bold",
                )
            )
            if style.value:
                shapes.append(
                    Text(
                        0,
                        top + label_height,
                        style.value,
                        theme.small_font_size,
                        fill=style.muted,
                        anchor="middle",
                        baseline="top",
                    )
                )
        drawn.append(
            Group(
                tuple(shapes),
                translate=(box.x, box.y),
                opacity=style.opacity,
                title=style.tooltip or None,
                classes=("node", style.kind),
                data={"activity": style.label} if style.kind == "activity" else {},
                meta=Meta(
                    "node",
                    key=ids[key],
                    label=style.label if style.kind == "activity" else style.tooltip,
                    info=style.info,
                ),
            )
        )
    elements = [*below, *drawn, *labels]
    return elements, (layout.width, layout.height), MapGeometry(layout, ids, elements)


# ---------------------------------------------------------------------- the model as data


@dataclass(slots=True)
class MapData:
    """A directly-follows graph and its metric layers, whatever it came from."""

    activities: tuple[str, ...]
    counts: dict[str, float]
    edges: dict[Edge, float]
    starts: dict[str, float]
    ends: dict[str, float]
    node_layers: dict[str, Mapping[str, float]]
    edge_layers: dict[str, Mapping[Edge, float]]
    order: dict[str, float] | None = None


def as_map_data(obj: object, function: str) -> MapData:
    """The parts of a DFG or heuristics net that a map draws."""
    if isinstance(obj, DFG):
        return MapData(
            obj.activities,
            {a: float(c) for a, c in obj.activity_counts.items()},
            {e: float(c) for e, c in obj.edges.items()},
            {a: float(c) for a, c in obj.start_activities.items()},
            {a: float(c) for a, c in obj.end_activities.items()},
            dict(obj.node_metrics),
            dict(obj.edge_metrics),
        )
    if isinstance(obj, HeuristicsNet):
        return MapData(
            obj.activities,
            {a: float(c) for a, c in obj.activity_counts.items()},
            {e: float(v.frequency) for e, v in obj.edges.items()},
            {a: float(c) for a, c in obj.start_activities.items()},
            {a: float(c) for a, c in obj.end_activities.items()},
            {},
            {"dependency": {e: float(v.dependency) for e, v in obj.edges.items()}},
        )
    raise RenderError(
        f"{function}() draws an EventLog, a DFG or a HeuristicsNet, got {type(obj).__name__}."
    )


def _from_log(log: EventLog, activities: float, paths: float, metrics: Collection[str]) -> DFG:
    if activities < 1.0 or paths < 1.0:
        simplify = resolve_feature(
            "intarsia.discover", "process_map", purpose="process_map(activities=..., paths=...)"
        )
        graph: DFG = simplify(log, activities=activities, paths=paths)
        if any(name.endswith("_duration") for name in metrics):
            # How long an activity takes does not depend on which paths were kept.
            for name, layer in DFG.from_log(log).node_metrics.items():
                if name.endswith("_service_time") and name not in graph.node_metrics:
                    kept = {a: v for a, v in layer.items() if a in graph.activities}
                    graph = graph.with_node_metric(name, kept)
        return graph
    if "case_frequency" in metrics:
        discover = resolve_feature(
            "intarsia.discover", "dfg", purpose='process_map(metric="case_frequency")'
        )
        counted: DFG = discover(log, case_frequency=True)
        return counted
    return DFG.from_log(log)


def process_order(data: MapData, log: EventLog | None = None) -> dict[str, float] | None:
    """Where every activity sits in the process: from the log if there is one, else the graph."""
    if log is not None and len(data.activities) <= 250:
        order = order_from_log(log, data.activities)
        if all(name in order for name in data.activities):
            return order
    return order_from_graph(data.activities, data.edges, data.starts, data.ends)


def check_size(n: int, max_nodes: int | None, function: str) -> None:
    """Refuse to draw an unreadable hairball, and say what to do instead."""
    if max_nodes is not None and n > max_nodes:
        raise RenderError(
            f"{function}(): {n} activities are more than max_nodes={max_nodes}; the map would "
            "be unreadable. Simplify it, for example process_map(log, activities=0.3, "
            "paths=0.2) or intarsia.discover.process_map(log, activities=..., paths=...), filter "
            "the log first, or pass max_nodes=None to draw everything."
        )


# ---------------------------------------------------------------------- scales


def _finite(values: Collection[float]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def color_scale(
    values: Collection[float],
    colors: tuple[str, ...],
    diverging: tuple[str, ...],
    *,
    transform: Literal["linear", "sqrt"] = "linear",
) -> SequentialScale | None:
    """A sequential scale from zero, or a diverging one around zero for signed values."""
    finite = _finite(values)
    if not finite:
        return None
    lo, hi = min(finite), max(finite)
    if lo < 0:
        reach = max(abs(lo), abs(hi))
        return DivergingScale((-reach, reach), center=0.0, colors=diverging)
    return SequentialScale((0.0, hi if hi > 0 else 1.0), transform=transform, colors=colors)


def is_count_like(metric: str) -> bool:
    """Whether a metric counts things (and so deserves a square-root scale)."""
    return "frequency" in metric or "count" in metric


def resolve_highlight(
    highlight: Highlight | None, activities: Collection[str], edges: Collection[Edge]
) -> tuple[set[str], set[Edge]] | None:
    """Activities and edges to emphasize.

    A list or tuple of activities is a variant (its activities and the steps between
    them), a set of activities selects them and the edges among them, and a collection of
    ``(source, target)`` pairs selects those edges and their ends.
    """
    if highlight is None:
        return None
    if isinstance(highlight, str):
        highlight = [highlight]
    items = list(highlight)
    known = set(activities)
    if all(isinstance(item, str) for item in items):
        names = [str(item) for item in items]
        unknown = [name for name in names if name not in known]
        if unknown:
            raise RenderError(
                f"highlight names {unknown[0]!r}, which is not an activity of this map. "
                f"Activities: {', '.join(sorted(known)[:12])}{', ...' if len(known) > 12 else ''}."
            )
        if isinstance(highlight, list | tuple):
            path = set(itertools.pairwise(names))
            path |= {(START, names[0]), (names[-1], END)} if names else set()
            return set(names), path
        chosen = set(names)
        return chosen, {e for e in edges if e[0] in chosen and e[1] in chosen}
    if all(isinstance(item, tuple) and len(item) == 2 for item in items):
        pairs = {(str(a), str(b)) for a, b in items}
        return {a for pair in pairs for a in pair}, pairs
    raise RenderError(
        "highlight must be a variant (a list of activities), a set of activities or a "
        f"collection of (source, target) edges, got {highlight!r}."
    )


# ---------------------------------------------------------------------- process_map


class _ProcessMapOptions(TypedDict, total=False):
    metric: str
    node_metric: str | None
    edge_metric: str | None
    activities: float
    paths: float
    direction: Literal["TB", "LR", "BT", "RL"]
    edge_labels: bool
    highlight: Highlight | None
    legend: bool
    title: str | None
    theme: str | Theme | None
    format: Callable[[float], str] | None
    max_nodes: int | None


class _ProcessMap(Protocol):
    """How ``process_map`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self,
        subject: EventLog | DFG | HeuristicsNet,
        /,
        *,
        ax: None = None,
        **options: Unpack[_ProcessMapOptions],
    ) -> Diagram: ...
    @overload
    def __call__(
        self,
        subject: EventLog | DFG | HeuristicsNet,
        /,
        *,
        ax: Axes,
        **options: Unpack[_ProcessMapOptions],
    ) -> Axes: ...
    @overload
    def __call__(
        self, /, *, ax: None = None, **options: Unpack[_ProcessMapOptions]
    ) -> Piece[EventLog | DFG | HeuristicsNet, Diagram]: ...
    @overload
    def __call__(
        self, /, *, ax: Axes, **options: Unpack[_ProcessMapOptions]
    ) -> Piece[EventLog | DFG | HeuristicsNet, Axes]: ...


@diagram_piece(_ProcessMap)
def process_map(
    obj: EventLog | DFG | HeuristicsNet,
    /,
    *,
    metric: str = "frequency",
    node_metric: str | None = None,
    edge_metric: str | None = None,
    activities: float = 1.0,
    paths: float = 1.0,
    direction: Literal["TB", "LR", "BT", "RL"] = "TB",
    edge_labels: bool = True,
    highlight: Highlight | None = None,
    legend: bool = True,
    title: str | None = None,
    theme: str | Theme | None = None,
    format: Callable[[float], str] | None = None,
    max_nodes: int | None = 60,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw a process map: activities as boxes, directly-follows steps as arrows.

    The picture needs neither Graphviz nor matplotlib. Activities are shaded by how often
    they occur, arrows are as thick as the flow they carry, the heaviest path runs
    straight from the start marker to the end marker, and rework loops curve back.

    Parameters
    ----------
    obj
        An event log (its directly-follows graph is computed), a `DFG` or a
        `HeuristicsNet`.
    metric
        What the map shows, on activities and on arrows alike: ``"frequency"``,
        ``"case_frequency"`` (in how many cases; for a log it is computed on demand),
        ``"mean_duration"`` / ``"median_duration"`` / ``"min_duration"`` /
        ``"max_duration"``, ``"dependency"`` for a heuristics net, or the name of any
        metric layer of the DFG. Where activities have no such layer (dependency) they
        keep their frequency and a plain fill. Layers with negative values get a
        diverging color scale.

        A duration colors the arrows by the *time between two activities*: from the
        completion of one to the start of the next. When the log has start timestamps
        the boxes are colored by the matching *service time* (``"mean_service_time"``
        for ``"mean_duration"``), the time the activity itself takes, and the two
        legends say which is which. Without start timestamps the boxes stay plain.
    node_metric, edge_metric
        Different metrics for the activities and for the arrows; each defaults to
        ``metric``.
    activities, paths
        For a log only: keep this share of the most frequent activities and paths, as
        ``intarsia.discover.process_map`` does. ``1.0`` keeps everything.
    direction
        ``"TB"`` flows downward, ``"LR"`` to the right (also ``"BT"``, ``"RL"``).
    edge_labels
        Write the value on every arrow.
    highlight
        Emphasize a part and dim the rest: a variant (list of activities in order), a set
        of activities, or a collection of ``(source, target)`` edges.
    legend
        Explain colors and widths below the map.
    title
        Heading above the map.
    theme
        A theme name (``"light"``, ``"dark"``, ``"paper"``) or `intarsia.viz.Theme`; the
        current theme by default.
    format
        Turns a value into its label. By default counts get thousands separators and
        durations read like ``"2h 5m"``.
    max_nodes
        Refuse to draw more activities than this (``None``: no limit). The error says how
        to simplify.
    ax
        Draw into these matplotlib axes and return them instead of a diagram.

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram` (``to_svg()``, ``save("map.png")``, shows itself in a
        notebook), or ``ax``.

    Notes
    -----
    Arrow width always shows frequency, because that is what "how much flows here" means.
    With another edge metric the arrow *color* shows the metric, so a rare but slow step is
    thin and dark.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> diagram = ia.plot.process_map(log)
    >>> diagram.to_svg().startswith("<svg")
    True
    >>> ia.plot.process_map(log, direction="LR", edge_labels=False).width > diagram.width
    True
    >>> lazy = ia.plot.process_map(metric="frequency", highlight=["a", "e", "d"])
    >>> type(log | lazy).__name__
    'Diagram'
    """
    check_option(direction, ("TB", "LR", "BT", "RL"), "direction", "process_map()")
    given = (("metric", metric), ("node_metric", node_metric), ("edge_metric", edge_metric))
    edge_metric = edge_metric or metric
    source = obj if isinstance(obj, EventLog) else None
    if isinstance(obj, EventLog):
        obj = _from_log(obj, activities, paths, {node_metric or metric, edge_metric})
    elif activities < 1.0 or paths < 1.0:
        raise RenderError(
            "activities= and paths= simplify an event log. For a DFG, simplify before "
            "building it: intarsia.discover.process_map(log, activities=..., paths=...)."
        )
    data = as_map_data(obj, "process_map")
    for option, value in given:
        if value is not None:
            _check_metric(data, value, option)
    if node_metric is None:
        # Time on an arrow is the wait between two activities; the time an activity
        # itself takes is its service time, known when the log has start timestamps.
        service = metric.removesuffix("_duration") + "_service_time"
        timed = metric.endswith("_duration") and service in data.node_layers
        node_metric = service if timed else metric
    data.order = process_order(data, source)
    check_size(len(data.activities), max_nodes, "process_map")
    t = get_theme(theme)
    with use_theme(t):
        return _process_map(
            data,
            t,
            node_metric,
            edge_metric,
            direction,
            edge_labels,
            highlight,
            legend,
            title,
            format,
            ax,
        )


def _check_metric(data: MapData, name: str, option: str = "metric") -> None:
    """Raise `intarsia.OptionError` unless the map has a metric of this name."""
    if name == "frequency" or name in data.node_layers or name in data.edge_layers:
        return
    layers = sorted({*data.node_layers, *data.edge_layers})
    try:
        check_choice(name, ["frequency", *layers], option, where="process_map()")
    except OptionError as error:
        raise with_hint(
            error,
            "Durations need a log with timestamps; other layers are added with "
            "DFG.with_edge_metric() / with_node_metric().",
        ) from None


def _process_map(
    data: MapData,
    t: Theme,
    node_metric: str,
    edge_metric: str,
    direction: Direction,
    edge_labels: bool,
    highlight: Highlight | None,
    legend: bool,
    title: str | None,
    format: Formatter | None,
    ax: Axes | None,
    overlay: Overlay | None = None,
    extra_legends: Sequence[Group] = (),
) -> Diagram | Axes:
    if not data.activities:
        note = Text(0, 0, "No activities to draw", t.font_size, fill=t.muted, baseline="top")
        width, height = measure_text("No activities to draw", size=t.font_size)
        return assemble([note], (width, height), theme=t, title=title, ax=ax)

    # ---- values: a layer that exists only for edges leaves the activities plain
    _check_metric(data, node_metric)
    _check_metric(data, edge_metric)
    node_values: Mapping[str, float] | None
    if node_metric == "frequency":
        node_values = data.counts
    else:
        node_values = data.node_layers.get(node_metric)
    edge_values: Mapping[Edge, float]
    if edge_metric == "frequency" or edge_metric not in data.edge_layers:
        edge_values, edge_metric = data.edges, "frequency"
    else:
        edge_values = data.edge_layers[edge_metric]
    shown_node_metric = node_metric if node_values is not None else "frequency"
    node_numbers = node_values if node_values is not None else data.counts
    node_format = format or formatter_for(shown_node_metric, node_numbers.values())
    edge_format = format or formatter_for(edge_metric, edge_values.values())
    if any(v < 0 for v in _finite(list(node_numbers.values()))) and format is None:
        node_format = signed(node_format)
    if any(v < 0 for v in _finite(list(edge_values.values()))) and format is None:
        edge_format = signed(edge_format)

    # ---- scales
    node_scale = (
        color_scale(
            list(node_values.values()),
            t.node_sequential,
            t.diverging,
            transform="sqrt" if is_count_like(node_metric) else "linear",
        )
        if node_values is not None
        else None
    )
    flow = _finite(list(data.edges.values()))
    width_scale = WidthScale((0.0, max(flow, default=1.0) or 1.0), transform="sqrt")
    quiet, strong = mix(t.edge, t.background, 0.15), mix(t.edge, t.ink, 0.6)
    if edge_metric == "frequency":
        edge_scale = color_scale(
            list(edge_values.values()), (quiet, strong), t.diverging, transform="sqrt"
        )
    else:
        edge_scale = color_scale(
            list(edge_values.values()),
            (mix(t.edge, t.background, 0.3), *t.sequential[2:]),
            t.diverging,
            transform="sqrt" if is_count_like(edge_metric) else "linear",
        )

    chosen = resolve_highlight(highlight, data.activities, data.edges)
    count_format = format or formatter_for("frequency")
    node_formats = {
        name: format or formatter_for(name, layer.values())
        for name, layer in sorted(data.node_layers.items(), key=lambda item: metric_rank(item[0]))
    }
    edge_formats = {
        name: format or formatter_for(name, layer.values())
        for name, layer in sorted(data.edge_layers.items(), key=lambda item: metric_rank(item[0]))
    }

    def node_info(activity: str) -> tuple[tuple[str, str], ...]:
        rows = [("Frequency", count_format(data.counts.get(activity, 0.0)))]
        for name, shape in node_formats.items():
            number = float(data.node_layers[name].get(activity, math.nan))
            if math.isfinite(number):
                rows.append((metric_title(name), shape(number)))
        if activity in data.starts:
            rows.append(("Cases starting here", count_format(data.starts[activity])))
        if activity in data.ends:
            rows.append(("Cases ending here", count_format(data.ends[activity])))
        return tuple(rows)

    def edge_info(edge: Edge) -> tuple[tuple[str, str], ...]:
        rows = [("Frequency", count_format(data.edges.get(edge, 0.0)))]
        for name, shape in edge_formats.items():
            number = float(data.edge_layers[name].get(edge, math.nan))
            if math.isfinite(number):
                rows.append((metric_title(name), shape(number)))
        return tuple(rows)

    # ---- styles
    nodes: dict[str, NodeStyle] = {}
    if data.starts:
        nodes[START] = NodeStyle("start", kind="start", tooltip="Start")
    for activity in data.activities:
        value = float(node_numbers.get(activity, math.nan))
        text = None if value != value else node_format(value)
        fill = t.node_fill
        if node_scale is not None:
            raw = (
                float(node_values.get(activity, math.nan)) if node_values is not None else math.nan
            )
            fill = mix(t.other, t.background, 0.6) if raw != raw else node_scale(raw)
        diverging = isinstance(node_scale, DivergingScale)
        ink = readable_text_color(fill, dark=t.ink, light=t.background) if diverging else t.ink
        style = NodeStyle(
            activity,
            text,
            fill=fill,
            stroke=mix(fill, t.ink, 0.28) if node_scale is not None else t.node_stroke,
            ink=ink,
            muted=mix(ink, fill, 0.32),
            stroke_width=t.node_stroke_width,
            tooltip=f"{activity}\n{metric_title(shown_node_metric)}: {text or '–'}",
            info=node_info(activity),
        )
        if chosen is not None:
            if activity in chosen[0]:
                style.stroke, style.stroke_width = t.accent, 1.8
            else:
                style.opacity = _DIM
        nodes[activity] = style
    if data.ends:
        nodes[END] = NodeStyle("end", kind="end", tooltip="End")

    edges: list[EdgeStyle] = []
    light = mix(t.edge, t.background, 0.35)

    def terminal(source: str, target: str, count: float) -> None:
        label = format(count) if format else formatter_for("frequency")(count)
        style = EdgeStyle(
            source,
            target,
            weight=count,
            width=1.0,
            color=light,
            label=label if edge_labels else None,
            terminal=True,
            ink=mix(t.muted, t.background, 0.25),
            tooltip=f"{'Starts' if source == START else 'Ends'} here: {label}",
            info=(("Cases", label),),
        )
        if chosen is not None:
            if (source, target) in chosen[1]:
                style.color = t.accent
            else:
                style.opacity = _DIM
        edges.append(style)

    for activity, count in data.starts.items():
        if activity in nodes:
            terminal(START, activity, count)
    for (a, b), frequency in data.edges.items():
        value = float(edge_values.get((a, b), math.nan))
        text = None if value != value else edge_format(value)
        color = t.other if value != value or edge_scale is None else edge_scale(value)
        arrow = EdgeStyle(
            a,
            b,
            weight=frequency,
            width=width_scale(frequency),
            color=color,
            label=text if edge_labels else None,
            tooltip=f"{a} → {b}\n{metric_title(edge_metric)}: {text or '–'}",
            info=edge_info((a, b)),
        )
        if chosen is not None:
            if (a, b) in chosen[1]:
                arrow.color, arrow.ink = t.accent, t.ink
            else:
                arrow.opacity = _DIM
        edges.append(arrow)
    for activity, count in data.ends.items():
        if activity in nodes:
            terminal(activity, END, count)

    elements, size, geometry = draw_map(
        nodes, edges, theme=t, direction=direction, order=data.order
    )
    if overlay is not None:
        more, extra_height = overlay(geometry, size)
        elements = [*elements, *more]
        geometry.elements = elements
        size = (size[0], size[1] + extra_height)

    legends: list[Group] = []
    if legend:
        if node_scale is not None:
            legends.append(
                color_legend(
                    node_scale,
                    title=f"{metric_title(node_metric)} (activities)",
                    format=node_format,
                    integer=is_count_like(node_metric),
                    theme=t,
                    length=130.0,
                )
            )
        if edge_metric != "frequency" and edge_scale is not None:
            legends.append(
                color_legend(
                    edge_scale,
                    title=f"{metric_title(edge_metric)} (arrows)",
                    format=edge_format,
                    integer=is_count_like(edge_metric),
                    theme=t,
                    length=130.0,
                )
            )
        widths = flow_legend(
            width_scale,
            flow,
            title="Frequency (arrows)",
            format=format or formatter_for("frequency"),
            theme=t,
        )
        if widths is not None:
            legends.append(widths)
    legends.extend(extra_legends)
    description = f"Process map: {len(data.activities)} activities, {len(data.edges)} edges"
    return assemble(
        elements, size, theme=t, title=title, legends=legends, description=description, ax=ax
    )
