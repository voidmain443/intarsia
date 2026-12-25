"""Drawing object-centric directly-follows graphs."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Literal

from intarsia.core import humanize_duration, piece
from intarsia.layout import EdgeRoute, EdgeSpec, NodeBox, NodeSpec, layered
from intarsia.ocel._ocdfg import OCDFG, discover_ocdfg
from intarsia.ocel._ocel import OCEL
from intarsia.viz import (
    Arrow,
    CategoricalScale,
    Circle,
    Diagram,
    Element,
    Group,
    Path,
    Rect,
    RenderError,
    Scene,
    Text,
    Theme,
    WidthScale,
    bounds,
    categorical_legend,
    format_number,
    get_theme,
    measure_text,
    mix,
    readable_text_color,
    wrap_text,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["plot_ocdfg"]

_PADDING = 18.0
_DOT = 3.25  # radius of the object type dots inside an activity box
_METRICS = {
    "frequency": "how often objects take that step",
    "mean_duration": "mean time between the two events",
    "median_duration": "median time between the two events",
    "min_duration": "shortest time between the two events",
    "max_duration": "longest time between the two events",
}


@piece
def plot_ocdfg(
    source: OCDFG | OCEL,
    /,
    *,
    object_types: str | Collection[str] | None = None,
    metric: Literal[
        "frequency", "mean_duration", "median_duration", "min_duration", "max_duration"
    ] = "frequency",
    min_share: float = 0.0,
    edge_labels: bool = True,
    direction: Literal["TB", "LR", "BT", "RL"] = "TB",
    legend: bool = True,
    title: str | None = None,
    theme: str | Theme | None = None,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw an object-centric directly-follows graph.

    Every object type has its own color. The activities are shared: the number in a box counts
    events, and its dots show which types take part. An arrow belongs to one type; it leads from
    an activity to the next one *of the same object*. A filled tag marks where the objects of a
    type begin, an outlined tag where they end.

    Parameters
    ----------
    source
        An `OCDFG`, or an `OCEL` from which it is discovered.
    object_types
        Draw only these types.
    metric
        What the arrows are labeled with. Their thickness always shows the frequency.
    min_share
        Leave out arrows below this share of the most frequent arrow of their type, for
        example ``0.05``.
    edge_labels
        Write the values on the arrows.
    direction
        ``"TB"`` flows downward, ``"LR"`` to the right (also ``"BT"``, ``"RL"``).
    legend
        Explain colors and numbers below the graph.
    title
        Heading above the graph.
    theme
        A theme name (``"light"``, ``"dark"``, ``"paper"``) or `intarsia.viz.Theme`; the current
        theme by default.
    ax
        Draw into these matplotlib axes and return them instead of a diagram.

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram` (``to_svg()``, ``save("graph.png")``, shows itself in a
        notebook), or ``ax``.

    Notes
    -----
    Colors follow the sorted object types of ``source``, so a type keeps its color when
    ``object_types`` selects some of them. Types beyond the palette share a neutral color.

    Examples
    --------
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=20)
    >>> diagram = ocel | ia.ocel.plot_ocdfg(min_share=0.05)
    >>> diagram.to_svg().startswith("<svg")
    True
    """
    if direction not in ("TB", "LR", "BT", "RL"):
        raise RenderError(f"direction must be 'TB', 'LR', 'BT' or 'RL', got {direction!r}.")
    if metric not in _METRICS:
        raise RenderError(
            f"metric must be one of {', '.join(map(repr, _METRICS))}, got {metric!r}."
        )
    t = get_theme(theme)
    full = source if isinstance(source, OCDFG) else discover_ocdfg(source)
    graph = full
    if object_types is not None or min_share > 0:
        graph = full.filter(object_types=object_types, min_share=min_share)
    colors = CategoricalScale(full.object_types, colors=t.categorical, other=t.other)
    drawing, size = _draw(graph, colors, metric, edge_labels, direction, t)
    note = "Numbers in boxes: events."
    if edge_labels:
        note += f" On arrows: {_METRICS[metric]}."
    scene = _page(
        drawing,
        size,
        title,
        _legend(graph, colors, note, max(size[0], 320.0), t) if legend else None,
        t,
    )
    diagram = Diagram(scene)
    if ax is None:
        return diagram
    diagram.draw(ax)
    return ax


# ---------------------------------------------------------------------- the graph


def _draw(
    graph: OCDFG,
    colors: CategoricalScale,
    metric: str,
    edge_labels: bool,
    direction: Literal["TB", "LR", "BT", "RL"],
    t: Theme,
) -> tuple[list[Element], tuple[float, float]]:
    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    shapes: dict[str, Group] = {}
    looks: list[tuple[str, str, float, str]] = []  # type, tooltip, frequency, label

    for i, activity in enumerate(graph.activities):
        types = [name for name in graph.object_types if activity in graph.graphs[name].activities]
        shape, width, height = _activity(graph, activity, types, colors, t)
        nodes.append(NodeSpec(f"a{i}", width, height))
        shapes[f"a{i}"] = shape
    number = {activity: f"a{i}" for i, activity in enumerate(graph.activities)}

    def connect(a: str, b: str, name: str, freq: int, top: int, label: str, tip: str) -> None:
        width = height = 0.0
        if label:
            width, height = measure_text(label, size=t.small_font_size)
            width, height = width + 8, height + 2
        # Relative to the type, so that the main path of every type counts, not only that of
        # the most numerous one.
        edges.append(
            EdgeSpec(a, b, name, 1.0 + 9.0 * freq / top, label_width=width, label_height=height)
        )
        looks.append((name, tip, float(freq), label))

    for k, (name, dfg) in enumerate(graph.graphs.items()):
        starts, ends = dfg.start_activities, dfg.end_activities
        top = max([1, *dfg.edges.values(), *starts.values(), *ends.values()])
        for kind, counts in (("start", starts), ("end", ends)):
            if counts:
                shape, width, height = _tag(name, kind == "start", colors(name), t)
                # Not pinned to the first or last rank: a tag stays next to its activity.
                nodes.append(NodeSpec(f"{kind}{k}", width, height))
                shapes[f"{kind}{k}"] = shape
        show = edge_labels and metric == "frequency"
        for activity, freq in starts.items():
            text = format_number(freq) if show else ""
            tip = f"{name}: {freq:,} start with {activity}"
            connect(f"start{k}", number[activity], name, freq, top, text, tip)
        for (a, b), freq in dfg.edges.items():
            text = ""
            if show:
                text = format_number(freq)
            elif edge_labels and (a, b) in dfg.edge_metrics.get(metric, {}):
                text = humanize_duration(dfg.edge_metrics[metric][a, b])
            tip = f"{name}: {a} → {b}, {freq:,} times"
            connect(number[a], number[b], name, freq, top, text, tip)
        for activity, freq in ends.items():
            text = format_number(freq) if show else ""
            tip = f"{name}: {freq:,} end with {activity}"
            connect(number[activity], f"end{k}", name, freq, top, text, tip)

    layout = layered(nodes, edges, direction=direction, node_sep=26.0, rank_sep=30.0, margin=2.0)
    widths = WidthScale.from_values(
        [freq for _, _, freq, _ in looks] or [1.0], transform="sqrt", widths=(1.25, 4.5)
    )
    lines: list[tuple[float, Element]] = []
    chips: list[Element] = []
    for route, (name, tip, flow, label) in zip(layout.edges, looks, strict=True):
        lines.append((flow, _edge(route, colors(name), widths(flow), name, tip)))
        if label and route.label is not None:
            chips.append(_chip(route.label, label, colors(name), t))
    lines.sort(key=lambda pair: -pair[0])  # thin arrows on top of thick ones
    placed = [
        Group(shapes[key].children, translate=(box.x, box.y), title=shapes[key].title,
              classes=shapes[key].classes, data=shapes[key].data)
        for key, box in _boxes(layout.nodes)
    ]  # fmt: skip
    return [*(line for _, line in lines), *chips, *placed], (layout.width, layout.height)


def _boxes(nodes: object) -> list[tuple[str, NodeBox]]:
    return list(nodes.items())  # type: ignore[attr-defined]


def _activity(
    graph: OCDFG, activity: str, types: Sequence[str], colors: CategoricalScale, t: Theme
) -> tuple[Group, float, float]:
    """An activity box centered at the origin: label, number of events, one dot per type."""
    label = wrap_text(
        " ".join(activity.split()) or " ", 150.0, size=t.font_size, weight="bold", max_lines=2
    )
    count = format_number(graph.activity_counts[activity])
    label_width, label_height = measure_text(label, size=t.font_size, weight="bold")
    count_width, count_height = measure_text(count, size=t.small_font_size)
    pitch = 2 * _DOT + 3
    dots_width = pitch * len(types) + 4 if types else 0.0
    width = max(label_width, count_width + dots_width) + 24
    height = label_height + count_height + 14
    top = -height / 2 + 7
    line = top + label_height + count_height / 2
    left = -(count_width + dots_width) / 2
    children: list[Element] = [
        Rect(-width / 2, -height / 2, width, height, t.radius, fill=t.node_fill,
             stroke=t.node_stroke, stroke_width=t.node_stroke_width, shadow=t.shadow),
        Text(0, top, label, t.font_size, fill=t.ink, weight="bold", anchor="middle",
             baseline="top", font=t.font),
        *(
            Circle(left + _DOT + i * pitch, line, _DOT, fill=colors(name))
            for i, name in enumerate(types)
        ),
        Text(left + dots_width + count_width / 2, line, count, t.small_font_size, fill=t.muted,
             anchor="middle", baseline="middle", font=t.font),
    ]  # fmt: skip
    details = [f"{activity}: {graph.activity_counts[activity]:,} events"]
    for name in types:
        objects = graph.object_counts.get((name, activity))
        if objects is not None:
            details.append(f"{name}: {objects:,} objects")
    tip = "\n".join(details)
    group = Group(tuple(children), title=tip, classes=("activity",), data={"activity": activity})
    return group, width, height


def _tag(name: str, start: bool, color: str, t: Theme) -> tuple[Group, float, float]:
    """The tag where a type begins (filled) or ends (outlined)."""
    label = wrap_text(" ".join(name.split()) or " ", 120.0, size=t.small_font_size, max_lines=1)
    text_width, text_height = measure_text(label, size=t.small_font_size, weight="bold")
    width, height = text_width + 20, text_height + 7
    ink = readable_text_color(color) if start else t.ink
    children = (
        Rect(-width / 2, -height / 2, width, height, height / 2,
             fill=color if start else t.background, stroke=color, stroke_width=1.5),
        Text(0, 0, label, t.small_font_size, fill=ink, weight="bold", anchor="middle",
             baseline="middle", font=t.font),
    )  # fmt: skip
    word = "start" if start else "end"
    group = Group(children, title=f"{word} of {name}", classes=(word,), data={"object-type": name})
    return group, width, height


def _edge(route: EdgeRoute, color: str, width: float, name: str, tip: str) -> Group:
    line = Path.bezier(
        route.points,
        stroke=color,
        stroke_width=width,
        cap="round",
        end_arrow=Arrow("triangle", 0.82),
    )
    return Group((line,), title=tip, classes=("edge",), data={"object-type": name})


def _chip(at: tuple[float, float], text: str, color: str, t: Theme) -> Group:
    """An edge label on a patch of background, in a readable shade of its type's color."""
    x, y = at
    width, height = measure_text(text, size=t.small_font_size)
    width += 5
    return Group(
        (
            Rect(x - width / 2, y - height / 2, width, height, 3.0, fill=t.background),
            Text(x, y, text, t.small_font_size, fill=mix(color, t.ink, 0.5), anchor="middle",
                 baseline="middle", font=t.font),
        )
    )  # fmt: skip


# ---------------------------------------------------------------------- the page


def _legend(
    graph: OCDFG, colors: CategoricalScale, note: str, width: float, t: Theme
) -> Group | None:
    """Object types with their number of objects, and what the numbers mean."""
    if not graph.object_types:
        return None
    names = {
        name: f"{name} ({format_number(graph.n_objects[name])})" for name in graph.object_types
    }
    listed = [
        name for name in graph.object_types if name in colors.categories[: len(colors.colors)]
    ]
    scale = CategoricalScale(
        tuple(names[n] for n in listed),
        colors=tuple(colors(n) for n in listed) or t.categorical,
        other=t.other,
    )
    rest = len(names) - len(listed)
    entries = categorical_legend(
        scale, title="Object types", other=f"{rest} more types" if rest else None, theme=t
    )
    box = bounds(entries)
    bottom = box[3] if box is not None else 0.0
    text = wrap_text(note, width, size=t.small_font_size)
    return Group(
        (
            entries,
            Text(0, bottom + t.spacing, text, t.small_font_size, fill=t.muted, baseline="top",
                 font=t.font),
        )
    )  # fmt: skip


def _page(
    drawing: list[Element],
    size: tuple[float, float],
    title: str | None,
    legend: Group | None,
    t: Theme,
) -> Scene:
    blocks: list[Element] = []
    top = _PADDING
    inner = max(size[0], 1.0)
    if title:
        heading = wrap_text(title, max(inner, 260.0), size=t.title_font_size, weight="bold")
        width, height = measure_text(heading, size=t.title_font_size, weight="bold")
        blocks.append(
            Text(_PADDING, top, heading, t.title_font_size, fill=t.ink, weight="bold",
                 baseline="top", font=t.font)
        )  # fmt: skip
        inner = max(inner, width)
        top += height + t.spacing * 1.5
    box = bounds(legend) if legend is not None else None
    if box is not None:
        inner = max(inner, box[2])
    blocks.append(Group(tuple(drawing), translate=(_PADDING + (inner - size[0]) / 2, top)))
    bottom = top + max(size[1], 1.0)
    if legend is not None and box is not None:
        bottom += t.spacing * 2
        blocks.append(Group((legend,), translate=(_PADDING, bottom)))
        bottom += box[3]
    return Scene(
        inner + 2 * _PADDING,
        bottom + _PADDING,
        tuple(blocks),
        background=t.background,
        font=t.font,
        title=title or "Object-centric directly-follows graph",
    )
