"""Process trees: operators as circles, activities as boxes."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack, overload

from intarsia.layout import Direction, EdgeSpec, NodeSpec, tree
from intarsia.models import Operator, ProcessTree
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
    Meta,
    Path,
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

__all__ = ["process_tree"]

_OPERATOR = 28.0
_TAU = 14.0
_DIM = 0.25
_NAMES = {
    Operator.SEQUENCE: "sequence",
    Operator.XOR: "exclusive choice",
    Operator.PARALLEL: "parallel",
    Operator.LOOP: "loop",
}


def _symbol(operator: Operator, ink: str) -> list[Element]:
    """The operator's symbol, drawn as strokes so that it needs no special font."""
    w = 1.7
    if operator is Operator.SEQUENCE:
        return [
            Path.line(
                [(-6.5, 0), (6.5, 0)], stroke=ink, stroke_width=w, end_arrow=Arrow("vee", 0.6)
            )
        ]
    if operator is Operator.XOR:
        return [
            Path.line([(-4.6, -4.6), (4.6, 4.6)], stroke=ink, stroke_width=w, cap="round"),
            Path.line([(-4.6, 4.6), (4.6, -4.6)], stroke=ink, stroke_width=w, cap="round"),
        ]
    if operator is Operator.PARALLEL:
        return [
            Path.line([(-6, 0), (6, 0)], stroke=ink, stroke_width=w, cap="round"),
            Path.line([(0, -6), (0, 6)], stroke=ink, stroke_width=w, cap="round"),
        ]
    # loop: three quarters of a circle with an arrowhead
    r, k = 5.4, 5.4 * 0.5523
    arc = [
        (r, 0.0),
        (r, k),
        (k, r),
        (0.0, r),
        (-k, r),
        (-r, k),
        (-r, 0.0),
        (-r, -k),
        (-k, -r),
        (0.6, -r),
    ]
    return [Path.bezier(arc, stroke=ink, stroke_width=w, end_arrow=Arrow("vee", 0.6))]


class _ProcessTreeOptions(TypedDict, total=False):
    direction: Literal["TB", "LR", "BT", "RL"]
    node_values: Mapping[str, float] | None
    highlight: Collection[str] | None
    legend: bool
    value_title: str
    title: str | None
    theme: str | Theme | None
    max_nodes: int | None


class _ProcessTree(Protocol):
    """How ``process_tree`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self, subject: ProcessTree, /, *, ax: None = None, **options: Unpack[_ProcessTreeOptions]
    ) -> Diagram: ...
    @overload
    def __call__(
        self, subject: ProcessTree, /, *, ax: Axes, **options: Unpack[_ProcessTreeOptions]
    ) -> Axes: ...
    @overload
    def __call__(
        self, /, *, ax: None = None, **options: Unpack[_ProcessTreeOptions]
    ) -> Piece[ProcessTree, Diagram]: ...
    @overload
    def __call__(
        self, /, *, ax: Axes, **options: Unpack[_ProcessTreeOptions]
    ) -> Piece[ProcessTree, Axes]: ...


@diagram_piece(_ProcessTree)
def process_tree(
    model: ProcessTree,
    /,
    *,
    direction: Literal["TB", "LR", "BT", "RL"] = "TB",
    node_values: Mapping[str, float] | None = None,
    highlight: Collection[str] | None = None,
    legend: bool = True,
    value_title: str = "Value",
    title: str | None = None,
    theme: str | Theme | None = None,
    max_nodes: int | None = 300,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw a process tree: operators as circles, activities as boxes.

    The operator symbols are an arrow (sequence), a cross (exclusive choice), a plus
    (parallel) and a circular arrow (loop). Silent leaves are small and quiet.

    Parameters
    ----------
    model
        The process tree.
    direction
        ``"TB"`` puts the root at the top, ``"LR"`` at the left (also ``"BT"``, ``"RL"``).
    node_values
        Numbers per activity, shown as fill color of the leaves.
    highlight
        Activities to emphasize, together with the path from the root to them; the rest
        is dimmed.
    legend
        Explain the operator symbols (and the colors of ``node_values``) below the tree.
    value_title
        Heading of the color legend.
    title, theme, ax
        As in `process_map`.
    max_nodes
        Refuse to draw a tree with more nodes than this (``None``: no limit).

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram`, or ``ax``.

    Examples
    --------
    >>> import intarsia as ia
    >>> model = ia.seq("a", ia.xor("b", "c"), ia.loop("d", ia.tau()))
    >>> diagram = ia.plot.process_tree(model)
    >>> diagram.to_svg().count('class="leaf"')
    4
    """
    if not isinstance(model, ProcessTree):
        raise RenderError(f"process_tree() draws a ProcessTree, got {type(model).__name__}.")
    check_option(direction, ("TB", "LR", "BT", "RL"), "direction", "process_tree()")
    if max_nodes is not None and model.size > max_nodes:
        raise RenderError(
            f"process_tree(): {model.size} nodes are more than max_nodes={max_nodes}. Discover "
            "the tree from a filtered log or with a higher noise threshold, or pass "
            "max_nodes=None to draw everything."
        )
    t = get_theme(theme)
    with use_theme(t):
        return _tree(model, t, direction, node_values, highlight, legend, value_title, title, ax)


def _tree(
    model: ProcessTree,
    t: Theme,
    direction: Direction,
    node_values: Mapping[str, float] | None,
    highlight: Collection[str] | None,
    legend: bool,
    value_title: str,
    title: str | None,
    ax: Axes | None,
) -> Diagram | Axes:
    values = {str(k): float(v) for k, v in (node_values or {}).items()}
    activities = set(model.activities)
    for option, keys in (("node_values", values), ("highlight", highlight or ())):
        unknown = [k for k in keys if k not in activities]
        if unknown:
            raise RenderError(
                f"{option} names {unknown[0]!r}, which is not an activity of the tree."
            )
    scale = color_scale(list(values.values()), t.node_sequential, t.diverging)
    show = formatter_for("value", values.values())

    # number the nodes in pre-order; children keep their order
    nodes: list[ProcessTree] = []
    parent: list[int] = []
    stack: list[tuple[ProcessTree, int]] = [(model, -1)]
    while stack:
        node, above = stack.pop()
        index = len(nodes)
        nodes.append(node)
        parent.append(above)
        stack.extend((child, index) for child in reversed(node.children))
    lit = [True] * len(nodes)
    if highlight is not None:
        chosen = set(highlight)
        lit = [False] * len(nodes)
        for i, node in enumerate(nodes):
            if node.label in chosen:
                j = i
                while j >= 0 and not lit[j]:
                    lit[j] = True
                    j = parent[j]

    specs: list[NodeSpec] = []
    labels: dict[int, tuple[float, float, str]] = {}
    for i, node in enumerate(nodes):
        if node.operator is not None:
            specs.append(NodeSpec(f"n{i}", _OPERATOR, _OPERATOR, "ellipse"))
        elif node.label is None:
            specs.append(NodeSpec(f"n{i}", _TAU, _TAU))
        else:
            label = fit_label(node.label, size=t.font_size, max_width=120.0)
            width, height = measure_text(label, size=t.font_size)
            labels[i] = (max(width + 18.0, 34.0), height + 10.0, label)
            specs.append(NodeSpec(f"n{i}", labels[i][0], labels[i][1]))
    links = [(parent[i], i) for i in range(1, len(nodes))]
    layout = tree(
        specs,
        [EdgeSpec(f"n{a}", f"n{b}") for a, b in links],
        direction=direction,
        node_sep=14.0,
        rank_sep=30.0,
        margin=0.0,
    )
    line = mix(t.edge, t.background, 0.15)
    elements: list[Element] = []

    def name_of(node: ProcessTree) -> str:
        if node.operator is not None:
            return _NAMES[node.operator].capitalize()
        return node.label if node.label is not None else "silent"

    for (a, b), route in zip(links, layout.edges, strict=True):
        on = lit[a] and lit[b]
        elements.append(
            Group(
                (
                    Path.bezier(
                        route.points,
                        stroke=t.accent if on and highlight is not None else line,
                        stroke_width=1.6 if on and highlight is not None else t.edge_stroke_width,
                        cap="round",
                        opacity=1.0 if on else _DIM,
                    ),
                ),
                classes=("branch",),
                meta=Meta(
                    "edge",
                    source=f"n{a}",
                    target=f"n{b}",
                    label=f"{name_of(nodes[a])} \u2192 {name_of(nodes[b])}",
                ),
            )
        )
    for i, node in enumerate(nodes):
        box = layout.nodes[f"n{i}"]
        opacity = 1.0 if lit[i] else _DIM
        if node.operator is not None:
            shapes: list[Element] = [
                Circle(
                    0,
                    0,
                    _OPERATOR / 2 - 0.6,
                    fill=t.surface,
                    stroke=mix(t.ink, t.background, 0.4),
                    stroke_width=1.2,
                ),
                *_symbol(node.operator, t.ink),
            ]
            kind, tip = "operator", _NAMES[node.operator].capitalize()
        elif node.label is None:
            shapes = [
                Rect(
                    -_TAU / 2,
                    -_TAU / 2,
                    _TAU,
                    _TAU,
                    3.0,
                    fill=mix(t.silent, t.background, 0.82),
                    stroke=mix(t.silent, t.background, 0.55),
                    stroke_width=1.0,
                ),
                Text(
                    0,
                    0,
                    "τ",
                    t.small_font_size - 1,
                    fill=t.muted,
                    anchor="middle",
                    baseline="middle",
                    italic=True,
                ),
            ]
            kind, tip = "tau", "Silent step"
        else:
            width, height, label = labels[i]
            value = values.get(node.label)
            fill = scale(value) if scale is not None and value is not None else t.node_fill
            ink = readable_text_color(fill, dark=t.ink, light=t.background)
            picked = highlight is not None and node.label in set(highlight)
            shapes = [
                Rect(
                    -width / 2,
                    -height / 2,
                    width,
                    height,
                    min(t.radius, 6.0),
                    fill=fill,
                    stroke=t.accent if picked else mix(fill, t.ink, 0.3),
                    stroke_width=1.8 if picked else t.node_stroke_width,
                ),
                Text(0, 0, label, t.font_size, fill=ink, anchor="middle", baseline="middle"),
            ]
            kind = "leaf"
            tip = node.label + (f"\n{value_title}: {show(value)}" if value is not None else "")
        elements.append(
            Group(
                tuple(shapes),
                translate=(box.x, box.y),
                opacity=opacity,
                title=tip,
                classes=(kind,),
                data={"activity": node.label} if node.label else {},
                meta=tip_meta("node", tip, key=f"n{i}"),
            )
        )
    legends: list[Group] = []
    if legend:
        used = [op for op in _NAMES if any(node.operator is op for node in nodes)]
        if used:
            legends.append(_operator_legend(used, t))
        if scale is not None:
            legends.append(
                color_legend(scale, title=value_title, format=show, theme=t, length=130.0)
            )
    description = f"Process tree: {len(nodes)} nodes, {len(labels)} activities"
    return assemble(
        elements,
        (layout.width, layout.height),
        theme=t,
        title=title,
        legends=legends,
        description=description,
        ax=ax,
    )


def _operator_legend(operators: list[Operator], t: Theme) -> Group:
    """One row: each operator symbol with its name."""
    size = t.small_font_size
    parts: list[Element] = []
    x = 0.0
    for operator in operators:
        name = _NAMES[operator]
        parts.append(
            Group(
                (
                    Circle(
                        0,
                        0,
                        9.4,
                        fill=t.surface,
                        stroke=mix(t.ink, t.background, 0.4),
                        stroke_width=1.0,
                    ),
                    Group(tuple(_symbol(operator, t.ink)), translate=(0, 0)),
                ),
                translate=(x + 10, 10),
            )
        )
        parts.append(Text(x + 25, 10, name, size, fill=t.muted, baseline="middle"))
        x += 25 + measure_text(name, size=size).width + 16
    return Group(tuple(parts))
