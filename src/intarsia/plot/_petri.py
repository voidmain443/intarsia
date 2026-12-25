"""Petri nets: places, transitions, tokens."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, Unpack, overload

from intarsia.layout import Direction, EdgeSpec, NodeSpec, layered
from intarsia.models import Marking, PetriNet, Place, Transition
from intarsia.plot._common import (
    assemble,
    check_option,
    chip,
    chip_size,
    diagram_piece,
    edge_path,
    fit_label,
    formatter_for,
    tip_meta,
)
from intarsia.plot._map import color_scale
from intarsia.viz import (
    Circle,
    Diagram,
    Element,
    Group,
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

__all__ = ["petri_net"]

Key = str | Place | Transition
_PLACE = 26.0
_SLIM = 9.0
_TALL = 30.0
_DIM = 0.25


def _resolve(net: PetriNet, mapping: Mapping[Any, Any] | None, option: str) -> dict[str, Any]:
    """Values by node name; keys may be nodes, node names or transition labels."""
    if mapping is None:
        return {}
    names = {p.name for p in net.places} | {t.name for t in net.transitions}
    by_label: dict[str, list[str]] = {}
    for transition in net.transitions:
        if transition.label is not None:
            by_label.setdefault(transition.label, []).append(transition.name)
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = key if isinstance(key, str) else getattr(key, "name", None)
        if name in names:
            out[name] = value
        elif name in by_label:
            for target in by_label[name]:
                out[target] = value
        else:
            raise RenderError(
                f"{option} names {key!r}, which is neither a node nor a transition label of "
                "this net."
            )
    return out


class _PetriNetOptions(TypedDict, total=False):
    marking: Marking | Mapping[Any, int] | None
    direction: Literal["LR", "TB", "RL", "BT"]
    node_values: Mapping[Key, float] | None
    node_labels: Mapping[Key, str] | None
    highlight: Collection[Key] | None
    place_labels: bool
    legend: bool
    value_title: str
    title: str | None
    theme: str | Theme | None
    max_nodes: int | None


class _PetriNet(Protocol):
    """How ``petri_net`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self, subject: PetriNet, /, *, ax: None = None, **options: Unpack[_PetriNetOptions]
    ) -> Diagram: ...
    @overload
    def __call__(
        self, subject: PetriNet, /, *, ax: Axes, **options: Unpack[_PetriNetOptions]
    ) -> Axes: ...
    @overload
    def __call__(
        self, /, *, ax: None = None, **options: Unpack[_PetriNetOptions]
    ) -> Piece[PetriNet, Diagram]: ...
    @overload
    def __call__(
        self, /, *, ax: Axes, **options: Unpack[_PetriNetOptions]
    ) -> Piece[PetriNet, Axes]: ...


@diagram_piece(_PetriNet)
def petri_net(
    net: PetriNet,
    /,
    *,
    marking: Marking | Mapping[Any, int] | None = None,
    direction: Literal["LR", "TB", "RL", "BT"] = "LR",
    node_values: Mapping[Key, float] | None = None,
    node_labels: Mapping[Key, str] | None = None,
    highlight: Collection[Key] | None = None,
    place_labels: bool = False,
    legend: bool = True,
    value_title: str = "Value",
    title: str | None = None,
    theme: str | Theme | None = None,
    max_nodes: int | None = 150,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw a Petri net: places as circles, transitions as boxes, tokens as dots.

    Silent transitions are slim dark bars. Places of the initial marking have a green
    outline, places of the final marking a red double ring. Arc weights above one are
    written on the arc.

    Parameters
    ----------
    net
        The net.
    marking
        The marking whose tokens are drawn; the initial marking by default.
    direction
        ``"LR"`` flows to the right, ``"TB"`` downward (also ``"RL"``, ``"BT"``).
    node_values
        Numbers for places or transitions, shown as fill color: for example how often a
        transition fired, or how many tokens were missing. Keys are nodes, node names or
        transition labels.
    node_labels
        An extra line of text for places or transitions, keyed like ``node_values``.
    highlight
        Nodes to emphasize; everything else is dimmed.
    place_labels
        Write the name under every place.
    legend, value_title
        Show a color legend for ``node_values``, under this heading.
    title, theme, ax
        As in `process_map`.
    max_nodes
        Refuse to draw more places and transitions than this (``None``: no limit).

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram`, or ``ax``.

    Examples
    --------
    >>> import intarsia as ia
    >>> net = ia.PetriNet()
    >>> _ = net.add_place("start"), net.add_place("end"), net.add_transition("t", label="ship")
    >>> net.add_arc("start", "t")
    >>> net.add_arc("t", "end")
    >>> net.initial_marking, net.final_marking = {"start": 1}, {"end": 1}
    >>> diagram = ia.plot.petri_net(net, node_values={"ship": 12})
    >>> diagram.to_svg().count("<circle") >= 2
    True
    """
    if not isinstance(net, PetriNet):
        raise RenderError(f"petri_net() draws a PetriNet, got {type(net).__name__}.")
    check_option(direction, ("LR", "TB", "RL", "BT"), "direction", "petri_net()")
    n = len(net.places) + len(net.transitions)
    if max_nodes is not None and n > max_nodes:
        raise RenderError(
            f"petri_net(): {n} places and transitions are more than max_nodes={max_nodes}. "
            "Reduce the net (intarsia.convert.reduce_petri), discover it from a filtered log, "
            "or pass max_nodes=None to draw everything."
        )
    t = get_theme(theme)
    with use_theme(t):
        return _petri(
            net,
            t,
            marking,
            direction,
            node_values,
            node_labels,
            highlight,
            place_labels,
            legend,
            value_title,
            title,
            ax,
        )


def _process_order(arcs: list[tuple[str, str]], starts: list[str]) -> dict[str, float]:
    """Where every place and transition sits in the process: its distance from the start.

    The number of arcs on the shortest way from the initial places. With these hints the
    layout turns only the arcs that lead back to something nearer to the start (a loop),
    instead of whichever arc happens to close a cycle; a branch that runs in parallel to
    the loop keeps its place among the steps it is concurrent with. (A walk weighted by
    frequency, as for process maps, would read a parallel split as a choice.)
    """
    after: dict[str, list[str]] = {}
    for source, target in arcs:
        after.setdefault(source, []).append(target)
    distance = dict.fromkeys(starts, 0.0)
    queue = list(starts)
    for name in queue:
        for target in after.get(name, ()):
            if target not in distance:
                distance[target] = distance[name] + 1.0
                queue.append(target)
    return distance


def _tokens(count: int, t: Theme, ink: str) -> list[Element]:
    if count <= 0:
        return []
    r = 2.6
    spots = {
        1: [(0.0, 0.0)],
        2: [(-4.2, 0.0), (4.2, 0.0)],
        3: [(-4.2, 3.4), (4.2, 3.4), (0.0, -3.9)],
        4: [(-4.2, -4.2), (4.2, -4.2), (-4.2, 4.2), (4.2, 4.2)],
    }.get(count)
    if spots is None:
        return [
            Text(
                0,
                0,
                str(count),
                t.small_font_size,
                fill=ink,
                anchor="middle",
                baseline="middle",
                weight="bold",
            )
        ]
    return [Circle(x, y, r, fill=ink) for x, y in spots]


def _petri(
    net: PetriNet,
    t: Theme,
    marking: Marking | Mapping[Any, int] | None,
    direction: Direction,
    node_values: Mapping[Key, float] | None,
    node_labels: Mapping[Key, str] | None,
    highlight: Collection[Key] | None,
    place_labels: bool,
    legend: bool,
    value_title: str,
    title: str | None,
    ax: Axes | None,
) -> Diagram | Axes:
    if not net.places and not net.transitions:
        message = "Empty Petri net"
        extent = measure_text(message, size=t.font_size)
        empty = Text(0, 0, message, t.font_size, fill=t.muted, baseline="top")
        return assemble([empty], (extent.width, extent.height), theme=t, title=title, ax=ax)
    shown = net.initial_marking if marking is None else Marking(marking)
    tokens = {place.name: count for place, count in shown.items()}
    initial = {place.name for place in net.initial_marking}
    final = {place.name for place in net.final_marking}
    values = {k: float(v) for k, v in _resolve(net, node_values, "node_values").items()}
    extra = {k: str(v) for k, v in _resolve(net, node_labels, "node_labels").items()}
    chosen = (
        None
        if highlight is None
        else set(_resolve(net, dict.fromkeys(highlight, True), "highlight"))
    )
    scale = color_scale(list(values.values()), t.node_sequential, t.diverging)
    show = formatter_for("value", values.values())
    horizontal = direction in ("LR", "RL")
    small = t.small_font_size

    specs: list[NodeSpec] = []
    boxes: dict[str, tuple[float, float, str]] = {}
    arcs = net.arcs
    sources = {s.name for s, _ in arcs}
    targets = {x.name for _, x in arcs}
    hints = _process_order(
        [(a.name, b.name) for a, b in arcs],
        [n for n in (place.name for place in net.places) if n in initial]
        or [place.name for place in net.places if place.name not in targets],
    )
    for place in net.places:
        pin = None
        if place.name in initial and place.name not in targets:
            pin = "min"
        elif place.name in final and place.name not in sources:
            pin = "max"
        specs.append(
            NodeSpec(place.name, _PLACE, _PLACE, "ellipse", pin, order=hints.get(place.name))
        )
    for transition in net.transitions:
        note = extra.get(transition.name)
        if transition.is_silent and not note:
            width, height = (_SLIM, _TALL) if horizontal else (_TALL, _SLIM)
            boxes[transition.name] = (width, height, "")
        else:
            label = fit_label(transition.label or "τ", size=t.font_size, max_width=130.0)
            if note:
                label += "\n" + fit_label(note, size=small, max_width=130.0, max_lines=1)
            lines = label.split("\n")
            n_main = len(lines) - (1 if note else 0)
            width = max(measure_text(line, size=t.font_size).width for line in lines[:n_main])
            height = measure_text("\n".join(lines[:n_main]), size=t.font_size).height
            if note:
                size = measure_text(lines[-1], size=small)
                width, height = max(width, size.width), height + size.height
            boxes[transition.name] = (max(width + 18.0, 34.0), max(height + 12.0, _TALL), label)
        specs.append(
            NodeSpec(transition.name, *boxes[transition.name][:2], order=hints.get(transition.name))
        )
    edge_specs = []
    for (source, target), weight in arcs.items():
        label_w, label_h = chip_size(str(weight), small) if weight > 1 else (0.0, 0.0)
        edge_specs.append(
            EdgeSpec(source.name, target.name, label_width=label_w, label_height=label_h)
        )
    layout = layered(
        specs,
        edge_specs,
        direction=direction,
        node_sep=26.0 if place_labels or any(k in extra for k in tokens) else 18.0,
        rank_sep=26.0,
        edge_sep=8.0,
        margin=0.0,
    )

    def dim(name: str) -> float:
        return 1.0 if chosen is None or name in chosen else _DIM

    elements: list[Element] = []
    chips: list[Element] = []

    def caption(node: object) -> str:
        label = getattr(node, "label", None)
        if isinstance(node, Transition):
            return str(label) if label is not None else "silent"
        return f"place {getattr(node, 'name', '')}"

    for ((source, target), weight), route in zip(arcs.items(), layout.edges, strict=True):
        opacity = min(dim(source.name), dim(target.name))
        elements.append(
            Group(
                (edge_path(route, stroke=t.edge, width=t.edge_stroke_width),),
                opacity=opacity,
                classes=("arc",),
                data={"source": source.name, "target": target.name},
                meta=tip_meta(
                    "edge",
                    f"{caption(source)} \u2192 {caption(target)}\nWeight: {weight}",
                    source=source.name,
                    target=target.name,
                ),
            )
        )
        if weight > 1 and route.label is not None:
            chips.extend(
                chip(*route.label, str(weight), size=small, ink=t.ink, background=t.background)
            )
    for place in net.places:
        box = layout.nodes[place.name]
        value = values.get(place.name)
        fill = scale(value) if scale is not None and value is not None else t.background
        ink = readable_text_color(fill, dark=t.ink, light=t.background)
        stroke, stroke_width = mix(t.ink, t.background, 0.35), 1.25
        if place.name in initial:
            stroke, stroke_width = t.start, 2.0
        if chosen is not None and place.name in chosen:
            stroke, stroke_width = t.accent, 2.2
        shapes: list[Element] = [
            Circle(
                0,
                0,
                _PLACE / 2 - stroke_width / 2,
                fill=fill,
                stroke=stroke,
                stroke_width=stroke_width,
            )
        ]
        if place.name in final:
            shapes = [
                Circle(0, 0, _PLACE / 2 - 0.75, fill=fill, stroke=t.end, stroke_width=1.5),
                Circle(0, 0, _PLACE / 2 - 4.0, fill=fill, stroke=t.end, stroke_width=1.0),
            ]
        shapes.extend(_tokens(tokens.get(place.name, 0), t, ink))
        below = [extra[place.name]] if place.name in extra else []
        if place_labels:
            below.insert(0, place.name)
        if below:
            text = "\n".join(fit_label(s, size=small, max_width=90.0, max_lines=1) for s in below)
            shapes.append(
                Text(
                    0,
                    _PLACE / 2 + 3,
                    text,
                    small,
                    fill=t.muted,
                    anchor="middle",
                    baseline="top",
                    halo=t.background,
                )
            )
        tip = f"Place {place.name}" + (
            f"\n{value_title}: {show(value)}" if value is not None else ""
        )
        elements.append(
            Group(
                tuple(shapes),
                translate=(box.x, box.y),
                opacity=dim(place.name),
                title=tip,
                classes=("place",),
                data={"name": place.name},
                meta=tip_meta(
                    "node",
                    tip + (f"\nTokens: {tokens[place.name]}" if tokens.get(place.name) else ""),
                    key=place.name,
                ),
            )
        )
    for transition in net.transitions:
        box = layout.nodes[transition.name]
        width, height, label = boxes[transition.name]
        value = values.get(transition.name)
        picked = chosen is not None and transition.name in chosen
        if not label:
            fill = scale(value) if scale is not None and value is not None else t.silent
            shapes = [
                Rect(
                    -width / 2,
                    -height / 2,
                    width,
                    height,
                    2.0,
                    fill=fill,
                    stroke=t.accent if picked else None,
                    stroke_width=2.0 if picked else 0.0,
                )
            ]
        else:
            fill = scale(value) if scale is not None and value is not None else t.node_fill
            ink = readable_text_color(fill, dark=t.ink, light=t.background)
            shapes = [
                Rect(
                    -width / 2,
                    -height / 2,
                    width,
                    height,
                    min(t.radius, 5.0),
                    fill=fill,
                    stroke=t.accent if picked else mix(fill, t.ink, 0.32),
                    stroke_width=2.0 if picked else t.node_stroke_width,
                )
            ]
            lines = label.split("\n")
            note = extra.get(transition.name)
            main = "\n".join(lines[:-1]) if note else label
            main_height = measure_text(main, size=t.font_size).height
            note_height = measure_text(lines[-1], size=small).height if note else 0.0
            top = -(main_height + note_height) / 2
            shapes.append(
                Text(
                    0,
                    top,
                    main,
                    t.font_size,
                    fill=ink,
                    anchor="middle",
                    baseline="top",
                    italic=transition.is_silent,
                )
            )
            if note:
                shapes.append(
                    Text(
                        0,
                        top + main_height,
                        lines[-1],
                        small,
                        fill=mix(ink, fill, 0.3),
                        anchor="middle",
                        baseline="top",
                    )
                )
        name = transition.label if transition.label is not None else "silent"
        tip = f"Transition {name}" + (
            f"\n{value_title}: {show(value)}" if value is not None else ""
        )
        elements.append(
            Group(
                tuple(shapes),
                translate=(box.x, box.y),
                opacity=dim(transition.name),
                title=tip,
                classes=("transition", "silent" if transition.is_silent else "visible"),
                data={"name": transition.name},
                meta=tip_meta("node", tip, key=transition.name),
            )
        )
    elements.extend(chips)
    legends: list[Group] = []
    if legend and scale is not None:
        legends.append(color_legend(scale, title=value_title, format=show, theme=t, length=130.0))
    height = layout.height + (small * 1.25 * 2 if place_labels or extra else 0.0)
    description = f"Petri net: {len(net.places)} places, {len(net.transitions)} transitions"
    return assemble(
        elements,
        (layout.width, height),
        theme=t,
        title=title,
        legends=legends,
        description=description,
        ax=ax,
    )
