"""Weighted networks, such as the handover of work between resources."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, Unpack, overload

import numpy as np

from intarsia.core import Table
from intarsia.layout import EdgeSpec, NodeSpec, circular, force, layered
from intarsia.plot._common import (
    assemble,
    check_option,
    chip,
    diagram_piece,
    edge_path,
    fit_label,
    flow_legend,
    formatter_for,
    tip_meta,
)
from intarsia.viz import (
    Circle,
    Diagram,
    Element,
    Group,
    RenderError,
    SequentialScale,
    Text,
    Theme,
    WidthScale,
    color_legend,
    get_theme,
    measure_text,
    mix,
)
from intarsia.viz import theme as use_theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from intarsia.core import Piece

__all__ = ["network"]

Edge = tuple[str, str]
_WEIGHT_COLUMNS = ("weight", "count", "frequency", "value")


def _edges_of(data: object, labels: Sequence[str] | None, weight: str | None) -> dict[Edge, float]:
    """``{(source, target): weight}`` from an edge table, a matrix or a mapping."""
    if isinstance(data, Mapping):
        return {(str(a), str(b)): float(w) for (a, b), w in data.items()}
    if isinstance(data, Table):
        columns = data.columns
        if "source" in columns and "target" in columns:
            name = weight or next((c for c in _WEIGHT_COLUMNS if c in columns), None)
            if name is not None and name not in columns:
                raise RenderError(
                    f"network(): the table has no column {name!r}. Columns: {', '.join(columns)}."
                )
            weights = data[name] if name is not None else np.ones(data.n_rows)
            return {
                (str(a), str(b)): float(w)
                for a, b, w in zip(data["source"], data["target"], weights, strict=True)
            }
        if len(columns) >= 2 and len(columns) - 1 == data.n_rows:
            names = [str(v) for v in data[columns[0]]]
            if set(names) == {str(c) for c in columns[1:]}:
                return {
                    (a, str(b)): float(data[b][i]) for i, a in enumerate(names) for b in columns[1:]
                }
        raise RenderError(
            "network() needs a table with the columns 'source' and 'target' (and a weight), "
            "or a square matrix table whose first column holds the row names."
        )
    matrix = np.asarray(data, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise RenderError(
            "network() needs an edge table, a mapping or a square matrix, got an array of "
            f"shape {matrix.shape}."
        )
    names = [str(v) for v in labels] if labels is not None else [str(i) for i in range(len(matrix))]
    if len(names) != len(matrix):
        raise RenderError(f"labels= has {len(names)} names for a matrix of {len(matrix)} rows.")
    return {(a, b): float(matrix[i, j]) for i, a in enumerate(names) for j, b in enumerate(names)}


class _NetworkOptions(TypedDict, total=False):
    labels: Sequence[str] | None
    weight: str | None
    layout: Literal["force", "circular", "layered"]
    directed: bool
    min_weight: float
    edge_labels: bool
    seed: int
    legend: bool
    weight_title: str
    title: str | None
    theme: str | Theme | None
    format: Callable[[float], str] | None
    max_nodes: int | None


class _Network(Protocol):
    """How ``network`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self, subject: Any, /, *, ax: None = None, **options: Unpack[_NetworkOptions]
    ) -> Diagram: ...
    @overload
    def __call__(
        self, subject: Any, /, *, ax: Axes, **options: Unpack[_NetworkOptions]
    ) -> Axes: ...
    @overload
    def __call__(
        self, /, *, ax: None = None, **options: Unpack[_NetworkOptions]
    ) -> Piece[Any, Diagram]: ...
    @overload
    def __call__(self, /, *, ax: Axes, **options: Unpack[_NetworkOptions]) -> Piece[Any, Axes]: ...


@diagram_piece(_Network)
def network(
    data: Table | Mapping[tuple[str, str], float] | Any,
    /,
    *,
    labels: Sequence[str] | None = None,
    weight: str | None = None,
    layout: Literal["force", "circular", "layered"] = "force",
    directed: bool = True,
    min_weight: float = 0.0,
    edge_labels: bool = False,
    seed: int = 0,
    legend: bool = True,
    weight_title: str = "Weight",
    title: str | None = None,
    theme: str | Theme | None = None,
    format: Callable[[float], str] | None = None,
    max_nodes: int | None = 80,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw a weighted network: who hands work to whom, what goes with what.

    Nodes grow and darken with the total weight of their edges, edges get wider and darker
    with their own weight, so the strong ties stand out.

    Parameters
    ----------
    data
        One of: a table with the columns ``source``, ``target`` and a weight (as
        ``intarsia.org.handover_of_work`` returns), a square matrix table whose first column
        holds the row names (``intarsia.org.handover_matrix``), a mapping
        ``{(source, target): weight}``, or a square array together with ``labels``.
    labels
        Node names for an array.
    weight
        Name of the weight column of an edge table; by default the first of ``weight``,
        ``count``, ``frequency``, ``value`` that exists, else every edge weighs one.
    layout
        ``"force"`` (related nodes end up close), ``"circular"`` or ``"layered"``.
    directed
        Draw arrowheads. Without them, ``a -> b`` and ``b -> a`` are added up.
    min_weight
        Hide edges lighter than this. Nodes stay.
    edge_labels
        Write the weight on every edge.
    seed
        Seed of the force layout; the same seed gives the same picture.
    legend, weight_title
        Explain widths and colors under this heading.
    title, theme, format, ax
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
    >>> handovers = {("Ana", "Bo"): 12, ("Bo", "Ana"): 3, ("Bo", "Cy"): 7}
    >>> diagram = ia.plot.network(handovers, layout="circular")
    >>> diagram.to_svg().count('class="node"')
    3
    """
    check_option(layout, ("force", "circular", "layered"), "layout", "network()")
    raw = _edges_of(data, labels, weight)
    names = list(dict.fromkeys(name for edge in raw for name in edge))
    edges: dict[Edge, float] = {}
    for (a, b), w in raw.items():
        if not math.isfinite(w) or w <= 0 or w < min_weight:
            continue
        key = (a, b) if directed or a <= b else (b, a)
        edges[key] = edges.get(key, 0.0) + w
    if max_nodes is not None and len(names) > max_nodes:
        raise RenderError(
            f"network(): {len(names)} nodes are more than max_nodes={max_nodes}. Keep the "
            "strongest ties (filter the table, or group rare nodes), or pass max_nodes=None."
        )
    t = get_theme(theme)
    with use_theme(t):
        return _network(
            names,
            edges,
            t,
            layout,
            directed,
            edge_labels,
            seed,
            legend,
            weight_title,
            title,
            format,
            ax,
        )


def _network(
    names: list[str],
    edges: dict[Edge, float],
    t: Theme,
    layout: str,
    directed: bool,
    edge_labels: bool,
    seed: int,
    legend: bool,
    weight_title: str,
    title: str | None,
    format: Callable[[float], str] | None,
    ax: Axes | None,
) -> Diagram | Axes:
    if not names:
        note = "No nodes to draw"
        extent = measure_text(note, size=t.font_size)
        empty = Text(0, 0, note, t.font_size, fill=t.muted, baseline="top")
        return assemble([empty], (extent.width, extent.height), theme=t, title=title, ax=ax)
    strength = dict.fromkeys(names, 0.0)
    for (a, b), w in edges.items():
        strength[a] += w
        if b != a:
            strength[b] += w
    show = format or formatter_for("weight", edges.values())
    top = max(strength.values(), default=0.0) or 1.0
    heaviest = max(edges.values(), default=0.0) or 1.0
    fills = SequentialScale((0.0, top), transform="sqrt", colors=t.node_sequential)
    widths = WidthScale((0.0, heaviest), transform="sqrt", widths=(0.8, 5.0))
    inks = SequentialScale(
        (0.0, heaviest),
        transform="sqrt",
        colors=(mix(t.edge, t.background, 0.45), mix(t.edge, t.ink, 0.55)),
    )
    small = t.small_font_size
    radius = {name: 7.0 + 13.0 * math.sqrt(strength[name] / top) for name in names}
    text = {name: fit_label(name, size=small, max_width=110.0, max_lines=1) for name in names}
    ids = {name: f"n{i}" for i, name in enumerate(names)}
    specs = [NodeSpec(ids[name], 2 * radius[name], 2 * radius[name], "ellipse") for name in names]
    edge_specs = [EdgeSpec(ids[a], ids[b], weight=w) for (a, b), w in edges.items()]
    if layout == "force":
        placed = force(specs, edge_specs, seed=seed, node_sep=46.0, margin=0.0)
    elif layout == "circular":
        placed = circular(specs, edge_specs, node_sep=46.0, margin=0.0)
    else:
        placed = layered(specs, edge_specs, node_sep=46.0, rank_sep=46.0, margin=0.0)

    order = sorted(range(len(edges)), key=lambda i: list(edges.values())[i])
    keys = list(edges)
    elements: list[Element] = []
    chips: list[Element] = []
    for i in order:
        (a, b), w = keys[i], edges[keys[i]]
        route = placed.edges[i]
        elements.append(
            Group(
                (edge_path(route, stroke=inks(w), width=widths(w), arrow=directed),),
                title=f"{a} {'→' if directed else '–'} {b}\n{weight_title}: {show(w)}",
                classes=("edge",),
                data={"source": a, "target": b},
                meta=tip_meta(
                    "edge",
                    f"{a} {'→' if directed else '–'} {b}\n{weight_title}: {show(w)}",
                    source=ids[a],
                    target=ids[b],
                ),
            )
        )
        if edge_labels:
            spot = route.label or route.sample(8)[len(route.sample(8)) // 2]
            chips.extend(chip(*spot, show(w), size=small - 1, ink=t.muted, background=t.background))
    lo_x = hi_x = 0.0
    hi_x, hi_y = placed.width, placed.height
    captions: list[Element] = []
    for name in names:
        box = placed.nodes[ids[name]]
        fill = fills(strength[name])
        elements.append(
            Group(
                (
                    Circle(
                        0,
                        0,
                        radius[name] - 0.5,
                        fill=fill,
                        stroke=mix(fill, t.ink, 0.35),
                        stroke_width=1.0,
                    ),
                ),
                translate=(box.x, box.y),
                title=f"{name}\n{weight_title}: {show(strength[name])}",
                classes=("node",),
                data={"name": name},
                meta=tip_meta(
                    "node", f"{name}\n{weight_title}: {show(strength[name])}", key=ids[name]
                ),
            )
        )
        half = measure_text(text[name], size=small).width / 2
        y = box.y + radius[name] + 2.5
        captions.append(
            Text(
                box.x,
                y,
                text[name],
                small,
                fill=t.ink,
                anchor="middle",
                baseline="top",
                halo=t.background,
                halo_width=3.0,
            )
        )
        lo_x, hi_x = min(lo_x, box.x - half), max(hi_x, box.x + half)
        hi_y = max(hi_y, y + small * 1.25)
    drawing = Group((*elements, *chips, *captions), translate=(-lo_x, 0.0))
    legends: list[Group] = []
    if legend and edges:
        legends.append(
            color_legend(fills, title=f"{weight_title} (nodes)", format=show, theme=t, length=120.0)
        )
        samples = flow_legend(
            widths, edges.values(), title=f"{weight_title} (edges)", format=show, theme=t
        )
        if samples is not None:
            legends.append(samples)
    description = f"Network: {len(names)} nodes, {len(edges)} edges"
    return assemble(
        [drawing],
        (hi_x - lo_x, hi_y),
        theme=t,
        title=title,
        legends=legends,
        description=description,
        ax=ax,
    )
