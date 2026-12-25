"""Difference maps: what changed between two processes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, Unpack, cast, overload

from intarsia.core import (
    EventLog,
    OptionError,
    PieceFactory,
    check_choice,
    humanize_duration,
    option_error,
)
from intarsia.layout import Direction
from intarsia.models import DFG
from intarsia.plot._common import (
    Formatter,
    assemble,
    check_option,
    formatter_for,
    metric_title,
    with_hint,
)
from intarsia.plot._map import (
    END,
    START,
    EdgeStyle,
    NodeStyle,
    as_map_data,
    check_size,
    draw_map,
    process_order,
)
from intarsia.plot._order import merge_orders
from intarsia.viz import (
    Diagram,
    DivergingScale,
    Group,
    Rect,
    RenderError,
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

__all__ = ["difference_map"]

Edge = tuple[str, str]
Unit = Literal["share", "seconds", "count", "number", "relative"]
_FADE = 0.3
_MINUS = "\u2212"
_DASH = "\u2013"

# Headings of the legend for the layers a comparison graph usually carries.
_TITLES = {
    "case_share": "Share of cases",
    "share": "Share of events",
    "probability": "Probability of the step",
    "per_case": "Occurrences per case",
    "start_share": "Share of cases starting here",
    "end_share": "Share of cases ending here",
    "frequency": "Frequency",
    "relative": "Relative change of frequency",
}


# ---------------------------------------------------------------------- formats


def _sign(value: float, text: str) -> str:
    """``text`` (of a magnitude) with a plus or a real minus sign."""
    return (_MINUS if value < 0 else "+") + text


def _points(value: float) -> str:
    """A difference of two shares, in percentage points."""
    if value != value:
        return "\u2013"
    scaled = abs(value) * 100
    text = f"{scaled:.0f}" if scaled >= 9.95 else f"{scaled:.1f}"
    return "0 pp" if float(text) == 0 else _sign(value, text) + " pp"


def _relative(value: float) -> str:
    if value != value:
        return "\u2013"
    if math.isinf(value):
        return "new" if value > 0 else "gone"
    scaled = abs(value) * 100
    text = f"{scaled:.0f}" if scaled >= 9.95 else f"{scaled:.1f}"
    return "0%" if float(text) == 0 else _sign(value, text) + "%"


def _seconds(value: float) -> str:
    if value != value:
        return "\u2013"
    text = humanize_duration(abs(value))
    return text if value == 0 or text == humanize_duration(0.0) else _sign(value, text)


def _amount(plain: Formatter) -> Formatter:
    def show(value: float) -> str:
        if value != value:
            return "\u2013"
        text = plain(abs(value))
        return text if value == 0 or text == plain(0.0) else _sign(value, text)

    return show


def _unit_of(base: str, layer: str, meta: Mapping[str, Any]) -> Unit:
    """The unit of a layer: from the graph's meta, else from the name of the layer."""
    units = meta.get("units")
    if isinstance(units, Mapping):
        for name in (layer, base):
            if units.get(name) in ("share", "seconds", "count"):
                return cast("Unit", units[name])
    name = base.lower()
    if "duration" in name or name.endswith(("_time", "_seconds")):
        return "seconds"
    if "share" in name or "probability" in name or name.endswith(("rate", "percent")):
        return "share"
    if "frequency" in name or "count" in name:
        return "count"
    return "number"


def _formats(unit: Unit, values: list[float]) -> tuple[Formatter, Formatter]:
    """How to write a difference and a value of one side, for a unit."""
    if unit == "share":
        return _points, formatter_for("share")
    if unit == "seconds":
        return _seconds, humanize_duration
    if unit == "relative":
        return _relative, formatter_for("frequency")
    plain = formatter_for("frequency" if unit == "count" else "value", values)
    return _amount(plain), plain


# ---------------------------------------------------------------------- the comparison


@dataclass(slots=True)
class _Comparison:
    """A comparison graph and what is known about its two sides."""

    graph: DFG
    arms: tuple[str, str] | None  # (control, treatment); None for a bare layer of changes
    order: dict[str, float] | None


def _split_names(log: EventLog, by: str, control: Any) -> tuple[str, str]:
    """The names of the two arms as `intarsia.experiment` orders them (control first)."""
    try:  # until comparison graphs carry meta["arms"], ask the experiment package itself
        from intarsia.experiment._ab import split_arms

        names, _ = split_arms(log, by, control)
        return str(names[0]), str(names[1])
    except (ImportError, AttributeError):  # pragma: no cover - the private helper moved
        values = sorted({str(v) for v in log.case_attr(by)})
        if control is not None and str(control) in values:
            values.sort(key=lambda v: v != str(control))
        return (values[0], values[1]) if len(values) == 2 else ("A", "B")


def _from_graphs(a: DFG, b: DFG) -> DFG:
    """A comparison graph of two bare DFGs: counts, event shares and shared layers."""
    activities = tuple(dict.fromkeys([*a.activities, *b.activities]))
    edges = list(dict.fromkeys([*a.edges, *b.edges]))
    node_layers: dict[str, dict[str, float]] = {}
    edge_layers: dict[str, dict[Edge, float]] = {}

    def both(
        base: str, first: Mapping[Any, float], second: Mapping[Any, float], keys: Any, out: Any
    ) -> None:
        out[f"{base}_a"] = {k: float(first.get(k, 0.0)) for k in keys}
        out[f"{base}_b"] = {k: float(second.get(k, 0.0)) for k in keys}
        out[f"{base}_delta"] = {k: out[f"{base}_b"][k] - out[f"{base}_a"][k] for k in keys}

    both("frequency", a.activity_counts, b.activity_counts, activities, node_layers)
    both("frequency", a.edges, b.edges, edges, edge_layers)
    events = [sum(g.activity_counts.values()) or 1 for g in (a, b)]
    steps = [sum(g.edges.values()) or 1 for g in (a, b)]
    both(
        "share",
        {k: v / events[0] for k, v in a.activity_counts.items()},
        {k: v / events[1] for k, v in b.activity_counts.items()},
        activities,
        node_layers,
    )
    both(
        "share",
        {k: v / steps[0] for k, v in a.edges.items()},
        {k: v / steps[1] for k, v in b.edges.items()},
        edges,
        edge_layers,
    )
    for name in sorted(set(a.node_metrics) & set(b.node_metrics)):
        keys = [k for k in activities if k in a.node_metrics[name] and k in b.node_metrics[name]]
        both(name, a.node_metrics[name], b.node_metrics[name], keys, node_layers)
    for name in sorted(set(a.edge_metrics) & set(b.edge_metrics)):
        pairs = [k for k in edges if k in a.edge_metrics[name] and k in b.edge_metrics[name]]
        both(name, a.edge_metrics[name], b.edge_metrics[name], pairs, edge_layers)

    def total(first: Mapping[Any, int], second: Mapping[Any, int]) -> dict[Any, int]:
        return {k: int(first.get(k, 0)) + int(second.get(k, 0)) for k in {**first, **second}}

    return DFG(
        total(a.edges, b.edges),
        activities=activities,
        start_activities=total(a.start_activities, b.start_activities),
        end_activities=total(a.end_activities, b.end_activities),
        activity_counts=total(a.activity_counts, b.activity_counts),
        edge_metrics=edge_layers,
        node_metrics=node_layers,
    )


def _is_comparison(graph: DFG) -> bool:
    return any(name.endswith("_delta") for name in (*graph.node_metrics, *graph.edge_metrics))


def _arms_of(graph: DFG) -> tuple[str, str] | None:
    arms = graph.meta.get("arms")
    if isinstance(arms, list | tuple) and len(arms) == 2:
        return str(arms[0]), str(arms[1])
    return None


def _order(graph: DFG, logs: list[EventLog]) -> dict[str, float] | None:
    """Process order of the union: from the logs when there are any, else from the graph."""
    data = as_map_data(graph, "difference_map")
    if logs:
        parts = []
        for log in logs:
            part = as_map_data(DFG.from_log(log), "difference_map")
            parts.append((process_order(part, log), part.counts))
        merged = merge_orders(parts)
        if merged is not None and all(name in merged for name in data.activities):
            return merged
    return process_order(data)


def _two_arms(
    parts: Mapping[Any, EventLog], by: str, control: Any, treatment: Any
) -> tuple[Any, Any]:
    """The control and the treatment among more than two arms, or an error that says how."""
    named = {str(key): key for key in parts}
    shown = ", ".join(repr(name) for name in named)
    for option, value in (("control", control), ("treatment", treatment)):
        if value is not None and str(value) not in named:
            try:
                check_choice(str(value), list(named), option, where="difference_map()")
            except OptionError as error:
                raise with_hint(error, f"These are the values of {by!r}.") from None
    if control is None and treatment is not None and len(named) == 2:
        control = next(name for name in named if name != str(treatment))
    if control is None and treatment is not None:
        control = next((name for name in named if name.casefold() == "control"), None)
    if control is not None and treatment is None and len(named) == 2:
        treatment = next(name for name in named if name != str(control))
    if control is None or treatment is None:
        first = str(control) if control is not None else next(iter(named))
        second = (
            str(treatment)
            if treatment is not None
            else next(name for name in named if name != first)
        )
        raise OptionError(
            f"difference_map() compares two arms, but {by!r} has {len(named)}: {shown}. "
            "Name the control and the arm to compare with it: "
            f"difference_map(log, by={by!r}, control={first!r}, treatment={second!r})."
        )
    if str(control) == str(treatment):
        raise OptionError(
            f"difference_map(): control and treatment are the same arm, {str(control)!r}."
        )
    return named[str(control)], named[str(treatment)]


def _compare(
    a: object,
    b: object,
    by: str | None,
    control: Any,
    treatment: Any,
    labels: tuple[str, str] | None,
) -> _Comparison:
    """Whatever was given, as one comparison graph."""
    for side in (a, b):
        if side is not None and not isinstance(side, EventLog | DFG):
            raise RenderError(
                f"difference_map() compares EventLogs or DFGs, got {type(side).__name__}."
            )
    if labels is not None and (len(labels) != 2 or labels[0] == labels[1]):
        raise RenderError(f"labels must be two different names, got {labels!r}.")
    if b is not None and (by is not None or control is not None or treatment is not None):
        raise RenderError(
            "by=, control= and treatment= split one log into its arms; with two logs or "
            "graphs the first one is the control."
        )
    if isinstance(a, EventLog) and b is None:
        from intarsia.experiment import compare_process

        column = by if by is not None else "arm"
        if column not in a.case_columns:
            known = ", ".join(repr(c) for c in a.case_columns) or "none"
            hint = "" if by is not None else " Name the attribute that holds the two arms: by=..."
            raise RenderError(
                f"difference_map() of one log compares its arms, but this log has no case "
                f"attribute {column!r} (case attributes: {known}).{hint} To compare two logs "
                "pass both: difference_map(a, b)."
            )
        parts = a.split_by(column)
        if treatment is None and len(parts) <= 2:
            graph = compare_process(a, by=column, control=control)
            arms = labels or _arms_of(graph) or _split_names(a, column, control)
            return _Comparison(graph, arms, _order(graph, [a]))
        first, second = _two_arms(parts, column, control, treatment)
        pair = (str(first), str(second))
        graph = compare_process({pair[0]: parts[first], pair[1]: parts[second]}, control=pair[0])
        return _Comparison(graph, labels or pair, _order(graph, [parts[first], parts[second]]))
    if isinstance(a, EventLog) and isinstance(b, EventLog):
        from intarsia.experiment import compare_process

        names = labels or ("A", "B")
        graph = compare_process({names[0]: a, names[1]: b})
        return _Comparison(graph, names, _order(graph, [a, b]))
    if isinstance(a, DFG) and b is None:
        if by is not None or control is not None or treatment is not None:
            raise RenderError(
                "by=, control= and treatment= split a log; a comparison graph already has "
                "its two sides."
            )
        sides = labels or _arms_of(a) or (("A", "B") if _is_comparison(a) else None)
        return _Comparison(a, sides, _order(a, []))
    first = DFG.from_log(a) if isinstance(a, EventLog) else cast("DFG", a)
    second = DFG.from_log(b) if isinstance(b, EventLog) else cast("DFG", b)
    graph = _from_graphs(first, second)
    return _Comparison(graph, labels or ("A", "B"), _order(graph, []))


@dataclass(slots=True)
class _Layer:
    """The change that is drawn, with the values of the two sides where they are known."""

    base: str
    unit: Unit
    nodes: dict[str, float]
    edges: dict[Edge, float]
    node_sides: tuple[Mapping[str, float], Mapping[str, float]] | None
    edge_sides: tuple[Mapping[Edge, float], Mapping[Edge, float]] | None


def _available(graph: DFG) -> list[str]:
    layers = {*graph.node_metrics, *graph.edge_metrics}
    found = sorted(name[: -len("_delta")] for name in layers if name.endswith("_delta"))
    if "frequency" in found:
        found.append("relative")
    return found


def _layer(graph: DFG, metric: str | None, compared: bool) -> _Layer:
    """Resolve ``metric`` to the layer of changes it names."""
    nodes, edges = graph.node_metrics, graph.edge_metrics
    available = _available(graph)
    if metric is None:
        for candidate in ("case_share", "share"):
            if candidate in available:
                metric = candidate
                break
        else:
            raise RenderError(
                "difference_map() with one DFG needs metric= to name the metric layer that "
                "holds the change; to compare two processes pass both: difference_map(a, b)."
            )
    base = metric[: -len("_delta")] if metric.endswith("_delta") else metric

    def pair(layers: Mapping[str, Mapping[Any, float]], name: str) -> Any:
        if f"{name}_a" in layers and f"{name}_b" in layers:
            return layers[f"{name}_a"], layers[f"{name}_b"]
        return None

    if base == "relative" and "frequency" in available:

        def ratio(sides: Any) -> dict[Any, float]:
            out: dict[Any, float] = {}
            for key in {**sides[0], **sides[1]} if sides else {}:
                old, new = float(sides[0].get(key, 0.0)), float(sides[1].get(key, 0.0))
                out[key] = (math.inf if new > 0 else 0.0) if old == 0 else (new - old) / old
            return out

        node_sides, edge_sides = pair(nodes, "frequency"), pair(edges, "frequency")
        return _Layer(
            base, "relative", ratio(node_sides), ratio(edge_sides), node_sides, edge_sides
        )
    if base in available:
        layer = f"{base}_delta"
        return _Layer(
            base,
            _unit_of(base, layer, graph.meta),
            {k: float(v) for k, v in nodes.get(layer, {}).items()},
            {k: float(v) for k, v in edges.get(layer, {}).items()},
            pair(nodes, base),
            pair(edges, base),
        )
    if metric in nodes or metric in edges:  # a layer that holds the change itself
        return _Layer(
            metric,
            _unit_of(metric, metric, graph.meta),
            {k: float(v) for k, v in nodes.get(metric, {}).items()},
            {k: float(v) for k, v in edges.get(metric, {}).items()},
            None,
            None,
        )
    if metric == "share" and compared:
        raise with_hint(
            option_error(
                "metric",
                metric,
                "one of " + ", ".join(map(repr, available)),
                where="difference_map()",
            ),
            'The share of all events ("share") is compared for two DFGs only; for logs '
            '"case_share" says how many cases pass.',
        )
    check_choice(metric, available, "metric", where="difference_map()")
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------- the picture


class _DifferenceMapOptions(TypedDict, total=False):
    by: str | None
    control: Any
    treatment: Any
    metric: str | None
    significant: bool | str | None
    labels: tuple[str, str] | None
    direction: Literal["TB", "LR", "BT", "RL"]
    edge_labels: bool
    legend: bool
    title: str | None
    theme: str | Theme | None
    format: Callable[[float], str] | None
    max_nodes: int | None


class _DifferenceMap(Protocol):
    """How ``difference_map`` is called: a `Diagram`, or the `Axes` given with ``ax=``."""

    @overload
    def __call__(
        self,
        a: EventLog | DFG,
        b: EventLog | DFG | None = None,
        /,
        *,
        ax: None = None,
        **options: Unpack[_DifferenceMapOptions],
    ) -> Diagram: ...
    @overload
    def __call__(
        self,
        a: EventLog | DFG,
        b: EventLog | DFG | None = None,
        /,
        *,
        ax: Axes,
        **options: Unpack[_DifferenceMapOptions],
    ) -> Axes: ...
    @overload
    def __call__(
        self,
        /,
        *,
        other: EventLog | DFG | None = None,
        ax: None = None,
        **options: Unpack[_DifferenceMapOptions],
    ) -> Piece[EventLog | DFG, Diagram]: ...
    @overload
    def __call__(
        self,
        /,
        *,
        other: EventLog | DFG | None = None,
        ax: Axes,
        **options: Unpack[_DifferenceMapOptions],
    ) -> Piece[EventLog | DFG, Axes]: ...


class _TwoSided(PieceFactory[Any, Any, Any]):
    """A piece whose eager call also takes the second side as a positional argument."""

    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 2 and "other" not in kwargs:
            return super().__call__(args[0], other=args[1], **kwargs)
        return super().__call__(*args, **kwargs)


def _difference_map(
    a: EventLog | DFG,
    /,
    *,
    other: EventLog | DFG | None = None,
    by: str | None = None,
    control: Any = None,
    treatment: Any = None,
    metric: str | None = None,
    significant: bool | str | None = None,
    labels: tuple[str, str] | None = None,
    direction: Literal["TB", "LR", "BT", "RL"] = "TB",
    edge_labels: bool = True,
    legend: bool = True,
    title: str | None = None,
    theme: str | Theme | None = None,
    format: Callable[[float], str] | None = None,
    max_nodes: int | None = 60,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Draw where two processes differ, on one map.

    The map covers the activities and steps of both sides. Color says in which direction
    an activity or a step changed and how much, the label gives the number, and whatever
    exists on one side only is dashed and named. The numbers are those of
    `intarsia.experiment.compare_process`: the map and the tables of an experiment agree.

    Call it in one of three ways:

    - ``difference_map(log, by="arm")``: one log, split by a case attribute with two
      values, as `intarsia.experiment.ab_test` splits it. With more values name the two:
      ``difference_map(log, by="channel", control="web", treatment="email")``.
    - ``difference_map(a, b)``: two logs (or two DFGs); ``a`` is the control. In a
      pipeline the second side is given by name: ``a | difference_map(other=b)``.
    - ``difference_map(graph)``: a comparison graph, the result of
      ``intarsia.experiment.compare_process``.

    Parameters
    ----------
    a, b
        Event logs or DFGs. The difference is always ``b - a`` (treatment minus control).
    by
        Case attribute that holds the two arms of one log. ``"arm"`` when left out.
    control
        Which value of ``by`` is the control. By default as in
        `intarsia.experiment.ab_test`.
    treatment
        Which value of ``by`` is compared with the control. Needed when ``by`` has more
        than two values: one map shows one treatment.
    metric
        What is compared. By default ``"case_share"``:

        - ``"case_share"``: the share of cases that pass through an activity or take a
          step, in percentage points (``"+3.6 pp"``). An activity that every case passes
          on both sides shows no change, whatever else happens.
        - ``"probability"``: of the visits to an activity, the share that continues
          along the step (percentage points).
        - ``"mean_duration"``, ``"median_duration"``: time on the step
          (``"\u221256s"``).
        - ``"frequency"`` (counts), ``"relative"`` (relative change of the counts),
          ``"per_case"`` (occurrences per case; rework).
        - any other layer of the graph with the suffix ``_delta``, by its name with or
          without that suffix, or a layer that holds changes itself.

        Two bare DFGs know no cases: for them the default is ``"share"``, the share of
        all events and of all steps.
    significant
        Fade what is not significant. By default the ``significant`` layer of the
        comparison is used when there is one (`compare_process` writes it), and the
        legend says so. ``False`` draws everything in full; a name selects another layer
        with truthy values for the significant elements.
    labels
        Names of the two sides ``(control, treatment)``. By default the values of
        ``by``, the names the comparison graph carries (``meta["arms"]``), or "A" and "B".
    direction, edge_labels, legend, title, theme, max_nodes, ax
        As in `process_map`.
    format
        Turns a difference into its label. By default from the unit of the metric:
        percentage points for shares, signed durations, signed counts.

    Returns
    -------
    Diagram or Axes
        An `intarsia.viz.Diagram`, or ``ax``.

    Raises
    ------
    OptionError
        For an unknown metric or direction, an unknown arm, or more than two arms
        without ``treatment``.
    RenderError
        For a log without the attribute ``by``, or a map with more than ``max_nodes``
        activities.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.ab_test_example(n_cases=2000)
    >>> diagram = ia.plot.difference_map(log, by="arm")
    >>> "Share of cases (treatment \u2212 control)" in diagram.to_svg()
    True

    Two logs, and the time on each step instead of the share of cases:

    >>> before = ia.EventLog.from_text("abcd*6, acd*4", start="2024-01-01", step="1h")
    >>> after = ia.EventLog.from_text("abcd*3, acd*5, aed*2", start="2024-01-01", step="2h")
    >>> diagram = ia.plot.difference_map(before, after, labels=("before", "after"))
    >>> "only after" in diagram.to_svg()
    True
    >>> slower = ia.plot.difference_map(before, after, metric="mean_duration")
    >>> "+1h" in slower.to_svg()
    True
    """
    check_option(direction, ("TB", "LR", "BT", "RL"), "direction", "difference_map()")
    compared = _compare(a, other, by, control, treatment, labels)
    layer = _layer(compared.graph, metric, compared.arms is not None)
    check_size(len(compared.graph.activities), max_nodes, "difference_map")
    t = get_theme(theme)
    with use_theme(t):
        return _draw(
            compared, layer, t, significant, direction, edge_labels, legend, title, format, ax
        )


_difference_map.__name__ = _difference_map.__qualname__ = "difference_map"
difference_map = cast("_DifferenceMap", _TwoSided(_difference_map))


def _nice_reach(reach: float, unit: Unit) -> float:
    """Round the largest change up to a number that reads well at the ends of the legend."""
    if unit == "seconds" or not math.isfinite(reach) or reach <= 0:
        return reach or 1.0
    factor = 100.0 if unit in ("share", "relative") else 1.0
    scaled = reach * factor
    power = 10.0 ** math.floor(math.log10(scaled))
    for step in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if step * power >= scaled * (1 - 1e-9):
            return step * power / factor
    return reach


def _draw(
    compared: _Comparison,
    layer: _Layer,
    t: Theme,
    significant: bool | str | None,
    direction: Direction,
    edge_labels: bool,
    legend: bool,
    title: str | None,
    format: Formatter | None,
    ax: Axes | None,
) -> Diagram | Axes:
    graph, arms = compared.graph, compared.arms
    activities = graph.activities
    edge_keys = list(graph.edges)
    if not activities:
        note = "No activities to draw"
        extent = measure_text(note, size=t.font_size)
        empty = Text(0, 0, note, t.font_size, fill=t.muted, baseline="top")
        return assemble([empty], (extent.width, extent.height), theme=t, title=title, ax=ax)

    finite = [v for v in [*layer.nodes.values(), *layer.edges.values()] if math.isfinite(v)]
    show, plain = _formats(layer.unit, finite)
    if format is not None:
        show = format
    reach = _nice_reach(max((abs(v) for v in finite), default=0.0), layer.unit)
    scale = DivergingScale((-reach, reach), center=0.0, colors=t.diverging)

    def color(value: float) -> str:
        return scale(max(-reach, min(reach, value)))

    # ---- which elements are significant
    flag_name = "significant" if significant in (None, True) else significant
    node_flags = graph.node_metrics.get(flag_name) if isinstance(flag_name, str) else None
    edge_flags = graph.edge_metrics.get(flag_name) if isinstance(flag_name, str) else None
    if significant not in (None, False) and node_flags is None and edge_flags is None:
        raise RenderError(f"difference_map() found no metric layer named {flag_name!r}.")
    tested = node_flags is not None or edge_flags is not None

    def faded(flags: Mapping[Any, float] | None, key: Any) -> bool:
        if flags is None:
            return False
        value = flags.get(key)
        return not (bool(value) and value == value)

    # ---- which elements exist on one side only
    node_counts = (graph.node_metrics.get("frequency_a"), graph.node_metrics.get("frequency_b"))
    edge_counts = (graph.edge_metrics.get("frequency_a"), graph.edge_metrics.get("frequency_b"))
    one_sided = False

    def side(counts: tuple[Any, Any], key: Any) -> str | None:
        nonlocal one_sided
        if arms is None or counts[0] is None or counts[1] is None:
            return None
        in_a, in_b = counts[0].get(key, 0) > 0, counts[1].get(key, 0) > 0
        if in_a == in_b:
            return None
        one_sided = True
        return f"only {arms[0]}" if in_a else f"only {arms[1]}"

    heading = _TITLES.get(layer.base) or metric_title(layer.base)
    tally = formatter_for("frequency")
    p_nodes = graph.node_metrics.get(f"{layer.base}_p_adjusted")
    p_edges = graph.edge_metrics.get(f"{layer.base}_p_adjusted")

    def rows(
        key: Any,
        change: str | None,
        sides: Any,
        counts: tuple[Any, Any],
        p_values: Mapping[Any, float] | None,
        flags: Mapping[Any, float] | None,
    ) -> tuple[tuple[str, str], ...]:
        out = [(f"{heading}, change", change or "\u2013")]
        if arms is not None and sides is not None:
            for name, values in zip(arms, sides, strict=True):
                if key in values and values[key] == values[key]:
                    out.append((f"{heading}, {name}", plain(float(values[key]))))
        if arms is not None and layer.base != "frequency" and None not in counts:
            for name, values in zip(arms, counts, strict=True):
                out.append((f"Frequency, {name}", tally(float(values.get(key, 0.0)))))
        if p_values is not None and key in p_values and p_values[key] == p_values[key]:
            out.append(("Adjusted p-value", f"{p_values[key]:.3g}"))
        if flags is not None:
            out.append(("Significant", "no" if faded(flags, key) else "yes"))
        return tuple(out)

    def caption(value: float, only: str | None) -> str | None:
        if only is None:
            return None if value != value else show(value)
        if value == value and math.isfinite(value) and layer.unit != "relative":
            return f"{only} \u00b7 {show(value)}"
        return only

    nodes: dict[str, NodeStyle] = {}
    if graph.start_activities:
        nodes[START] = NodeStyle("start", kind="start", tooltip="Start")
    for activity in activities:
        value = layer.nodes.get(activity, math.nan)
        only = side(node_counts, activity)
        fill = t.node_fill if value != value else color(value)
        ink = readable_text_color(fill, dark=t.ink, light=t.background)
        text = caption(value, only)
        style = NodeStyle(
            activity,
            text,
            fill=fill,
            stroke=mix(fill, t.ink, 0.3),
            ink=ink,
            muted=mix(ink, fill, 0.25),
            stroke_width=t.node_stroke_width,
            dash=(4.0, 3.0) if only else (),
            tooltip=f"{activity}\n{heading}: {text or _DASH}",
            info=rows(activity, text, layer.node_sides, node_counts, p_nodes, node_flags),
        )
        if faded(node_flags, activity):
            style.opacity = _FADE
        nodes[activity] = style
    if graph.end_activities:
        nodes[END] = NodeStyle("end", kind="end", tooltip="End")

    # ---- arrows are as wide as the larger of their two shares of the flow
    count_a, count_b = edge_counts
    if count_a is not None and count_b is not None:
        total_a, total_b = sum(count_a.values()) or 1.0, sum(count_b.values()) or 1.0
        size_of = {
            e: max(count_a.get(e, 0.0) / total_a, count_b.get(e, 0.0) / total_b) for e in edge_keys
        }
    else:
        flow = float(sum(graph.edges.values())) or 1.0
        size_of = {e: graph.edges[e] / flow for e in edge_keys}
    width_scale = WidthScale((0.0, max(size_of.values(), default=1.0) or 1.0), transform="sqrt")
    light = mix(t.edge, t.background, 0.35)
    edges: list[EdgeStyle] = [
        EdgeStyle(START, x, weight=1.0, width=1.0, color=light, terminal=True)
        for x in graph.start_activities
        if x in nodes
    ]
    for e in edge_keys:
        value = layer.edges.get(e, math.nan)
        only = side(edge_counts, e)
        text = caption(value, only)
        near_zero = value == value and abs(value) < reach * 0.04
        stroke = (
            t.other if value != value else (t.edge if near_zero else mix(color(value), t.ink, 0.12))
        )
        arrow = EdgeStyle(
            e[0],
            e[1],
            weight=max(size_of[e], 1e-6),
            width=width_scale(size_of[e]),
            color=stroke,
            label=text if edge_labels else None,
            dash=(5.0, 3.0) if only else (),
            tooltip=f"{e[0]} \u2192 {e[1]}\n{heading}: {text or _DASH}",
            info=rows(e, text, layer.edge_sides, edge_counts, p_edges, edge_flags),
        )
        if faded(edge_flags, e):
            arrow.opacity = _FADE
        edges.append(arrow)
    edges.extend(
        EdgeStyle(x, END, weight=1.0, width=1.0, color=light, terminal=True)
        for x in graph.end_activities
        if x in nodes
    )

    elements, size, _ = draw_map(
        nodes, edges, theme=t, direction=direction, quiet_back=False, order=compared.order
    )
    legends: list[Group] = []
    if legend:
        name = heading
        if arms is not None:
            name += f" ({arms[1]} \u2212 {arms[0]})"
        legends.append(color_legend(scale, title=name, format=show, theme=t, length=150.0))
        notes: list[tuple[str, bool, str]] = []
        if one_sided and arms is not None:
            notes.append(("Dashed", True, f"dashed: only in {arms[0]} or {arms[1]}"))
        if tested:
            notes.append(("Faded", False, "faded: not significant"))
        if notes:
            legends.append(_notes_legend(t, notes))
    description = f"Difference map: {len(activities)} activities, {len(edge_keys)} edges"
    return assemble(
        elements, size, theme=t, title=title, legends=legends, description=description, ax=ax
    )


def _notes_legend(t: Theme, notes: list[tuple[str, bool, str]]) -> Group:
    """Explain the dashed outline and the faded elements, one below the other."""
    size = t.small_font_size
    row = size * 1.25 + 6.0
    parts: list[Rect | Text] = []
    for i, (_, dashed, text) in enumerate(notes):
        y = i * (row + 2.0)
        parts.append(
            Rect(
                0.5,
                y + 0.5,
                26,
                13,
                4,
                fill=t.background if dashed else mix(t.diverging[-1], t.background, 0.5),
                stroke=t.muted if dashed else None,
                stroke_width=1.0 if dashed else 0.0,
                dash=(4.0, 3.0) if dashed else (),
                opacity=1.0 if dashed else _FADE,
            )
        )
        parts.append(Text(34, y + 7, text, size, fill=t.ink, baseline="middle"))
    return Group(tuple(parts))
