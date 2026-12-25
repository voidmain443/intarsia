"""What all diagrams share: formatting, labels, edges and the final assembly (internal)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from intarsia.core import OptionError, check_choice, humanize_duration, piece
from intarsia.layout import EdgeRoute
from intarsia.viz import (
    Arrow,
    Diagram,
    Element,
    Group,
    Meta,
    Path,
    Rect,
    Scene,
    Text,
    Theme,
    WidthScale,
    bounds,
    format_number,
    measure_text,
    wrap_text,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "PADDING",
    "Formatter",
    "assemble",
    "check_option",
    "chip",
    "chip_size",
    "edge_path",
    "fit_label",
    "flow_legend",
    "formatter_for",
    "metric_title",
    "signed",
    "with_hint",
]

PADDING = 18.0
"""Free space around a diagram, in pixels."""

Formatter = Callable[[float], str]

_CHIP_PAD_X = 3.5
_CHIP_PAD_Y = 0.5


def check_option(
    value: object, options: Sequence[object], name: str, where: str | None = None
) -> None:
    """Raise `intarsia.OptionError` unless ``value`` is one of ``options``."""
    check_choice(value, options, name, where=where)


def with_hint(error: OptionError, hint: str) -> OptionError:
    """The same error with a sentence that says what to do next."""
    text = str(error)
    return OptionError(f"{text}{'' if text.endswith(('?', '.')) else '.'} {hint}")


# ---------------------------------------------------------------------- numbers


def _percent(value: float) -> str:
    if value != value:
        return "–"
    scaled = value * 100
    return f"{scaled:.0f}%" if abs(scaled) >= 10 or scaled == 0 else f"{scaled:.1f}%"


def _count(value: float) -> str:
    return "–" if value != value else format_number(round(value))


def _number(value: float) -> str:
    return "–" if value != value else format_number(value)


def _ratio(value: float) -> str:
    return "–" if value != value else f"{value:.2f}"


def formatter_for(metric: str, values: Iterable[float] = ()) -> Formatter:
    """The label format that suits a metric: counts, durations, shares or plain numbers."""
    name = metric.lower()
    if "duration" in name or name.endswith(("_time", "_seconds")):
        return humanize_duration
    if name.endswith(("share", "probability", "rate", "percent")):
        return _percent
    if name in ("dependency", "significance", "p_value"):
        return _ratio
    finite = [v for v in values if v == v and math.isfinite(v)]
    if "frequency" in name or "count" in name or (finite and all(v == int(v) for v in finite)):
        return _count
    return _number


def signed(format: Formatter) -> Formatter:
    """The same format with an explicit plus sign for positive values."""

    def with_sign(value: float) -> str:
        text = format(value)
        return f"+{text}" if value > 0 and not text.startswith("+") else text

    return with_sign


_TITLES = {
    "frequency": "Frequency",
    "case_frequency": "Cases",
    "mean_duration": "Mean time between activities",
    "median_duration": "Median time between activities",
    "min_duration": "Shortest time between activities",
    "max_duration": "Longest time between activities",
    "mean_service_time": "Mean service time",
    "median_service_time": "Median service time",
    "min_service_time": "Shortest service time",
    "max_service_time": "Longest service time",
    "dependency": "Dependency",
}


def metric_rank(metric: str) -> tuple[int, str]:
    """Sort key that lists the well-known metric layers first, in a fixed order."""
    known = list(_TITLES)
    return (known.index(metric) if metric in known else len(known), metric)


def metric_title(metric: str) -> str:
    """A legend heading for a metric layer name."""
    return _TITLES.get(metric, metric.replace("_", " ").strip().capitalize() or "Value")


def tip_meta(
    role: Literal["node", "edge", "label"],
    tip: str,
    *,
    key: str | None = None,
    source: str | None = None,
    target: str | None = None,
) -> Meta:
    """Interactive metadata from tooltip text: a heading, then ``name: value`` rows."""
    head, *rest = tip.split("\n")
    rows: list[tuple[str, str]] = []
    for line in rest:
        name, found, value = line.rpartition(": ")
        rows.append((name, value) if found else ("", line))
    return Meta(role, key=key, source=source, target=target, label=head, info=tuple(rows))


# ---------------------------------------------------------------------- labels


def fit_label(
    text: str, *, size: float, bold: bool = False, max_width: float = 150.0, max_lines: int = 2
) -> str:
    """Wrap a label into at most ``max_lines`` lines of ``max_width``; the rest becomes ``…``."""
    cleaned = " ".join(str(text).split()) or " "
    return wrap_text(
        cleaned, max_width, size=size, weight="bold" if bold else "normal", max_lines=max_lines
    )


def chip_size(text: str, size: float) -> tuple[float, float]:
    """Size of the background box behind an edge label."""
    width, height = measure_text(text, size=size)
    return width + 2 * _CHIP_PAD_X, height + 2 * _CHIP_PAD_Y


def chip(
    x: float, y: float, text: str, *, size: float, ink: str, background: str, opacity: float = 1.0
) -> list[Element]:
    """An edge label centered at ``(x, y)`` on a box in the background color."""
    width, height = chip_size(text, size)
    return [
        Rect(x - width / 2, y - height / 2, width, height, 3.0, fill=background, opacity=opacity),
        Text(x, y, text, size, fill=ink, anchor="middle", baseline="middle", opacity=opacity),
    ]


def edge_path(
    route: EdgeRoute | Sequence[tuple[float, float]],
    *,
    stroke: str,
    width: float,
    arrow: bool = True,
    dash: tuple[float, ...] = (),
    opacity: float = 1.0,
) -> Path:
    """The curve of a laid-out edge, with a tidy arrowhead at its target."""
    points = route.points if isinstance(route, EdgeRoute) else route
    return Path.bezier(
        points,
        stroke=stroke,
        stroke_width=width,
        end_arrow=Arrow("triangle", 0.82) if arrow else "none",
        dash=dash,
        cap="butt" if dash else "round",
        opacity=opacity,
    )


# ---------------------------------------------------------------------- pieces

_F = TypeVar("_F")


def diagram_piece(kind: Callable[..., _F], /) -> Callable[[Callable[..., Any]], _F]:
    """Turn a drawing function into a piece whose calls are typed by the protocol ``kind``.

    A drawing returns a `Diagram`, or the `Axes` it was given with ``ax=``. The generic
    type of a piece cannot say that, so every drawing function declares a protocol with
    the four cases (eager or deferred, with or without ``ax``) and is checked against it.
    """

    def decorate(function: Callable[..., Any]) -> _F:
        return cast("_F", piece(function))

    return decorate


# ---------------------------------------------------------------------- assembly


def assemble(
    elements: Sequence[Element],
    size: tuple[float, float],
    *,
    theme: Theme,
    title: str | None = None,
    legends: Sequence[Group] = (),
    description: str | None = None,
    ax: Axes | None = None,
) -> Diagram | Axes:
    """Put the drawing, its title and its legends into a scene.

    ``elements`` use the coordinates of a box of ``size`` with its corner at the origin.
    Returns a `Diagram`, or the axes when ``ax`` is given.
    """
    width, height = size
    blocks: list[Element] = []
    top = PADDING
    inner = max(width, 1.0)
    if title:
        heading = fit_label(
            title, size=theme.title_font_size, bold=True, max_width=max(inner, 260.0), max_lines=2
        )
        text_width, text_height = measure_text(heading, size=theme.title_font_size, weight="bold")
        blocks.append(
            Text(
                PADDING,
                top,
                heading,
                theme.title_font_size,
                fill=theme.ink,
                weight="bold",
                baseline="top",
            )
        )
        top += text_height + theme.spacing * 1.5
        inner = max(inner, text_width)
    row: list[tuple[Group, float, float]] = []
    for legend in legends:
        box = bounds(legend)
        if box is not None:
            row.append((legend, box[2] - box[0], box[3] - box[1]))
    gap = theme.spacing * 3.5
    legend_width = sum(w for _, w, _ in row) + gap * max(0, len(row) - 1)
    inner = max(inner, legend_width)
    blocks.append(Group(tuple(elements), translate=(PADDING + (inner - width) / 2, top)))
    bottom = top + max(height, 1.0)
    if row:
        bottom += theme.spacing * 2.5
        x = PADDING
        for legend, w, _ in row:
            blocks.append(Group((legend,), translate=(x, bottom)))
            x += w + gap
        bottom += max(h for _, _, h in row)
    scene = Scene(
        inner + 2 * PADDING,
        bottom + PADDING,
        tuple(blocks),
        background=theme.background,
        font=theme.font,
        title=description or title,
    )
    diagram = Diagram(scene)
    if ax is not None:
        diagram.draw(ax)
        return ax
    return diagram


def _nice(value: float, up: bool) -> float:
    """The nearest 1, 2 or 5 times a power of ten at or beyond ``value``."""
    if value <= 0 or not math.isfinite(value):
        return value
    power = 10.0 ** math.floor(math.log10(value))
    steps = (1.0, 2.0, 5.0, 10.0)
    if up:
        return next(step * power for step in steps if step * power >= value * (1 - 1e-9))
    return next(step * power for step in reversed(steps) if step * power <= value * (1 + 1e-9))


def flow_legend(
    scale: WidthScale,
    values: Iterable[float],
    *,
    title: str,
    format: Formatter,
    theme: Theme,
    color: str | None = None,
    sample: float = 28.0,
) -> Group | None:
    """Explain line widths with two or three round values that occur in the data.

    Never zero, and never two samples that look the same: a value is shown only when its
    line is visibly wider than the previous one.
    """
    finite = sorted(v for v in values if v > 0 and math.isfinite(v))
    if not finite:
        return None
    lo, hi = finite[0], finite[-1]
    low = _nice(lo, up=True)
    high = _nice(hi, up=False)
    if high < lo:
        high = hi
    if low > high:
        low = lo
    middle = _nice(((math.sqrt(low) + math.sqrt(high)) / 2) ** 2, up=False)
    shown: list[float] = []
    for value in (low, middle, high):
        if lo <= value <= hi and (not shown or scale(value) - scale(shown[-1]) >= 0.9):
            shown.append(value)
    if shown[-1] != high and len(shown) > 1 and scale(high) - scale(shown[-2]) >= 0.9:
        shown[-1] = high
    size = theme.small_font_size
    line = measure_text("0", size=size).height
    elements: list[Element] = [Text(0, 0, title, size, fill=theme.muted, baseline="top")]
    y = line + theme.spacing * 0.75 + line / 2
    x = 0.0
    for value in shown:
        label = format(value)
        elements.append(
            Path.line(
                [(x, y), (x + sample, y)], stroke=color or theme.edge, stroke_width=scale(value)
            )
        )
        x += sample + theme.spacing * 0.75
        elements.append(Text(x, y, label, size, fill=theme.muted, baseline="middle"))
        x += measure_text(label, size=size).width + theme.spacing * 1.5
    return Group(tuple(elements))
