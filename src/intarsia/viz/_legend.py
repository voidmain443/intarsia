"""Legends, built from ordinary scene elements.

Every builder returns a `Group` whose content starts at ``(0, 0)``; place it with
``Group([legend], translate=(x, y))`` and read its size with `bounds`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

from intarsia.viz._geometry import outline
from intarsia.viz._scales import (
    CategoricalScale,
    DivergingScale,
    SequentialScale,
    WidthScale,
    format_number,
)
from intarsia.viz._scene import Circle, Element, Group, Path, Rect, Text, bounds
from intarsia.viz._text import measure_text
from intarsia.viz._theme import Theme, get_theme

__all__ = ["categorical_legend", "color_legend", "width_legend"]

_STRIPS = 64


def _at_origin(elements: list[Element]) -> Group:
    box = bounds(elements)
    assert box is not None
    return Group(tuple(elements), translate=(-box[0], -box[1]), classes=("legend",))


def _title(text: str | None, theme: Theme) -> tuple[list[Element], float]:
    """A heading at the origin and the y where the legend body starts."""
    if not text:
        return [], 0.0
    size = theme.small_font_size
    label = Text(0, 0, text, size, fill=theme.muted, baseline="top", font=theme.font)
    return [label], measure_text(text, size=size).height + theme.spacing / 2


def _readable_ticks(
    ticks: Callable[[int], list[float]],
    count: int,
    place: Callable[[float], float],
    size: Callable[[float], float],
    gap: float,
) -> list[float]:
    """The most ticks, evenly chosen, whose labels do not touch each other."""
    values: list[float] = []
    for n in range(count, 0, -1):
        values = ticks(n)
        if all(
            place(b) - place(a) >= (size(a) + size(b)) / 2 + gap
            for a, b in itertools.pairwise(values)
        ):
            return values
    return values[:1]


def color_legend(
    scale: SequentialScale,
    /,
    *,
    title: str | None = None,
    length: float = 160.0,
    thickness: float = 8.0,
    ticks: int = 4,
    integer: bool = False,
    format: Callable[[float], str] = format_number,
    theme: str | Theme | None = None,
) -> Group:
    """A horizontal color bar with ticks, for a sequential or diverging scale.

    Parameters
    ----------
    scale
        The scale to explain.
    title
        Heading above the bar.
    length, thickness
        Size of the bar in pixels.
    ticks
        How many labels to aim for; labels that would collide are left out.
    integer
        Label whole numbers only (for counts).
    format
        Turns a tick value into its label, e.g. ``intarsia.core.humanize_duration``.
    theme
        Theme for the text; the current one by default.

    Returns
    -------
    Group
        Elements with their top-left corner at ``(0, 0)``.

    Examples
    --------
    >>> from intarsia.viz import Diagram, Scene, SequentialScale, color_legend
    >>> legend = color_legend(SequentialScale((0, 120)), title="Frequency", integer=True)
    >>> "Frequency" in Diagram(Scene(200, 60, [legend])).to_svg()
    True
    """
    t = get_theme(theme)
    elements, top = _title(title, t)
    size = t.small_font_size
    lo, hi = scale.domain
    radius = min(thickness / 2, length / 2)

    # A rounded bar in the first color, strips painted over each other so that no seams show
    # between them, and a rounded cap in the last color.
    elements.append(Rect(0, top, length, thickness, radius, fill=_color_at(scale, 0.0)))
    if lo < hi:
        flat = length - radius
        for i in range(1, _STRIPS):
            left = length * i / _STRIPS
            if radius <= left < flat:
                color = _color_at(scale, (i + 0.5) / _STRIPS)
                elements.append(Rect(left, top, flat - left, thickness, fill=color))
        elements.append(_right_cap(flat, top, radius, thickness, _color_at(scale, 1.0)))
    elements.append(Rect(0, top, length, thickness, radius, stroke=t.other, stroke_width=0.75))

    def place(value: float) -> float:
        return scale.position(value) * length

    def width(value: float) -> float:
        return measure_text(format(value), size=size).width

    y = top + thickness
    values = _readable_ticks(
        lambda n: scale.ticks(n, integer=integer), ticks, place, width, t.spacing
    )
    if (
        isinstance(scale, DivergingScale)
        and lo < hi
        and not (values and min(values) == lo and max(values) == hi)
    ):
        # A scale of differences is read at its ends: label both, whatever the round ticks.
        ends = [lo, scale.center, hi] if lo < scale.center < hi else [lo, hi]
        fits = all(
            place(b) - place(a) >= (width(a) + width(b)) / 2 + t.spacing
            for a, b in itertools.pairwise(ends)
        )
        values = ends if fits else [lo, hi]
    for tick in values:
        x = min(length - radius, max(radius, place(tick)))
        elements.append(Path.line([(x, y + 2), (x, y + 5)], stroke=t.muted, stroke_width=0.75))
        elements.append(
            Text(
                x,
                y + 6,
                format(tick),
                size,
                fill=t.muted,
                anchor="middle",
                baseline="top",
                font=t.font,
            )
        )
    return _at_origin(elements)


def _color_at(scale: SequentialScale, position: float) -> str:
    """The color shown at a fraction of the bar (inverts ``scale.position``)."""
    lo, hi = scale.domain
    for _ in range(50):
        middle = (lo + hi) / 2
        if scale.position(middle) < position:
            lo = middle
        else:
            hi = middle
    return scale((lo + hi) / 2)


def _right_cap(left: float, top: float, radius: float, height: float, color: str) -> Path:
    """The right half of a rounded box ``2 * radius`` wide, starting at its middle."""
    whole = outline(Rect(left - radius, top, 2 * radius, height, radius))
    return Path((left, top), whole.segments[1:4], closed=True, fill=color)


def width_legend(
    scale: WidthScale,
    /,
    *,
    title: str | None = None,
    ticks: int = 3,
    integer: bool = False,
    format: Callable[[float], str] = format_number,
    color: str | None = None,
    sample: float = 28.0,
    theme: str | Theme | None = None,
) -> Group:
    """Sample lines of a few thicknesses with their values, for edge widths.

    Parameters
    ----------
    scale
        The scale to explain.
    title
        Heading above the samples.
    ticks
        How many samples to aim for.
    integer
        Use whole numbers only (for counts).
    format
        Turns a value into its label.
    color
        Line color; the theme's ``edge`` by default.
    sample
        Length of each line in pixels.
    theme
        Theme for text and lines; the current one by default.

    Returns
    -------
    Group
        Elements with their top-left corner at ``(0, 0)``.

    Examples
    --------
    >>> from intarsia.viz import Diagram, Scene, WidthScale, width_legend
    >>> legend = width_legend(WidthScale((0, 500), transform="sqrt"), title="Cases", integer=True)
    >>> "Cases" in Diagram(Scene(240, 60, [legend])).to_svg()
    True
    """
    t = get_theme(theme)
    elements, top = _title(title, t)
    size = t.small_font_size
    middle = top + measure_text("0", size=size).height / 2
    x = 0.0
    values = scale.ticks(ticks, integer=integer)
    if len(values) > ticks + 1:  # keep the largest and an even spacing
        values = values[:: -math.ceil(len(values) / ticks)][::-1]
    for value in values:
        label = format(value)
        elements.append(
            Path.line(
                [(x, middle), (x + sample, middle)],
                stroke=color or t.edge,
                stroke_width=scale(value),
            )
        )
        x += sample + t.spacing * 0.75
        elements.append(Text(x, middle, label, size, fill=t.muted, baseline="middle", font=t.font))
        x += measure_text(label, size=size).width + t.spacing * 1.5
    return _at_origin(elements)


def categorical_legend(
    scale: CategoricalScale,
    /,
    *,
    title: str | None = None,
    other: str | None = None,
    theme: str | Theme | None = None,
) -> Group:
    """One dot and name per category, stacked vertically.

    Parameters
    ----------
    scale
        The scale to explain. Categories that share the ``other`` color are not listed
        one by one.
    title
        Heading above the entries.
    other
        Name for the ``other`` color. By default it is shown as "Other" only if some
        category uses it.
    theme
        Theme for the text; the current one by default.

    Returns
    -------
    Group
        Elements with their top-left corner at ``(0, 0)``.

    Examples
    --------
    >>> from intarsia.viz import CategoricalScale, Diagram, Scene, categorical_legend
    >>> legend = categorical_legend(CategoricalScale(("web", "phone")), title="Channel")
    >>> svg = Diagram(Scene(240, 60, [legend])).to_svg()
    >>> "web" in svg and "phone" in svg
    True
    """
    t = get_theme(theme)
    elements, top = _title(title, t)
    size = t.small_font_size
    row = measure_text("0", size=size).height + t.spacing / 2
    entries = [(str(c), color) for c, color in zip(scale.categories, scale.colors, strict=False)]
    if other is not None or len(scale.categories) > len(scale.colors):
        entries.append((other or "Other", scale.other))
    for i, (name, color) in enumerate(entries):
        y = top + (i + 0.5) * row
        elements.append(Circle(4, y, 4, fill=color))
        elements.append(
            Text(8 + t.spacing * 0.75, y, name, size, fill=t.ink, baseline="middle", font=t.font)
        )
    return _at_origin(elements) if elements else Group(())
