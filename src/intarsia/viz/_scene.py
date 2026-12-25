"""The scene graph: immutable shapes that know nothing about how they are drawn."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from intarsia.viz._color import ColorLike, normalize_paint
from intarsia.viz._errors import RenderError
from intarsia.viz._text import (
    LINE_HEIGHT,
    MIDDLE_SHIFT,
    Weight,
    line_width,
    measure_text,
    normalize_text,
)

__all__ = [
    "DEFAULT_FONT",
    "Arrow",
    "ArrowKind",
    "Bounds",
    "Circle",
    "Element",
    "Ellipse",
    "Group",
    "Meta",
    "Path",
    "Point",
    "Polygon",
    "Rect",
    "Scene",
    "Shadow",
    "Shape",
    "Text",
    "bounds",
]

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]
ArrowKind = Literal["triangle", "vee", "dot", "none"]

DEFAULT_FONT: tuple[str, ...] = (
    "Helvetica Neue",
    "Segoe UI",
    "Arial",
    "Liberation Sans",
    "Apple SD Gothic Neo",
    "Malgun Gothic",
    "Noto Sans KR",
    "Noto Sans CJK KR",
    "NanumGothic",
    "DejaVu Sans",
)
"""Default font stack: neutral sans-serifs first, then Korean system fonts."""

_T = TypeVar("_T")


def _set(obj: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(obj, name, value)


def _number(value: float, what: str, *, minimum: float = -math.inf) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise RenderError(f"{what} must be a number, got {value!r}.") from None
    if not math.isfinite(number) or number < minimum:
        limit = f" >= {minimum:g}" if minimum > -math.inf else ""
        raise RenderError(f"{what} must be a finite number{limit}, got {value!r}.")
    return number


def _choice(value: _T, allowed: Sequence[_T], what: str) -> _T:
    if value not in allowed:
        options = ", ".join(repr(a) for a in allowed)
        raise RenderError(f"{what} must be one of {options}; got {value!r}.")
    return value


def _opacity(value: float) -> float:
    number = _number(value, "opacity", minimum=0.0)
    if number > 1:
        raise RenderError(f"opacity must be between 0 and 1, got {value!r}.")
    return number


def _points(points: Iterable[Sequence[float]], what: str) -> tuple[Point, ...]:
    out: list[Point] = []
    for point in points:
        try:
            x, y = point
        except (TypeError, ValueError):
            raise RenderError(f"{what} must be (x, y) pairs, got {point!r}.") from None
        out.append((_number(x, what), _number(y, what)))
    return tuple(out)


@dataclass(frozen=True)
class Shadow:
    """A soft drop shadow for filled shapes.

    Parameters
    ----------
    dx, dy
        Offset in pixels.
    blur
        Blur radius in pixels, as in CSS (twice the standard deviation).
    color
        Shadow color, normally translucent.

    Examples
    --------
    >>> from intarsia.viz import Rect, Shadow
    >>> card = Rect(0, 0, 120, 40, 6, fill="white", shadow=Shadow(dy=2.0, blur=6.0))
    >>> card.shadow.blur
    6.0
    """

    dx: float = 0.0
    dy: float = 1.0
    blur: float = 3.0
    color: ColorLike = "#0000001f"

    def __post_init__(self) -> None:
        _set(
            self,
            dx=_number(self.dx, "Shadow.dx"),
            dy=_number(self.dy, "Shadow.dy"),
            blur=_number(self.blur, "Shadow.blur", minimum=0.0),
            color=normalize_paint(self.color) or "#00000000",
        )


@dataclass(frozen=True)
class Arrow:
    """An arrowhead. Its size grows with the stroke width of the path it sits on.

    Parameters
    ----------
    kind
        ``"triangle"`` (filled), ``"vee"`` (open chevron), ``"dot"`` or ``"none"``.
    size
        Multiplier on the default size.

    Examples
    --------
    >>> from intarsia.viz import Arrow, Path
    >>> edge = Path.line([(0, 0), (60, 0)], stroke="gray", end_arrow=Arrow("vee", 1.5))
    >>> Arrow("vee", 1.5).length(2.0) > Arrow("vee").length(2.0)
    True
    """

    kind: ArrowKind = "triangle"
    size: float = 1.0

    def __post_init__(self) -> None:
        _choice(self.kind, ("triangle", "vee", "dot", "none"), "Arrow.kind")
        _set(self, size=_number(self.size, "Arrow.size", minimum=0.0))

    def length(self, stroke_width: float) -> float:
        """Length of the head along the path, in pixels.

        A constant plus a multiple of the stroke width: hairlines keep a visible head and
        thick edges do not end in a giant one.
        """
        return self.size * (5.0 + 2.0 * stroke_width)


@dataclass(frozen=True, kw_only=True)
class Shape:
    """Styling shared by all shapes. Not drawn itself.

    Parameters
    ----------
    fill, stroke
        Colors, or ``None`` for no fill or outline (the default for both).
    stroke_width
        Outline width in pixels.
    dash
        Alternating on and off lengths in pixels; empty for a solid line.
    cap, join
        Line ends (``"butt"``, ``"round"``, ``"square"``) and corners (``"miter"``,
        ``"round"``, ``"bevel"``).
    opacity
        Multiplies the alpha of fill, stroke and shadow.
    shadow
        Optional `Shadow`; only filled shapes cast one.

    Examples
    --------
    `Shape` is the common base of `Rect`, `Circle`, `Ellipse`, `Polygon` and `Path`; create
    one of those:

    >>> from intarsia.viz import Circle, Shape
    >>> isinstance(Circle(10, 10, 4, fill="#3366cc"), Shape)
    True
    """

    fill: ColorLike | None = None
    stroke: ColorLike | None = None
    stroke_width: float = 1.0
    dash: tuple[float, ...] = ()
    cap: Literal["butt", "round", "square"] = "butt"
    join: Literal["miter", "round", "bevel"] = "round"
    opacity: float = 1.0
    shadow: Shadow | None = None

    def __post_init__(self) -> None:
        dash = tuple(_number(d, "dash", minimum=0.0) for d in self.dash)
        if dash and sum(dash) == 0:
            raise RenderError("dash needs at least one positive length; use () for solid.")
        _set(
            self,
            fill=normalize_paint(self.fill),
            stroke=normalize_paint(self.stroke),
            stroke_width=_number(self.stroke_width, "stroke_width", minimum=0.0),
            dash=dash * 2 if len(dash) % 2 else dash,
            opacity=_opacity(self.opacity),
        )
        _choice(self.cap, ("butt", "round", "square"), "cap")
        _choice(self.join, ("miter", "round", "bevel"), "join")


@dataclass(frozen=True)
class Rect(Shape):
    """A rectangle given by its top-left corner, optionally with rounded corners.

    Examples
    --------
    >>> from intarsia.viz import Rect
    >>> Rect(10, 10, 80, 30, radius=6, fill="white", stroke="#ccc").fill
    '#ffffff'
    """

    x: float
    y: float
    width: float
    height: float
    radius: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        width = _number(self.width, "Rect.width", minimum=0.0)
        height = _number(self.height, "Rect.height", minimum=0.0)
        radius = _number(self.radius, "Rect.radius", minimum=0.0)
        _set(
            self,
            x=_number(self.x, "Rect.x"),
            y=_number(self.y, "Rect.y"),
            width=width,
            height=height,
            radius=min(radius, width / 2, height / 2),
        )


@dataclass(frozen=True)
class Circle(Shape):
    """A circle given by its center and radius.

    Examples
    --------
    >>> from intarsia.viz import Circle, bounds
    >>> bounds(Circle(10, 10, 4, fill="#3366cc"))
    (6.0, 6.0, 14.0, 14.0)
    """

    cx: float
    cy: float
    r: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _set(
            self,
            cx=_number(self.cx, "Circle.cx"),
            cy=_number(self.cy, "Circle.cy"),
            r=_number(self.r, "Circle.r", minimum=0.0),
        )


@dataclass(frozen=True)
class Ellipse(Shape):
    """An axis-aligned ellipse given by its center and two radii.

    Examples
    --------
    >>> from intarsia.viz import Ellipse, bounds
    >>> bounds(Ellipse(20, 10, 12, 6, stroke="black"))
    (8.0, 4.0, 32.0, 16.0)
    """

    cx: float
    cy: float
    rx: float
    ry: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _set(
            self,
            cx=_number(self.cx, "Ellipse.cx"),
            cy=_number(self.cy, "Ellipse.cy"),
            rx=_number(self.rx, "Ellipse.rx", minimum=0.0),
            ry=_number(self.ry, "Ellipse.ry", minimum=0.0),
        )


@dataclass(frozen=True)
class Polygon(Shape):
    """A closed polygon through ``points`` (at least three).

    Examples
    --------
    >>> from intarsia.viz import Polygon, bounds
    >>> bounds(Polygon(((0, 0), (10, 0), (5, 8)), fill="#3366cc"))
    (0.0, 0.0, 10.0, 8.0)
    """

    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        points = _points(self.points, "Polygon points")
        if len(points) < 3:
            raise RenderError(f"Polygon needs at least 3 points, got {len(points)}.")
        _set(self, points=points)


@dataclass(frozen=True)
class Path(Shape):
    """A connected run of straight lines and cubic Bezier curves, with optional arrowheads.

    Usually built with `Path.line` or `Path.bezier`.

    Parameters
    ----------
    start
        First point.
    segments
        Each segment is the tuple of points that follow the current one: ``(end,)`` is a
        line, ``(control1, control2, end)`` a cubic Bezier curve.
    closed
        Join the end to the start.
    start_arrow, end_arrow
        An `Arrow`, or just its kind such as ``"triangle"``. Heads are drawn in the stroke
        color with their tip exactly on the end of the path; the line is shortened so that
        it never shows through.

    Examples
    --------
    >>> from intarsia.viz import Path
    >>> curve = Path.bezier(
    ...     [(0, 0), (20, 0), (20, 30), (40, 30)], stroke="gray", end_arrow="triangle"
    ... )
    >>> curve.start, len(curve.segments)
    ((0.0, 0.0), 1)
    >>> Path.line([(0, 0), (10, 0), (10, 10)], stroke="black").segments[-1]
    ((10.0, 10.0),)
    """

    start: Point
    segments: tuple[tuple[Point, ...], ...]
    closed: bool = field(default=False, kw_only=True)
    start_arrow: Arrow | ArrowKind = field(default="none", kw_only=True)
    end_arrow: Arrow | ArrowKind = field(default="none", kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        segments = tuple(_points(segment, "Path segment points") for segment in self.segments)
        if not segments:
            raise RenderError("Path needs at least one segment.")
        for segment in segments:
            if len(segment) not in (1, 3):
                raise RenderError(
                    f"A Path segment has 1 point (line) or 3 (cubic curve), got {len(segment)}."
                )
        arrows = {}
        for name in ("start_arrow", "end_arrow"):
            arrow = getattr(self, name)
            arrows[name] = arrow if isinstance(arrow, Arrow) else Arrow(arrow)
            if self.closed and arrows[name].kind != "none":
                raise RenderError("A closed Path has no ends, so it cannot carry arrowheads.")
        _set(self, start=_points([self.start], "Path.start")[0], segments=segments, **arrows)

    @classmethod
    def line(
        cls,
        points: Iterable[Sequence[float]],
        /,
        *,
        closed: bool = False,
        start_arrow: Arrow | ArrowKind = "none",
        end_arrow: Arrow | ArrowKind = "none",
        fill: ColorLike | None = None,
        stroke: ColorLike | None = None,
        stroke_width: float = 1.0,
        dash: tuple[float, ...] = (),
        cap: Literal["butt", "round", "square"] = "butt",
        join: Literal["miter", "round", "bevel"] = "round",
        opacity: float = 1.0,
        shadow: Shadow | None = None,
    ) -> Path:
        """A polyline through two or more points.

        Examples
        --------
        >>> from intarsia.viz import Path
        >>> Path.line([(0, 0), (10, 0), (10, 5)], stroke="black").end
        (10.0, 5.0)
        """
        pts = _points(points, "Path.line points")
        if len(pts) < 2:
            raise RenderError(f"Path.line needs at least 2 points, got {len(pts)}.")
        return cls(
            pts[0],
            tuple((p,) for p in pts[1:]),
            closed=closed,
            start_arrow=start_arrow,
            end_arrow=end_arrow,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            dash=dash,
            cap=cap,
            join=join,
            opacity=opacity,
            shadow=shadow,
        )

    @classmethod
    def bezier(
        cls,
        control_points: Iterable[Sequence[float]],
        /,
        *,
        closed: bool = False,
        start_arrow: Arrow | ArrowKind = "none",
        end_arrow: Arrow | ArrowKind = "none",
        fill: ColorLike | None = None,
        stroke: ColorLike | None = None,
        stroke_width: float = 1.0,
        dash: tuple[float, ...] = (),
        cap: Literal["butt", "round", "square"] = "butt",
        join: Literal["miter", "round", "bevel"] = "round",
        opacity: float = 1.0,
        shadow: Shadow | None = None,
    ) -> Path:
        """A piecewise cubic Bezier curve from its control polygon.

        ``control_points`` holds ``3 n + 1`` points: the start, then two control points and
        an end point per piece. An ``(m, 2)`` array works too.

        Examples
        --------
        >>> from intarsia.viz import Path
        >>> curve = Path.bezier([(0, 0), (0, 5), (10, 5), (10, 10)], stroke="black")
        >>> len(curve.segments), curve.end
        (1, (10.0, 10.0))
        """
        pts = _points(control_points, "Path.bezier points")
        if len(pts) < 4 or len(pts) % 3 != 1:
            raise RenderError(
                f"Path.bezier needs 3n + 1 control points (4, 7, 10, ...), got {len(pts)}."
            )
        return cls(
            pts[0],
            tuple(pts[i : i + 3] for i in range(1, len(pts), 3)),
            closed=closed,
            start_arrow=start_arrow,
            end_arrow=end_arrow,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            dash=dash,
            cap=cap,
            join=join,
            opacity=opacity,
            shadow=shadow,
        )

    @property
    def end(self) -> Point:
        """Last point."""
        return self.segments[-1][-1]


@dataclass(frozen=True)
class TextLine:
    """One line of a `Text`, resolved to where and how large it is drawn."""

    text: str
    x: float
    baseline: float
    width: float


@dataclass(frozen=True)
class Text:
    """A label of one or more lines (separated by ``\\n``).

    Parameters
    ----------
    x, y
        Anchor position.
    text
        The label. It is stored in normalized form (composed Unicode, no control characters).
    size
        Font size in pixels.
    fill
        Text color.
    anchor
        Which part of each line sits at ``x``: ``"start"``, ``"middle"`` or ``"end"``.
    baseline
        What sits at ``y``: ``"alphabetic"`` (the first baseline), or the ``"top"``,
        ``"middle"`` or ``"bottom"`` of the whole block as measured by `measure_text`.
    weight, italic
        Font style.
    max_width
        If the measured text is wider, the font shrinks until it fits. To shorten or break
        the text instead, use `truncate_text` or `wrap_text` first.
    line_height
        Distance between baselines as a multiple of ``size``.
    halo, halo_width
        Color and width of an outline behind the glyphs, to keep labels readable on top of
        lines.
    font
        Font family names overriding `Scene.font`.
    opacity
        Multiplies the alpha of the text.

    Examples
    --------
    >>> from intarsia.viz import Diagram, Scene, Text
    >>> label = Text(60, 20, "register request", 12, anchor="middle", weight="bold")
    >>> "register request" in Diagram(Scene(120, 40, [label])).to_svg()
    True
    """

    x: float
    y: float
    text: str
    size: float = 13.0
    fill: ColorLike | None = field(default="#191919", kw_only=True)
    anchor: Literal["start", "middle", "end"] = field(default="start", kw_only=True)
    baseline: Literal["alphabetic", "top", "middle", "bottom"] = field(
        default="alphabetic", kw_only=True
    )
    weight: Weight = field(default="normal", kw_only=True)
    italic: bool = field(default=False, kw_only=True)
    max_width: float | None = field(default=None, kw_only=True)
    line_height: float = field(default=LINE_HEIGHT, kw_only=True)
    halo: ColorLike | None = field(default=None, kw_only=True)
    halo_width: float = field(default=2.0, kw_only=True)
    font: tuple[str, ...] | None = field(default=None, kw_only=True)
    opacity: float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        size = _number(self.size, "Text.size", minimum=0.0)
        if size == 0:
            raise RenderError("Text.size must be positive, got 0.")
        if self.max_width is not None:
            max_width = _number(self.max_width, "Text.max_width", minimum=0.0)
            if max_width == 0:
                raise RenderError("Text.max_width must be positive, got 0.")
            _set(self, max_width=max_width)
        _choice(self.anchor, ("start", "middle", "end"), "Text.anchor")
        _choice(self.baseline, ("alphabetic", "top", "middle", "bottom"), "Text.baseline")
        _choice(self.weight, ("normal", "bold"), "Text.weight")
        _set(
            self,
            x=_number(self.x, "Text.x"),
            y=_number(self.y, "Text.y"),
            text=normalize_text(str(self.text)),
            size=size,
            fill=normalize_paint(self.fill),
            line_height=_number(self.line_height, "Text.line_height", minimum=0.0),
            halo=normalize_paint(self.halo),
            halo_width=_number(self.halo_width, "Text.halo_width", minimum=0.0),
            font=None if self.font is None else _font(self.font),
            opacity=_opacity(self.opacity),
        )

    @property
    def drawn_size(self) -> float:
        """Font size after shrinking to ``max_width``."""
        if self.max_width is None:
            return self.size
        width = measure_text(
            self.text, size=self.size, weight=self.weight, italic=self.italic
        ).width
        return self.size * min(1.0, self.max_width / width) if width else self.size

    def lines(self) -> list[TextLine]:
        """Every line with its anchor x, alphabetic baseline and measured width."""
        size = self.drawn_size
        lines = self.text.split("\n")
        step = size * self.line_height
        top = {"middle": self.y - len(lines) * step / 2, "bottom": self.y - len(lines) * step}
        first = top.get(self.baseline, self.y) + step / 2 + MIDDLE_SHIFT * size
        if self.baseline == "alphabetic":
            first = self.y
        return [
            TextLine(
                line, self.x, first + i * step, line_width(line, size, self.weight, self.italic)
            )
            for i, line in enumerate(lines)
        ]


def _font(font: str | Iterable[str]) -> tuple[str, ...]:
    names = (font,) if isinstance(font, str) else tuple(font)
    cleaned = tuple(re.sub("[\"'\\\\;]", "", name).strip() for name in names)
    if not cleaned or not all(cleaned):
        raise RenderError(f"font must be one or more family names, got {font!r}.")
    return cleaned


_DATA_KEY = re.compile(r"[a-z][a-z0-9_.-]*")


def _clean(value: object) -> str | None:
    return None if value is None else normalize_text(str(value))


@dataclass(frozen=True)
class Meta:
    """What an element *is*, for interactive output: its identity and the numbers behind it.

    Static output ignores it. ``Diagram.to_html()`` uses it for tooltips and for
    emphasizing a node together with its edges.

    Parameters
    ----------
    role
        ``"node"``, ``"edge"`` or ``"label"`` (a label that belongs to an edge).
    key
        Identity of a node among the nodes of the diagram.
    source, target
        For an edge (and its label): the keys of the nodes it connects.
    label
        Heading of the tooltip.
    info
        ``(name, value)`` rows of the tooltip, already formatted for people. Given as a
        mapping or as pairs; the order is kept.

    Examples
    --------
    >>> from intarsia.viz import Meta
    >>> Meta("node", key="a", label="Register", info={"Frequency": "1,204"}).info
    (('Frequency', '1,204'),)
    """

    role: Literal["node", "edge", "label"]
    key: str | None = field(default=None, kw_only=True)
    source: str | None = field(default=None, kw_only=True)
    target: str | None = field(default=None, kw_only=True)
    label: str | None = field(default=None, kw_only=True)
    info: Mapping[str, object] | tuple[tuple[str, str], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        _choice(self.role, ("node", "edge", "label"), "Meta.role")
        pairs = self.info.items() if isinstance(self.info, Mapping) else self.info
        _set(
            self,
            key=_clean(self.key),
            source=_clean(self.source),
            target=_clean(self.target),
            label=_clean(self.label),
            info=tuple(
                (normalize_text(str(name)), normalize_text(str(value))) for name, value in pairs
            ),
        )


@dataclass(frozen=True)
class Group:
    """Elements that move, fade and carry metadata together.

    Parameters
    ----------
    children
        Shapes, texts and groups, drawn in order.
    translate
        Offset ``(dx, dy)`` added to every child.
    opacity
        Multiplies the opacity of every child. (Children that overlap inside a faded group
        therefore show through each other, identically in every backend.)
    title
        Tooltip text (SVG only).
    id, classes, data
        ``id``, ``class`` and ``data-*`` attributes for the SVG output. ``data`` is given as
        a mapping and stored as sorted ``(key, value)`` pairs of strings.
    meta
        Identity and numbers of the element for interactive output (`Meta`); ignored by
        static output.

    Examples
    --------
    >>> from intarsia.viz import Circle, Group
    >>> node = Group([Circle(0, 0, 5)], translate=(20, 20), data={"activity": "a"})
    >>> node.data
    (('activity', 'a'),)
    """

    children: tuple[Element, ...]
    translate: Point = field(default=(0.0, 0.0), kw_only=True)
    opacity: float = field(default=1.0, kw_only=True)
    title: str | None = field(default=None, kw_only=True)
    id: str | None = field(default=None, kw_only=True)
    classes: tuple[str, ...] = field(default=(), kw_only=True)
    data: Mapping[str, object] | tuple[tuple[str, str], ...] = field(default=(), kw_only=True)
    meta: Meta | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.meta is not None and not isinstance(self.meta, Meta):
            raise RenderError(f"Group.meta must be a Meta, got {type(self.meta).__name__}.")
        pairs = self.data.items() if isinstance(self.data, Mapping) else self.data
        data = tuple(sorted((str(k), normalize_text(str(v))) for k, v in pairs))
        for key, _ in data:
            if not _DATA_KEY.fullmatch(key):
                raise RenderError(
                    f"Group.data key {key!r} cannot become a data- attribute; use lowercase "
                    "letters, digits, '-', '_' or '.', starting with a letter."
                )
        classes = self.classes.split() if isinstance(self.classes, str) else self.classes
        _set(
            self,
            children=_elements(self.children, "Group.children"),
            translate=_points([self.translate], "Group.translate")[0],
            opacity=_opacity(self.opacity),
            title=None if self.title is None else normalize_text(str(self.title)),
            id=None if self.id is None else normalize_text(str(self.id)),
            classes=tuple(normalize_text(str(c)) for c in classes),
            data=data,
        )


Element = Rect | Circle | Ellipse | Polygon | Path | Text | Group
"""Anything that can be placed in a `Scene` or a `Group`."""

_ELEMENT_TYPES = (Rect, Circle, Ellipse, Polygon, Path, Text, Group)


def _elements(elements: Iterable[Element], what: str) -> tuple[Element, ...]:
    if isinstance(elements, _ELEMENT_TYPES):
        elements = (elements,)
    out = tuple(elements)
    for element in out:
        if not isinstance(element, _ELEMENT_TYPES):
            raise RenderError(
                f"{what} must be shapes, texts or groups, got {type(element).__name__}."
            )
    return out


@dataclass(frozen=True)
class Scene:
    """A drawing: a size, an optional background and an ordered list of elements.

    Coordinates are abstract pixels with the origin at the top left and y growing downward.
    Later elements are drawn on top. Anything outside the size is clipped.

    Parameters
    ----------
    width, height
        Size in pixels; both positive.
    elements
        What to draw.
    background
        Background color, or ``None`` for transparent.
    font
        Font family names tried in order for all text.
    title
        Accessible name of the drawing (``aria-label`` in SVG).

    Examples
    --------
    >>> from intarsia.viz import Rect, Scene
    >>> scene = Scene(100, 40, [Rect(5, 5, 90, 30, fill="#eee")], background="white")
    >>> len(scene.elements)
    1
    """

    width: float
    height: float
    elements: tuple[Element, ...] = ()
    background: ColorLike | None = field(default=None, kw_only=True)
    font: tuple[str, ...] = field(default=DEFAULT_FONT, kw_only=True)
    title: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        width = _number(self.width, "Scene.width", minimum=0.0)
        height = _number(self.height, "Scene.height", minimum=0.0)
        if not width or not height:
            raise RenderError(f"A Scene needs a positive size, got {width:g} x {height:g}.")
        _set(
            self,
            width=width,
            height=height,
            elements=_elements(self.elements, "Scene.elements"),
            background=normalize_paint(self.background),
            font=_font(self.font),
            title=None if self.title is None else normalize_text(str(self.title)),
        )

    @classmethod
    def fit(
        cls,
        elements: Iterable[Element],
        /,
        *,
        padding: float = 16.0,
        background: ColorLike | None = None,
        font: tuple[str, ...] = DEFAULT_FONT,
        title: str | None = None,
    ) -> Scene:
        """A scene just large enough for ``elements`` plus ``padding`` on every side.

        Stroke widths, arrowheads and shadows are not part of the bounds; ``padding``
        should cover them.

        Examples
        --------
        >>> from intarsia.viz import Circle, Scene
        >>> scene = Scene.fit([Circle(0, 0, 10, fill="black")], padding=5)
        >>> scene.width, scene.height
        (30.0, 30.0)
        """
        children = _elements(elements, "Scene.fit elements")
        box = bounds(children)
        if box is None:
            raise RenderError("Scene.fit needs at least one non-empty element.")
        x0, y0, x1, y1 = box
        moved = Group(children, translate=(padding - x0, padding - y0))
        return cls(
            x1 - x0 + 2 * padding,
            y1 - y0 + 2 * padding,
            (moved,),
            background=background,
            font=font,
            title=title,
        )


# ---------------------------------------------------------------------------- bounds


def _cubic_extent(p0: float, p1: float, p2: float, p3: float) -> list[float]:
    """Values of one coordinate at the ends and interior extrema of a cubic."""
    a = -p0 + 3 * p1 - 3 * p2 + p3
    b = 2 * (p0 - 2 * p1 + p2)
    c = p1 - p0
    roots: list[float] = []
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            roots = [-c / b]
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            roots = [(-b + s * math.sqrt(disc)) / (2 * a) for s in (1, -1)]
    values = [p0, p3]
    for t in roots:
        if 0 < t < 1:
            u = 1 - t
            values.append(u**3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t**3 * p3)
    return values


def _path_bounds(path: Path) -> Bounds:
    xs, ys = [path.start[0]], [path.start[1]]
    current = path.start
    for segment in path.segments:
        if len(segment) == 3:
            points = (current, *segment)
            xs += _cubic_extent(*(p[0] for p in points))
            ys += _cubic_extent(*(p[1] for p in points))
        else:
            xs.append(segment[0][0])
            ys.append(segment[0][1])
        current = segment[-1]
    return min(xs), min(ys), max(xs), max(ys)


def _text_bounds(text: Text) -> Bounds | None:
    if not text.text.strip():
        return None
    size = text.drawn_size
    boxes: list[Bounds] = []
    for line in text.lines():
        shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[text.anchor] * line.width
        middle = line.baseline - MIDDLE_SHIFT * size
        half = LINE_HEIGHT * size / 2
        boxes.append((line.x - shift, middle - half, line.x - shift + line.width, middle + half))
    return _union(boxes)


def _union(boxes: Sequence[Bounds]) -> Bounds | None:
    if not boxes:
        return None
    x0, y0, x1, y1 = zip(*boxes, strict=True)
    return min(x0), min(y0), max(x1), max(y1)


def bounds(element: Element | Iterable[Element], /) -> Bounds | None:
    """Geometric extent ``(x0, y0, x1, y1)`` of an element or several elements.

    Uses the measured size of text and ignores stroke widths, arrowheads and shadows.
    ``None`` when there is nothing to draw.

    Examples
    --------
    >>> from intarsia.viz import Circle, Group, bounds
    >>> bounds(Group([Circle(0, 0, 5)], translate=(10, 20)))
    (5.0, 15.0, 15.0, 25.0)
    """
    match element:
        case Rect(x=x, y=y, width=w, height=h):
            return x, y, x + w, y + h
        case Circle(cx=cx, cy=cy, r=r):
            return cx - r, cy - r, cx + r, cy + r
        case Ellipse(cx=cx, cy=cy, rx=rx, ry=ry):
            return cx - rx, cy - ry, cx + rx, cy + ry
        case Polygon(points=points):
            xs, ys = zip(*points, strict=True)
            return min(xs), min(ys), max(xs), max(ys)
        case Path():
            return _path_bounds(element)
        case Text():
            return _text_bounds(element)
        case Group(translate=(dx, dy)):
            box = bounds(element.children)
            if box is None:
                return None
            return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy
        case _:
            return _union([box for e in element if (box := bounds(e)) is not None])
