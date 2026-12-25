"""The SVG backend: a pure function from a scene to a string."""

from __future__ import annotations

import hashlib
import json
import math

from intarsia.viz._color import parse_color
from intarsia.viz._geometry import resolve_arrows
from intarsia.viz._scene import (
    Circle,
    Element,
    Ellipse,
    Group,
    Meta,
    Path,
    Polygon,
    Rect,
    Scene,
    Shadow,
    Shape,
    Text,
)

__all__ = ["render_svg"]

Attributes = list[tuple[str, str]]

_GENERIC = {"serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui"}


def _num(value: float, digits: int = 2) -> str:
    """Shortest decimal form after rounding (``-0`` becomes ``0``)."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_attribute(text: str) -> str:
    return _escape(text).replace('"', "&quot;").replace("\n", "&#10;")


def _tag(name: str, attributes: Attributes, content: str | None = None) -> str:
    head = name + "".join(f' {key}="{_escape_attribute(value)}"' for key, value in attributes)
    return f"<{head}/>" if content is None else f"<{head}>{content}</{name}>"


def _paint(name: str, color: str | None, opacity: float) -> Attributes:
    if color is None:
        return [(name, "none")]
    parsed = parse_color(color)
    out = [(name, parsed.rgb_hex)]
    alpha = _num(parsed.a * opacity, 3)
    if alpha != "1":
        out.append((f"{name}-opacity", alpha))
    return out


def _families(font: tuple[str, ...]) -> str:
    names = [name if name in _GENERIC else f"'{name}'" for name in font]
    if not _GENERIC.intersection(font):
        names.append("sans-serif")
    return ",".join(names)


class _Writer:
    """Collects shadow filters while elements are rendered."""

    def __init__(self, metadata: bool = False) -> None:
        self.filters: dict[str, str] = {}
        self.metadata = metadata

    def _shadow(self, shadow: Shadow) -> str:
        color = parse_color(shadow.color)
        key = hashlib.blake2b(repr(shadow).encode(), digest_size=4).hexdigest()
        name = f"intarsia-shadow-{key}"
        if name not in self.filters:
            self.filters[name] = _tag(
                "filter",
                [
                    ("id", name),
                    ("x", "-50%"),
                    ("y", "-50%"),
                    ("width", "200%"),
                    ("height", "200%"),
                    ("color-interpolation-filters", "sRGB"),
                ],
                _tag(
                    "feGaussianBlur",
                    [("in", "SourceAlpha"), ("stdDeviation", _num(shadow.blur / 2))],
                )
                + _tag(
                    "feOffset", [("dx", _num(shadow.dx)), ("dy", _num(shadow.dy)), ("result", "b")]
                )
                + _tag(
                    "feFlood",
                    [("flood-color", color.rgb_hex), ("flood-opacity", _num(color.a, 3))],
                )
                + _tag("feComposite", [("in2", "b"), ("operator", "in")])
                + _tag(
                    "feMerge",
                    [],
                    _tag("feMergeNode", []) + _tag("feMergeNode", [("in", "SourceGraphic")]),
                ),
            )
        return f"url(#{name})"

    def _style(self, shape: Shape, opacity: float) -> Attributes:
        opacity *= shape.opacity
        fill = shape.fill if isinstance(shape.fill, str) else None
        stroke = shape.stroke if isinstance(shape.stroke, str) else None
        out = _paint("fill", fill, opacity)
        if stroke is not None and shape.stroke_width > 0:
            out += _paint("stroke", stroke, opacity)
            if shape.stroke_width != 1:
                out.append(("stroke-width", _num(shape.stroke_width)))
            if shape.dash:
                out.append(("stroke-dasharray", " ".join(_num(d) for d in shape.dash)))
            if shape.cap != "butt":
                out.append(("stroke-linecap", shape.cap))
            if shape.join != "miter" and not isinstance(shape, Circle | Ellipse):
                out.append(("stroke-linejoin", shape.join))
        if shape.shadow is not None and fill is not None:
            out.append(("filter", self._shadow(shape.shadow)))
        return out

    def _path(self, path: Path, opacity: float) -> str:
        line, heads = resolve_arrows(path)
        parts = [f"M{_num(line.start[0])} {_num(line.start[1])}"]
        for segment in line.segments:
            command = "L" if len(segment) == 1 else "C"
            parts.append(command + " ".join(f"{_num(x)} {_num(y)}" for x, y in segment))
        if line.closed:
            parts.append("Z")
        out = [_tag("path", [("d", "".join(parts)), *self._style(line, opacity)])]
        out += [self.render(head, opacity) for head in heads]
        return "\n".join(out)

    def _text(self, text: Text, opacity: float) -> str:
        fill = text.fill if isinstance(text.fill, str) else None
        if not text.text.strip() or fill is None:
            return ""
        attributes: Attributes = []
        if text.font is not None:
            attributes.append(("font-family", _families(text.font)))
        # Rounding down keeps the promise that text fits its measured box.
        attributes.append(("font-size", _num(math.floor(text.drawn_size * 100) / 100)))
        if text.weight != "normal":
            attributes.append(("font-weight", text.weight))
        if text.italic:
            attributes.append(("font-style", "italic"))
        if text.anchor != "start":
            attributes.append(("text-anchor", text.anchor))
        attributes += _paint("fill", fill, opacity * text.opacity)
        if isinstance(text.halo, str) and text.halo_width > 0:
            attributes += _paint("stroke", text.halo, opacity * text.opacity)
            attributes.append(("stroke-width", _num(2 * text.halo_width)))
            attributes += [("stroke-linejoin", "round"), ("paint-order", "stroke")]
        lines = [line for line in text.lines() if line.text.strip()]
        if any(line.text != " ".join(line.text.split()) for line in lines):
            attributes.append(("xml:space", "preserve"))
        positions = [[("x", _num(line.x)), ("y", _num(line.baseline))] for line in lines]
        if len(lines) == 1:
            return _tag("text", positions[0] + attributes, _escape(lines[0].text))
        spans = [
            _tag("tspan", position, _escape(line.text))
            for position, line in zip(positions, lines, strict=True)
        ]
        return _tag("text", attributes, "".join(spans))

    def _group(self, group: Group, opacity: float) -> str:
        attributes: Attributes = []
        if group.id is not None:
            attributes.append(("id", group.id))
        if group.classes:
            attributes.append(("class", " ".join(group.classes)))
        if isinstance(group.data, tuple):
            attributes += [(f"data-{key}", value) for key, value in group.data]
        if self.metadata and group.meta is not None:
            attributes += _meta(group.meta)
        if group.translate != (0.0, 0.0):
            dx, dy = group.translate
            attributes.append(("transform", f"translate({_num(dx)} {_num(dy)})"))
        parts = [_tag("title", [], _escape(group.title))] if group.title else []
        parts += [self.render(child, opacity * group.opacity) for child in group.children]
        return _tag("g", attributes, "\n".join(["", *filter(None, parts), ""]))

    def render(self, element: Element, opacity: float) -> str:
        match element:
            case Group():
                return self._group(element, opacity)
            case Text():
                return self._text(element, opacity)
            case Path():
                return self._path(element, opacity)
            case Rect():
                attributes = [
                    ("x", _num(element.x)),
                    ("y", _num(element.y)),
                    ("width", _num(element.width)),
                    ("height", _num(element.height)),
                ]
                if element.radius > 0:
                    attributes.append(("rx", _num(element.radius)))
                return _tag("rect", attributes + self._style(element, opacity))
            case Circle():
                attributes = [
                    ("cx", _num(element.cx)),
                    ("cy", _num(element.cy)),
                    ("r", _num(element.r)),
                ]
                return _tag("circle", attributes + self._style(element, opacity))
            case Ellipse():
                attributes = [
                    ("cx", _num(element.cx)),
                    ("cy", _num(element.cy)),
                    ("rx", _num(element.rx)),
                    ("ry", _num(element.ry)),
                ]
                return _tag("ellipse", attributes + self._style(element, opacity))
            case Polygon():
                points = " ".join(f"{_num(x)},{_num(y)}" for x, y in element.points)
                return _tag("polygon", [("points", points), *self._style(element, opacity)])


def _meta(meta: Meta) -> Attributes:
    """``data-ia-*`` attributes: everything is text in attributes, nothing is markup."""
    out: Attributes = [("data-ia-role", meta.role)]
    for name, value in (("key", meta.key), ("from", meta.source), ("to", meta.target)):
        if value is not None:
            out.append((f"data-ia-{name}", value))
    if meta.label is not None:
        out.append(("data-ia-label", meta.label))
    if meta.info:
        rows = [list(row) for row in meta.info]
        out.append(("data-ia-info", json.dumps(rows, ensure_ascii=False, separators=(",", ":"))))
    return out


def render_svg(
    scene: Scene, *, scale: float = 1.0, responsive: bool = False, metadata: bool = False
) -> str:
    """Render a scene as a standalone SVG document. Same scene, same bytes.

    With ``metadata`` the `Meta` of groups is written as ``data-ia-*`` attributes (for
    interactive output); without it the output does not depend on them.
    """
    writer = _Writer(metadata)
    body = [writer.render(element, 1.0) for element in scene.elements]
    attributes: Attributes = [
        ("xmlns", "http://www.w3.org/2000/svg"),
        ("width", _num(scene.width * scale)),
        ("height", _num(scene.height * scale)),
        ("viewBox", f"0 0 {_num(scene.width)} {_num(scene.height)}"),
        ("font-family", _families(scene.font)),
        ("role", "img"),
    ]
    if scene.title:
        attributes.append(("aria-label", scene.title))
    if responsive:
        attributes.append(("style", "max-width:100%;height:auto"))
    parts = [""]
    if writer.filters:
        parts.append(_tag("defs", [], "".join(writer.filters.values())))
    if isinstance(scene.background, str):
        parts.append(
            _tag(
                "rect",
                [
                    ("width", _num(scene.width)),
                    ("height", _num(scene.height)),
                    *_paint("fill", scene.background, 1.0),
                ],
            )
        )
    parts += [part for part in body if part]
    return _tag("svg", attributes, "\n".join([*parts, ""])) + "\n"
