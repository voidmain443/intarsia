"""Geometry both backends share: arrowheads and shape outlines."""

from __future__ import annotations

import math

from intarsia.viz._scene import Arrow, Circle, Ellipse, Path, Point, Polygon, Rect, Shape

__all__ = ["outline", "resolve_arrows"]

_KAPPA = 0.5522847498307936  # control-point distance that makes a cubic a quarter circle
_HEAD_ASPECT = 0.84  # width of a triangle head divided by its length


def _lerp(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _split_head(start: Point, segment: tuple[Point, ...], t: float) -> tuple[Point, ...]:
    """The part of a segment before parameter ``t``."""
    if len(segment) == 1:
        return (_lerp(start, segment[0], t),)
    c1, c2, end = segment
    a, b, c = _lerp(start, c1, t), _lerp(c1, c2, t), _lerp(c2, end, t)
    d, e = _lerp(a, b, t), _lerp(b, c, t)
    return a, d, _lerp(d, e, t)


def _reverse(
    start: Point, segments: tuple[tuple[Point, ...], ...]
) -> tuple[Point, tuple[tuple[Point, ...], ...]]:
    points = [start]
    out: list[tuple[Point, ...]] = []
    for segment in segments:
        points.append(segment[-1])
        out.append((*reversed(segment[:-1]), points[-2]))
    return points[-1], tuple(reversed(out))


def _trim_end(
    start: Point, segments: tuple[tuple[Point, ...], ...], distance: float
) -> tuple[tuple[Point, ...], ...]:
    """Cut the path where it last enters the disc of radius ``distance`` around its end."""
    tip = segments[-1][-1]
    kept = list(segments)
    while kept:
        begin = kept[-2][-1] if len(kept) > 1 else start
        if math.dist(begin, tip) >= distance or len(kept) == 1:
            break
        kept.pop()
    begin = kept[-2][-1] if len(kept) > 1 else start
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if math.dist(_split_head(begin, kept[-1], mid)[-1], tip) > distance:
            lo = mid
        else:
            hi = mid
    kept[-1] = _split_head(begin, kept[-1], lo)
    return tuple(kept)


def _extent(start: Point, segments: tuple[tuple[Point, ...], ...]) -> float:
    """Length of the control polygon: how much room there is for arrowheads."""
    total, current = 0.0, start
    for segment in segments:
        for point in segment:
            total += math.dist(current, point)
            current = point
    return total


def _head(
    arrow: Arrow, path: Path, tip: Point, back: Point, length: float
) -> Polygon | Path | Circle:
    """The arrowhead with its point at ``tip``, looking away from ``back``."""
    span = math.dist(back, tip) or 1.0
    ux, uy = (tip[0] - back[0]) / span, (tip[1] - back[1]) / span

    def at(along: float, across: float) -> Point:
        return tip[0] - ux * along - uy * across, tip[1] - uy * along + ux * across

    if arrow.kind == "dot":
        radius = length * 0.38
        cx, cy = at(radius, 0.0)
        return Circle(cx, cy, radius, fill=path.stroke, opacity=path.opacity)
    half = length * _HEAD_ASPECT / 2
    if arrow.kind == "triangle":
        points = (tip, at(length, half), at(length, -half))
        return Polygon(points, fill=path.stroke, opacity=path.opacity)
    inset = path.stroke_width / 2  # the round join then ends exactly at the tip
    return Path.line(
        [at(length * 0.9, half), at(inset, 0.0), at(length * 0.9, -half)],
        stroke=path.stroke,
        stroke_width=path.stroke_width,
        cap="round",
        join="round",
        opacity=path.opacity,
    )


def resolve_arrows(path: Path) -> tuple[Path, list[Polygon | Path | Circle]]:
    """Replace arrowheads by plain shapes and shorten the line underneath them."""
    ends = [path.start_arrow, path.end_arrow]
    heads: list[Polygon | Path | Circle] = []
    if path.stroke is None or path.stroke_width == 0:
        return path, heads
    room = _extent(path.start, path.segments)
    lengths = [
        a.length(path.stroke_width) if isinstance(a, Arrow) and a.kind != "none" else 0.0
        for a in ends
    ]
    if room == 0 or sum(lengths) == 0:
        return path, heads
    shrink = min(1.0, 0.8 * room / sum(lengths))  # very short edges get smaller heads
    start, segments = path.start, path.segments
    for arrow, length in ((path.end_arrow, lengths[1]), (path.start_arrow, lengths[0])):
        if isinstance(arrow, Arrow) and length > 0:
            length *= shrink
            tip = segments[-1][-1]
            back = _trim_end(start, segments, length)[-1][-1]
            if math.dist(back, tip) <= length * 1e-6:
                # The curve comes back to its own end, so the cut says nothing about
                # the direction: take it from the last control point that is elsewhere.
                points = [start, *(point for segment in segments for point in segment)]
                back = next((q for q in reversed(points) if math.dist(q, tip) > 0), tip)
            if back == tip:  # every point is the end point: no direction, no head
                start, segments = _reverse(start, segments)
                continue
            heads.append(_head(arrow, path, tip, back, length))
            # Where the line stops: under the head, but clear of its tip.
            inset = {"triangle": 0.9 * length, "vee": path.stroke_width / 2, "dot": 0.4 * length}
            segments = _trim_end(start, segments, inset[arrow.kind])
        start, segments = _reverse(start, segments)
    line = Path(
        start,
        segments,
        fill=path.fill,
        stroke=path.stroke,
        stroke_width=path.stroke_width,
        dash=path.dash,
        cap=path.cap,
        join=path.join,
        opacity=path.opacity,
        shadow=path.shadow,
    )
    return line, heads


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> Path:
    kx, ky = rx * _KAPPA, ry * _KAPPA
    return Path(
        (cx + rx, cy),
        (
            ((cx + rx, cy + ky), (cx + kx, cy + ry), (cx, cy + ry)),
            ((cx - kx, cy + ry), (cx - rx, cy + ky), (cx - rx, cy)),
            ((cx - rx, cy - ky), (cx - kx, cy - ry), (cx, cy - ry)),
            ((cx + kx, cy - ry), (cx + rx, cy - ky), (cx + rx, cy)),
        ),
        closed=True,
    )


def outline(shape: Shape) -> Path:
    """The outline of any shape as a `Path` (geometry only, without styling)."""
    match shape:
        case Path():
            return shape
        case Circle(cx=cx, cy=cy, r=r):
            return _ellipse(cx, cy, r, r)
        case Ellipse(cx=cx, cy=cy, rx=rx, ry=ry):
            return _ellipse(cx, cy, rx, ry)
        case Polygon(points=points):
            return Path.line(points, closed=True)
        case Rect(x=x, y=y, width=w, height=h, radius=r):
            right, bottom = x + w, y + h
            if r == 0:
                return Path.line([(x, y), (right, y), (right, bottom), (x, bottom)], closed=True)
            k = r * (1 - _KAPPA)
            return Path(
                (x + r, y),
                (
                    ((right - r, y),),
                    ((right - k, y), (right, y + k), (right, y + r)),
                    ((right, bottom - r),),
                    ((right, bottom - k), (right - k, bottom), (right - r, bottom)),
                    ((x + r, bottom),),
                    ((x + k, bottom), (x, bottom - k), (x, bottom - r)),
                    ((x, y + r),),
                    ((x, y + k), (x + k, y), (x + r, y)),
                ),
                closed=True,
            )
        case _:
            raise TypeError(f"no outline for {type(shape).__name__}")
