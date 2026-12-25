"""Animated process maps: the log replayed on its map, one dot per case."""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path as FilePath
from typing import Literal

import numpy as np

from intarsia.core import EventLog, humanize_duration, piece
from intarsia.plot._common import check_option, formatter_for
from intarsia.plot._map import (
    END,
    START,
    MapGeometry,
    _from_log,
    _process_map,
    as_map_data,
    check_size,
    process_order,
)
from intarsia.plot._player import BAR, CSS, REDUCED_MOTION, SCRIPT
from intarsia.viz import (
    CategoricalScale,
    Diagram,
    Element,
    Group,
    Rect,
    RenderError,
    Text,
    Theme,
    categorical_legend,
    get_theme,
    measure_text,
    mix,
)
from intarsia.viz import theme as use_theme
from intarsia.viz._html import fragment, page
from intarsia.viz._svg import render_svg

__all__ = ["Animation", "animate"]

Mode = Literal["absolute", "aligned"]
Point = tuple[float, float]

_STEP = 0.25  # seconds of playback that a step takes at least, so that it can be seen
_TAIL = 0.8  # seconds of empty map before the animation starts again
_TIMELINE = 46.0  # height of the time line below the map


@dataclass(frozen=True, slots=True)
class _Case:
    """One dot: the activities it visits and when (seconds of playback)."""

    activities: tuple[str, ...]
    arrive: tuple[float, ...]
    leave: tuple[float, ...]
    color: int


@dataclass(frozen=True, slots=True)
class _Clock:
    """How playback time relates to log time."""

    mode: Mode
    origin: float  # log time (seconds since the epoch) at the start; 0 when aligned
    span: float  # log seconds covered
    rate: float  # log seconds per second of playback
    lead: float  # playback seconds before log time starts to run
    duration: float  # playback seconds until log time has run out
    total: float  # playback seconds of one loop


def _schedule(
    log: EventLog,
    shown: frozenset[str],
    picks: Sequence[int],
    colors: Sequence[int],
    mode: Mode,
    duration: float,
) -> tuple[list[_Case], _Clock]:
    """Turn the picked cases into timed visits of the activities on the map."""
    stamps = log.timestamps.astype("datetime64[ns]").astype(np.int64) / 1e9
    begins = (
        log.start_timestamps.astype("datetime64[ns]").astype(np.int64) / 1e9
        if log.has_start_timestamps
        else stamps
    )
    names = list(log.activities)
    codes = np.asarray(log.activity_codes, dtype=np.int64)
    offsets = np.asarray(log.offsets, dtype=np.int64)
    keep = np.array([name in shown for name in names], dtype=bool)

    raw: list[tuple[tuple[str, ...], list[float], list[float], int]] = []
    for case, color in zip(picks, colors, strict=True):
        rows = np.arange(offsets[case], offsets[case + 1])
        rows = rows[keep[codes[rows]]] if len(rows) else rows
        if not len(rows):
            continue
        done = [float(v) for v in stamps[rows]]
        start = [min(float(a), b) for a, b in zip(begins[rows], done, strict=True)]
        raw.append((tuple(names[c] for c in codes[rows]), start, done, color))

    lead = min(_STEP, duration / 8)
    if not raw:
        return [], _Clock(mode, 0.0, 0.0, 0.0, lead, duration, duration + _TAIL)
    if mode == "absolute":
        origin = min(start[0] for _, start, _, _ in raw)
        span = max(max(done) for _, _, done, _ in raw) - origin
    else:
        origin = 0.0
        span = max(max(done) - start[0] for _, start, done, _ in raw)
    rate = span / (duration - 2 * lead) if span > 0 else 0.0

    cases: list[_Case] = []
    longest = duration
    for activities, start, done, color in raw:
        zero = origin if mode == "absolute" else start[0]
        arrive: list[float] = []
        leave: list[float] = []
        for a, b in zip(start, done, strict=True):
            at = lead + ((a - zero) / rate if rate else 0.0)
            until = lead + ((b - zero) / rate if rate else 0.0)
            if leave:
                at = max(at, leave[-1] + lead)  # a step that takes no time is still shown
            arrive.append(at)
            leave.append(max(until, at))
        longest = max(longest, leave[-1] + lead)
        cases.append(_Case(activities, tuple(arrive), tuple(leave), color))
    return cases, _Clock(mode, origin, span, rate, lead, duration, longest + _TAIL)


# ---------------------------------------------------------------------- geometry


_LABEL = '<g class="edge-label"'


def _n(value: float, digits: int = 1) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    if text in ("-0", ""):
        return "0"
    return text[1:] if text.startswith("0.") else text


def _curve_length(points: Sequence[Point]) -> float:
    """Length of a piecewise cubic Bezier curve given by its control polygon."""
    total = 0.0
    for i in range(0, len(points) - 3, 3):
        p0, p1, p2, p3 = points[i : i + 4]
        last = p0
        for k in range(1, 25):
            t = k / 24
            u = 1 - t
            x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
            y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
            total += math.hypot(x - last[0], y - last[1])
            last = (x, y)
    return total


class _Routes:
    """Paths that dots take through a laid-out map, shared by cases with the same trace."""

    def __init__(self, geometry: MapGeometry) -> None:
        self._ids = geometry.node_ids
        layout = geometry.layout
        self._center = {key: (layout.nodes[i].x, layout.nodes[i].y) for key, i in self._ids.items()}
        self._legs: dict[tuple[str, str], tuple[Point, ...]] = {}
        for route in layout.edges:
            self._legs.setdefault((route.source, route.target), route.points)
        self.paths: dict[
            tuple[str, ...], tuple[int, str, tuple[float, ...], tuple[float, ...]]
        ] = {}

    def _leg(self, a: str, b: str) -> tuple[Point, ...] | None:
        if a not in self._ids or b not in self._ids:
            return None
        return self._legs.get((self._ids[a], self._ids[b]))

    def path(self, activities: tuple[str, ...]) -> tuple[int, tuple[float, ...], tuple[float, ...]]:
        """Index of the path of a trace, and how far along it each visit starts and ends.

        The distances are fractions of the length of the path.
        """
        if activities not in self.paths:
            self.paths[activities] = (len(self.paths), *self._build(activities))
        index, _, arrive, leave = self.paths[activities]
        return index, arrive, leave

    def _build(
        self, activities: tuple[str, ...]
    ) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
        stops = [START, *activities, END]
        parts: list[str] = []
        here: Point | None = None
        length = 0.0
        arrive: list[float] = []
        leave: list[float] = []

        def line(to: Point) -> None:
            nonlocal here, length
            if here is None:
                parts.append(f"M{_n(to[0])} {_n(to[1])}")
            elif to != here:
                parts.append(f"L{_n(to[0])} {_n(to[1])}")
                length += math.hypot(to[0] - here[0], to[1] - here[1])
            here = to

        for i in range(1, len(stops)):
            a, b = stops[i - 1], stops[i]
            leg = self._leg(a, b)
            terminal = a == START or b == END
            if leg is None and terminal:
                # No start or end marker for this activity on the map: the dot appears
                # (or disappears) in the activity itself.
                if b == END:
                    leave.append(length)
                else:
                    line(self._center[b])
                    arrive.append(length)
                continue
            if leg is None:
                # A step the map does not draw: the direct line between the two boxes.
                if a != START:
                    line(self._center[a])
                    leave.append(length)
                line(self._center[b])
                arrive.append(length)
                continue
            if a != START:
                line(self._center[a])
            line(leg[0])
            if a != START:
                leave.append(length)
            for k in range(1, len(leg) - 2, 3):
                parts.append("C" + " ".join(f"{_n(x)} {_n(y)}" for x, y in leg[k : k + 3]))
            length += _curve_length(leg)
            here = leg[-1]
            if b != END:
                arrive.append(length)
        if length <= 0:
            parts.append("l.01 0")
            length = 0.01
        return (
            "".join(parts),
            tuple(v / length for v in arrive),
            tuple(v / length for v in leave),
        )


# ---------------------------------------------------------------------- the result


@dataclass(slots=True)
class _Parts:
    """Everything the two output formats are assembled from."""

    diagram: Diagram
    offset: Point
    defs: str  # shared paths, with ``@@`` where the id prefix goes
    dots: str
    head: str
    clock: _Clock
    radius: float
    stroke: str
    mark: str = field(default="")


class Animation:
    """A log replayed on its process map. Returned by `intarsia.plot.animate`.

    In a notebook it displays itself with play / pause, a time slider, a speed control
    and a clock. `to_svg` gives a pure animated SVG that plays wherever SVG images play.

    Attributes
    ----------
    n_cases
        Cases in the log.
    n_shown
        Cases that move as dots (a reproducible sample when the log has more than
        ``max_cases``; cases without any activity on the map have no dot).
    mode, duration
        As given to `animate`. ``loop_duration`` is the length of one loop in seconds: the
        duration, a short pause, and whatever steps without duration needed on top.

    Examples
    --------
    >>> import intarsia as ia
    >>> animation = ia.plot.animate(ia.datasets.request_handling())
    >>> isinstance(animation, ia.plot.Animation)
    True
    >>> animation.to_svg().count("<animateMotion") > 0
    True
    """

    __slots__ = ("_parts", "duration", "loop_duration", "mode", "n_cases", "n_shown")

    def __init__(self, parts: _Parts, n_cases: int, n_shown: int) -> None:
        self._parts = parts
        self.n_cases = n_cases
        self.n_shown = n_shown
        self.mode: Mode = parts.clock.mode
        self.duration = parts.clock.duration
        self.loop_duration = parts.clock.total

    def __repr__(self) -> str:
        return (
            f"Animation({self.n_shown:,} of {self.n_cases:,} cases, {self.duration:g} s, "
            f"{self.mode})"
        )

    @property
    def diagram(self) -> Diagram:
        """The map without the dots: an ordinary `Diagram`."""
        return self._parts.diagram

    def _animated(self, svg: str) -> str:
        """Add the moving dots to the SVG of the map."""
        p = self._parts
        cut = svg.rindex("</svg>")
        dx, dy = p.offset
        shift = f' transform="translate({_n(dx, 2)} {_n(dy, 2)})"'

        def dots(transform: str) -> str:
            return (
                f"<defs>{p.defs}</defs>\n"
                f'<g class="ia-dots"{transform} stroke="{p.stroke}" stroke-width="1.2" '
                f'pointer-events="none">\n{p.dots}</g>\n'
            )

        tail = f'<style>{REDUCED_MOTION}</style>\n<g class="ia-head"{shift}>{p.head}</g>\n'
        # The dots run along the arrows, where the edge labels sit. The map draws its
        # labels last, so the dots go right below them: the numbers stay readable while
        # it plays. (That place is inside the group of the map, which is shifted already.)
        first = svg.find(_LABEL)
        if first < 0 or not p.dots:
            whole = svg[:cut] + dots(shift) + tail + svg[cut:]
        else:
            whole = svg[:first] + dots("") + svg[first:cut] + tail + svg[cut:]
        return whole.replace("@@", p.mark)

    def to_svg(self, *, scale: float = 1.0, responsive: bool = False) -> str:
        """The animation as one SVG document without any script.

        It loops for ever and plays wherever an SVG image plays, for example as
        ``<img src="map.svg">`` or in a README. Viewers that do not animate show the map.
        The same input always gives exactly the same string.

        Parameters
        ----------
        scale
            Multiplies the nominal width and height.
        responsive
            Let the image shrink to the width of the page that contains it.
        """
        return self._animated(self._parts.diagram.to_svg(scale=scale, responsive=responsive))

    def to_html(self, *, full: bool = True, title: str | None = None) -> str:
        """The animation as self-contained HTML with a player.

        Play / pause, a slider for the position, a speed control and a clock that shows
        log time; the map underneath is interactive as in ``Diagram.to_html``. Nothing is
        loaded from the network. Without scripts the animation simply plays.

        Parameters
        ----------
        full
            A complete HTML document. ``False`` gives a fragment for a page of your own.
        title
            Title of the document. By default the title of the map.
        """
        scene = self._parts.diagram.scene
        clock = self._parts.clock
        svg = self._animated(render_svg(scene, responsive=True, metadata=True))
        body = fragment(
            scene,
            svg,
            kinds=("diagram", "animation"),
            attributes=(
                ("data-ia-mode", clock.mode),
                ("data-ia-total", f"{clock.total:.4f}"),
                ("data-ia-lead", f"{clock.lead:.4f}"),
                ("data-ia-rate", repr(clock.rate)),
                ("data-ia-origin", repr(clock.origin)),
                ("data-ia-span", repr(clock.span)),
            ),
            inner=BAR,
            css=CSS,
            scripts=(SCRIPT,),
        )
        if not full:
            return body
        background = scene.background if isinstance(scene.background, str) else "#ffffff"
        return page(body, title=title or scene.title or "Animation", background=background)

    def _repr_html_(self) -> str:
        return self.to_html(full=False)

    def _repr_svg_(self) -> str:
        # For front ends that cannot show HTML output: the animated picture.
        return self.to_svg(responsive=True)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the animation to a file: ``.svg`` (pure animated SVG) or ``.html``."""
        target = FilePath(path)
        suffix = target.suffix.lower()
        if suffix == ".svg":
            text = self.to_svg()
        elif suffix in (".html", ".htm"):
            text = self.to_html()
        else:
            raise RenderError(
                f"Cannot save an animation as {target.name!r}: use a name ending in .svg "
                "(animated image) or .html (with a player)."
            )
        target.write_text(text, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------- drawing


def _stamp(seconds: float) -> str:
    return str(np.datetime64(round(seconds), "s").astype("datetime64[m]")).replace("T", " ")


def _timeline(
    width: float, top: float, clock: _Clock, note: str, t: Theme
) -> tuple[list[Element], str, float]:
    """The time line below the map, its animated marker, and the height it needs."""
    y = top + 18.0
    size = t.small_font_size
    if clock.mode == "absolute":
        left, right = _stamp(clock.origin), _stamp(clock.origin + clock.span)
    else:
        left, right = "Case start", f"+{humanize_duration(clock.span)}"
    elements: list[Element] = [
        Rect(0, y - 1.5, width, 3.0, 1.5, fill=mix(t.edge, t.background, 0.55)),
        Text(0, y + 8, left, size, fill=t.muted, baseline="top"),
        Text(width, y + 8, right, size, fill=t.muted, baseline="top", anchor="end"),
    ]
    used = measure_text(left, size=size).width + measure_text(right, size=size).width
    height = _TIMELINE
    if used + measure_text(note, size=size).width + 24 <= width:
        elements.append(
            Text(width / 2, y + 8, note, size, fill=t.muted, baseline="top", anchor="middle")
        )
    else:  # a narrow map: the note gets a line of its own
        row = measure_text(left, size=size).height + 3
        elements.append(Text(0, y + 8 + row, note, size, fill=t.muted, baseline="top"))
        height += row
    a = clock.lead / clock.total
    b = max(a, min(1.0, (clock.duration - clock.lead) / clock.total))
    head = (
        f'<circle cy="{_n(y)}" r="4.5" fill="{t.accent}" stroke="{t.background}" '
        f'stroke-width="1.5" opacity="0">'
        f'<animate attributeName="cx" dur="{_n(clock.total, 3)}s" repeatCount="indefinite" '
        f'values="0;0;{_n(width)};{_n(width)}" keyTimes="0;{_n(a, 5)};{_n(b, 5)};1"/>'
        f'<set attributeName="opacity" to="1"/></circle>'
    )
    return elements, head, height


def _dots(
    cases: Sequence[_Case], routes: _Routes, clock: _Clock, palette: Sequence[str], radius: float
) -> tuple[str, str]:
    """SVG of the shared paths and of the dots, grouped by color."""
    loop = f'dur="{_n(clock.total, 3)}s" repeatCount="indefinite"'
    groups: dict[int, list[str]] = {}
    for case in cases:
        index, arrive, leave = routes.path(case.activities)
        begin = max(0.0, case.arrive[0] - clock.lead)
        end = min(clock.total, case.leave[-1] + clock.lead)
        times = [0.0, begin]
        points = [0.0, 0.0]
        for i in range(len(case.activities)):
            times += [case.arrive[i], case.leave[i]]
            points += [arrive[i], leave[i]]
        times += [end, clock.total]
        points += [1.0, 1.0]
        # After rounding the values must still never run backwards.
        key_times = [round(min(1.0, v / clock.total), 5) for v in times]
        key_points = [round(min(1.0, max(0.0, v)), 4) for v in points]
        for k in range(1, len(key_times)):
            key_times[k] = max(key_times[k], key_times[k - 1])
            key_points[k] = max(key_points[k], key_points[k - 1])
        key_times[-1] = 1.0
        on, off = key_times[1], key_times[-2]
        if on <= 0:
            values, moments = "1;0", f"0;{_n(off, 5)}"
        else:
            values, moments = "0;1;0", f"0;{_n(on, 5)};{_n(off, 5)}"
        groups.setdefault(case.color, []).append(
            f'<circle r="{_n(radius, 2)}" opacity="0">'
            f'<animateMotion {loop} calcMode="linear" '
            f'keyPoints="{";".join(_n(v, 4) for v in key_points)}" '
            f'keyTimes="{";".join(_n(v, 5) for v in key_times)}">'
            f'<mpath href="#ia-@@-p{index}"/></animateMotion>'
            f'<animate attributeName="opacity" {loop} calcMode="discrete" '
            f'values="{values}" keyTimes="{moments}"/></circle>'
        )
    dots = "".join(
        f'<g fill="{palette[color]}">\n' + "\n".join(items) + "\n</g>\n"
        for color, items in sorted(groups.items())
    )
    defs = "".join(
        f'<path id="ia-@@-p{index}" d="{d}"/>'
        for index, d, _, _ in sorted(routes.paths.values(), key=lambda item: item[0])
    )
    return defs, dots


def _find_offset(diagram: Diagram, elements: Sequence[Element]) -> Point:
    wanted = tuple(elements)
    for element in diagram.scene.elements:
        if isinstance(element, Group) and element.children == wanted:
            return element.translate
    raise RenderError("animate() could not place the dots on the map.")  # pragma: no cover


@piece
def animate(
    log: EventLog,
    /,
    *,
    mode: Mode = "absolute",
    duration: float = 20.0,
    color_by: str | None = None,
    max_cases: int | None = 300,
    seed: int = 0,
    dot_size: float = 9.0,
    metric: str = "frequency",
    node_metric: str | None = None,
    edge_metric: str | None = None,
    activities: float = 1.0,
    paths: float = 1.0,
    direction: Literal["TB", "LR", "BT", "RL"] = "TB",
    edge_labels: bool = True,
    legend: bool = True,
    title: str | None = None,
    theme: str | Theme | None = None,
    format: Callable[[float], str] | None = None,
    max_nodes: int | None = 60,
) -> Animation:
    """Replay a log on its process map: one dot per case, timed from the log.

    The map is drawn exactly as `process_map` draws it for the whole log. Each case is a
    dot that leaves an activity when its event happens and arrives at the next activity
    when the next event happens, so the time between two events is the travel time along
    the arrow, and slow steps are slow dots.

    Parameters
    ----------
    log
        An event log with timestamps.
    mode
        ``"absolute"``: cases start when they started in the log, which shows arrival
        patterns and work piling up. ``"aligned"``: all cases start together, which shows
        where cases spend their time.
    duration
        Seconds of playback into which the log time is compressed (at least 1).
    color_by
        A case attribute; dots are colored by its value and a legend explains the colors.
        Values beyond the palette of the theme share its neutral color.
    max_cases
        Show at most this many cases, drawn at random; ``None`` shows all. A browser
        animates a few thousand dots at best, and the file grows with every dot.
    seed
        Seed of that sample. The same input and seed give the same output.
    dot_size
        Diameter of a dot in pixels.
    metric, node_metric, edge_metric, activities, paths, direction, edge_labels, legend, \
title, theme, format, max_nodes
        As for `process_map`.

    Returns
    -------
    Animation
        Displays itself with a player in a notebook; ``save("map.svg")`` writes a pure
        animated SVG, ``save("map.html")`` a page with the player. ``n_shown`` and
        ``n_cases`` say how many cases are shown.

    Raises
    ------
    MissingRoleError
        If the log has no timestamps.
    OptionError
        For an unknown ``mode``, ``direction``, ``metric`` or theme name.
    RenderError
        For a duration, size or number of cases that cannot be drawn, an unknown
        ``color_by``, or a map with more than ``max_nodes`` activities.

    Notes
    -----
    - *Steps the map does not draw* (after ``activities=`` or ``paths=`` simplified it):
      events of activities that are not on the map are skipped, and a step without an
      arrow takes the direct line between the two boxes.
    - *Repetitions of one activity* travel around its loop arrow.
    - *Events at the same time*: a step never takes less than a quarter of a second of
      playback, so that it can be seen. A case with such steps runs late by that much.
    - *Start timestamps*: with them, a dot arrives when the activity starts, crosses the
      box while it is worked on and leaves when it completes. Without them it passes
      through the box at once. Activities of one case that overlap are shown one after
      the other.
    - A dot appears at the start marker a moment before the first event of its case and
      disappears into the end marker a moment after the last.

    Examples
    --------
    >>> import intarsia as ia
    >>> movie = ia.plot.animate(ia.datasets.request_handling(), duration=12)
    >>> movie
    Animation(6 of 6 cases, 12 s, absolute)
    >>> movie.to_svg().count("<animateMotion")
    6
    >>> "<script" in movie.to_svg(), "<script" in movie.to_html()
    (False, True)
    """
    if not isinstance(log, EventLog):
        raise RenderError(f"animate() replays an EventLog, got {type(log).__name__}.")
    check_option(mode, ("absolute", "aligned"), "mode", "animate()")
    check_option(direction, ("TB", "LR", "BT", "RL"), "direction", "animate()")
    if not (isinstance(duration, int | float) and 1 <= duration < math.inf):
        raise RenderError(f"duration must be at least 1 second, got {duration!r}.")
    if max_cases is not None and (isinstance(max_cases, bool) or max_cases < 1):
        raise RenderError(f"max_cases must be a positive number or None, got {max_cases!r}.")
    if not 0 < dot_size < math.inf:
        raise RenderError(f"dot_size must be a positive number, got {dot_size!r}.")
    log.timestamps  # noqa: B018 - raises the helpful error for a log without timestamps
    node_metric = node_metric or metric
    edge_metric = edge_metric or metric
    data = as_map_data(_from_log(log, activities, paths, {node_metric, edge_metric}), "animate")
    data.order = process_order(data, log)
    check_size(len(data.activities), max_nodes, "animate")
    t = get_theme(theme)

    # ---- which cases, and their colors
    n_cases = log.n_cases
    picks = list(range(n_cases))
    if max_cases is not None and n_cases > max_cases:
        chosen = np.random.default_rng(seed).choice(n_cases, size=int(max_cases), replace=False)
        picks = sorted(int(i) for i in chosen)
    palette: list[str] = [t.accent]
    colors = [0] * len(picks)
    legends: list[Group] = []
    if color_by is not None:
        if color_by not in log.case_columns:
            known = ", ".join(repr(c) for c in log.case_columns) or "none"
            raise RenderError(
                f"color_by={color_by!r} is not a case attribute of this log. Available: {known}."
            )
        values = [_plain(v) for v in log.case_attr(color_by)]
        categories = sorted(set(values), key=lambda v: (v is None, str(v)))
        with use_theme(t):
            scale = CategoricalScale(tuple(categories))
        palette = [*scale.colors[: len(categories)], scale.other]
        slot = {c: min(i, len(palette) - 1) for i, c in enumerate(categories)}
        colors = [slot[values[i]] for i in picks]
        if legend:
            legends.append(categorical_legend(scale, title=color_by, theme=t))

    cases, clock = _schedule(log, frozenset(data.activities), picks, colors, mode, float(duration))
    count = formatter_for("frequency")
    note = (
        f"{count(len(cases))} of {count(n_cases)} cases"
        if len(cases) != n_cases
        else f"{count(n_cases)} cases"
    )
    captured: list[tuple[MapGeometry, str]] = []

    def overlay(geometry: MapGeometry, size: tuple[float, float]) -> tuple[list[Element], float]:
        elements, head, height = _timeline(size[0], size[1], clock, note, t)
        captured.append((geometry, head))
        return elements, height

    with use_theme(t):
        diagram = _process_map(
            data,
            t,
            node_metric,
            edge_metric,
            direction,
            edge_labels,
            None,
            legend,
            title,
            format,
            None,
            overlay=overlay,
            extra_legends=legends,
        )
    assert isinstance(diagram, Diagram)
    if not captured:  # a log without events: nothing moves
        parts = _Parts(diagram, (0.0, 0.0), "", "", "", clock, dot_size / 2, t.background)
        return Animation(parts, n_cases, 0)
    geometry, head = captured[0]
    defs, dots = _dots(cases, _Routes(geometry), clock, palette, dot_size / 2)
    parts = _Parts(
        diagram,
        _find_offset(diagram, geometry.elements),
        defs,
        dots,
        head,
        clock,
        dot_size / 2,
        t.background,
    )
    digest = hashlib.blake2b(digest_size=4)
    for text in (diagram.to_svg(), defs, dots, head):
        digest.update(text.encode())
    parts.mark = digest.hexdigest()
    return Animation(parts, n_cases, len(cases))


def _plain(value: object) -> Hashable:
    """A case attribute value as a plain Python value (``None`` for a missing one)."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    item = getattr(value, "item", None)
    plain = item() if callable(item) else value
    return plain if isinstance(plain, Hashable) else str(plain)
