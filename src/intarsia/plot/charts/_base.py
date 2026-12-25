"""What all charts share: figure, header, legend, ticks, text that fits (internal)."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    SECONDS,
    SHARE,
    ColumnNotFoundError,
    EmptyLogError,
    EventLog,
    PieceError,
    Table,
    check_range,
    humanize_duration,
    import_optional,
    is_missing,
)
from intarsia.viz import RenderError, SequentialScale, Theme, get_theme, mix, mpl_style
from intarsia.viz import theme as use_theme
from intarsia.viz._mpl import fonts_for, quiet_glyphs

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

PT = 0.75
"""Points per theme pixel."""

MARGIN = 14.0
"""Free space around a chart that has its own figure, in points."""

MAX_ROW_LABEL = 190.0
"""Longest row label, in points."""


# ---------------------------------------------------------------------- input


def check_positive(value: int | None, name: str, *, where: str) -> None:
    """Raise unless ``value`` is ``None`` or a whole number from 1 on."""
    if value is not None:
        check_range(value, name, low=1, integer=True, where=where)


_ADVICE = {
    "ABResult": "Draw it with forest_chart(result).",
    "Comparison": "Draw it with forest_chart(comparison).",
    "ExperimentResult": "Draw it with metric_chart(result) or matrix_chart(result).",
    "Experiment": "Run it first: metric_chart(experiment.run()).",
}


def is_result(data: object, name: str) -> bool:
    """Whether ``data`` is an instance of a class of `intarsia.experiment`.

    The charts do not import that package: without it there can be no such instance.
    """
    module = sys.modules.get("intarsia.experiment")
    return module is not None and isinstance(data, getattr(module, name))


def _advice(data: object) -> str:
    return next((f" {text}" for name, text in _ADVICE.items() if is_result(data, name)), "")


def need_log(data: object, chart: str) -> EventLog:
    """The subject as a non-empty log."""
    if not isinstance(data, EventLog):
        name = type(data).__name__
        raise PieceError(f"{chart}() needs an EventLog, got {name}.{_advice(data)}")
    if data.n_cases == 0:
        raise EmptyLogError(f"{chart}() has nothing to draw: the log has no cases.")
    return data


def need_table(data: object, chart: str, columns: Iterable[str]) -> Table:
    """The subject as a non-empty table that has certain columns."""
    if not isinstance(data, Table):
        name = type(data).__name__
        raise PieceError(f"{chart}() needs an EventLog or a Table, got {name}.{_advice(data)}")
    wanted = list(dict.fromkeys(columns))
    missing = [c for c in wanted if c not in data.columns]
    if missing:
        raise ColumnNotFoundError(
            f"{chart}() needs a table with the {'column' if len(wanted) == 1 else 'columns'} "
            f"{', '.join(map(repr, wanted))}. Missing: {', '.join(map(repr, missing))}; the table "
            f"has {', '.join(map(repr, data.columns))}."
        )
    if data.n_rows == 0:
        raise EmptyLogError(f"{chart}() has nothing to draw: the table has no rows.")
    return data


# ---------------------------------------------------------------------- text


def count(value: float) -> str:
    """A count: in full below 10,000, compact above."""
    from intarsia.viz import format_number

    return format_number(value)


def plural(n: int, noun: str) -> str:
    """``"1 case"``, ``"1,284 cases"``."""
    many = noun[:-1] + "ies" if noun.endswith("y") else noun + "s"
    return f"{n:,} {noun if n == 1 else many}"


def short(name: str) -> str:
    """A parameter without its step: ``"top_variants.k"`` is ``"k"``."""
    return name.rsplit(".", 1)[-1]


def words(name: str) -> str:
    """The name of a metric or column as text: ``"case_share"`` is ``"Case share"``."""
    known = {"mae": "MAE", "rmse": "RMSE", "nmae": "NMAE", "auc": "AUC"}
    text = known.get(name) or short(name).replace("_", " ")
    return text[:1].upper() + text[1:]


def percent(share: float) -> str:
    """A share as a percentage with a sensible number of digits."""
    value = 100 * share
    if not math.isfinite(value):
        return "–"
    if 0 < value < 0.1:
        return "<0.1%"
    if abs(value) >= 9.95 or value == round(value):
        return "<100%" if value < 100 and round(value) == 100 else f"{value:.0f}%"
    return f"{value:.1f}%"


def duration_text(seconds: float) -> str:
    """`humanize_duration` with a plain zero, as an axis needs it."""
    return "0" if seconds == 0 else humanize_duration(seconds)


@lru_cache(maxsize=4096)
def _width(text: str, size: float, bold: bool, family: tuple[str, ...]) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    font = FontProperties(family=list(family), size=size, weight="bold" if bold else "normal")
    width, _, _ = text_to_path.get_text_width_height_descent(text, font, False)
    return float(width)


def fonts(text: str = "", *, bold: bool = False) -> list[str]:
    """The fonts of the current style and what ``text`` needs beyond them.

    Every text of a chart that may hold a name from the data gets its family from here, and
    is measured with it. Artists of given axes do not know the style by themselves.
    """
    import matplotlib as mpl

    return fonts_for(text, mpl.rcParams["font.family"], bold=bold)


def text_width(text: str, size: float, *, bold: bool = False) -> float:
    """Width of the widest line, in points, in the font of the current style."""
    family = tuple(fonts(text, bold=bold))
    return max((_width(line, size, bold, family) for line in text.split("\n") if line), default=0.0)


def shorten(text: str, width: float, size: float, *, bold: bool = False) -> str:
    """Cut a label with an ellipsis so that it is at most ``width`` points wide."""
    text = " ".join(text.split())
    if text_width(text, size, bold=bold) <= width:
        return text
    lo, hi = 1, len(text)
    while lo < hi:  # the longest prefix that fits
        mid = (lo + hi + 1) // 2
        if text_width(text[:mid].rstrip() + "…", size, bold=bold) <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def wrap(text: str, width: float, size: float, *, bold: bool = False) -> str:
    """Break a sentence between words so that its lines are at most ``width`` points wide."""
    lines: list[str] = []
    for word in text.split(" "):
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(joined, size, bold=bold) <= width:
            lines[-1] = joined
        else:
            lines.append(word)
    if len(lines) > 1 and " " not in lines[-1] and lines[-2].count(" ") > 1:
        lines[-2], word = lines[-2].rsplit(" ", 1)  # no line with a single word
        lines[-1] = f"{word} {lines[-1]}"
        if text_width(lines[-1], size, bold=bold) > width:
            lines[-2:] = [f"{lines[-2]} {word}", lines[-1].split(" ", 1)[1]]
    return "\n".join(lines)


# ---------------------------------------------------------------------- ticks

_MINUTE, _HOUR, _DAY, _YEAR = 60.0, 3600.0, 86400.0, 365.25 * 86400.0
_STEPS = (
    *(f * 10.0**e for e in range(-9, 0) for f in (1, 2, 5)),
    *(1.0, 2.0, 5.0, 10.0, 15.0, 30.0),
    *(m * _MINUTE for m in (1, 2, 5, 10, 15, 30)),
    *(h * _HOUR for h in (1, 2, 3, 6, 12)),
    *(d * _DAY for d in (1, 2, 5, 7, 14, 28, 56, 91, 182)),
    *(y * _YEAR for y in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)),
)
_LOG_TICKS = (
    *(10.0**e for e in range(-9, 0)),
    *(1.0, 10.0, _MINUTE, 10 * _MINUTE, _HOUR, 6 * _HOUR, _DAY, 7 * _DAY, 28 * _DAY),
    *(182 * _DAY, _YEAR, 10 * _YEAR, 100 * _YEAR),
)


def duration_step(span: float, count: int) -> float:
    """The smallest natural step (15 minutes, 6 hours, ...) that divides ``span`` in at most
    ``count`` parts."""
    return next((s for s in _STEPS if span / s <= count), max(span / count, 1e-9))


@dataclass(frozen=True)
class Unit:
    """How to write values: as durations, as percentages or as plain numbers."""

    duration: bool = False
    integer: bool = False
    share: bool = False
    name: str = ""  # of another unit, such as "EUR"

    def text(self, value: float) -> str:
        if self.share:
            return percent(value)
        return duration_text(value) if self.duration else count(value)

    def heading(self, noun: str) -> str:
        """The name of a quantity together with its unit: ``"Cost in EUR"``."""
        return f"{noun} in {self.name}" if self.name else noun

    def step(self, span: float, n: int) -> float:
        """A natural bin width."""
        if self.duration:
            return duration_step(span, n)
        raw = span / n
        base = 10.0 ** math.floor(math.log10(raw))
        step = next(f * base for f in (1, 2, 5, 10) if f * base >= raw * (1 - 1e-9))
        return max(step, 1.0) if self.integer else step

    def ticks(self, lo: float, hi: float, n: int, *, log: bool = False) -> list[float]:
        if not hi > lo:
            return [lo]
        if self.duration and log:
            for ladder in (_LOG_TICKS, _STEPS):
                ticks = [v for v in ladder if lo <= v <= hi]
                if len(ticks) >= 3:
                    break
            return ticks[:: math.ceil(len(ticks) / n)] if ticks else [lo, hi]
        if self.duration:
            step = duration_step(hi - lo, n)
            first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
            return [i * step for i in range(first, last + 1)]
        scale = SequentialScale((lo, hi), transform="log" if log else "linear")
        return scale.ticks(n, integer=self.integer)

    def labels(self, ticks: Sequence[float]) -> list[str]:
        if self.duration:
            return [duration_text(v) for v in ticks]
        if self.share:
            return [f"{100 * v:.4g}%" for v in ticks]
        top = max((abs(v) for v in ticks), default=0)
        for limit, unit in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
            if top >= limit:
                size = 1e3 if unit == "K" else limit
                return ["0" if v == 0 else f"{v / size:g}{unit}" for v in ticks]
        return [f"{v:,.0f}" if float(v).is_integer() else f"{v:g}" for v in ticks]


NUMBERS = Unit()
COUNTS = Unit(integer=True)
DURATIONS = Unit(duration=True)
SHARES = Unit(share=True)


def unit_of(name: str | None) -> Unit | None:
    """The `Unit` for the unit of a table column; ``None`` when it has none."""
    if not name:
        return None
    return {SECONDS: DURATIONS, SHARE: SHARES, COUNT: COUNTS}.get(name) or Unit(name=name)


def units_of_rows(table: Table, column: str) -> list[str]:
    """The unit of every cell of a column, whether the column or each row says it.

    An empty text stands for no unit.
    """
    link = table.row_units.get(column)
    if link is None:
        return [table.unit(column) or ""] * table.n_rows
    return ["" if is_missing(u) else str(u) for u in table[link.column].tolist()]


def one_unit(table: Table, column: str, chart: str) -> str | None:
    """The unit that all numbers of a column have; an error if they have different ones."""
    known = np.isfinite(table[column].astype(np.float64)).tolist()
    found = {u for u, ok in zip(units_of_rows(table, column), known, strict=True) if ok}
    if len(found) > 1:
        names = ", ".join(sorted(u or "no unit" for u in found))
        raise RenderError(
            f"{chart}() cannot draw {column!r} on one axis: its rows have different units "
            f"({names}). Filter the table to the rows of one unit."
        )
    return found.pop() or None if found else None


# ---------------------------------------------------------------------- legend


@dataclass(frozen=True)
class Key:
    """A legend entry: a mark (``square``, ``dot``, ``line``) and its name."""

    label: str
    color: str
    mark: str = "square"


@dataclass(frozen=True)
class Ramp:
    """A legend entry for a continuous color scale, with the values at its ends."""

    low: str
    high: str
    colors: tuple[str, ...]


Legend = Sequence[Key | Ramp]


def _legend_box(
    entries: Legend, width: float, t: Theme, *, one_row: bool = False
) -> tuple[Any, float]:
    """An offset box with the entries flowing over as many rows as needed, and its height.

    With ``one_row`` the entries that do not fit are only counted.
    """
    from matplotlib.offsetbox import DrawingArea, HPacker, TextArea, VPacker
    from matplotlib.patches import Circle, Rectangle

    size, line = t.small_font_size * PT, t.small_font_size * PT * 1.55

    def words(text: str) -> TextArea:
        return TextArea(text, textprops={"size": size, "color": t.muted, "family": fonts(text)})

    rows: list[list[Artist]] = [[]]
    used = 0.0
    for number, entry in enumerate(entries):
        if isinstance(entry, Ramp):
            swatch = DrawingArea(72, 7)
            stops, parts = len(entry.colors) - 1, 36
            for i in range(parts):
                at = i / (parts - 1) * stops
                k = min(int(at), stops - 1)
                color = mix(entry.colors[k], entry.colors[k + 1], at - k)
                swatch.add_artist(Rectangle((i * 2, 0), 2.4, 7, facecolor=color, linewidth=0))
            parts_: list[Artist] = [words(entry.low), swatch, words(entry.high)]
            need = 72 + 10 + text_width(entry.low + entry.high, size)
        else:
            room = width - (24 if len(entries) == 1 or not one_row else 86)
            label = shorten(entry.label, min(170.0, max(room, 24.0)), size)
            wide = 13.0 if entry.mark == "line" else 7.0
            swatch = DrawingArea(wide, 7)
            if entry.mark == "dot":
                swatch.add_artist(Circle((3.5, 3.5), 3.2, facecolor=entry.color, linewidth=0))
            elif entry.mark == "line":
                swatch.add_artist(Rectangle((0, 2.6), 13, 1.8, facecolor=entry.color, linewidth=0))
            else:
                swatch.add_artist(Rectangle((0, 0), 7, 7, facecolor=entry.color, linewidth=0))
            parts_ = [swatch, words(label)]
            need = wide + 5 + text_width(label, size)
        last = number == len(entries) - 1
        if one_row and rows[-1] and used + need + (0 if last else 62) > width:
            rows[-1].append(words(f"+{len(entries) - number} more"))
            break
        if rows[-1] and used + need > width:
            rows.append([])
            used = 0.0
        rows[-1].append(HPacker(children=parts_, pad=0, sep=5, align="center"))
        used += need + 18
    packed: list[Artist] = [HPacker(children=row, pad=0, sep=18, align="center") for row in rows]
    return VPacker(children=packed, pad=0, sep=4, align="left"), len(rows) * line


def identity_legend(
    labels: Sequence[str], colors: dict[str, str], t: Theme, mark: str = "square"
) -> list[Key]:
    """Entries for colored labels, and one for everything drawn in the "other" color."""
    keys = [Key(label, colors[label], mark) for label in labels if label in colors]
    rest = [label for label in labels if label not in colors]
    if rest:
        keys.append(Key(rest[0] if len(rest) == 1 else f"other ({len(rest)})", t.other, mark))
    return keys


# ---------------------------------------------------------------------- frame


@contextmanager
def styled(theme: str | Theme | None, chart: str) -> Iterator[Theme]:
    """The theme of one chart, active only while the chart is being drawn."""
    mpl = import_optional("matplotlib", purpose=f"{chart}()")
    t = get_theme(theme)
    # Activity names are text, never TeX formulas, even with two dollar signs in them.
    plain = mpl.rc_context({"text.parse_math": False})
    with use_theme(t), mpl_style(t), plain, quiet_glyphs():
        yield t


def root_figure(ax: Axes) -> Figure:
    """The figure that holds the axes, also when they are in a subfigure."""
    try:
        found: Any = ax.get_figure(root=True)
    except TypeError:  # before matplotlib 3.10
        found = ax.get_figure().figure  # type: ignore[union-attr]
    return found  # type: ignore[no-any-return]


class Slot:
    """An axes locator that keeps a chart inside the place its axes were given.

    Titles, legends and row labels stand around the axes. The locator moves the edges of the
    axes inward by what they need, so the chart as a whole fills exactly the rectangle that the
    caller, or a layout engine, assigned to the axes. The assigned position itself
    (``ax.get_position(original=True)``) is not touched, so layout engines keep working.
    """

    def __init__(self, base: Callable[[Any, Any], Any] | None) -> None:
        self.base = base  # a locator the axes had before, as inset axes do
        self.clear()

    def clear(self) -> None:
        self.insets = (0.0, 0.0, 0.0, 0.0)  # left, bottom, right, top, in points
        self.measured: tuple[float, float] | None = None
        self.dpi = 0.0  # the resolution of that measure
        self.wider: dict[float, tuple[float, float, float, float]] = {}  # at other ones
        self.busy = False

    def cell(self, ax: Axes, renderer: Any = None) -> tuple[Any, float, float]:
        """The assigned rectangle in figure fractions, and the size of the figure in points."""
        box = self.base(ax, renderer) if self.base else ax.get_position(original=True)
        page, scale = ax.figure.bbox, 72 / ax.figure.dpi
        return box, float(page.width * scale), float(page.height * scale)

    def size(self, ax: Axes) -> tuple[float, float]:
        box, wide, high = self.cell(ax)
        return float(box.width * wide), float(box.height * high)

    def measure(self, ax: Axes, renderer: Any = None) -> None:
        """Reserve the room that the chart needs around its axes now."""
        self.busy = True
        try:
            for _ in range(2):  # tick labels may change with the size of the axes
                ax.apply_aspect(self(ax, renderer))
                self.insets = overhang(ax, renderer)
            self.measured = self.size(ax)
            self.dpi, self.wider = float(ax.figure.dpi), {}
            ax.apply_aspect(self(ax, renderer))
        finally:
            self.busy = False

    def at_resolution(self, ax: Axes, renderer: Any) -> tuple[float, float, float, float]:
        """The insets at the resolution of the figure now.

        Text is not equally wide in points at every resolution: its glyphs are fitted to the
        pixels, which can change a short word by a point or two. Where the text needs over a
        point more than was measured, the axes give way; otherwise the layout stays the same
        at every resolution.
        """
        dpi = float(ax.figure.dpi)
        if self.measured is None or self.busy or dpi == self.dpi:
            return self.insets
        if dpi not in self.wider:
            self.busy = True
            try:
                ax.apply_aspect(self(ax, renderer))
                now = overhang(ax, renderer)
            finally:
                self.busy = False
            fits = all(b - a <= 1.0 for a, b in zip(self.insets, now, strict=True))
            self.wider[dpi] = (
                self.insets if fits else tuple(map(max, self.insets, now))  # type: ignore[assignment]
            )
        return self.wider[dpi]

    def __call__(self, ax: Axes, renderer: Any) -> Any:
        from matplotlib.transforms import Bbox

        if self.measured is not None and not self.busy:
            now = self.size(ax)
            if max(abs(a - b) for a, b in zip(now, self.measured, strict=True)) > 0.5:
                self.measure(ax, renderer)  # a layout engine or a new figure size
        box, wide, high = self.cell(ax, renderer)
        left, bottom, right, top = self.at_resolution(ax, renderer)
        x0, y0 = box.x0 + left / wide, box.y0 + bottom / high
        return Bbox.from_bounds(
            x0,
            y0,
            max(box.x1 - right / wide - x0, 12 / wide),
            max(box.y1 - top / high - y0, 12 / high),
        )

    def get_subplotspec(self) -> Any:
        """``tight_layout`` asks the locator, not the axes, for their place in the grid."""
        return self.spec

    spec: Any = None


class Frame:
    """The axes of one chart, with the header above them.

    A chart without ``ax`` gets a figure in which everything it draws around its axes fits
    exactly. Given axes keep the place they have in their figure, and the chart fits itself,
    header and labels included, into it. `settle` does both.
    """

    def __init__(
        self,
        ax: Axes | None,
        t: Theme,
        *,
        size: tuple[float, float],
        figsize: tuple[float, float] | None = None,
        grid: str | None = None,
        spine: str | None = "bottom",
    ) -> None:
        self.t = t
        self.own = ax is None
        self.free_height = figsize is None
        self.small, self.normal = t.small_font_size * PT, t.font_size * PT
        if ax is None:
            plt = import_optional("matplotlib.pyplot")
            width, height = figsize or size
            figure = plt.figure(figsize=(width, height), layout="none")
            side, base = MARGIN / 72 / width, MARGIN / 72 / height
            ax = figure.add_axes((side, base, 1 - 2 * side, 1 - 2 * base))
        elif not hasattr(ax, "transAxes"):
            raise PieceError(f"ax must be a matplotlib Axes, got {type(ax).__name__}.")
        assert ax is not None
        self.ax: Axes = ax
        self.slot: Slot | None = None
        self.n_rows, self.shrink = 0, 1.0
        if not self.own:
            before = ax.get_axes_locator()
            self.slot = before if isinstance(before, Slot) else Slot(before)
            self.slot.clear()
            self.slot.spec = ax.get_subplotspec()
            ax.set_axes_locator(self.slot)  # type: ignore[arg-type]
            ax.apply_aspect(self.slot(ax, None))
        self._style(grid, spine)

    def _style(self, grid: str | None, spine: str | None) -> None:
        ax, t = self.ax, self.t
        ax.set_facecolor(t.background)
        for side, line in ax.spines.items():
            line.set_visible(side == spine)
            line.set_color(t.other)
            line.set_linewidth(0.75)
        ax.grid(False)
        ax.set_axisbelow(True)
        if grid is not None:
            ax.grid(True, axis=grid, color=t.grid, linewidth=0.75, linestyle="-")  # type: ignore[arg-type]
        ax.tick_params(
            length=0,
            pad=5,
            labelsize=self.small,
            labelcolor=t.muted,
            labelfontfamily=fonts(),
        )

    # ------------------------------------------------------------------ measures

    @property
    def width(self) -> float:
        """Width of the axes in points."""
        return float(self.ax.get_window_extent().width / self.ax.figure.dpi * 72)

    @property
    def height(self) -> float:
        """Height of the axes in points."""
        return float(self.ax.get_window_extent().height / self.ax.figure.dpi * 72)

    @property
    def cell(self) -> tuple[float, float]:
        """Width and height in points of the place for the whole chart; the height is infinite
        if the figure grows with its content."""
        if self.slot is not None:
            return self.slot.size(self.ax)
        width, height = (float(v) * 72 - 2 * MARGIN for v in root_figure(self.ax).get_size_inches())
        return width, math.inf if self.free_height else height

    @property
    def row_size(self) -> float:
        """Font size for texts in the rows: normal, or less when the rows are very narrow."""
        size = self.normal * self.shrink
        if not self.n_rows or math.isinf(self.cell[1]):
            return size
        return min(size, max(self.height / self.n_rows * 0.8, 4.5))

    def _overhang(self) -> tuple[float, float, float, float]:
        """How far the chart reaches beyond its axes: left, bottom, right, top, in points."""
        return overhang(self.ax)

    # ------------------------------------------------------------------ axes

    def set_ticks(
        self, axis: str, unit: Unit, *, n: int = 6, log: bool = False, headless: bool = False
    ) -> None:
        """Round ticks inside the current limits of the ``"x"`` or ``"y"`` axis."""
        lo, hi = sorted(self.ax.get_xlim() if axis == "x" else self.ax.get_ylim())
        n = max(2, min(n, int(self.width // 46 if axis == "x" else self.height // 18)))
        ticks = unit.ticks(lo, hi, n, log=log)
        self.label_ticks(axis, ticks, [""] * len(ticks) if headless else unit.labels(ticks))

    def label_ticks(self, axis: str, ticks: Sequence[float], labels: Sequence[str]) -> None:
        from matplotlib.ticker import NullLocator

        which = self.ax.xaxis if axis == "x" else self.ax.yaxis
        self.ax.tick_params(axis=axis, labelfontfamily=fonts("".join(labels)))  # type: ignore[arg-type]
        which.set_minor_locator(NullLocator())
        which.set_ticks(list(ticks), labels=list(labels))

    def rows(self, labels: Sequence[str], *, ink: bool = True) -> None:
        """One horizontal row per label, the first at the top."""
        # Long names in a narrow place: slightly smaller letters first, then an ellipsis.
        widest, longest = self.cell[0] * 0.48, max(text_width(v, self.normal) for v in labels)
        self.shrink = min(1.0, max(0.82, widest / max(min(longest, MAX_ROW_LABEL), 1.0)))
        widest = min(MAX_ROW_LABEL, widest / self.shrink)
        short = [shorten(label, widest, self.normal) for label in labels]
        self.n_rows = len(labels)
        self.ax.set_ylim(len(labels) - 0.5, -0.5)
        self.label_ticks("y", range(len(labels)), short)
        self.ax.tick_params(
            axis="y",
            labelsize=self.normal * self.shrink,
            labelcolor=self.t.ink if ink else self.t.muted,
            pad=7,
        )
        for label in self.ax.get_yticklabels():
            label.set(va="center")

    def time_axis(self, lo: float, hi: float) -> None:
        """A date axis from ``lo`` to ``hi`` (matplotlib day numbers)."""
        from datetime import UTC

        from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

        if hi <= lo:
            lo, hi = lo - 0.02, hi + 0.02
        axis = self.ax.xaxis
        self.ax.set_xlim(lo, hi)
        room = max(3, min(9, int(self.width // 62)))
        locator = AutoDateLocator(  # type: ignore[no-untyped-call]
            minticks=min(3, room), maxticks=room, tz=UTC
        )
        axis.set_major_locator(locator)
        formatter = ConciseDateFormatter(locator, tz=UTC)  # type: ignore[no-untyped-call]
        axis.set_major_formatter(formatter)
        axis.get_offset_text().set(color=self.t.muted, size=self.small, family=fonts())

    # ------------------------------------------------------------------ texts

    def note(self, x: float, y: float, text: str, **style: Any) -> Any:
        """Text at a data position, shifted by ``dx`` and ``dy`` points."""
        offset = (style.pop("dx", 0.0), style.pop("dy", 0.0))
        style = {"size": self.small, "color": self.t.muted, "va": "center", **style}
        style.setdefault("family", fonts(text, bold=style.get("weight") == "bold"))
        coords = style.pop("coords", "data")
        return self.ax.annotate(
            text,
            (x, y),
            xycoords=coords,
            xytext=offset,
            textcoords="offset points",
            annotation_clip=False,
            **style,
        )

    def head(
        self,
        title: str | None,
        subtitle: str | None,
        *,
        default: tuple[str, str] = ("", ""),
        legend: Legend = (),
        unit: str = "",
        gap: float = 10.0,
        vital: bool = False,
    ) -> None:
        """Title, subtitle, legend and axis unit above the axes, flush with the row labels.

        ``None`` stands for the default text, an empty string for no text. When the place is
        too low for all of it, the parts that matter least are left out. A ``vital`` legend, one
        without which the marks cannot be read, is cut last.
        """
        from matplotlib.offsetbox import AnnotationBbox
        from matplotlib.transforms import ScaledTranslation

        optional = subtitle is None
        title = default[0] if title is None else title
        subtitle = default[1] if subtitle is None else subtitle
        ax, t = self.ax, self.t
        left, bottom, right, top = self._overhang()
        room = 0.97 * min(self.width + left + right, self.cell[0])
        y = max(gap, top + 4)
        large = t.title_font_size * PT
        title = wrap(title, room, large, bold=True)
        subtitle = wrap(subtitle, room, self.normal)
        one_row = False

        def needed() -> float:
            high = y + (self.small * 1.35 + 7 if unit else 0)
            if legend:
                high += _legend_box(legend, room, t, one_row=one_row)[1] + 6
            if subtitle:
                high += self.normal * (1.35 + 1.55 * subtitle.count("\n")) + 3
            return high + (large * (1.2 + 1.5 * title.count("\n")) if title else 0)

        total = self.cell[1]
        limit = total - bottom - 0.4 * total if math.isfinite(total) else math.inf
        if needed() > limit and optional:
            subtitle = ""
        if needed() > limit:
            title = shorten(title, room, large, bold=True)
        if (
            needed() > limit + (0.22 if vital else 0.06) * total
        ):  # colors without names are worth little
            one_row = True
        if needed() > limit:
            subtitle = shorten(subtitle, room, self.normal)
        if needed() > limit:
            unit = ""
        if needed() > limit + (0.26 if vital else 0.1) * total:
            legend = ()
        if needed() > limit + 0.25 * total:
            subtitle = ""
        if needed() > limit + 0.35 * total:
            title = ""

        def put(text: str, size: float, **style: Any) -> float:
            self.note(
                0, 1, text, coords="axes fraction", dx=-left, dy=y, size=size, va="bottom",
                ha="left", linespacing=1.3, **style,
            )  # fmt: skip
            return size * (1.35 + 1.55 * text.count("\n"))

        if unit:
            y += put(unit, self.small) + 7
        if legend:
            box, height = _legend_box(legend, room, t, one_row=one_row)
            ax.add_artist(
                AnnotationBbox(
                    box,
                    (0, 1),
                    xybox=(-left, y),
                    xycoords="axes fraction",
                    pad=0,
                    frameon=False,
                    boxcoords="offset points",
                    box_alignment=(0, 0),
                    annotation_clip=False,
                )
            )
            y += height + 6
        elif unit:
            y += 3
        if subtitle:
            y += put(subtitle, self.normal, color=t.muted) + 3
        if title:
            made = ax.set_title(title, loc="left", y=1.0, pad=0)
            made.set(
                size=large,
                family=fonts(title, bold=True),
                weight="bold",
                color=t.ink,
                va="bottom",
                linespacing=1.25,
            )
            made.set_transform(
                ax.transAxes + ScaledTranslation(-left / 72, y / 72, ax.figure.dpi_scale_trans)
            )

    # ------------------------------------------------------------------ layout

    def settle(self, content: float | None = None) -> None:
        """Make room for everything around the axes.

        ``content`` is the wanted height of the axes in points; the figure grows or shrinks
        to it unless the caller fixed the figure size or gave the axes.
        """
        if self.slot is not None:
            self.slot.measure(self.ax)
            self._fit_rows()
            return
        figure = root_figure(self.ax)
        for _ in range(2):  # tick labels may change with the size of the axes
            width, height = (float(v) * 72 for v in figure.get_size_inches())
            if content is not None and self.free_height:
                _, bottom, _, top = self._overhang()
                height = content + bottom + top + 2 * MARGIN
                figure.set_size_inches(width / 72, height / 72)
            fit(self.ax, (MARGIN, MARGIN, width - 2 * MARGIN, height - 2 * MARGIN))
        self._fit_rows()

    def _fit_rows(self) -> None:
        """Smaller row labels, and only some of them, when the rows are very narrow."""
        if not self.n_rows or self.row_size >= self.normal:
            return
        self.ax.tick_params(axis="y", labelsize=self.row_size)
        stride = math.ceil(5.2 / (self.height / self.n_rows))
        if stride > 1 and len(labels := self.ax.get_yticklabels()) == self.n_rows:
            texts = [v.get_text() if i % stride == 0 else "" for i, v in enumerate(labels)]
            self.label_ticks("y", range(self.n_rows), texts)


def overhang(ax: Axes, renderer: Any = None) -> tuple[float, float, float, float]:
    """How far the artists of ``ax`` reach beyond it: left, bottom, right, top, in points."""
    scale = 72 / ax.figure.dpi
    outer = ax.get_tightbbox(renderer)
    inner = ax.get_window_extent()
    if outer is None:
        return 0.0, 0.0, 0.0, 0.0
    return (
        max(0.0, (inner.x0 - outer.x0) * scale),
        max(0.0, (inner.y0 - outer.y0) * scale),
        max(0.0, (outer.x1 - inner.x1) * scale),
        max(0.0, (outer.y1 - inner.y1) * scale),
    )


def fit(ax: Axes, cell: tuple[float, float, float, float]) -> None:
    """Move ``ax`` so that it and everything around it fills ``cell``.

    ``cell`` is (left, bottom, width, height) in points from the lower left figure corner.
    """
    figure = root_figure(ax)
    total = [float(v) * 72 for v in figure.get_size_inches()]
    left, bottom, right, top = overhang(ax)
    x, y, width, height = cell
    ax.set_position(
        (
            (x + left) / total[0],
            (y + bottom) / total[1],
            max(width - left - right, 24.0) / total[0],
            max(height - bottom - top, 24.0) / total[1],
        )
    )


# ---------------------------------------------------------------------- marks


@lru_cache(maxsize=1)
def _bar_class() -> Any:
    from matplotlib.patches import Rectangle
    from matplotlib.path import Path

    class Bar(Rectangle):
        """A rectangle whose data end has round corners, whatever the axis scales are."""

        _intarsia_round = ("", 0.0)

        def get_path(self) -> Path:
            end, radius = self._intarsia_round
            corners = self.get_transform().transform([(0, 0), (1, 1)])
            wide, high = np.abs(corners[1] - corners[0])
            figure = self.axes.figure if self.axes is not None else None
            if not end or figure is None or not (wide > 0.5 and high > 0.5):
                return Path.unit_rectangle()
            r = radius * figure.dpi / 72
            along, across = (wide, high) if end in ("right", "both") else (high, wide)
            r = min(r, across / 2, along / (2 if end == "both" else 1))
            a, b = r / along, r / across
            left = [(a, 1), (0, 1), (0, 1 - b), (0, b), (0, 0), (a, 0)]
            points = [(1 - a, 0), (1, 0), (1, b), (1, 1 - b), (1, 1), (1 - a, 1)]
            points += left if end == "both" else [(0, 1), (0, 0)]
            curve = [Path.LINETO, Path.CURVE3, Path.CURVE3]
            codes = [Path.MOVETO, *curve[1:], *curve]
            codes += curve * 2 if end == "both" else [Path.LINETO] * 2
            if end == "top":
                points = [(y, x) for x, y in points]
            elif end == "bottom":
                points = [(y, 1 - x) for x, y in points]
            return Path([*points, points[0]], [*codes, Path.CLOSEPOLY])

    return Bar


def bar(
    ax: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
    *,
    end: str = "right",
    radius: float = 2.5,
    **style: Any,
) -> Rectangle:
    """Add a bar with a rounded data end (``right``, ``top``, ``bottom``, ``both``, ``""``)."""
    made: Rectangle = _bar_class()((x, y), width, height, facecolor=color, linewidth=0, **style)
    made._intarsia_round = (end, radius)  # type: ignore[attr-defined]
    ax.add_patch(made)
    return made


def soft(color: str, t: Theme, amount: float = 0.6) -> str:
    """A color moved toward the page."""
    return mix(color, t.background, amount)


def to_days(times: NDArray[np.datetime64]) -> NDArray[np.float64]:
    """Timestamps as matplotlib day numbers."""
    from matplotlib.dates import date2num

    return np.asarray(date2num(times), dtype=np.float64)  # type: ignore[no-untyped-call]


def room_for_labels(values: Sequence[float], widths: Sequence[float], total: float) -> float:
    """The axis limit that leaves space for a label after the end of every bar."""
    return max(
        (v * total / max(total - w - 6, total * 0.25) for v, w in zip(values, widths, strict=True)),
        default=1.0,
    )


def moderate(values: Iterable[float], fallback: float = 1.0) -> float:
    """The largest value, or ``fallback`` when there is nothing above zero."""
    top = max(values, default=0.0)
    return top if top > 0 else fallback


Formatter = Callable[[float], str]
