"""Matrices: transitions, footprints, resources by activity."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog, OptionError, PieceError, Table, check_choice, piece
from intarsia.models import DFG
from intarsia.plot.charts._base import (
    COUNTS,
    DURATIONS,
    SHARES,
    Frame,
    Key,
    Legend,
    Ramp,
    Unit,
    count,
    fonts,
    is_result,
    need_log,
    need_table,
    plural,
    short,
    shorten,
    styled,
    text_width,
    unit_of,
    units_of_rows,
    words,
)
from intarsia.plot.charts._colors import rank_activities
from intarsia.plot.charts._metrics import grid_of
from intarsia.viz import RenderError, Theme, mix, readable_text_color, to_hex

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["draw_cells", "matrix_chart"]

_CELL = 25.0  # height in points
_SYMBOLS = {
    "→": "directly followed by",
    "←": "directly follows",
    "∥": "in both orders",
    "#": "never next to each other",
}


def draw_cells(
    frame: Frame,
    values: NDArray[np.float64],
    *,
    transform: str,
    blank_zero: bool,
    text: Callable[[float], str] = count,
    annotate: bool | None = False,
    from_zero: bool = True,
    signed: bool = False,
    written: NDArray[Any] | None = None,
) -> Ramp:
    """Color the cells of the prepared axes and return the legend entry.

    ``written`` holds the text of every cell when ``text`` cannot tell it from the value.
    """
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, PowerNorm

    ax, t = frame.ax, frame.t
    hidden = ~np.isfinite(values) | ((values == 0) & blank_zero)
    seen = values[~hidden]
    if seen.shape[0] == 0:
        seen = np.array([0.0, 1.0])
    high = float(np.max(seen))
    # Counts start at zero, so that a pale cell means little and not just the least.
    low = 0.0 if from_zero and seen.min() >= 0 and transform != "log" else float(np.min(seen))
    ramp = t.sequential
    if signed or low < 0:  # differences: neutral at zero, two hues
        high = max(abs(high), abs(low))
        low, ramp = -high, t.diverging
    if high <= low:
        low = high - 1.0 if transform != "log" else high / 2
    norm = {
        "linear": lambda: Normalize(low, high),
        "sqrt": lambda: PowerNorm(0.5, low, high),
        "log": lambda: LogNorm(low, high),  # type: ignore[no-untyped-call]
    }[transform]()
    cmap = LinearSegmentedColormap.from_list("intarsia", list(ramp)).with_extremes(bad=t.surface)
    rows, columns = values.shape
    mesh = ax.pcolormesh(
        np.arange(columns + 1) - 0.5,
        np.arange(rows + 1) - 0.5,
        np.ma.masked_array(values, hidden),
        cmap=cmap,
        norm=norm,
        edgecolors=t.background,
        linewidth=1.5,
        antialiased=True,
    )
    mesh.set_gid("cells")
    ax.set(xlim=(-0.5, columns - 0.5), ylim=(rows - 0.5, -0.5))
    if annotate is None:
        cell = frame.width / columns - 4 if frame.height / rows > frame.small * 1.15 else 0.0
        every = map(text, seen.tolist()) if written is None else written[~hidden].tolist()
        widest = max((text_width(v, frame.small) for v in every), default=0.0)
        annotate = values.size <= 900 and widest <= cell
    if annotate:
        for (i, j), value in np.ndenumerate(values):
            if not hidden[i, j]:
                fill = to_hex(cmap(float(norm(value)))[:3])
                label = text(float(value)) if written is None else str(written[i, j])
                ax.text(j, i, label, ha="center", va="center_baseline", family=fonts(label),
                        size=frame.small, color=readable_text_color(fill), gid="cell")  # fmt: skip
    return Ramp(text(low), text(high), ramp)


@dataclass
class _Cells:
    """A matrix read from a table."""

    values: NDArray[Any]
    rows: list[str]
    columns: list[str]
    units: NDArray[Any]  # of every cell; None where the table has no such cell
    difference: bool = False  # the table marks the numbers as differences

    def kinds(self) -> set[str]:
        """The different units of the cells that have a value."""
        return {u for u in self.units[np.isfinite(self.values)].tolist() if u is not None}


def _wide(table: Table) -> _Cells:
    """A matrix from a table in wide form or from a list of (row, column, value)."""
    links = table.row_units
    # A column that only holds the units of the others is not part of the matrix.
    names = [c for c in table.columns if c not in {link.column for link in links.values()}]
    numeric = [c for c in names if table[c].dtype.kind in "iufb"]
    if set(names) >= {"a", "b", "delta"}:
        if "source" not in names:
            raise RenderError(
                "Differences of single activities are not a matrix. Draw them with "
                "forest_chart(table)."
            )
        numeric = ["delta"]
    if len(names) >= 2 and "source" in names and "target" in names and numeric:
        chosen = numeric[0]
        rows = sorted({str(v) for v in table["source"]} | {str(v) for v in table["target"]})
        at = {name: i for i, name in enumerate(rows)}
        cells = np.zeros((len(rows), len(rows)))
        units = np.full(cells.shape, None, dtype=object)
        for a, b, v, unit in zip(
            table["source"], table["target"], table[chosen], units_of_rows(table, chosen),
            strict=True,
        ):  # fmt: skip
            place = at[str(a)], at[str(b)]
            cells[place], units[place] = v, unit
        marked = chosen in links and links[chosen].difference
        return _Cells(cells, rows, rows, units, marked)
    across = names[1:]
    crossed = [c.split("=", 1) for c in across]
    pivoted = all(len(c) == 2 for c in crossed) and len({c[0] for c in crossed}) == 1
    # The rows of a pivot table may be numbers, such as the values of a parameter.
    if not across or (names[0] in numeric and not pivoted) or set(across) - set(numeric):
        raise RenderError(
            "matrix_chart() needs a table with one column of row labels followed by numeric "
            f"columns, or with 'source', 'target' and a number; got the columns {table.columns}."
        )
    units = np.full((table.n_rows, len(across)), None, dtype=object)
    for k, c in enumerate(across):
        units[:, k] = units_of_rows(table, c)
    return _Cells(
        np.column_stack([table[c].astype(np.float64) for c in across]),
        [str(v) for v in table[names[0]]],
        [c[1] for c in crossed] if pivoted else across,
        units,
        all(c in links and links[c].difference for c in across),
    )


def _writer(unit: Unit | None, signed: bool) -> Callable[[float], str]:
    """How to write the numbers of one unit, differences with their sign."""
    plain = count if unit is None else unit.text
    tail = f" {unit.name}" if unit is not None and unit.name else ""
    if not signed:
        return lambda v: plain(v) + tail

    def text(v: float) -> str:
        written = plain(v).replace("-", "−")
        if unit is not None and unit.share:  # a difference of shares is in percentage points
            written = written.replace("%", " pp")
        return (written if v <= 0 or written.startswith("<") else f"+{written}") + tail

    return text


def _within_units(cells: NDArray[Any], units: NDArray[Any]) -> NDArray[np.float64]:
    """Every number divided by the largest of its unit: seconds and shares share no scale."""
    out = cells.astype(np.float64)
    for unit in {u for u in units.ravel().tolist() if u is not None}:
        mine = (units == unit) & np.isfinite(out)
        largest = float(np.max(np.abs(out[mine]), initial=0.0))
        out[mine] /= largest or 1.0
    return out


def _against(data: Any, tail: str = "") -> str:
    """Which log was subtracted from which."""
    arms: tuple[str, ...] = tuple(data.meta.get("arms") or ())
    named = f"{arms[1]} − {arms[0]}" if len(arms) == 2 else "Second log minus first log"
    return named + tail


@piece
def matrix_chart(
    data: Any,
    /,
    *,
    metric: str | None = None,
    rows: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    scale: Literal["sqrt", "linear", "log"] = "sqrt",
    unit: Literal["count", "percent", "duration", "number"] | None = None,
    annotate: bool | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw a matrix as a heatmap, or a footprint matrix as symbols.

    Parameters
    ----------
    data
        One of:

        * a log or a `DFG`: how often each activity directly follows each other one (for a log
          in process order: by the average position in the cases),
        * a footprint object (:func:`intarsia.discover.footprints`): its relations,
        * a wide table with a column of row labels and one numeric column per matrix column,
          such as :func:`intarsia.org.handover_matrix` or ``resource_activity_matrix``,
        * a table with ``source``, ``target`` and a number; of
          :func:`intarsia.experiment.process_differences` it shows ``delta``,
        * an `ExperimentResult` with two varied parameters, or its ``pivot()``: the mean of a
          metric for every combination,
        * a two-dimensional array together with ``rows`` and ``columns``. An array of texts is
          drawn as symbols.
    metric
        For a log or `DFG`: ``"frequency"`` (default) or an edge metric such as
        ``"median_duration"``. For an `ExperimentResult`: one of its metrics, by default the
        first.
    rows, columns
        Labels for an array.
    scale
        How numbers become colors. ``"sqrt"`` and ``"log"`` keep small values visible beside
        very large ones. Negative numbers always get a linear scale with two hues that meet at
        zero.
    unit
        How to write the numbers. By default the unit that comes with the table, the `DFG` or
        the experiment, and counts or numbers otherwise.
    annotate
        Write the values into the cells; by default when they fit.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import matrix_chart
    >>> ax = matrix_chart(ia.datasets.simple("L1"))
    >>> int(ax.collections[0].get_array().sum())  # 23 events in 6 cases
    17
    >>> ax = matrix_chart(ia.discover.footprints(ia.datasets.simple("L1")))
    """
    check_choice(scale, ("sqrt", "linear", "log"), "scale", where="matrix_chart()")
    if unit is not None:
        check_choice(
            unit, ("count", "percent", "duration", "number"), "unit", where="matrix_chart()"
        )
    heading, about = "Matrix", ""
    counts = True  # zeros are empty cells, and colors start at zero
    known: Unit | None = None  # the unit that comes with the data
    units: NDArray[Any] | None = None  # of every cell, when they differ
    marked = False  # the data says that its numbers are differences
    position: dict[str, float] = {}
    if isinstance(data, EventLog):
        _, position = rank_activities(need_log(data, "matrix_chart"))
        data = DFG.from_log(data)
    cells: NDArray[Any]
    if is_result(data, "ExperimentResult"):
        cells, rows, columns, heading, about, known = grid_of(data, metric)
        counts, scale = False, "linear" if scale == "sqrt" else scale
    elif isinstance(data, DFG):
        metric = metric or "frequency"
        cells = data.matrix(metric)
        rows = columns = list(data.activities)
        if position:  # in process order the main flow lies along the diagonal
            order = np.argsort([position[a] for a in rows], kind="stable")
            cells, rows = cells[np.ix_(order, order)], [rows[i] for i in order]
            columns = rows
        named = dict(data.meta.get("units") or {})
        known = unit_of(named.get(metric) or data.to_table().unit(metric))
        duration = "duration" in metric and "pvalue" not in metric and "p_adj" not in metric
        if known is None and duration:
            unit = unit or "duration"
        heading = "What follows what"
        about = "Row: activity, column: the next activity"
        if metric != "frequency":
            heading = f"{words(metric)} from row to column"
            about = _against(data) if metric.endswith("_delta") else ""
            inside = cells[np.isfinite(cells)]
            fits = inside.size and np.abs(inside).max() <= 1 and np.any(inside % 1)
            if unit is None and known is None and fits:
                unit = "percent"
    elif callable(getattr(data, "relation", None)) and hasattr(data, "activities"):
        rows = columns = list(data.activities)
        cells = np.array([[data.relation(a, b) for b in rows] for a in rows], dtype=object)
        cells = cells.reshape(len(rows), len(rows))
        heading, about = "Footprint", "How the activity of the row relates to that of the column"
    elif isinstance(data, Table):
        table_ = _wide(need_table(data, "matrix_chart", ()))
        cells, rows, columns = table_.values, table_.rows, table_.columns
        marked, kinds_in = table_.difference, table_.kinds()
        if len(kinds_in) == 1:
            known = unit_of(next(iter(kinds_in)))
        elif len(kinds_in) > 1 and unit is None:
            units = table_.units
        first, second = data.columns[:2] if len(data.columns) > 1 else ("", "")
        differences = "delta" in data.columns
        if "=" in second and not differences:
            counts, scale = False, "linear" if scale == "sqrt" else scale
            about = f"Row: {short(first)}, column: {short(second.split('=')[0])}"
        if data.columns[0] in ("source", "resource"):
            heading = {
                "source": "Handovers from row to column",
                "resource": "Who does what",
            }[data.columns[0]]
        if differences:
            heading = "Differences between two logs"
            if "metric" in data.columns and len(set(data["metric"])) == 1:
                heading = f"Difference in {words(str(data['metric'][0])).lower()}"
            about = _against(data, ", from the row to the column")
        inside = cells[np.isfinite(cells)]
        guess = unit is None and known is None and units is None and counts
        if guess and inside.size and np.abs(inside).max() <= 1:
            unit = "percent" if np.any(inside % 1) else None
    else:
        cells = np.asarray(data)
        if cells.ndim != 2:
            raise PieceError(
                "matrix_chart() needs a log, a DFG, a footprint, a table or a two-dimensional "
                f"array, got {type(data).__name__}."
            )
    if cells.size == 0:
        raise RenderError("matrix_chart() has nothing to draw: the matrix is empty.")
    rows = [str(i) for i in range(cells.shape[0])] if rows is None else list(rows)
    columns = [str(i) for i in range(cells.shape[1])] if columns is None else list(columns)
    if (len(rows), len(columns)) != cells.shape:
        raise OptionError(
            f"The matrix is {cells.shape[0]} × {cells.shape[1]}, but there are {len(rows)} row and "
            f"{len(columns)} column labels."
        )
    symbols = cells.dtype.kind in "OUS"
    if symbols and (kinds := len({str(v) for v in cells.ravel()})) > 8:
        raise RenderError(f"A symbol matrix can have up to 8 different symbols, got {kinds}.")
    if not symbols:
        found = cells[np.isfinite(cells.astype(np.float64))]
        if scale == "log" and np.any(found < 0):
            raise OptionError("matrix_chart(): scale='log' needs values that are not negative.")
        if scale == "sqrt" and np.any(found < 0):
            scale = "linear"
        if unit is not None:
            known = {"percent": SHARES, "duration": DURATIONS, "count": COUNTS}.get(unit)
        whole = known is None or not (known.share or known.duration)
        if (
            isinstance(data, Table)
            and not about
            and heading != "Matrix"
            and whole
            and units is None
        ):
            what = "handover" if heading.startswith("Hand") else "event"
            about = plural(int(found.sum()), what)
    signed = not symbols and (
        bool(np.any(found < 0))
        or (isinstance(data, DFG) and str(metric).endswith("_delta"))
        or (isinstance(data, Table) and "delta" in data.columns)
        or marked
    )
    if signed and scale != "log":
        scale = "linear"
    text = _writer(known, signed)
    written: NDArray[Any] | None = None
    if units is not None:  # every cell in its own unit, and colors that compare like with like
        written = np.full(cells.shape, "", dtype=object)
        for place, u in np.ndenumerate(units):
            if u is not None and np.isfinite(cells[place]):
                written[place] = _writer(unit_of(u), signed)(float(cells[place]))
        cells = _within_units(cells, units)
        about = "; ".join(v for v in (about, "colors compare cells of the same unit") if v)
        about = about[:1].upper() + about[1:] if about.startswith("colors") else about

    with styled(theme, "matrix_chart") as t:
        n = len(columns)
        label_room = max(text_width(shorten(r, 190, 10), 10) for r in rows) / 72
        wide = 26.0 if symbols else max(46.0 if n <= 14 else 34.0, 0)
        size = (min(max(label_room + n * wide / 72 + 0.6, 4.6), 14.0), 5.0)
        frame = Frame(ax, t, size=size, figsize=figsize, spine=None)
        ax = frame.ax
        frame.rows(rows)
        ax.set_xlim(-0.5, n - 0.5)
        frame.settle(len(rows) * _CELL)
        _column_labels(frame, columns)
        frame.settle(len(rows) * _CELL)
        legend: Legend
        if symbols:
            legend = _draw_symbols(frame, cells)
        else:
            legend = [
                draw_cells(
                    frame, cells.astype(np.float64), transform=scale, blank_zero=counts, text=text,
                    annotate=annotate, from_zero=counts, signed=signed, written=written,
                )
            ]  # fmt: skip
        if (ax.texts and not symbols) or written is not None:
            legend = []  # the numbers say it better
        frame.head(title, subtitle, default=(heading, about), legend=legend, gap=8)
        frame.settle(len(rows) * _CELL)
    return ax


def _column_labels(frame: Frame, columns: Sequence[str]) -> None:
    """Labels below the matrix: level when they fit, otherwise slanted."""
    slot, size = frame.width / len(columns) - 6, max(frame.row_size, min(6.0, frame.normal))
    longest = min(150.0, frame.cell[0] * 0.4, frame.cell[1] * 0.32)
    short = [shorten(c, longest, size) for c in columns]
    level = max(text_width(c, size) for c in short) <= slot
    stride = max(1, math.ceil(size * 1.25 / (slot + 6)))
    if not level:
        short = [c if i % stride == 0 else "" for i, c in enumerate(short)]
    frame.label_ticks("x", range(len(columns)), short)
    frame.ax.tick_params(axis="x", labelsize=size, labelcolor=frame.t.ink, pad=6)
    if not level:
        for label in frame.ax.get_xticklabels():
            label.set(rotation=40, ha="right", rotation_mode="anchor")


def _draw_symbols(frame: Frame, cells: NDArray[Any]) -> Legend:
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    ax, t = frame.ax, frame.t
    kinds = list(dict.fromkeys(str(v) for v in cells.ravel()))
    ordered = [s for s in _SYMBOLS if s in kinds] + sorted(set(kinds) - set(_SYMBOLS))
    tints = {
        "→": mix(t.accent, t.background, 0.55),
        "←": mix(t.accent, t.background, 0.85),
        "∥": mix(t.diverging[-2], t.background, 0.45),
        "#": t.surface,
    }
    spare = iter([c for c in t.categorical if c != t.accent])
    fills = {s: tints.get(s) or mix(next(spare, t.other), t.background, 0.55) for s in ordered}
    boxes, colors = [], []
    size = min(frame.normal, 0.8 * min(frame.width / cells.shape[1], frame.height / cells.shape[0]))
    for (i, j), value in np.ndenumerate(cells):
        symbol = str(value)
        boxes.append(Rectangle((j - 0.5, i - 0.5), 1, 1))
        colors.append(fills[symbol])
        quiet = symbol == "#"
        ax.text(j, i, symbol, ha="center", va="center", size=size, gid="cell",
                color=t.muted if quiet else readable_text_color(fills[symbol]))  # fmt: skip
    ax.add_collection(
        PatchCollection(boxes, facecolors=colors, edgecolors=t.background, linewidths=1.5),
        autolim=False,
    )
    ax.set(xlim=(-0.5, cells.shape[1] - 0.5), ylim=(cells.shape[0] - 0.5, -0.5))
    return [Key(f"{s}  {_SYMBOLS[s]}", fills[s]) for s in ordered if s in _SYMBOLS]
