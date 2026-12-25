"""A metric over parameters: experiment grids and the evaluation of predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import ColumnNotFoundError, EmptyLogError, Table, check_choice, is_missing, piece
from intarsia.plot.charts._base import (
    COUNTS,
    DURATIONS,
    NUMBERS,
    SHARES,
    Frame,
    Key,
    Unit,
    identity_legend,
    is_result,
    need_table,
    one_unit,
    percent,
    plural,
    short,
    soft,
    styled,
    text_width,
    unit_of,
    words,
)
from intarsia.plot.charts._colors import assign, column_scope
from intarsia.viz import RenderError, SequentialScale, Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from intarsia.experiment import ExperimentResult

__all__ = ["grid_of", "metric_chart"]

Floats = NDArray[np.float64]

_RISING = ("accuracy", "auc")  # larger is better
_FALLING = ("mae", "rmse", "nmae", "log_loss", "brier")
_AVERAGED = ("accuracy", "mae", "log_loss", "brier")  # means over prefixes
_BASELINES = ("BaseRate", "MeanBaseline")


def _numeric(column: NDArray[Any]) -> bool:
    return column.dtype.kind in "iuf" and bool(np.all(np.isfinite(column.astype(np.float64))))


def _distinct(column: NDArray[Any]) -> list[Any]:
    if _numeric(column):
        return np.unique(column).tolist()  # type: ignore[no-any-return]
    return list(dict.fromkeys(column.tolist()))


def _find(name: str, columns: Sequence[str], option: str) -> str:
    """A column by its full name or, for a parameter, by the name of the option alone."""
    if name in columns:
        return name
    found = [c for c in columns if short(c) == name]
    if len(found) == 1:
        return found[0]
    raise ColumnNotFoundError(
        f"There is no {option} {name!r}; choose from {', '.join(map(repr, columns))}."
    )


# ---------------------------------------------------------------------- experiments


def _swept(result: ExperimentResult) -> list[str]:
    """What varies in an experiment: parameters first, then the log."""
    table = result.table()
    if table.n_rows == 0:
        raise EmptyLogError("There is nothing to draw: the experiment has no runs.")
    return [c for c in (*result.params, "log") if len(_distinct(table[c])) > 1]


def _measured(result: ExperimentResult, metric: str | None) -> str:
    table = result.table()
    numeric = [m for m in result.metrics if table[m].dtype.kind in "biuf"]
    if metric is not None:
        return _find(metric, [*numeric, "runtime"], "metric")
    if not numeric:
        raise RenderError("The experiment has no numeric metric; metric='runtime' always exists.")
    return numeric[0]


def grid_of(
    result: ExperimentResult, metric: str | None
) -> tuple[Floats, list[str], list[str], str, str, Unit | None]:
    """Mean of a metric over the two parameters of an experiment, for `matrix_chart`."""
    table = result.table()
    chosen, swept = _measured(result, metric), _swept(result)
    if len(swept) != 2:
        raise RenderError(
            f"A matrix needs exactly two varied parameters, this experiment has {len(swept)}"
            f"{': ' + ', '.join(swept) if swept else ''}. Use metric_chart(result), or choose two "
            "with matrix_chart(result.pivot(rows, columns, metric))."
        )
    down, across = (table[c] for c in swept)
    rows, columns = _distinct(down), _distinct(across)
    values = table[chosen].astype(np.float64)
    cells = np.full((len(rows), len(columns)), np.nan)
    down_, across_ = np.array(down.tolist(), object), np.array(across.tolist(), object)
    for i, a in enumerate(rows):
        for j, b in enumerate(columns):
            at = values[_same(down_, a) & _same(across_, b)]
            at = at[np.isfinite(at)]
            if at.shape[0]:
                cells[i, j] = float(np.mean(at))
    about = f"Row: {short(swept[0])}, column: {short(swept[1])}"
    runs = table.n_rows / max(cells.size, 1)
    if runs > 1:
        about += f"; mean of {runs:.3g} runs per cell"
    unit = unit_of(result.units.get(chosen))
    heading = (unit or NUMBERS).heading(words(chosen))
    return cells, [_name(v) for v in rows], [_name(v) for v in columns], heading, about, unit


def _same(column: NDArray[Any], value: Any) -> NDArray[np.bool_]:
    return np.array([v is value or bool(v == value) for v in column.tolist()], dtype=bool)


def _name(value: Any) -> str:
    if is_missing(value):
        return "–"
    return f"{value:g}" if isinstance(value, float) else str(value)


# ---------------------------------------------------------------------- what to draw


@dataclass
class _Data:
    x: NDArray[Any]
    values: Floats
    names: list[str] | None  # the series of each row
    order: list[str]  # of the series
    metric: str
    x_name: str
    by_name: str = ""
    ordered: bool = False  # series are numbers from low to high
    unit: Unit = NUMBERS
    size: NDArray[Any] | None = None  # prefixes behind each value
    notes: list[str] = field(default_factory=list)
    model: bool = False


def _model_names(table: Table) -> list[str]:
    encodings = table["encoding"] if "encoding" in table.columns else [""] * table.n_rows
    return [
        f"{model}{' · ' + str(code) if code else ''}".replace("()", "")
        for model, code in zip(table["model"], encodings, strict=True)
    ]


def _from_table(
    table: Table, metric: str | None, x: str | None, by: str | None, unit: str | None
) -> _Data:
    columns = list(table.columns)
    predicted = "n" in columns and any(m in columns for m in ("accuracy", "mae"))
    if metric is None:
        if not predicted:
            raise RenderError(
                "metric_chart() cannot tell which column is the metric. Pass metric= and x=; the "
                f"table has {', '.join(map(repr, columns))}."
            )
        metric = "accuracy" if "accuracy" in columns else "mae"
    metric = _find(metric, columns, "metric")
    if table[metric].dtype.kind not in "biuf":
        raise RenderError(f"{metric!r} is not numeric, so it cannot be drawn.")
    if x is None:
        x = next((c for c in ("prefix_length", "progress", "model") if c in columns), None)
        if x is None or not predicted:
            raise RenderError(
                "metric_chart() cannot tell what to put on the axis. Pass x=; the table has "
                f"{', '.join(map(repr, columns))}."
            )
    x = _find(x, columns, "column")
    if by is None and "model" in columns and x != "model" and predicted:
        by = "model"
    names: list[str] | None = None
    if by is not None:
        by = _find(by, columns, "column")
        names = _model_names(table) if by == "model" else [_name(v) for v in table[by]]
    across = np.array(_model_names(table), dtype=object) if x == "model" else table[x]
    return _Data(
        x=across,
        values=table[metric].astype(np.float64),
        names=names,
        order=list(dict.fromkeys(names or [])),
        metric=metric,
        x_name=x,
        by_name=by or "",
        ordered=by is not None and by != "model" and _numeric(table[by]),
        # A unit given by the caller holds for every row.
        unit=(None if unit else unit_of(one_unit(table, metric, "metric_chart"))) or NUMBERS,
        size=table["n"] if predicted else None,
        model="model" in (x, by),
    )


def _from_result(
    result: ExperimentResult, metric: str | None, x: str | None, by: str | None
) -> _Data:
    table = result.table()
    chosen, swept = _measured(result, metric), _swept(result)
    options = [*result.params, "log"]
    x = _find(x, options, "parameter") if x is not None else None
    by = _find(by, options, "parameter") if by is not None else None
    if x is None:
        rest = [c for c in swept if c != by]
        if not rest:
            raise RenderError(
                "Nothing varies in this experiment, so there is no axis to draw the metric over."
            )
        x = next((c for c in rest if _numeric(table[c])), rest[0])
    if by is None:
        by = next((c for c in swept if c != x), None)
    notes = []
    hidden = [short(c) for c in swept if c not in (x, by)]
    if hidden:
        notes.append(f"over all values of {' and '.join(hidden)}")
    names, order, numbers = None, [], False
    if by is not None:
        numbers = _numeric(table[by])
        label = "" if by == "log" else f"{short(by)} = "
        names = [label + _name(v) for v in table[by].tolist()]
        order = [label + _name(v) for v in _distinct(table[by])]
    return _Data(
        x=table[x],
        values=table[chosen].astype(np.float64),
        names=names,
        order=list(dict.fromkeys(order)),
        metric=chosen,
        x_name=x,
        by_name=by or "",
        ordered=numbers,
        unit=unit_of(result.units.get(chosen)) or NUMBERS,
        notes=notes,
    )


@piece
def metric_chart(
    data: Table | ExperimentResult,
    /,
    *,
    metric: str | None = None,
    x: str | None = None,
    by: str | None = None,
    unit: Literal["number", "percent", "duration"] | None = None,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw how a metric depends on a parameter, on the prefix length, or on the model.

    Numbers on the axis give lines, anything else one row per value. Several measurements at the
    same place, such as the repetitions of an experiment, are drawn as their mean and a band (or
    bar) from the lowest to the highest.

    Parameters
    ----------
    data
        One of:

        * the `ExperimentResult` of :meth:`intarsia.experiment.Experiment.run`,
        * the table of :func:`intarsia.predict.evaluate` or :func:`intarsia.predict.benchmark`,
        * any table with one row per measurement, together with ``metric`` and ``x``.
    metric
        The metric to draw. By default the first of an experiment (``"runtime"`` works too), and
        ``"accuracy"`` or ``"mae"`` of predictions.
    x
        What to put on the axis: a parameter (``"top_variants.k"`` or just ``"k"``), ``"log"``,
        or a column. By default the first varied parameter with numbers, or the prefix length,
        the progress or the model of predictions.
    by
        One line or color per value of this. By default the next varied parameter, or the model.
    unit
        How to write values: ``"number"``, ``"percent"`` or ``"duration"`` (seconds). By default
        the unit that the table or the experiment has for the metric.
    colors
        ``{name in the legend: color}``.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    The metric axis does not start at zero. Parameters that vary but are neither ``x`` nor
    ``by`` are averaged, and the subtitle says so.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import metric_chart
    >>> log = ia.EventLog.from_text("abcd, axyd, " * 20, start="2024-01-01", case_step="3h")
    >>> table = ia.predict.benchmark(log, by="prefix_length", encodings=["last_state"])
    >>> ax = metric_chart(table)
    >>> ax.get_title(loc="left")
    'Accuracy by prefix length'
    """
    if unit is not None:
        check_choice(unit, ("number", "percent", "duration"), "unit", where="metric_chart()")
    if is_result(data, "ExperimentResult"):
        found = _from_result(data, metric, x, by)  # type: ignore[arg-type]
    else:
        found = _from_table(need_table(data, "metric_chart", ()), metric, x, by, unit)
    if unit is not None:
        found.unit = {"duration": DURATIONS, "percent": SHARES, "number": NUMBERS}[unit]
    good = np.isfinite(found.values) & np.array([not is_missing(v) for v in found.x.tolist()])
    if not good.any():
        raise EmptyLogError(f"metric_chart() has no usable values of {found.metric!r} to draw.")
    if not good.all():
        found.notes.append(f"{plural(int((~good).sum()), 'value')} missing")
        found.x, found.values = found.x[good], found.values[good]
        if found.names is not None:
            found.names = [name for name, ok in zip(found.names, good, strict=True) if ok]
            found.order = [name for name in found.order if name in set(found.names)]
        if found.size is not None:
            found.size = found.size[good]
    # Models often differ by less than a whole percent.
    text = (lambda v: f"{100 * v:.1f}%") if found.unit.share else found.unit.text
    noun = found.unit.heading(words(found.metric))
    level = _numeric(found.x)
    title_ = f"{noun} by {short(found.x_name).replace('_', ' ')}"
    with styled(theme, "metric_chart") as t:
        shades, legend = _shades(found, colors, t, "line" if level else "dot")
        draw = _lines if level else _dots
        size = (8.0, 4.4) if level else (7.5, 4.0)
        frame = Frame(ax, t, size=size, figsize=figsize, grid="y" if level else "x", spine=None)
        draw(frame, found, shades, legend, text, title, subtitle, title_)
    return frame.ax


def _shades(
    found: _Data, colors: Mapping[str, str] | None, t: Theme, mark: str
) -> tuple[dict[str, str], list[Key]]:
    """A color per series and the legend."""
    if found.names is None:
        return {"": t.accent}, []
    if found.ordered:  # numbers get a light-to-dark ramp, so the order is visible
        scale = SequentialScale((0, 1), colors=t.sequential[2:])
        n = max(len(found.order) - 1, 1)
        shades = {name: scale(i / n) for i, name in enumerate(found.order)}
        shades |= {name: c for name, c in (colors or {}).items() if name in shades}
    else:
        shades = assign(column_scope(found.by_name), found.order, t, colors=colors)
    legend = identity_legend(found.order, shades, t, mark)
    return {name: shades.get(name, t.other) for name in found.order}, legend


def _groups(found: _Data) -> dict[str, list[tuple[Any, Floats]]]:
    """For every series, the places on the axis and the values measured there."""
    names = np.array(found.names if found.names is not None else [""] * len(found.x), dtype=object)
    places = _distinct(found.x)
    every = np.array(found.x.tolist(), dtype=object)
    at = [_same(every, p) for p in places]
    out: dict[str, list[tuple[Any, Floats]]] = {}
    for name in found.order or [""]:
        mine = names == name
        picked = [(p, found.values[mine & here]) for p, here in zip(places, at, strict=True)]
        out[name] = [(p, v) for p, v in picked if v.shape[0]]
    return out


def _about(found: _Data, groups: dict[str, list[tuple[Any, Floats]]], text: Any, form: str) -> str:
    """What the marks mean, how much data is behind them, and the best value if that is known."""
    parts = []
    most = max(len(v) for places in groups.values() for _, v in places)
    if most > 1:
        fewest = min(len(v) for places in groups.values() for _, v in places)
        runs = f"{most}" if most == fewest else f"{fewest} to {most}"
        mean, band = ("Line", "band") if form == "lines" else ("Dot", "bar")
        parts.append(f"{mean}: mean, {band}: lowest to highest of {runs} runs")
    rising = found.metric.endswith(_RISING)
    if form == "dots" and (rising or found.metric in _FALLING):
        value, place, name = (max if rising else min)(
            ((float(np.mean(v)), p, name) for name, places in groups.items() for p, v in places),
            key=lambda item: item[0],
        )
        parts.append(f"best {text(value)}: {_name(place)}{f' ({name})' if name else ''}")
    if form == "lines" and found.size is not None and found.metric.endswith(_AVERAGED):
        # Weighted by the number of prefixes this is the metric over all of them.
        names = np.array(found.names or [""] * len(found.values), dtype=object)
        whole = {
            name: float(np.average(found.values[names == name], weights=found.size[names == name]))
            for name in groups
        }
        name = (max if rising else min)(whole, key=lambda k: whole[k])
        parts.append(f"best overall: {name} ({text(whole[name])})" if name else
                     f"overall {text(whole[name])}")  # fmt: skip
    if found.size is not None and form == "lines":
        first, last = np.argmin(found.x.astype(np.float64)), np.argmax(found.x.astype(np.float64))
        if found.size[first] != found.size[last]:
            parts.append(
                f"{int(found.size[first]):,} prefixes at the left end, "
                f"{int(found.size[last]):,} at the right"
            )
    line = "; ".join([*parts, *found.notes])
    return line[:1].upper() + line[1:]


def _range(values: Floats) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    pad = (high - low) * 0.07 or abs(high) * 0.1 or 1.0
    return low - pad, high + pad


def _lines(
    frame: Frame, found: _Data, shades: dict[str, str], legend: list[Key], text: Any,
    title: str | None, subtitle: str | None, heading: str,
) -> None:  # fmt: skip
    ax, t = frame.ax, frame.t
    groups = _groups(found)
    places = np.array(_distinct(found.x), dtype=np.float64)
    low, high = float(np.min(places)), float(np.max(places))
    whole = bool(np.all(places == np.round(places)))

    def axes() -> None:
        pad = (high - low) * max(0.02, 6 / frame.width) or 0.5
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(*_range(found.values))
        frame.set_ticks("y", found.unit, n=5)
        labels = [percent(v) if found.x_name == "progress" else _name(v) for v in places.tolist()]
        widest = max(text_width(v, frame.small) for v in labels) + 8
        gaps = np.diff(places) / (high - low) * frame.width if high > low else np.array([1e9])
        if float(np.min(gaps)) >= widest:  # name the values that were tried
            frame.label_ticks("x", places.tolist(), labels)
        else:
            frame.set_ticks("x", COUNTS if whole else NUMBERS, n=8)

    axes()
    frame.settle()
    about = _about(found, groups, text, "lines")
    unit = found.unit.heading(words(found.metric)) if title is not None else ""
    frame.head(title, subtitle, default=(heading, about), legend=legend, unit=unit)
    frame.settle()
    axes()
    style: dict[str, Any] = {"scalex": False, "scaley": False}
    ax.axhline(ax.get_ylim()[0], color=t.other, linewidth=1.5, zorder=1)
    # The first series, the baselines of a benchmark, lie underneath.
    for i, (name, rows) in enumerate(groups.items()):
        color, z = shades[name], 3 + i / 100
        x = np.array([p for p, _ in rows], dtype=np.float64)
        mean = np.array([np.mean(v) for _, v in rows])
        if any(v.shape[0] > 1 for _, v in rows):
            bottom, top = (np.array([f(v.tolist()) for _, v in rows]) for f in (min, max))
            ax.fill_between(x, bottom, top, color=color, alpha=0.16, linewidth=0, zorder=2,
                            gid="band")  # fmt: skip
        dense = places.shape[0] > 25
        ax.plot(
            x, mean, color=color, linewidth=1.9, marker="" if dense and len(x) > 1 else "o",
            markersize=6.5, markeredgecolor=t.background, markeredgewidth=1.2, zorder=z,
            gid="series", label=name, **style,
        )  # fmt: skip


def _dots(
    frame: Frame, found: _Data, shades: dict[str, str], legend: list[Key], text: Any,
    title: str | None, subtitle: str | None, heading: str,
) -> None:  # fmt: skip
    ax, t = frame.ax, frame.t
    groups = _groups(found)
    places = _distinct(found.x)
    single = found.names is None
    baseline = [found.model and str(p).startswith(_BASELINES) for p in places]
    if single and any(baseline) and not all(baseline):
        legend = [Key("model", t.accent, "dot"), Key("baseline", t.edge, "dot")]
    row = {name: i for i, name in enumerate(map(_name, places))}
    frame.rows(list(row))
    if single:
        for p, v in groups[""]:
            frame.note(
                1, row[_name(p)], text(float(np.mean(v))), coords=("axes fraction", "data"), dx=12,
                size=frame.row_size, color=t.ink,
            )  # fmt: skip
    content = len(row) * (28.0 if single else max(28.0, 11.0 * len(groups) + 8))

    def axis() -> None:
        ax.set_xlim(*_range(found.values))
        frame.set_ticks("x", found.unit, n=5)

    axis()
    frame.settle(content)
    about = _about(found, groups, text, "dots")
    unit = found.unit.heading(words(found.metric)) if title is not None else ""
    frame.head(title, subtitle, default=(heading, about), legend=legend, unit=unit)
    frame.settle(content)
    axis()
    ax.hlines(range(len(row)), 0, 1, transform=ax.get_yaxis_transform(), color=t.grid,
              linewidth=0.75, zorder=1)  # fmt: skip
    step = 0.0 if single else min(0.7 / len(groups), 0.3)
    for i, (name, rows) in enumerate(groups.items()):
        for p, v in rows:
            y = row[_name(p)] + (i - (len(groups) - 1) / 2) * step
            color = t.edge if single and baseline[row[_name(p)]] else shades[name]
            if v.shape[0] > 1:
                ax.plot([np.min(v), np.max(v)], [y, y], color=soft(color, t, 0.45), linewidth=3,
                        solid_capstyle="round", zorder=2, gid="band", scalex=False,
                        scaley=False)  # fmt: skip
            ax.plot([np.mean(v)], [y], "o", color=color, markersize=8, zorder=3, gid="estimate",
                    markeredgecolor=t.background, markeredgewidth=1.2, scalex=False,
                    scaley=False)  # fmt: skip
