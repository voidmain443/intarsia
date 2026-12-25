"""Distributions: of a value per case, and of two samples against each other."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia import stats
from intarsia.core import (
    ColumnNotFoundError,
    EmptyLogError,
    EventLog,
    OptionError,
    PieceError,
    Table,
    check_choice,
    option_error,
    piece,
    to_seconds,
)
from intarsia.plot.charts._base import (
    COUNTS,
    DURATIONS,
    NUMBERS,
    Frame,
    Key,
    Unit,
    bar,
    check_positive,
    identity_legend,
    need_log,
    need_table,
    one_unit,
    percent,
    plural,
    soft,
    styled,
    text_width,
    unit_of,
    words,
)
from intarsia.plot.charts._colors import assign, categories, column_scope
from intarsia.viz import RenderError, Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["compare_distributions", "duration_chart"]

Floats = NDArray[np.float64]


# ---------------------------------------------------------------------- numbers


def _numbers(values: ArrayLike) -> Floats:
    """Plain numbers from an array or a sequence; time spans become seconds."""
    raw = np.asarray(values)
    if raw.dtype.kind == "m" or (raw.dtype == object and any(_span(v) for v in raw.ravel())):
        return to_seconds(raw.ravel().astype("timedelta64[ns]"))
    try:
        return raw.astype(np.float64).ravel()
    except (TypeError, ValueError):
        raise PieceError(
            f"The values must be numbers or time spans, got an array of {raw.dtype}."
        ) from None


def _span(value: object) -> bool:
    return isinstance(value, timedelta | np.timedelta64)


def _usable(values: ArrayLike, log_scale: bool) -> tuple[Floats, int]:
    """The finite (and, on a log scale, positive) values, and how many were left out."""
    data = _numbers(values)
    good = np.isfinite(data)
    if log_scale:
        good &= data > 0
    return data[good], int(data.shape[0] - np.count_nonzero(good))


def _edges(values: Floats, unit: Unit, log_scale: bool, bins: int | None) -> Floats:
    """Bin edges at natural values."""
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo == hi == 0:
        return np.array([0.0, 1.0])
    if hi <= lo:
        wide = abs(lo) * 0.1 or 1.0
        return np.array([lo - wide / 2, lo + wide / 2])
    if bins is None:
        scaled = np.log(values) if log_scale else values
        q1, q3 = np.quantile(scaled, [0.25, 0.75])
        span = float(np.max(scaled) - np.min(scaled))
        width = 2 * float(q3 - q1) / values.shape[0] ** (1 / 3)
        bins = int(np.clip(span / width, 8, 40)) if width > 0 else 20
    if log_scale:
        return np.geomspace(lo, hi, bins + 1, dtype=np.float64)
    if unit.integer and hi - lo < 40:
        return np.arange(lo - 0.5, hi + 1.0)
    step = unit.step(hi - lo, bins)
    first, last = math.floor(lo / step + 1e-9), math.floor(hi / step + 1e-9) + 1
    return np.arange(first, last + 1, dtype=np.float64) * step


def _density(values: Floats, log_scale: bool, points: int = 160) -> tuple[Floats, Floats]:
    """A Gaussian kernel density between the extremes, scaled to a maximum of 1."""
    data = np.log(values) if log_scale else values
    lo, hi = float(np.min(data)), float(np.max(data))
    grid = np.linspace(lo, hi, points)
    if hi <= lo:
        return np.exp(grid) if log_scale else grid, np.ones(points)
    q1, q3 = np.quantile(data, [0.25, 0.75])
    sizes = [s for s in (float(data.std()), float(q3 - q1) / 1.34) if s > 0]
    width = max(0.9 * min(sizes) * data.shape[0] ** -0.2, (hi - lo) / 200)
    fine = np.linspace(lo, hi, 513)  # binning first keeps large samples cheap
    weight, _ = np.histogram(data, bins=fine)
    middle = (fine[1:] + fine[:-1]) / 2
    height = np.exp(-0.5 * ((grid[:, None] - middle[None, :]) / width) ** 2) @ weight
    return np.exp(grid) if log_scale else grid, height / height.max()


def _steps(values: Floats) -> tuple[Floats, Floats]:
    """The empirical distribution function as a staircase from 0 to 1."""
    x, counts = np.unique(values, return_counts=True)
    y = np.cumsum(counts) / values.shape[0]
    if x.shape[0] > 4000:
        keep = np.unique(np.linspace(0, x.shape[0] - 1, 4000).astype(int))
        x, y = x[keep], y[keep]
    return np.concatenate((x[:1], x)), np.concatenate(([0.0], y))


# ---------------------------------------------------------------------- one value per case


def _values(
    data: EventLog | Table | NDArray[Any] | Sequence[Any], value: str, by: str | None
) -> tuple[Floats, NDArray[Any] | None, Unit, str]:
    noun = {"duration": "Case duration", "length": "Events per case"}.get(value, words(value))
    if not isinstance(data, EventLog | Table) and isinstance(data, np.ndarray | Sequence):
        if by is not None:
            raise OptionError(
                "duration_chart(): plain numbers have no groups, so by= cannot be used. Pass a "
                "table with a column for the groups, or use compare_distributions(a, b)."
            )
        numbers = _numbers(data)
        if value == "duration":
            return numbers, None, DURATIONS, "Duration"
        whole = np.all(numbers[np.isfinite(numbers)] % 1 == 0)
        return numbers, None, COUNTS if whole else NUMBERS, noun
    if isinstance(data, Table):
        table = need_table(data, "duration_chart", (value, *([by] if by else [])))
    else:
        log = need_log(data, "duration_chart")
        if value == "duration":
            log.roles.require("timestamp", needed_for="duration_chart()")
        table = stats.case_table(log)
        for name in (value, by):
            if name is not None and name not in table.columns:
                raise ColumnNotFoundError(
                    f"There is no value {name!r} per case; available: "
                    f"{', '.join(map(repr, table.columns))}."
                )
    column = table[value]
    if column.dtype.kind not in "iufb":
        raise RenderError(f"{value!r} is not numeric, so it has no distribution to draw.")
    unit = unit_of(one_unit(table, value, "duration_chart"))
    if unit is None:  # a table of the user's own
        spans = value == "duration" or value.endswith("_duration")
        unit = DURATIONS if spans else (COUNTS if column.dtype.kind in "iub" else NUMBERS)
    group = None if by is None else table[by]
    return column.astype(np.float64), group, unit, unit.heading(noun)


@piece
def duration_chart(
    data: EventLog | Table | NDArray[Any] | Sequence[Any],
    /,
    *,
    value: str = "duration",
    by: str | None = None,
    kind: Literal["histogram", "ecdf", "box", "violin"] = "histogram",
    log_scale: bool = False,
    bins: int | None = None,
    max_groups: int = 8,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw the distribution of the case duration, or of any other number per case.

    Parameters
    ----------
    data
        A log, a table with one row per case such as :func:`intarsia.stats.case_table`, or plain
        numbers: an array or a sequence of seconds or time spans, for example
        ``log.case_durations()``.
    value
        ``"duration"``, ``"length"`` or a numeric case attribute. For plain numbers it only
        names them; anything but ``"duration"`` is written as numbers instead of durations.
    by
        A case attribute to compare groups by. Histograms, boxes and violins then get one row
        per group, ECDFs one line per group.
    kind
        ``"histogram"``; ``"ecdf"``, the share of cases up to each value; ``"box"``, the middle
        half with whiskers from the 5th to the 95th percentile; or ``"violin"``.
    log_scale
        Logarithmic axis. Cases with a value of zero cannot be shown on it; the subtitle counts
        them.
    bins
        Approximate number of bins. They start and end at round values.
    max_groups
        Smaller groups beyond this number are merged into "other".
    colors
        ``{group: color}`` for the lines of an ECDF.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    MissingRoleError
        If ``value`` is ``"duration"`` and the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import duration_chart
    >>> ax = duration_chart(ia.datasets.request_handling(), by="tier", kind="box")
    >>> [label.get_text() for label in ax.get_yticklabels()]
    ['standard (4)', 'gold (2)']
    >>> ax = duration_chart([3600, 5400, 9000])
    >>> ax.texts[0].get_text()
    'Values per 15m'
    """
    check_choice(kind, ("histogram", "ecdf", "box", "violin"), "kind", where="duration_chart()")
    check_positive(bins, "bins", where="duration_chart()")
    check_positive(max_groups, "max_groups", where="duration_chart()")
    column, group, unit, noun = _values(data, value, by)
    values, left_out = _usable(column, log_scale)
    if values.shape[0] == 0:
        raise EmptyLogError(f"duration_chart() has no usable {value!r} to draw.")
    good = np.isfinite(column) & ((column > 0) if log_scale else True)
    samples: dict[str, Floats] = {}
    if group is not None:
        names, codes = categories(group[good])
        if len(names) > max_groups:
            rest = len(names) - max_groups + 1
            names = [*names[: max_groups - 1], f"other ({rest} groups)"]
            codes = np.minimum(codes, max_groups - 1)
        samples = {name: values[codes == i] for i, name in enumerate(names)}
    middle = float(np.median(values))
    each = "case" if isinstance(data, EventLog | Table) else "value"
    about = f"{plural(values.shape[0], each)}, median {unit.text(middle)}"
    if left_out:
        about += f"; {left_out:,} without a {'positive ' if log_scale else ''}value not shown"
    if kind == "box":
        about += ". Box: middle half, line: 5th to 95th percentile"
    heading = noun if by is None else f"{noun} by {by}"

    with styled(theme, "duration_chart") as t:
        rows = kind in ("box", "violin") or (kind == "histogram" and by is not None)
        frame = Frame(
            ax, t, size=(7.5, 4.0), figsize=figsize, grid="x" if rows else "y",
            spine=None if rows else "bottom",
        )  # fmt: skip
        _value_axis(frame, values, unit, log_scale)
        default = (heading, about)
        if rows:
            shown = samples or {"": values}
            _rows(frame, shown, values, unit, kind, log_scale, bins, title, subtitle, default)
        elif kind == "histogram":
            _histogram(frame, values, unit, log_scale, bins, title, subtitle, default, each)
        else:
            found = assign(column_scope(by), list(samples), t, colors=colors) if by else {}
            lines = samples or {"": values}
            shades = {name: found.get(name, t.other) if by else t.accent for name in lines}
            legend = identity_legend(list(samples), found, t, "line") if by else []
            _curves(frame, lines, shades, unit, legend, title, subtitle, default, each)
    return frame.ax


def _value_axis(
    frame: Frame, values: Floats, unit: Unit, log_scale: bool, edges: Floats | None = None
) -> None:
    ax = frame.ax
    lo, hi = float(np.min(values)), float(np.max(values))
    if edges is not None:
        lo, hi = float(edges[0]), float(edges[-1])
    if log_scale:
        ax.set_xscale("log")
        pad = (hi / lo) ** 0.02 if hi > lo else 1.5
        ax.set_xlim(lo / pad, hi * pad)
    else:
        span = hi - lo or abs(lo) * 0.2 or 1.0
        pad = 0.0 if edges is not None and span > 0 else span * 0.02
        # Starting at zero is worth a little empty space.
        ax.set_xlim(0 if 0 <= lo <= 0.35 * hi and lo - pad < 0.35 * hi else lo - pad, hi + pad)
    frame.set_ticks("x", unit, n=max(3, min(8, int(frame.width // 58))), log=log_scale)


def _side(frame: Frame, value: float, text: str) -> dict[str, Any]:
    """Put a text to the right of a value, or to the left where it would leave the plot."""
    ax, scale = frame.ax, 72 / frame.ax.figure.dpi
    at = float(ax.transData.transform((value, 0))[0]) * scale
    box, need = ax.get_window_extent(), text_width(text, frame.small) + 7
    right = box.x1 * scale - at
    if right >= need or right >= at - box.x0 * scale:
        return {"dx": 5, "ha": "left"}
    return {"dx": -5, "ha": "right"}


def _reference(frame: Frame, value: float, text: str) -> None:
    """A dashed line across the plot, named at its upper end."""
    frame.ax.axvline(value, color=frame.t.muted, linewidth=1.1, dashes=(4, 3), zorder=3)
    side = _side(frame, value, text)
    frame.ax.annotate(
        text, (value, 1), xycoords=("data", "axes fraction"), xytext=(side["dx"], -2),
        textcoords="offset points", ha=side["ha"], va="top", size=frame.small, color=frame.t.ink,
        zorder=4, bbox={"facecolor": frame.t.background, "linewidth": 0, "pad": 1.0},
    )  # fmt: skip


def _histogram(
    frame: Frame, values: Floats, unit: Unit, log_scale: bool, bins: int | None,
    title: str | None, subtitle: str | None, default: tuple[str, str], each: str,
) -> None:  # fmt: skip
    ax, t = frame.ax, frame.t
    edges = _edges(values, unit, log_scale, bins)
    height, _ = np.histogram(values, bins=edges)
    _value_axis(frame, values, unit, log_scale, edges)
    ax.set_ylim(0, float(np.max(height)) * 1.18)
    frame.set_ticks("y", COUNTS, n=4)
    frame.settle()
    per = f"{each.capitalize()}s"
    if unit.duration and not log_scale:
        width = unit.text(float(edges[1] - edges[0]))
        named = {"1m": "minute", "1h": "hour", "1d": "day", "7d": "week"}
        per += f" per {named.get(width, width)}"
    frame.head(title, subtitle, default=default, unit=per)
    frame.settle()
    _value_axis(frame, values, unit, log_scale, edges)
    _bars(frame, edges, height, t.accent)
    median, p95 = (float(q) for q in np.quantile(values, [0.5, 0.95]))
    at = ax.transData.transform([(median, 0), (p95, 0)])[:, 0] * 72 / ax.figure.dpi
    text = f"median {unit.text(median)}"
    _reference(frame, median, text)
    if values.shape[0] >= 20 and at[1] - at[0] > text_width(text, frame.small) + 14:
        tail = f"95% below {unit.text(p95)}"
        if _side(frame, p95, tail)["dx"] > 0 or at[1] - at[0] > sum(
            text_width(v, frame.small) + 10 for v in (text, tail)
        ):
            _reference(frame, p95, tail)


def _bars(
    frame: Frame, edges: Floats, height: NDArray[Any], color: str, *, base: float = 0.0,
    scale: float = 1.0, end: str = "top",
) -> None:  # fmt: skip
    """Touching bars, separated by a hairline of background."""
    ax = frame.ax
    points = ax.transData.transform(np.column_stack((edges, np.zeros(edges.shape[0]))))[:, 0]
    gap = min(1.2 * ax.figure.dpi / 72, 0.25 * float(np.min(np.diff(points))))
    back = ax.transData.inverted()
    left = back.transform(np.column_stack((points[:-1] + gap / 2, points[:-1])))[:, 0]
    right = back.transform(np.column_stack((points[1:] - gap / 2, points[1:])))[:, 0]
    for a, b, h in zip(left, right, height.tolist(), strict=True):
        if h:
            up = h * scale
            y = min(base, base + up)
            bar(ax, a, y, b - a, abs(up), color, end=end, radius=2, gid="bars", zorder=2)


def _rows(
    frame: Frame, samples: dict[str, Floats], values: Floats, unit: Unit, kind: str,
    log_scale: bool, bins: int | None, title: str | None, subtitle: str | None,
    default: tuple[str, str],
) -> None:  # fmt: skip
    """One row per group, with its median written behind it."""
    ax, t = frame.ax, frame.t
    n = len(samples)
    frame.rows([f"{name} ({v.shape[0]:,})" if name else "" for name, v in samples.items()])
    medians = [float(np.median(v)) for v in samples.values()]
    named = any(samples)
    if named:
        for i, m in enumerate(medians):
            frame.note(
                1, i, unit.text(m), coords=("axes fraction", "data"), dx=10, color=t.ink,
                size=frame.row_size,
            )  # fmt: skip
        frame.note(1, 1, "median", coords="axes fraction", dx=10, dy=5, va="bottom")
    pitch = {"box": 32.0, "violin": 46.0, "histogram": 52.0}[kind] if named else 90.0
    frame.settle(n * pitch)
    frame.head(title, subtitle, default=default)
    frame.settle(n * pitch)
    edges = _edges(values, unit, log_scale, bins) if kind == "histogram" else None
    _value_axis(frame, values, unit, log_scale, edges)
    pale = soft(t.accent, t, 0.62)
    for i, (sample, middle) in enumerate(zip(samples.values(), medians, strict=True)):
        if kind == "histogram":
            assert edges is not None
            height, _ = np.histogram(sample, bins=edges)
            base = i + 0.36
            # The rows count downward, so the upper end of a bar is its smaller y.
            scale = -0.76 / float(np.max(height))
            _bars(frame, edges, height, pale, base=base, scale=scale, end="bottom")
            ax.plot([middle] * 2, [base, base - 0.76], color=t.accent, linewidth=1.8, zorder=3)
            ax.axhline(base, color=t.other, linewidth=0.75, zorder=1)
            continue
        low, q1, q3, high = np.quantile(sample, [0.05, 0.25, 0.75, 0.95]).tolist()
        if kind == "violin":
            x, density = _density(sample, log_scale)
            ax.fill_between(
                x, i - 0.4 * density, i + 0.4 * density, color=pale, linewidth=0, zorder=2
            )
            ax.plot([q1, q3], [i, i], color=t.accent, linewidth=4, zorder=3, solid_capstyle="butt")
        else:
            ax.plot([low, high], [i, i], color=soft(t.accent, t, 0.35), linewidth=1.2, zorder=2)
            bar(ax, q1, i - 0.24, q3 - q1, 0.48, pale, end="both", gid="box", zorder=2.5)
        if kind == "violin":
            ax.plot(
                [middle], [i], "o", color=t.background, markersize=6, markeredgecolor=t.accent,
                markeredgewidth=1.6, gid="median", zorder=4,
            )  # fmt: skip
        else:
            ax.plot(
                [middle] * 2, [i - 0.24, i + 0.24], color=t.accent, linewidth=2.4, gid="median",
                solid_capstyle="butt", zorder=4,
            )  # fmt: skip


def _curves(
    frame: Frame, samples: dict[str, Floats], shades: Mapping[str, str], unit: Unit,
    legend: Sequence[Key], title: str | None, subtitle: str | None, default: tuple[str, str],
    each: str,
) -> None:  # fmt: skip
    """Empirical distribution functions with their medians marked."""
    ax, t = frame.ax, frame.t
    ax.set_ylim(0, 1.02)
    frame.label_ticks("y", [0, 0.25, 0.5, 0.75, 1], [percent(v) for v in (0, 0.25, 0.5, 0.75, 1)])
    frame.settle()
    frame.head(
        title, subtitle, default=default, legend=legend, unit=f"Share of {each}s up to a value"
    )
    frame.settle()
    low, high = ax.get_xlim()
    for i, (name, sample) in enumerate(samples.items()):
        x, y = _steps(sample)
        x, y = np.concatenate(([min(low, x[0])], x, [high])), np.concatenate(([0.0], y, [1.0]))
        ax.plot(
            x, y, color=shades[name], linewidth=1.8, drawstyle="steps-post", gid="ecdf",
            zorder=3 - i / 100, scalex=False, scaley=False,
        )  # fmt: skip
    medians = [float(np.median(v)) for v in samples.values()]
    for name, m in zip(samples, medians, strict=True):
        ax.plot(
            [m], [0.5], "o", color=shades[name], markersize=7, markeredgecolor=t.background,
            markeredgewidth=1.4, zorder=5, gid="median", scalex=False, scaley=False,
        )  # fmt: skip
    if len(samples) == 1:
        text = f"median {unit.text(medians[0])}"
        side = _side(frame, medians[0], text)
        frame.note(medians[0], 0.5, text, **{**side, "dx": 1.8 * side["dx"]}, dy=-7, color=t.ink)


# ---------------------------------------------------------------------- two samples


def compare_distributions(
    a_values: ArrayLike,
    b_values: ArrayLike,
    /,
    *,
    labels: tuple[str, str] = ("A", "B"),
    kind: Literal["ecdf", "histogram"] = "ecdf",
    unit: Literal["duration", "number"] = "duration",
    log_scale: bool = False,
    bins: int | None = None,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw two samples against each other, for example the two arms of an experiment.

    Parameters
    ----------
    a_values, b_values
        Numbers or time spans; missing values are ignored. Durations are seconds.
    labels
        Names of the samples.
    kind
        ``"ecdf"`` overlays the distribution functions: where one line is further left, that
        sample is smaller. ``"histogram"`` mirrors the shares of both samples at one axis.
    unit
        How to write values: as durations or as plain numbers.
    log_scale
        Logarithmic axis; values that are not positive cannot be shown on it.
    bins
        Approximate number of bins of the histograms.
    colors
        ``{label: color}`` for samples that should not use their session color.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> from intarsia.plot.charts import compare_distributions
    >>> ax = compare_distributions([60, 120, 180], [30, 60, 90], labels=("old", "new"))
    >>> ax.get_title(loc="left")
    'The median goes from 2m to 1m (−50%)'
    """
    check_choice(kind, ("ecdf", "histogram"), "kind", where="compare_distributions()")
    check_choice(unit, ("duration", "number"), "unit", where="compare_distributions()")
    check_positive(bins, "bins", where="compare_distributions()")
    if len(labels) != 2 or labels[0] == labels[1]:
        raise option_error("labels", labels, "two different names", where="compare_distributions()")
    a, a_out = _usable(a_values, log_scale)
    b, b_out = _usable(b_values, log_scale)
    if not a.shape[0] or not b.shape[0]:
        raise EmptyLogError("compare_distributions() needs at least one usable value per sample.")
    both = np.concatenate((a, b))
    whole = bool(np.all(both == np.round(both)))
    shown = DURATIONS if unit == "duration" else (COUNTS if whole else NUMBERS)
    before, after = float(np.median(a)), float(np.median(b))
    change = f" ({100 * (after - before) / before:+.0f}%)" if before > 0 else ""
    change = change.replace("-", "−")
    heading = f"The median goes from {shown.text(before)} to {shown.text(after)}{change}"
    if before == after:
        heading = f"Both medians are {shown.text(before)}"
    about = " against ".join(
        f"{name} (n = {v.shape[0]:,})" for name, v in zip(labels, (a, b), strict=True)
    )
    if a_out + b_out:
        about += f"; {plural(a_out + b_out, 'unusable value')} not shown"
    with styled(theme, "compare_distributions") as t:
        found = assign("sample", list(labels), t, colors=colors)
        for name in labels:
            found.setdefault(name, t.other)
        frame = Frame(ax, t, size=(7.5, 4.2), figsize=figsize, grid="y")
        samples = dict(zip(labels, (a, b), strict=True))
        if kind == "ecdf":
            _value_axis(frame, both, shown, log_scale)
            legend = [Key(name, found[name], "line") for name in labels]
            _curves(
                frame, samples, found, shown, legend, title, subtitle, (heading, about), "value"
            )
        else:
            edges = _edges(both, shown, log_scale, bins)
            _mirrored(
                frame, samples, found, shown, log_scale, edges, title, subtitle, (heading, about)
            )
    return frame.ax


def _mirrored(
    frame: Frame, samples: dict[str, Floats], shades: Mapping[str, str], unit: Unit,
    log_scale: bool, edges: Floats, title: str | None, subtitle: str | None,
    default: tuple[str, str],
) -> None:  # fmt: skip
    ax, t = frame.ax, frame.t
    share = [np.histogram(v, bins=edges)[0] / v.shape[0] for v in samples.values()]
    top = max(float(np.max(s)) for s in share)
    both = np.concatenate(list(samples.values()))
    ax.set_ylim(-top * 1.22, top * 1.22)
    ticks = [v for v in NUMBERS.ticks(0, top * 1.1, 3) if v > 0]
    every = [*(-v for v in reversed(ticks)), 0.0, *ticks]
    frame.label_ticks("y", every, [percent(abs(v)) for v in every])
    _value_axis(frame, both, unit, log_scale, edges)
    frame.settle()
    legend = [Key(name, shades[name]) for name in samples]
    frame.head(title, subtitle, default=default, legend=legend, unit="Share of the sample per bar")
    frame.settle()
    _value_axis(frame, both, unit, log_scale, edges)
    ax.axhline(0, color=t.background, linewidth=2, zorder=3)
    for sign, (name, sample), s in zip((1, -1), samples.items(), share, strict=True):
        _bars(frame, edges, s, shades[name], scale=sign, end="top" if sign > 0 else "bottom")
        middle = float(np.median(sample))
        ax.plot([middle] * 2, [0, sign * top * 1.1], color=t.ink, linewidth=1.2, dashes=(4, 3),
                zorder=4, gid="median")  # fmt: skip
        text = f"{name}: median {unit.text(middle)}"
        frame.note(middle, sign * top * 1.1, text, color=t.ink, **_side(frame, middle, text))
