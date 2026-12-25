"""How the load of a process develops over time and over the week."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia import stats
from intarsia.core import (
    DurationLike,
    EventLog,
    Table,
    check_choice,
    option_error,
    parse_duration,
    piece,
)
from intarsia.plot.charts._base import (
    COUNTS,
    Frame,
    Key,
    bar,
    check_positive,
    count,
    duration_text,
    moderate,
    need_log,
    need_table,
    soft,
    styled,
    to_days,
)
from intarsia.plot.charts._matrix import draw_cells
from intarsia.viz import RenderError, Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["timeseries_chart", "weekday_hour_heatmap"]

What: TypeAlias = Literal["events", "arrivals", "throughput", "active"]

_SERIES: dict[str, tuple[Callable[..., Table], str, str, str]] = {
    # function, column, name, unit
    "events": (stats.events_over_time, "events", "Events", "Events"),
    "arrivals": (stats.arrivals_over_time, "cases", "Started cases", "Cases"),
    "throughput": (stats.throughput_over_time, "cases", "Finished cases", "Cases"),
    "active": (stats.active_cases_over_time, "cases", "Cases in progress", "Cases"),
}
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _period(every: DurationLike) -> str:
    """The bucket width as a word: ``"day"``, ``"6h"``."""
    if every in ("month", "quarter", "year"):
        return str(every)
    seconds = parse_duration(every)
    names = {60.0: "minute", 3600.0: "hour", 86400.0: "day", 604800.0: "week"}
    return names.get(seconds) or duration_text(seconds)


def _smoothed(values: NDArray[np.float64], width: int) -> NDArray[np.float64]:
    """Centered moving average; at the ends over the buckets that exist."""
    total = np.concatenate(([0.0], np.cumsum(values)))
    at = np.arange(values.shape[0])
    low = np.maximum(at - (width - 1) // 2, 0)
    high = np.minimum(at + width // 2 + 1, values.shape[0])
    out: NDArray[np.float64] = (total[high] - total[low]) / (high - low)
    return out


@piece
def timeseries_chart(
    data: EventLog | Table,
    /,
    *,
    metric: What | Sequence[What] = "events",
    every: DurationLike = "1d",
    utc_offset: DurationLike = 0,
    smooth: int | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw how many events or cases there are per hour, day, week or month.

    Few buckets become columns, many become a line.

    Parameters
    ----------
    data
        A log; or a table with ``time`` and one column of counts, such as the result of
        :func:`intarsia.stats.events_over_time`.
    metric
        ``"events"``, ``"arrivals"`` (cases that start), ``"throughput"`` (cases that end),
        ``"active"`` (cases in progress), or a list of the last three to compare them.
    every, utc_offset
        Bucket width and the offset of local time, as in :func:`intarsia.stats.events_over_time`.
    smooth
        Width of a centered moving average in buckets, for example 7 for daily values with a
        weekly rhythm. The raw values stay visible in the background.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import timeseries_chart
    >>> ax = timeseries_chart(ia.datasets.request_handling(), metric="arrivals")
    >>> ax.get_title(loc="left")
    'Started cases per day'
    """
    kinds: list[str] = [metric] if isinstance(metric, str) else list(metric)
    for kind in kinds:
        check_choice(kind, tuple(_SERIES), "metric", where="timeseries_chart()")
    if not kinds or ("events" in kinds and len(kinds) > 1):
        raise option_error(
            "metric",
            metric,
            "at least one series, and 'events' cannot share an axis with counts of cases",
            where="timeseries_chart()",
        )
    check_positive(smooth, "smooth", where="timeseries_chart()")
    series: list[tuple[str, NDArray[Any], NDArray[np.float64]]] = []
    if isinstance(data, Table):
        table = need_table(data, "timeseries_chart", ("time",))
        columns = [c for c in table.columns if c != "time"]
        if len(columns) != 1:
            raise RenderError(f"The table needs 'time' and one more column, got {table.columns}.")
        unit = columns[0].capitalize()
        series.append((unit, table["time"], table[columns[0]].astype(np.float64)))
        gaps = np.diff(table["time"]) / np.timedelta64(1, "s")
        step = float(np.median(gaps)) if gaps.shape[0] else 86400.0
        # Months and quarters are not durations; name them by their usual length.
        named = {"month": (27, 32), "quarter": (89, 93), "year": (364, 367)}
        period = next(
            (n for n, (a, b) in named.items() if a * 86400 < step < b * 86400), _period(step)
        )
    else:
        log = need_log(data, "timeseries_chart")
        log.roles.require("timestamp", needed_for="timeseries_chart()")
        unit, period = _SERIES[kinds[0]][3], _period(every)
        for kind in dict.fromkeys(kinds):
            function, column, name, _ = _SERIES[kind]
            found = function(log, every=every, utc_offset=utc_offset)
            series.append((name, found["time"], found[column].astype(np.float64)))
        # Before the first and after the last bucket of a series its count is zero.
        axis = np.unique(np.concatenate([time for _, time, _ in series]))
        for i, (name, time, values) in enumerate(series):
            full = np.zeros(axis.shape[0])
            full[np.searchsorted(axis, time)] = values
            series[i] = (name, axis, full)

    with styled(theme, "timeseries_chart") as t:
        frame = Frame(ax, t, size=(9, 3.8), figsize=figsize, grid="y")
        ax = frame.ax
        starts = np.concatenate([time for _, time, _ in series])
        low, high = to_days(np.array([starts.min(), starts.max()])).tolist()
        longest = max(series, key=lambda s: s[1].shape[0])
        days = to_days(longest[1])
        width = float(np.median(np.diff(days))) if days.shape[0] > 1 else (
            parse_duration(every) / 86400 if period not in ("month", "quarter", "year") else 30.0
        )  # fmt: skip
        columns_ = len(series) == 1 and days.shape[0] <= 45 and smooth is None
        first, last = (low, high + width) if columns_ else (low, max(high, low + width * 0.5))
        top = moderate(float(np.max(v)) for _, _, v in series)
        ax.set_ylim(0, top * 1.06)
        frame.set_ticks("y", COUNTS, n=4)
        frame.time_axis(first, last)
        frame.settle()
        colors = [t.accent] if len(series) == 1 else list(t.categorical)
        legend = (
            [Key(name, c, "line") for (name, _, _), c in zip(series, colors, strict=False)]
            if len(series) > 1
            else []
        )
        name, time, values = series[0]
        peak = int(np.argmax(values))
        mean = float(np.mean(values))
        when = _moment(time[peak], period)
        about = f"Average {count(round(mean, 0 if mean >= 100 else 1))}"
        about += f", peak {count(values[peak])} ({when})"
        if len(series) > 1:
            about = "Totals: " + ", ".join(f"{n.lower()} {count(v.sum())}" for n, _, v in series)
            if "active" in kinds:
                about = "Highest: " + ", ".join(
                    f"{n.lower()} {count(float(np.max(v)))}" for n, _, v in series
                )
        if smooth and smooth > 1:
            about += f"; line: moving average over {smooth} {period}s"
        heading = " and ".join(n if i == 0 else n.lower() for i, (n, _, _) in enumerate(series))
        frame.head(
            title,
            subtitle,
            default=(f"{heading} per {period}", about),
            legend=legend,
            unit=f"{unit} per {period}" if title is not None or len(series) > 1 else "",
        )
        frame.settle()
        frame.time_axis(first, last)
        if columns_:
            gap = min(1.6 * (last - first) / frame.width, 0.3 * width)
            widths = np.append(np.diff(days), width)
            thick = 34.0 * (last - first) / frame.width  # wide columns only shout
            for x, own, v in zip(days.tolist(), widths.tolist(), values.tolist(), strict=True):
                if v:
                    wide = min(own - gap, thick)
                    bar(ax, x + (own - wide) / 2, 0, wide, v, t.accent, end="top", gid="bars")
        else:
            for (_, time, values), color in zip(series, colors, strict=False):
                _line(frame, to_days(time), values, color, smooth, wash=len(series) == 1)
    return ax


def _moment(when: np.datetime64, period: str) -> str:
    unit = {"month": "M", "quarter": "M", "year": "Y"}.get(period)
    if unit is None:
        midnight = when == when.astype("datetime64[D]")
        unit = "D" if midnight else "m"
    return str(np.datetime_as_string(when, unit=unit)).replace("T", " ")  # type: ignore[call-overload]


def _line(
    frame: Frame,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    color: str,
    smooth: int | None,
    *,
    wash: bool,
) -> None:
    ax, t = frame.ax, frame.t
    style: dict[str, Any] = {"scalex": False, "scaley": False}
    main = y
    if smooth and smooth > 1:
        ax.plot(x, y, color=soft(color, t, 0.6), linewidth=0.9, zorder=2, gid="raw", **style)
        main = _smoothed(y, smooth)
    if wash:
        ax.fill_between(x, 0, main, color=soft(color, t, 0.88), linewidth=0, zorder=1)
    ax.plot(x, main, color=color, linewidth=1.8, zorder=3, gid="series", **style)


@piece
def weekday_hour_heatmap(
    data: EventLog,
    /,
    *,
    utc_offset: DurationLike = 0,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw when work happens: events by weekday and hour of the day.

    Parameters
    ----------
    data
        The log.
    utc_offset
        Offset of your local time from UTC, e.g. ``"9h"`` for Seoul. Without it the hours are
        UTC hours.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import weekday_hour_heatmap
    >>> ax = weekday_hour_heatmap(ia.datasets.request_handling())
    >>> int(ax.collections[0].get_array().sum())
    42
    """
    log = need_log(data, "weekday_hour_heatmap")
    log.roles.require("timestamp", needed_for="weekday_hour_heatmap()")
    cells = stats.weekday_hour_matrix(log, utc_offset=utc_offset)
    day, hour = np.unravel_index(int(np.argmax(cells)), cells.shape)
    with styled(theme, "weekday_hour_heatmap") as t:
        frame = Frame(ax, t, size=(8.5, 3.6), figsize=figsize, spine=None)
        ax = frame.ax
        frame.rows(_WEEKDAYS)
        ax.set_xlim(-0.5, 23.5)
        hours = range(0, 24, next(h for h in (3, 6, 12) if h == 12 or frame.width * h > 24 * 29))
        frame.label_ticks("x", hours, [f"{h:02d}:00" for h in hours])
        busiest = f"{_WEEKDAYS[day]} {hour:02d}:00 to {(hour + 1) % 24:02d}:00"
        office = cells[:5, 9:18].sum() / cells.sum()
        weekend = cells[5:].sum() / cells.sum()
        content = 7 * 24.0
        frame.settle(content)
        legend = draw_cells(frame, cells.astype(np.float64), transform="linear", blank_zero=True)
        frame.head(
            title,
            subtitle,
            default=(
                f"Busiest hour: {busiest}",
                f"Events by weekday and hour; {office:.0%} Monday to Friday 09:00 to 18:00, "
                f"{weekend:.0%} on weekends",
            ),
            legend=[legend],
        )
        frame.settle(content)
    return ax
