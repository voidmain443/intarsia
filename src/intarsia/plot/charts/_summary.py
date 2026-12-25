"""An overview of a log on one page."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from intarsia import stats
from intarsia.core import EmptyLogError, EventLog, import_optional, piece
from intarsia.plot.charts._bars import activity_chart, bottleneck_chart
from intarsia.plot.charts._base import (
    MARGIN,
    PT,
    Frame,
    count,
    duration_text,
    fonts,
    need_log,
    percent,
    styled,
    text_width,
)
from intarsia.plot.charts._distributions import duration_chart
from intarsia.plot.charts._time import timeseries_chart, weekday_hour_heatmap
from intarsia.plot.charts._variants import variants_chart
from intarsia.viz import Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["summary_figure"]

_SPACE = 30.0  # between panels, in points


def _headline(log: EventLog) -> list[tuple[str, str]]:
    row = stats.summary(log).row(0)
    numbers = [
        (count(row["cases"]), "case" if row["cases"] == 1 else "cases"),
        (count(row["events"]), "event" if row["events"] == 1 else "events"),
        (count(row["activities"]), "activities"),
        (count(row["variants"]), "variant" if row["variants"] == 1 else "variants"),
    ]
    if log.has_timestamps:
        numbers.append((duration_text(row["median_duration"]), "median duration"))
        numbers.append((duration_text(row["p95_duration"]), "95th percentile"))
    else:
        numbers.append((f"{row['median_length']:g}", "events in the median case"))
    numbers.append((percent(stats.rework_rate(log)), "cases with rework"))
    return numbers


def _blank(ax: Axes, t: Theme, heading: str, reason: str) -> None:
    """A panel that says why it is empty."""
    frame = Frame(ax, t, size=(4, 3), spine=None)
    ax.set(xticks=[], yticks=[])
    frame.head(heading, "")
    frame.settle()
    frame.note(0.5, 0.5, reason, coords="axes fraction", ha="center", size=frame.normal)


def _bucket(log: EventLog) -> str:
    """A bucket width that gives a readable number of buckets."""
    assert log.time_range is not None
    days = float((log.time_range[1] - log.time_range[0]) / np.timedelta64(1, "D"))
    for limit, every in ((3, "1h"), (120, "1d"), (900, "1w")):
        if days <= limit:
            return every
    return "month"


@piece
def summary_figure(
    data: EventLog,
    /,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    k: int = 6,
    utc_offset: str | float = 0,
    figsize: tuple[float, float] | None = None,
    theme: str | Theme | None = None,
) -> Figure:
    """Draw a one-page overview: key numbers, variants, activities, load and time.

    Parameters
    ----------
    data
        The log. An order-only log gets the panels that need no time.
    title, subtitle
        Headline of the page; ``""`` removes it.
    k
        Number of variants.
    utc_offset
        Offset of local time from UTC, e.g. ``"9h"``.
    figsize
        Size in inches.
    theme
        Theme name, `Theme`, or ``None`` for the current theme.

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    A panel for which the log has no data, such as waiting times when every case has a single
    event, stays empty and says why.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import summary_figure
    >>> figure = summary_figure(ia.datasets.request_handling())
    >>> len(figure.axes)
    6
    """
    log = need_log(data, "summary_figure")
    timed = log.has_timestamps
    with styled(theme, "summary_figure") as t:
        plt = import_optional("matplotlib.pyplot")
        shown = min(k, log.variants().n_rows)
        tall = 3.0 + 0.36 * shown + (5.6 if timed else 0.3 * min(log.n_activities, 8) + 0.6)
        width, height = figsize or (13.0, max(tall, 6.0))
        figure: Figure = plt.figure(figsize=(width, height), layout="none")
        w, h = width * 72, height * 72
        margin = MARGIN * 1.7
        inner = w - 2 * margin

        def write(x: float, y: float, text: str, size: float, **style: Any) -> None:
            style = {"color": t.ink, "va": "baseline", "ha": "left", **style}
            style["family"] = fonts(text, bold=style.get("weight") == "bold")
            figure.text(x / w, y / h, text, size=size, **style)

        top = h - margin
        heading = "Process overview" if title is None else title
        if subtitle is None:
            span = log.time_range
            subtitle = "" if span is None else " to ".join(
                str(np.datetime_as_string(v, unit="D")) for v in span
            )  # fmt: skip
        if heading:
            top -= 18
            write(margin, top, heading, t.title_font_size * PT * 1.6, weight="bold")
        if subtitle:
            top -= 17
            write(margin, top, subtitle, t.font_size * PT * 1.05, color=t.muted)
        top -= 40
        numbers = _headline(log)
        slot = inner / len(numbers)
        large = min(21.0, 21.0 * slot / 118)
        for i, (value, name) in enumerate(numbers):
            fitted = min(large, large * (slot - 12) / max(text_width(value, large, bold=True), 1))
            write(margin + i * slot, top, value, fitted, weight="bold")
            write(margin + i * slot, top - 14, name, t.small_font_size * PT, color=t.muted)
        top -= 14 + _SPACE

        def panel(
            x: float, y: float, wide: float, high: float, draw: Callable[[Axes], Any]
        ) -> None:
            cell = ((margin + x * inner) / w, y / h, wide * inner / w, high / h)
            ax = figure.add_axes(cell)
            try:
                draw(ax)
            except EmptyLogError:  # one panel without data is no reason to lose the page
                ax.clear()
                _blank(ax, t, "", "no data for this panel")

        def bottlenecks(ax: Axes) -> None:
            if log.n_events == log.n_cases:
                heading = "Total waiting time between activities"
                _blank(ax, t, heading, "no transitions in this log")
            else:
                bottleneck_chart(log, k=8, ax=ax)

        bottom = margin
        room = top - bottom
        half = 0.5 - _SPACE / inner / 2
        other = 0.5 + _SPACE / inner / 2
        if timed:
            first = room * (0.36 * shown + 1.15) / (0.36 * shown + 1.15 + 5.6)
            rest = (room - first - 2 * _SPACE) / 2
        else:
            first = room * (shown + 2.5) / (shown + 2.5 + min(log.n_activities, 8) + 1.5)
            rest = room - first - _SPACE
        panel(0, top - first, 1, first, lambda ax: variants_chart(log, k=k, ax=ax))
        y = top - first - _SPACE - rest
        third = (1 - 2 * _SPACE / inner) / 3
        step = third + _SPACE / inner
        if timed:
            every = _bucket(log)
            panel(
                0, y, half * 1.0, rest,
                lambda ax: timeseries_chart(log, every=every, utc_offset=utc_offset, ax=ax),
            )  # fmt: skip
            panel(other, y, half, rest, lambda ax: duration_chart(log, ax=ax))
            y -= _SPACE + rest
            panel(0, y, third, rest, lambda ax: activity_chart(log, k=8, ax=ax))
            panel(step, y, third, rest, bottlenecks)
            panel(
                2 * step, y, third, rest,
                lambda ax: weekday_hour_heatmap(log, utc_offset=utc_offset, ax=ax),
            )  # fmt: skip
        else:
            panel(0, y, half, rest, lambda ax: activity_chart(log, k=8, ax=ax))
            panel(other, y, half, rest, lambda ax: duration_chart(log, value="length", ax=ax))
    return figure
