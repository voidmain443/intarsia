"""Ranked bars and funnels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from intarsia import stats
from intarsia.core import (
    DurationLike,
    EventLog,
    OptionError,
    Table,
    check_choice,
    ignore_missing_activities,
    option_error,
    piece,
    warn_missing_activities,
)
from intarsia.plot.charts._base import (
    Frame,
    Key,
    bar,
    check_positive,
    duration_text,
    moderate,
    need_log,
    need_table,
    percent,
    plural,
    room_for_labels,
    shorten,
    soft,
    styled,
    text_width,
    wrap,
)
from intarsia.plot.charts._colors import (
    ACTIVITY,
    assign,
    categories,
    column_scope,
    rank_activities,
)
from intarsia.viz import RenderError, Theme, to_hex

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["activity_chart", "bottleneck_chart", "funnel_chart"]

_PITCH = 25.0
_THICK = 0.62


def _ranked_bars(
    frame: Frame,
    labels: Sequence[str],
    values: Sequence[float],
    texts: Sequence[str],
    fills: Sequence[str],
    title: str | None,
    subtitle: str | None,
    default: tuple[str, str],
) -> None:
    """Horizontal bars with the value behind each one; the value axis is not needed then."""
    ax, t = frame.ax, frame.t
    frame.rows(labels)
    ax.set_xticks([])
    content = len(labels) * _PITCH
    frame.settle(content)
    frame.head(title, subtitle, default=default, gap=6)
    frame.settle(content)
    widths = [text_width(text, frame.row_size) for text in texts]
    ax.set_xlim(0, moderate([room_for_labels(values, widths, frame.width)]))
    for i, (value, text, fill) in enumerate(zip(values, texts, fills, strict=True)):
        bar(ax, 0, i - _THICK / 2, value, _THICK, fill, gid="bars")
        frame.note(value, i, text, dx=5, color=t.ink, size=frame.row_size)
    ax.axvline(0, color=t.other, linewidth=0.75)


@piece
def activity_chart(
    data: EventLog | Table,
    /,
    *,
    metric: Literal["events", "event_share", "cases", "case_share"] = "events",
    k: int | None = 20,
    color_by: Literal["activity"] | None = None,
    color: str | None = None,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw how often each activity occurs, most frequent first.

    Parameters
    ----------
    data
        A log, or the table of :func:`intarsia.stats.activity_frequency`.
    metric
        ``"events"`` (occurrences), ``"event_share"`` (of all events), ``"cases"`` (with the
        activity) or ``"case_share"`` (of all cases).
    k
        Number of activities; ``None`` for all.
    color_by
        ``"activity"`` gives every activity its session color, which ties the chart to others
        beside it. By default all bars have one color.
    color
        That one color, by default the accent of the theme.
    colors
        ``{activity: color}`` for activities that should not use their session color.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import activity_chart
    >>> ax = activity_chart(ia.datasets.request_handling(), metric="case_share", k=3)
    >>> [text.get_text() for text in ax.texts][:2]
    ['6 cases; top 3 of 8 activities', '100%']
    """
    check_choice(
        metric, ("events", "event_share", "cases", "case_share"), "metric", where="activity_chart()"
    )
    check_positive(k, "k", where="activity_chart()")
    if color_by is not None:
        check_choice(color_by, ("activity",), "color_by", where="activity_chart()")
        if color is not None:
            raise option_error(
                "color", color, "left out when color_by is given", where="activity_chart()"
            )
    position: dict[str, float] | None = None
    if isinstance(data, Table):
        table = need_table(data, "activity_chart", ("activity", metric))
        about = plural(table.n_rows, "activity")
        ranked = [str(a) for a in table["activity"]]
    else:
        log = need_log(data, "activity_chart")
        table = stats.activity_frequency(log)
        about = plural(log.n_cases, "case")
        if metric.startswith("event"):
            about = f"{plural(log.n_events, 'event')} in {about}"
        ranked, position = rank_activities(log)
    table = table.take(np.argsort(-table[metric], kind="stable"))
    top = table.head(k if k is not None else table.n_rows)
    if top.n_rows < table.n_rows:
        about += f"; top {top.n_rows} of {table.n_rows} activities"
    values = top[metric].astype(np.float64).tolist()
    names = [str(a) for a in top["activity"]]
    share = metric.endswith("share")
    with styled(theme, "activity_chart") as t:
        if color_by is not None or colors:
            found = assign(ACTIVITY, ranked, t, colors=colors, position=position)
            fills = [found.get(name, t.other) for name in names]
        else:
            fills = [to_hex(color) if color else t.accent] * len(names)
        frame = Frame(ax, t, size=(7.5, 4), figsize=figsize, spine=None)
        _ranked_bars(
            frame,
            names,
            values,
            [percent(v) if share else f"{v:,.0f}" for v in values],
            fills,
            title,
            subtitle,
            (
                {
                    "events": "Events per activity",
                    "event_share": "Share of all events",
                    "cases": "Cases with each activity",
                    "case_share": "Share of cases with each activity",
                }[metric],
                about,
            ),
        )
    return frame.ax


@piece
def bottleneck_chart(
    data: EventLog | Table,
    /,
    *,
    by: Literal["transition", "activity"] = "transition",
    metric: Literal["waiting", "sojourn", "service"] = "waiting",
    rank: Literal["total", "mean", "median"] = "total",
    k: int | None = 10,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw where cases lose their time, slowest first.

    Parameters
    ----------
    data
        A log, or a table of :func:`intarsia.stats.bottlenecks`, ``waiting_times``,
        ``sojourn_times`` or ``service_times``.
    by
        One bar per transition (``a → b``) or per activity. Sojourn and service times exist
        per activity only.
    metric
        ``"waiting"``, ``"service"`` or both together, ``"sojourn"``. Without start timestamps
        a log cannot tell them apart; see :func:`intarsia.stats.waiting_times`. A table already
        holds one of them; the option then only names it.
    rank
        The statistic to show: ``"total"``, ``"mean"`` or ``"median"``.
    k
        Number of bars; ``None`` for all.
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
    >>> from intarsia.plot.charts import bottleneck_chart
    >>> ax = bottleneck_chart(ia.datasets.request_handling(), k=3)
    >>> ax.get_yticklabels()[0].get_text()
    'check ticket → decide'
    """
    check_choice(by, ("transition", "activity"), "by", where="bottleneck_chart()")
    check_choice(metric, ("waiting", "sojourn", "service"), "metric", where="bottleneck_chart()")
    check_choice(rank, ("total", "mean", "median"), "rank", where="bottleneck_chart()")
    check_positive(k, "k", where="bottleneck_chart()")
    column = f"{rank}_duration"
    if isinstance(data, Table):
        table = need_table(data, "bottleneck_chart", (column,))
        by = "transition" if "source" in table.columns else "activity"
        need_table(data, "bottleneck_chart", ("target",) if by == "transition" else ("activity",))
    else:
        log = need_log(data, "bottleneck_chart")
        log.roles.require("timestamp", needed_for="bottleneck_chart()")
        if by == "activity":
            # Not stats.bottlenecks(by="activity"), which measures the work, not the waiting.
            table = {
                "waiting": stats.waiting_times,
                "sojourn": stats.sojourn_times,
                "service": stats.service_times,
            }[metric](log)
        elif metric == "waiting":
            table = stats.bottlenecks(log, by=by, rank=rank, k=None)
        else:
            raise OptionError(
                f"bottleneck_chart(): metric={metric!r} is known per activity only; add "
                "by='activity', or use metric='waiting'."
            )
        need_table(table, "bottleneck_chart", ())
    table = table.take(np.argsort(-table[column], kind="stable"))
    top = table.head(k if k is not None else table.n_rows)
    values = top[column].astype(np.float64).tolist()
    if by == "transition":
        names = [f"{a} → {b}" for a, b in zip(top["source"], top["target"], strict=True)]
    else:
        names = [str(a) for a in top["activity"]]
    where = "between activities" if by == "transition" else "per activity"
    if "share" in top.columns and rank == "total":
        about = f"{names[0]} takes {percent(float(top['share'][0]))} of all {metric} time"
    else:
        about = f"Slowest: {names[0]}, {duration_text(values[0])}"
    if top.n_rows < table.n_rows:
        about += f"; top {top.n_rows} of {table.n_rows}"
    with styled(theme, "bottleneck_chart") as t:
        frame = Frame(ax, t, size=(7.5, 4), figsize=figsize, spine=None)
        fills = [t.accent, *[soft(t.accent, t, 0.5)] * (len(names) - 1)]
        _ranked_bars(
            frame,
            names,
            values,
            [duration_text(v) for v in values],
            fills,
            title,
            subtitle,
            (f"{rank.capitalize()} {metric} time {where}", about),
        )
    return frame.ax


# ---------------------------------------------------------------------- funnel


@piece
def funnel_chart(
    data: EventLog | Table,
    /,
    *,
    steps: Iterable[str | Iterable[str]] | None = None,
    by: str | None = None,
    strict: bool = False,
    within: DurationLike | None = None,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw how many cases get through a list of steps.

    One group: the height is the number of cases, and the percentages between the columns are
    step-to-step conversions. Several groups (``by``): the height is the conversion from the
    first step, so groups of different size compare fairly.

    Parameters
    ----------
    data
        A log, or the table of :func:`intarsia.stats.funnel`; for several groups a table that has
        those rows for every group and a column naming the group.
    steps
        The funnel, as in :func:`intarsia.stats.funnel`. Required for a log.
    by
        A case attribute (or, for a table, a column) whose values are drawn side by side, for
        example the arm of an experiment.
    strict, within
        Passed to :func:`intarsia.stats.funnel`.
    colors
        ``{group: color}`` for groups that should not use their session color.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import funnel_chart
    >>> log = ia.EventLog.from_text("view cart pay *4, view cart *3, view *3")
    >>> ax = funnel_chart(log, steps=["view", "cart", "pay"])
    >>> ax.get_title(loc="left")
    '40% of cases get from view to pay'
    """
    groups: dict[str, Table] = {}
    if isinstance(data, Table):
        table = need_table(data, "funnel_chart", ("activity", "cases", *([by] if by else [])))
        if by is None:
            groups[""] = table
        else:
            names, codes = categories(table[by])
            for i in dict.fromkeys(codes.tolist()):
                groups[names[i]] = table.filter(codes == i)
    else:
        log = need_log(data, "funnel_chart")
        if steps is None:
            raise OptionError(
                "funnel_chart() needs steps for a log: steps=['view', 'cart', 'pay']."
            )
        steps = [s if isinstance(s, str) else tuple(s) for s in steps]
        named = [a for s in steps for a in ((s,) if isinstance(s, str) else s)]
        warn_missing_activities(log, named, where="funnel_chart()")
        parts = {"": log}
        if by is not None:
            names, codes = categories(log.case_attr(by))
            order = np.argsort(np.array(names), kind="stable").tolist()
            parts = {names[i]: log.filter_cases(codes == i) for i in order}
        with ignore_missing_activities():  # a group may lack a step that the log has
            for name, part in parts.items():
                groups[name] = stats.funnel(part, steps=steps, strict=strict, within=within)
    first = next(iter(groups.values()))
    labels = [str(a) for a in first["activity"]]
    if any([str(a) for a in g["activity"]] != labels for g in groups.values()):
        raise RenderError(f"Every group of {by!r} must have the same steps in the same order.")
    with styled(theme, "funnel_chart") as t:
        if len(groups) > len(t.categorical):
            raise RenderError(
                f"{by!r} has {len(groups)} values, but only {len(t.categorical)} can be told apart "
                "side by side. Filter the log first."
            )
        wide = max(1.35 * len(labels) + 0.6, 4.5) if by is None else 1.7 * len(labels) + 0.6
        frame = Frame(ax, t, size=(min(wide, 13.0), 4.4), figsize=figsize)
        if by is None:
            _one_funnel(frame, first, labels, title, subtitle)
        else:
            _many_funnels(frame, groups, labels, by, colors, title, subtitle)
    return frame.ax


def _step(name: str, slot: float, frame: Frame) -> str:
    """The name on a few short lines; what is still too wide is cut."""
    lines = wrap(name, slot, frame.normal).split("\n")
    if len(lines) > 3:
        lines = [*lines[:2], " ".join(lines[2:])]
    return "\n".join(shorten(line, slot, frame.normal) for line in lines)


def _step_labels(frame: Frame, labels: Sequence[str]) -> None:
    slot = frame.width / len(labels) - 8
    frame.ax.set_xlim(-0.5, len(labels) - 0.5)
    frame.label_ticks("x", range(len(labels)), [_step(name, slot, frame) for name in labels])
    frame.ax.tick_params(axis="x", labelsize=frame.normal, labelcolor=frame.t.ink, pad=7)
    frame.ax.set_yticks([])


def _one_funnel(
    frame: Frame, table: Table, labels: list[str], title: str | None, subtitle: str | None
) -> None:
    ax, t = frame.ax, frame.t
    cases = table["cases"].astype(np.float64).tolist()
    n = len(cases)
    _step_labels(frame, labels)
    top = moderate(cases)
    ax.set_ylim(0, top * 1.16)
    frame.settle()
    done = percent(cases[-1] / cases[0]) if cases[0] else "0%"
    about = f"{plural(int(cases[0]), 'case')} start, {plural(int(cases[-1]), 'case')} finish"
    lost = [a - b for a, b in pairwise(cases)]
    if lost and max(lost) > 0:
        worst = int(np.argmax(lost))
        about += f"; the largest loss is before {labels[worst + 1]}"
    frame.head(
        title,
        subtitle,
        default=(f"{done} of cases get from {labels[0]} to {labels[-1]}", about),
        gap=6,
    )
    frame.settle()
    _step_labels(frame, labels)
    half = 0.27
    widest = max(text_width(f"{c:,.0f}", frame.normal, bold=True) for c in cases)
    ax.set_ylim(0, top * max(1.16, 1 / (1 - min(18 / frame.height, 0.6))))
    for i in range(n):
        bar(ax, i - half, 0, 2 * half, cases[i], t.accent, end="top", radius=3, gid="bars")
        if widest < frame.width / n - 3:
            frame.note(
                i, cases[i], f"{cases[i]:,.0f}", dy=5, va="bottom", ha="center", weight="bold",
                color=t.ink, size=frame.normal,
            )  # fmt: skip
        if i + 1 < n and cases[i] > 0:
            ax.fill(
                [i + half, i + 1 - half, i + 1 - half, i + half],
                [0, 0, cases[i + 1], cases[i]],
                color=soft(t.accent, t, 0.84),
                linewidth=0,
                zorder=0.8,
            )
            # Beside the axis there is always room, however small the next step is.
            text = percent(cases[i + 1] / cases[i])
            if text_width(text, frame.small) < (1 - 2 * half) * frame.width / n:
                frame.note(i + 0.5, 0, text, dy=10, ha="center", color=t.ink, size=frame.small)


def _many_funnels(
    frame: Frame,
    groups: dict[str, Table],
    labels: list[str],
    by: str,
    colors: Mapping[str, str] | None,
    title: str | None,
    subtitle: str | None,
) -> None:
    ax, t = frame.ax, frame.t
    found = assign(column_scope(by), list(groups), t, colors=colors)
    reach: dict[str, Any] = {}
    for name, table in groups.items():
        cases = table["cases"].astype(np.float64)
        reach[name] = cases / cases[0] if cases[0] else np.zeros(cases.shape[0])
    _step_labels(frame, labels)
    ax.set_ylim(0, 1.1)
    frame.settle()
    ends = ", ".join(f"{name} {percent(float(r[-1]))}" for name, r in reach.items())
    legend = [
        Key(f"{name} ({plural(int(groups[name]['cases'][0]), 'case')})", found.get(name, t.other))
        for name in groups
    ]
    frame.head(
        title,
        subtitle,
        default=(f"Conversion from {labels[0]} by {by}", f"Reach {labels[-1]}: {ends}"),
        legend=legend,
        gap=6,
    )
    frame.settle()
    _step_labels(frame, labels)
    ax.set_ylim(0, max(1.1, 1 / (1 - min(15 / frame.height, 0.6))))
    slot = 0.8 / len(groups)
    gap = 2.0 / (frame.width / len(labels))
    for g, (name, r) in enumerate(reach.items()):
        for i, value in enumerate(r.tolist()):
            x = i - 0.4 + g * slot
            fill = found.get(name, t.other)
            bar(ax, x + gap / 2, 0, slot - gap, value, fill, end="top", gid="bars")
            text = percent(value)
            if text_width(text, frame.small) + 2 < slot * frame.width / len(labels):
                frame.note(x + slot / 2, value, text, dy=4, va="bottom", ha="center", color=t.ink)
