"""Charts in which every event is visible: dotted chart, timeline, performance spectrum."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia import stats
from intarsia.core import (
    ColumnNotFoundError,
    EventLog,
    OptionError,
    Table,
    as_rng,
    check_choice,
    piece,
    warn_missing_activities,
)
from intarsia.plot.charts._base import (
    COUNTS,
    DURATIONS,
    Frame,
    Key,
    Legend,
    bar,
    check_positive,
    count,
    duration_text,
    fonts,
    identity_legend,
    need_log,
    need_table,
    plural,
    styled,
    text_width,
    to_days,
)
from intarsia.plot.charts._colors import (
    ACTIVITY,
    assign,
    categories,
    column_scope,
    rank_activities,
)
from intarsia.viz import RenderError, Theme, readable_text_color

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["dotted_chart", "performance_spectrum", "timeline_chart"]

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

_HEAVY = 20_000  # marks from which on a layer is stored as pixels in vector files
_MAX_LANES = 30


def _column(log: EventLog, name: str, option: str) -> NDArray[Any]:
    """An event column, or a case attribute repeated for the events of the case."""
    if name in log.case_columns:
        return log.case_attr(name)[log.case_index]
    if name in log:
        return log[name]
    raise ColumnNotFoundError(
        f"{option}={name!r} is neither an option nor a column. Columns: "
        f"{', '.join(map(repr, (*log.columns, *log.case_columns)))}."
    )


def _event_colors(
    log: EventLog, by: str | None, colors: Mapping[str, str] | None, t: Theme
) -> tuple[NDArray[np.int64], list[str], Legend]:
    """A color index per event, the colors, and the legend."""
    if by is None:
        return np.zeros(log.n_events, dtype=np.int64), [t.accent], []
    if by in ("activity", log.roles.activity):
        names, codes = list(log.activities), log.activity_codes.astype(np.int64)
        ranked, position = rank_activities(log)
        found = assign(ACTIVITY, ranked, t, colors=colors, position=position)
        ranked = sorted(ranked, key=lambda label: position[label])  # legends follow the process
    else:
        values = _column(log, by, "color_by")
        if values.dtype.kind in "iuf" and np.unique(values).shape[0] > len(t.categorical):
            return _classes(values.astype(np.float64), t)
        names, codes = categories(values)
        ranked = names
        found = assign(column_scope(by), names, t, colors=colors)
    # "other" is drawn first, underneath everything that has a name.
    slots = {label: i + 1 for i, label in enumerate(found)}
    lookup = np.array([slots.get(name, 0) for name in names], dtype=np.int64)
    legend = identity_legend(ranked, found, t, "dot")
    return lookup[codes], [t.other, *found.values()], legend


def _classes(values: Floats, t: Theme) -> tuple[Ints, list[str], Legend]:
    """Numbers as five classes with equally many events each."""
    known = np.isfinite(values)
    edges = np.unique(np.quantile(values[known], np.linspace(0, 1, 6)))
    n = max(edges.shape[0] - 1, 1)
    codes = np.where(known, np.clip(np.searchsorted(edges, values, "right"), 1, n), 0)
    ramp = _ramp(n, t)
    ends = [count(v) for v in edges.tolist()]
    legend = [
        Key(f"{ends[i]} – {ends[min(i + 1, len(ends) - 1)]}", c, "dot") for i, c in enumerate(ramp)
    ]
    return codes.astype(np.int64), [t.other, *ramp], legend


def _ramp(n: int, t: Theme) -> list[str]:
    """``n`` ordered colors that all stand out from the page."""
    from intarsia.viz import SequentialScale

    scale = SequentialScale((0, 1), colors=t.sequential[1:])
    return [scale(i / max(n - 1, 1)) for i in range(n)]


def _case_rows(log: EventLog, y: str | None) -> tuple[Floats, int, list[str] | None, str]:
    """Row of every event, number of rows, lane labels (for attributes), and a description."""
    if y is None:
        y = "start" if log.has_timestamps else "length"
    n = log.n_cases
    order_text = {
        "start": "earliest case at the top",
        "duration": "fastest case at the top",
        "length": "shortest case at the top",
        "case": "in the order of their ids",
    }
    key: NDArray[Any]
    if y == "start":
        log.roles.require("timestamp", needed_for="dotted_chart(y='start')")
        key = stats.case_table(log)["start"]
    elif y == "duration":
        log.roles.require("timestamp", needed_for="dotted_chart(y='duration')")
        key = stats.case_durations(log)
    elif y == "length":
        key = stats.case_lengths(log)
    elif y == "case":
        key = np.arange(n)
    else:
        values = _column(log, y, "y")
        numeric = values.dtype.kind in "iuf" and np.unique(values).shape[0] > _MAX_LANES
        if y in log.case_columns and numeric:
            key = log.case_attr(y)
            order_text[y] = f"lowest {y} at the top"
        else:
            names, codes = categories(values)
            if len(names) > _MAX_LANES:
                rest = len(names) - _MAX_LANES + 1
                names = [*names[: _MAX_LANES - 1], f"other ({rest})"]
                codes = np.minimum(codes, _MAX_LANES - 1)
            # Every case keeps its own height inside the lanes, so its events line up.
            spread = (np.arange(n) * 0.6180339887498949) % 1 - 0.5
            return codes + 0.62 * spread[log.case_index], len(names), names, f"one lane per {y}"
    row = np.empty(n, dtype=np.float64)
    row[np.argsort(key, kind="stable")] = np.arange(n)
    return row[log.case_index], n, None, order_text[y]


@piece
def dotted_chart(
    data: EventLog,
    /,
    *,
    x: Literal["time", "elapsed", "index"] = "time",
    y: str | None = None,
    color_by: str | None = "activity",
    colors: Mapping[str, str] | None = None,
    sample: int | None = None,
    seed: int = 0,
    size: float | None = None,
    alpha: float | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw every event as a dot: time to the right, one row per case.

    The chart that shows a whole log at once. Vertical bands are batches or outages, slanted
    edges are the arrival rate, empty stretches are weekends and holidays.

    Parameters
    ----------
    data
        The log.
    x
        ``"time"`` for the calendar, ``"elapsed"`` for the time since the case started,
        ``"index"`` for the position in the case (works without timestamps).
    y
        How cases are sorted: ``"start"``, ``"duration"``, ``"length"`` or ``"case"`` (id); or
        the name of a column, for example the resource, to get one lane per value. A case
        attribute with many distinct numbers sorts the cases. By default ``"start"``, or
        ``"length"`` for a log without timestamps.
    color_by
        ``"activity"``, the name of a column, or ``None`` for one color. A column with many
        distinct numbers is colored in five classes from low to high.
    colors
        ``{value: color}`` for values that should not use their session color.
    sample
        Draw only this many randomly chosen cases. The subtitle says so.
    seed
        Seed of the sample.
    size, alpha
        Dot diameter in points and opacity. By default both follow the number of events.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    MissingRoleError
        If the log is order-only and ``x`` or ``y`` needs time.

    Notes
    -----
    From 20,000 events on the dots are stored as pixels in PDF and SVG files; the texts stay
    text.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import dotted_chart
    >>> ax = dotted_chart(ia.datasets.request_handling(), x="elapsed", y="duration")
    >>> sum(len(line.get_xdata()) for line in ax.lines if line.get_gid() == "events")
    42
    """
    check_choice(x, ("time", "elapsed", "index"), "x", where="dotted_chart()")
    check_positive(sample, "sample", where="dotted_chart()")
    log = need_log(data, "dotted_chart")
    if x != "index":
        log.roles.require("timestamp", needed_for=f"dotted_chart(x={x!r})")
    everything = log.n_cases
    part = sample is not None and sample < everything
    with styled(theme, "dotted_chart") as t:
        if part:
            rank_first = log  # colors follow the whole log, not the sample
            _event_colors(rank_first, color_by, colors, t)
            log = log.sample(sample, seed=as_rng(seed))
        rows, n_rows, lanes, order = _case_rows(log, y)
        few = lanes is None and n_rows <= 30
        frame = Frame(
            ax, t, size=(9.5, 5.6), figsize=figsize, grid="x", spine="bottom" if few else None
        )
        few = few and frame.cell[1] * 0.6 / n_rows > 7  # room for a label per case
        ax = frame.ax
        if lanes is not None:
            frame.rows(lanes)
        elif few:
            names = np.empty(n_rows, dtype=object)
            names[rows[log.offsets[:-1]].astype(np.int64)] = [str(c) for c in log.case_ids]
            frame.rows(names.tolist())
        else:
            ax.set_ylim(n_rows - 0.5 + n_rows * 0.01, -0.5 - n_rows * 0.01)
            ax.set_yticks([])
        across = _dots_x(log, x)
        low, high = float(np.min(across)), float(np.max(across))
        codes, palette, legend = _event_colors(log, color_by, colors, t)

        def limits() -> None:
            pad = (high - low) * max(0.012, 5.5 / frame.width)
            if x == "time":
                frame.time_axis(low - pad, high + pad)
            else:
                ax.set_xlim(low - pad if x == "elapsed" else 0.5, high + (pad or 0.5))
                frame.set_ticks("x", DURATIONS if x == "elapsed" else COUNTS, n=8)

        limits()
        frame.settle(n_rows * 26.0 if few or lanes is not None else None)
        if lanes is None:
            size_text = f"{plural(log.n_cases, 'case')}, {plural(log.n_events, 'event')}"
        else:
            size_text = plural(log.n_events, "event")
        if part:
            size_text = f"Random sample of {count(log.n_cases)} of {plural(everything, 'case')}"
        about = {
            "time": "Every event on the calendar",
            "elapsed": "Every event by time since the case started",
            "index": "Every event by its position in the case",
        }[x]
        frame.head(title, subtitle, default=(about, f"{size_text}, {order}"), legend=legend, gap=8)
        frame.settle(n_rows * 26.0 if few or lanes is not None else None)
        limits()
        pitch = frame.height / n_rows
        if few:
            first, last = log.offsets[:-1], log.offsets[1:] - 1
            ax.hlines(rows[first], across[first], across[last], color=t.grid, linewidth=2, zorder=1)
        _dots(frame, across, rows, codes, palette, pitch if lanes is None else 13.0, size, alpha)
    return ax


def _dots_x(log: EventLog, x: str) -> Floats:
    if x == "index":
        return log.positions.astype(np.float64) + 1.0
    if x == "time":
        return to_days(log.timestamps)
    ns = log.timestamps.view(np.int64)
    out: Floats = (ns - ns[log.offsets[:-1]][log.case_index]) / 1e9
    return out


def _dots(
    frame: Frame,
    x: Floats,
    y: Floats,
    codes: Ints,
    palette: Sequence[str],
    pitch: float,
    size: float | None,
    alpha: float | None,
) -> None:
    n = x.shape[0]
    area = frame.width * frame.height
    if size is None:
        size = float(np.clip(min(pitch * 0.5, 1.4 * (area / n) ** 0.5), 1.1, 9.0))
    if alpha is None:
        alpha = float(np.clip((area / (n * size * size * 0.8)) ** 0.5, 0.25, 1.0))
    ring = {"markeredgecolor": frame.t.background, "markeredgewidth": 0.8} if size >= 6 else {}
    # One line per color is much faster than a scatter plot. Several rounds over the colors
    # keep a frequent color from covering all the others.
    rounds = 1 if n < 5_000 else 12
    part = np.arange(n) * 7919 % rounds
    for r in range(rounds):
        for i in range(len(palette)):
            code = (i + r) % len(palette)  # every color is on top in some round
            color = palette[code]
            chosen = np.flatnonzero((codes == code) & (part == r))
            if chosen.shape[0] == 0:
                continue
            (line,) = frame.ax.plot(
                x[chosen],
                y[chosen],
                linestyle="none",
                marker="o",
                markersize=size,
                color=color,
                alpha=alpha,
                rasterized=n >= _HEAVY,
                scalex=False,
                scaley=False,
                gid="events",
                zorder=2,
                clip_on=n >= _HEAVY,
                **({"markeredgewidth": 0} | ring),  # type: ignore[arg-type]
            )
            line.set_in_layout(False)


# ---------------------------------------------------------------------- timeline


@piece
def timeline_chart(
    data: EventLog,
    /,
    *,
    cases: Sequence[Hashable] | None = None,
    k: int = 15,
    x: Literal["time", "elapsed"] = "time",
    color_by: str | None = "activity",
    colors: Mapping[str, str] | None = None,
    labels: bool = True,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw selected cases as a Gantt chart.

    With start timestamps every event is a bar from its beginning to its completion, and the
    thin line between bars is waiting time. Events without a start timestamp are dots.
    Overlapping work of one case is stacked.

    Parameters
    ----------
    data
        The log.
    cases
        Case ids to show, from top to bottom. By default the first ``k`` cases to start.
    k
        Number of cases when ``cases`` is not given.
    x
        ``"time"`` for the calendar or ``"elapsed"`` for the time since the case started,
        which makes cases comparable.
    color_by, colors
        As in :func:`dotted_chart`.
    labels
        Write activity names inside the bars where they fit.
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
    >>> from intarsia.plot.charts import timeline_chart
    >>> ax = timeline_chart(ia.datasets.request_handling(), cases=[3, 5])
    >>> [label.get_text() for label in ax.get_yticklabels()]
    ['3', '5']
    """
    check_choice(x, ("time", "elapsed"), "x", where="timeline_chart()")
    check_positive(k, "k", where="timeline_chart()")
    log = need_log(data, "timeline_chart")
    log.roles.require("timestamp", needed_for="timeline_chart()")
    start = stats.case_table(log)["start"]
    if cases is None:
        chosen = np.argsort(start, kind="stable")[:k]
    else:
        index = {c: i for i, c in enumerate(log.case_ids.tolist())}
        unknown = [c for c in cases if c not in index]
        if unknown or not len(cases):
            raise OptionError(
                f"timeline_chart(): cases must list ids of the log; not found: {unknown!r}."
            )
        chosen = np.array([index[c] for c in cases], dtype=np.int64)
    with styled(theme, "timeline_chart") as t:
        frame = Frame(ax, t, size=(9.5, 5), figsize=figsize, grid="x")
        ax = frame.ax
        codes, palette, _ = _event_colors(log, color_by, colors, t)
        end = log.timestamps
        begin = end.copy()
        if log.has_start_timestamps:
            known = ~np.isnat(log.start_timestamps)
            begin[known] = np.minimum(log.start_timestamps[known], end[known])
        if x == "time":
            left, right = to_days(begin), to_days(end)
        else:
            zero = start[log.case_index]
            left = (begin - zero).astype(np.int64) / 1e9
            right = (end - zero).astype(np.int64) / 1e9
        events = [np.arange(log.offsets[c], log.offsets[c + 1]) for c in chosen]
        shown = np.concatenate(events)
        low, high = float(np.min(left[shown])), float(np.max(right[shown]))
        frame.rows([str(log.case_ids[c]) for c in chosen])

        def limits() -> None:
            pad = (high - low) * max(0.015, 5.5 / frame.width)
            if x == "time":
                frame.time_axis(low - pad, high + pad)
            else:
                ax.set_xlim(low - pad, high + (pad or 1))
                frame.set_ticks("x", DURATIONS, n=8)

        limits()
        content = len(events) * 30.0
        frame.settle(content)
        # Only what is visible belongs into the legend, in the colors of the whole log.
        names, picked = _shown_names(log, color_by, shown)
        by_name = {name: palette[codes[e]] for name, e in picked.items()}
        named = {name: c for name, c in by_name.items() if codes[picked[name]] != 0}
        if color_by in ("activity", log.roles.activity):
            position = rank_activities(log)[1]
            names.sort(key=lambda label: position[label])
        legend = identity_legend(names, named, t) if color_by else []
        whole = "the first to start" if cases is None and len(chosen) < log.n_cases else ""
        text = f"{plural(len(chosen), 'case')}{', ' + whole if whole else ''}"
        waiting = "; lines between bars are waiting time" if log.has_start_timestamps else ""
        frame.head(
            title,
            subtitle,
            default=("Case timelines", text + waiting),
            legend=legend,
            gap=8,
        )
        frame.settle(content)
        limits()
        scale = frame.width / (ax.get_xlim()[1] - ax.get_xlim()[0])
        activity = np.asarray(log.activities, dtype=object)[log.activity_codes]
        for row, members in enumerate(events):
            ax.hlines(
                row, np.min(left[members]), np.max(right[members]), color=t.other, linewidth=1.25,
                zorder=1,
            )  # fmt: skip
            points = members[right[members] <= left[members]]
            lasting = members[right[members] > left[members]]
            for lane, lanes, e in _stack(lasting, left, right):
                high_ = 0.62 / lanes
                y = row - 0.31 + lane * high_
                width = right[e] - left[e]
                fill = palette[codes[e]]
                drawn = max(width, 2.5 / scale)
                bar(ax, left[e], y, drawn, high_ * 0.94, fill, end="both", zorder=2, gid="work")
                text = str(activity[e])
                if labels and lanes == 1 and text_width(text, frame.small) + 8 < width * scale:
                    ax.text(
                        left[e] + width / 2, row, text, ha="center", va="center_baseline",
                        size=frame.small, color=readable_text_color(fill), zorder=3,
                        family=fonts(text),
                    )  # fmt: skip
            for code in np.unique(codes[points]):
                at = points[codes[points] == code]
                ax.plot(
                    right[at], np.full(at.shape[0], row), "o", color=palette[code], markersize=9,
                    markeredgecolor=t.background, markeredgewidth=1, clip_on=False, gid="events",
                    zorder=3, scalex=False, scaley=False,
                )  # fmt: skip
    return ax


def _shown_names(log: EventLog, by: str | None, shown: Ints) -> tuple[list[str], dict[str, int]]:
    """Color labels among the shown events, and an event for each."""
    if by is None:
        return [], {}
    if by in ("activity", log.roles.activity):
        values = np.asarray(log.activities)[log.activity_codes[shown]]
    else:
        values = _column(log, by, "color_by")[shown]
    names, codes = categories(values)
    return names, {name: int(shown[np.argmax(codes == i)]) for i, name in enumerate(names)}


def _stack(events: Ints, left: Floats, right: Floats) -> list[tuple[int, int, int]]:
    """Sublanes for the overlapping intervals of a case: ``(lane, lanes, event)``."""
    out: list[tuple[int, int, int]] = []
    group: list[tuple[int, int]] = []
    free: list[float] = []  # when each lane becomes free

    def close() -> None:
        out.extend((lane, len(free), e) for lane, e in group)

    for e in sorted(events.tolist(), key=lambda e: (left[e], right[e])):
        if free and left[e] >= max(free):
            close()
            group, free = [], []
        lane = next((i for i, until in enumerate(free) if until <= left[e]), len(free))
        if lane == len(free):
            free.append(0.0)
        free[lane] = right[e]
        group.append((lane, e))
    close()
    return out


# ---------------------------------------------------------------------- spectrum


def _main_path(log: EventLog) -> list[str]:
    """The beginning of the most frequent variant, up to five different activities."""
    path: list[str] = []
    for label in log.variants()["variant"][0]:
        if label in path or len(path) == 5:
            break
        path.append(label)
    if len(path) < 2:  # it starts with a repetition: take the most frequent real transition
        table = stats.directly_follows(log)
        changes = table.filter(table["source"] != table["target"])
        for row in (changes if changes.n_rows else table).head(1).rows():
            path = [str(row["source"]), str(row["target"])]
    return path


@piece
def performance_spectrum(
    data: EventLog | Table,
    /,
    *,
    steps: Sequence[str] | None = None,
    classes: int = 4,
    alpha: float | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw every single transition as a line from one activity to the next.

    Each pair of neighboring steps is a segment. A line starts on the upper axis when a case
    leaves the first activity and ends on the lower axis when it reaches the second. Parallel
    lines mean first in, first out; crossing lines mean overtaking; a fan that meets in one
    point is a batch; flat lines are slow cases.

    Parameters
    ----------
    data
        A log, or the table of :func:`intarsia.stats.transition_times`.
    steps
        Two or more activities. By default the start of the most frequent variant, or for a
        table its most frequent transition.
    classes
        Number of speed classes. Each class holds the same share of the transitions of a
        segment.
    alpha
        Opacity of the lines. By default it follows their number.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Notes
    -----
    After Denisov, Fahland and van der Aalst, "Unbiased, Fine-Grained Description of Processes
    Performance from Event Data" (2018). As there, a transition is a pair of *directly*
    following events.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import performance_spectrum
    >>> ax = performance_spectrum(ia.datasets.request_handling(), steps=["check ticket", "decide"])
    >>> sum(len(c.get_segments()) for c in ax.collections if c.get_gid() == "transitions")
    5
    """
    from itertools import pairwise

    check_positive(classes, "classes", where="performance_spectrum()")
    if isinstance(data, Table):
        table = need_table(
            data, "performance_spectrum", ("source", "target", "start", "end", "duration")
        )
        if steps is None:
            pairs = zip(table["source"], table["target"], strict=True)
            names, _ = categories(np.array(["\0".join(pair) for pair in pairs]))
            steps = names[0].split("\0")
    else:
        log = need_log(data, "performance_spectrum")
        log.roles.require("timestamp", needed_for="performance_spectrum()")
        steps = _main_path(log) if steps is None else steps
        table = stats.transition_times(log)
    if isinstance(steps, str) or len(steps) < 2:
        raise OptionError(
            f"performance_spectrum() needs at least two steps such as ['a', 'b'], got {steps!r}."
        )
    known = {str(v) for name in ("source", "target") for v in table[name]}
    if isinstance(data, EventLog):
        known |= set(data.activities)
    warn_missing_activities(sorted(known), steps, where="performance_spectrum()")
    parts = [
        table.filter((table["source"] == a) & (table["target"] == b)) for a, b in pairwise(steps)
    ]
    n = sum(p.n_rows for p in parts)
    if n == 0:
        raise RenderError(f"No case goes directly from one to the next of the steps {list(steps)}.")
    with styled(theme, "performance_spectrum") as t:
        from matplotlib.collections import LineCollection

        height = 1.7 + 1.45 * len(parts)
        frame = Frame(ax, t, size=(9.5, height), figsize=figsize, grid="x", spine=None)
        ax = frame.ax
        frame.rows([str(s) for s in steps])
        ax.set_ylim(len(parts) + 0.06, -0.06)
        low = min(float(np.min(to_days(p["start"]))) for p in parts if p.n_rows)
        high = max(float(np.max(to_days(p["end"]))) for p in parts if p.n_rows)
        pad = (high - low) * 0.01
        frame.time_axis(low - pad, high + pad)
        frame.settle()
        ramp = _ramp(classes, t)
        name = {2: "half", 3: "third", 4: "quarter", 5: "fifth"}.get(classes, "class")
        texts = [f"fastest {name}", *[""] * (classes - 2), f"slowest {name}"]
        legend = [Key(text, c, "line") for text, c in zip(texts, ramp, strict=False)]
        if frame.width < 260:
            legend = [Key(k.label.split(" ")[0], k.color, k.mark) for k in legend]
        if classes == 1:
            legend = []
        slowest = max(
            (i for i, p in enumerate(parts) if p.n_rows),
            key=lambda i: float(np.median(parts[i]["duration"])),
        )
        median = duration_text(float(np.median(parts[slowest]["duration"])))
        where = f"{steps[slowest]} → {steps[slowest + 1]}: {median}"
        what = "median of the slowest segment," if len(parts) > 1 else "median for"
        frame.head(
            title,
            subtitle,
            default=(
                f"Performance spectrum: {steps[0]} to {steps[-1]}",
                f"{plural(n, 'transition')}; {what} {where}",
            ),
            legend=legend,
        )  # fmt: skip
        frame.settle()
        frame.time_axis(low - pad, high + pad)
        for i, p in enumerate(parts):
            if p.n_rows == 0:
                text = f"no case goes directly from {steps[i]} to {steps[i + 1]}"
                frame.note(0.5, i + 0.5, text, coords=("axes fraction", "data"), ha="center")
                continue
            seconds = p["duration"]
            edges = np.quantile(seconds, np.linspace(0, 1, classes + 1)[1:-1])
            group = np.searchsorted(edges, seconds, side="left")
            begin, end = to_days(p["start"]), to_days(p["end"])
            shade = alpha or float(np.clip((400 / p.n_rows) ** 0.5, 0.18, 0.9))
            thick = float(np.clip(1.6 * (200 / p.n_rows) ** 0.25, 0.5, 1.8))
            for c in range(classes):
                at = np.flatnonzero(group == c)
                lines = np.empty((at.shape[0], 2, 2))
                lines[:, 0, 0], lines[:, 1, 0] = begin[at], end[at]
                lines[:, 0, 1], lines[:, 1, 1] = i, i + 1
                made = LineCollection(
                    list(lines), colors=ramp[c], linewidths=thick, alpha=shade, gid="transitions",
                    rasterized=n >= _HEAVY, zorder=2 + c / classes, capstyle="butt",
                )  # fmt: skip
                made.set_in_layout(False)
                ax.add_collection(made, autolim=False)
        ax.hlines(range(len(steps)), 0, 1, transform=ax.get_yaxis_transform(), color=t.muted,
                  linewidth=1, zorder=4)  # fmt: skip
    return ax
