"""The variant explorer."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain, count
from typing import TYPE_CHECKING, Any

import numpy as np

from intarsia import stats
from intarsia.core import EventLog, Table, display_width, piece
from intarsia.plot.charts._base import (
    Frame,
    Key,
    bar,
    check_positive,
    duration_text,
    identity_legend,
    need_log,
    need_table,
    percent,
    plural,
    shorten,
    soft,
    styled,
    text_width,
)
from intarsia.plot.charts._colors import ACTIVITY, assign, rank_activities, rank_variants
from intarsia.viz import Theme, readable_text_color

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["variants_chart"]

_PITCH = 30.0  # row height
_HIGH = 0.76  # chevron height as a share of the row
_GAP = 2.0  # between chevrons
_NARROWEST = 7.0
_WIDEST = 118.0
_SMALLER = 0.82  # how far a label may shrink to fit
_TRACK = 84.0  # width of the coverage bar


def _wrapped(label: str, size: float) -> list[tuple[float, str]]:
    """Ways to write a label on one or two lines, with their widths, the best first."""
    words = label.split(" ")
    options = [label]
    options += ["\n".join((" ".join(words[:i]), " ".join(words[i:]))) for i in range(1, len(words))]
    sized = [(text_width(text, size), text) for text in options]
    return [sized[0], *sorted(sized[1:])[:1]]


def _clipped(text: str, width: float, size: float) -> str | None:
    """Every line cut to the width; ``None`` when too little of a word would be left."""
    lines = [shorten(line, width, size) for line in text.split("\n")]
    # Four Latin letters are enough to guess a word, and two of a script with wide characters.
    if any(v.endswith("…") and display_width(v[:-1]) < 4 for v in lines):
        return None
    return "\n".join(lines)


def codes(labels: Sequence[str]) -> dict[str, str]:
    """A short code for each label, made of the initials of its words; no two are equal."""
    out: dict[str, str] = {}
    for label in labels:
        words = [w for w in re.split(r"[\W_]+", label) if w] or [label]
        if len(words) > 1:
            initials = "".join(w[0] for w in words[:3]).upper()
            more = (words[0][0].upper() + c + initials[1:] for c in words[0][1:].lower())
            tries = [initials, *more]
        else:
            tries = [words[0][0].upper() + c for c in words[0][1:].lower()] or [words[0]]
        numbered = (f"{tries[0]}{n}" for n in count(2))
        out[label] = next(c for c in chain(tries, numbered) if c not in out.values())
    return out


@dataclass(frozen=True)
class _Plan:
    """The horizontal arrangement, in points."""

    step: float  # chevron width including the gap
    shown: int  # chevrons per row at most
    start: float
    labels: dict[str, tuple[str, float]]  # text (with line breaks) and font size
    key: dict[str, str]  # abbreviated labels and how the legend writes them


def _plan(
    rows: Sequence[tuple[str, ...]],
    start: float,
    room: float,
    size: float,
    labels: bool,
    lines: int,
    order: Mapping[str, float],
) -> _Plan:
    longest = max(len(v) for v in rows)
    fits = int(room // _NARROWEST)
    shown = longest if longest <= fits else max(1, int((room - 26) // _NARROWEST) - 1)
    used = sorted({label for v in rows for label in v[:shown]}, key=lambda a: (order[a], a))
    options = {label: _wrapped(label, size)[:lines] for label in used} if labels else {}
    space = room if shown == longest else room - 26
    # Room for every label on one line if possible, otherwise for the wrapped labels.
    level = max((o[0][0] for o in options.values()), default=30.0) + 18
    wrapped = max((min(o)[0] for o in options.values()), default=30.0) + 18
    wanted = level if level <= min(space / shown, _WIDEST) else wrapped
    step = min(space / shown, _WIDEST, max(wanted, 34.0))
    inside = step - _GAP - 9
    chosen: dict[str, tuple[str, float]] = {}
    for label, ways in options.items():
        # One line, two lines, and then slightly smaller letters.
        for width, text in ways:
            if width <= inside:
                chosen[label] = (text, size)
                break
        else:
            width, text = min(ways)
            if width * _SMALLER <= inside:
                chosen[label] = (text, size * _SMALLER)
    # What is still too long is abbreviated and explained in the legend: a cut word if it says
    # enough and nothing else looks the same, otherwise the initials.
    key: dict[str, str] = {}
    cut = {
        label: _clipped(min(ways)[1], inside, size * _SMALLER)
        for label, ways in options.items()
        if label not in chosen
    }
    times = Counter([*cut.values(), *(text for text, _ in chosen.values())])
    for label, brief in cut.items():
        if brief is not None and times[brief] == 1:
            chosen[label], key[label] = (brief, size * _SMALLER), label
    short = codes(used)
    for label in cut:
        tight = step - _GAP - 2  # one line of initials may reach into the tip
        width = text_width(short[label], size)
        if label not in chosen and width * _SMALLER <= tight:
            chosen[label] = (short[label], size * min(1.0, tight / width))
            key[label] = f"{short[label]} = {label}"
    return _Plan(step, shown, start, chosen, key)


@piece
def variants_chart(
    data: EventLog | Table,
    /,
    *,
    k: int = 10,
    labels: bool = True,
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw the variant explorer: the most frequent paths as rows of colored chevrons.

    Every row is one variant, every chevron one event. On the left stand the number of cases
    and their share, on the right the median case duration (when the log has timestamps) and
    the coverage: the solid part of the bar is this variant, the pale part all variants above.

    Parameters
    ----------
    data
        A log, or the table of :func:`intarsia.stats.variants`.
    k
        Number of variants.
    labels
        Write activity names inside the chevrons. Names that do not fit are cut or replaced by
        their initials, and a legend explains these. Where not even initials fit, the legend
        names the colors.
    colors
        ``{activity: color}`` for activities that should not use their session color.
    title, subtitle
        Replace the automatic texts; ``""`` removes them.
    figsize
        Size in inches. By default the height follows the number of rows.
    ax
        Draw here instead of in a new figure.
    theme
        Theme name, `Theme`, or ``None`` for the current theme.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    Variants that are too long for the width are cut and end with the number of hidden events.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import variants_chart
    >>> ax = variants_chart(ia.datasets.request_handling(), k=3)
    >>> ax.get_title(loc="left")
    'Top 3 variants cover 67% of all cases'
    """
    check_positive(k, "k", where="variants_chart()")
    if isinstance(data, Table):
        if "count" in data.columns and "cases" not in data.columns:
            data = data.rename({"count": "cases"})  # the table of log.variants()
        table = need_table(data, "variants_chart", ("variant", "cases"))
        ranked, position = rank_variants(table)
    else:
        log = need_log(data, "variants_chart")
        table = stats.variants(log)
        ranked, position = rank_activities(log)
    cases = table["cases"].astype(np.int64)
    total = int(cases.sum())
    top = table.head(k)
    rows: list[tuple[str, ...]] = [tuple(v) for v in top["variant"]]
    n, rest = len(rows), table.n_rows - len(rows)
    share = cases[:n] / total
    reached = np.cumsum(cases[:n]) / total

    with styled(theme, "variants_chart") as t:
        frame = Frame(ax, t, size=(11.5, 5), figsize=figsize, spine=None)
        ax, size = frame.ax, frame.small
        color = assign(ACTIVITY, ranked, t, colors=colors, position=position)
        width = frame.width
        # In a low place the rows get narrower, and with them what fits into a chevron.
        last = n - 0.5 + (0.62 if rest else 0.0)
        pitch = min(_PITCH, max(frame.cell[1] - 50, frame.cell[1] / 2) / (last + 1.15))
        if pitch < size * 1.3:
            size = max(4.5, pitch / 1.3)
        lines = 2 if pitch * _HIGH > 2.1 * size else 1
        large = min(frame.normal, size * frame.normal / frame.small)
        counts, shares = [f"{c:,}" for c in cases[:n]], [percent(s) for s in share]
        count_right = max(text_width(c, large, bold=True) for c in [*counts, "Cases"])
        share_right = count_right + 12 + max(text_width(s, size) for s in [*shares, "Share"])
        times = (
            [duration_text(v) for v in top["median_duration"]]
            if "median_duration" in top.columns and width > 420
            else []
        )
        # A narrow place has room for the paths and little else.
        with_share, with_coverage = width >= 230, width >= 300
        track = min(_TRACK, width * 0.14)
        track_left = width - 34 - track
        time_right = track_left - 18
        right = time_right - max(text_width(s, size) for s in [*times, "Median time"]) - 16
        if not times:
            right = track_left - 18 if with_coverage else width
        start = (share_right if with_share else count_right) + 16

        def arranged(end: float) -> _Plan:
            room = max(end - start - 8, _NARROWEST * 2)
            return _plan(rows, start, room, size, labels, lines, position)

        plan = arranged(right)
        if labels and with_coverage and set(plan.labels) < {a for v in rows for a in v}:
            wider = arranged(width)  # names matter more than the bars on the right
            if len(wider.labels) > len(plan.labels):
                plan, with_coverage, times = wider, False, []

        used = {label for v in rows for label in v[: plan.shown]}
        if used - set(plan.labels):  # too narrow even for initials: the colors speak
            legend = identity_legend(sorted(used, key=lambda a: position[a]), color, t)
            plan = replace(plan, labels={})
        else:
            legend = [Key(text, color.get(a, t.other)) for a, text in plan.key.items()]
        covered = percent(float(reached[-1]))
        what = f"Top {n} variants cover" if n > 1 else "The top variant covers"
        frame.head(
            title,
            subtitle,
            default=(
                f"{what} {covered} of all cases"
                if rest
                else f"{plural(n, 'variant')} in {plural(total, 'case')}",
                f"{plural(total, 'case')} follow {plural(table.n_rows, 'different path')}",
            ),
            legend=legend,
            gap=6,
            vital=True,
        )
        ax.set(xlim=(0, width), ylim=(last, -1.15), xticks=[], yticks=[])
        frame.settle((last + 1.15) * _PITCH)

        # The header may have left less than expected.
        real = frame.height / (last + 1.15)
        if real < pitch:
            size, large = size * real / pitch, large * real / pitch
            shrunk = {k: (text, high * real / pitch) for k, (text, high) in plan.labels.items()}
            plan = replace(plan, labels=shrunk)
        heads = [(count_right, "Cases", "right")]
        if with_share:
            heads.append((share_right, "Share", "right"))
        if times:
            heads.append((time_right, "Median time", "right"))
        if with_coverage:
            heads.append((track_left, "Coverage", "left"))
        for x, name, side in heads:
            ax.text(x, -0.82, name, ha=side, va="center", size=size, color=t.muted)
        _chevrons(frame, rows, plan, color, size)
        for i in range(n):
            ax.text(count_right, i, counts[i], ha="right", va="center", weight="bold", size=large)
            muted: dict[str, Any] = {"va": "center", "ha": "right", "size": size, "color": t.muted}
            if with_share:
                ax.text(share_right, i, shares[i], **muted)
            if times:
                ax.text(time_right, i, times[i], **muted)
            if with_coverage:
                ax.text(width, i, percent(float(reached[i])), **muted)
        if with_coverage:
            _coverage(frame, share, reached, track_left, track)
        if rest:
            left = percent(1 - float(reached[-1]))
            text = f"+ {plural(rest, 'more variant')} ({left} of cases)"
            text = shorten(text, width - start, size)
            ax.text(start, n - 0.12, text, va="center", size=size, color=t.muted)
    return ax


def _chevrons(
    frame: Frame, rows: Sequence[tuple[str, ...]], plan: _Plan, color: dict[str, str], small: float
) -> None:
    from matplotlib.collections import PolyCollection

    t, ax = frame.t, frame.ax
    step, half = plan.step, _HIGH / 2
    depth = min(7.0, step * 0.35)
    shapes, fills = [], []
    for i, variant in enumerate(rows):
        for j, label in enumerate(variant[: plan.shown]):
            x0 = plan.start + j * step
            x1 = x0 + step - _GAP
            shape = [(x0, i - half), (x1, i - half), (x1 + depth, i), (x1, i + half)]
            shape += [(x0, i + half), (x0 + depth, i)] if j else [(x0, i + half)]
            shapes.append(shape)
            fill = color.get(label, t.other)
            fills.append(fill)
            if label in plan.labels:
                # Every line sits on its own baseline: a centered text box would move with
                # the height of its glyphs, and Hangul is taller than Latin.
                text, size = plan.labels[label]
                lines = text.split("\n")
                tip = depth if len(text) <= 5 else depth * 0.4
                x = (x0 + (depth if j else 0) + x1 + tip) / 2
                ink = readable_text_color(fill)
                for number, line in enumerate(lines):
                    down = number - (len(lines) - 1) / 2
                    drop = size * (0.35 + 1.05 * down)
                    frame.note(
                        x, i, line, dy=-drop, va="baseline", ha="center", color=ink, size=size
                    )
        hidden = len(variant) - plan.shown
        if hidden > 0:
            x = plan.start + plan.shown * step + depth + 2
            ax.text(x, i, f"+{hidden}", va="center", size=small, color=t.muted)
    ax.add_collection(
        PolyCollection(
            shapes, facecolors=fills, edgecolors=fills, linewidths=0.8, joinstyle="round",
            label="variants",
        ),
        autolim=False,
    )  # fmt: skip


def _coverage(frame: Frame, share: Any, reached: Any, left: float, width: float) -> None:
    t, ax = frame.t, frame.ax
    high = 7 / _PITCH
    for i, (own, until) in enumerate(zip(share.tolist(), reached.tolist(), strict=True)):
        y = i - high / 2
        before = until - own
        bar(ax, left, y, width, high, t.grid, end="both", radius=2)
        if before > 0:
            bar(ax, left, y, before * width, high, soft(t.accent, t, 0.62), end="", gid="before")
        bar(ax, left + before * width, y, own * width, high, t.accent, end="", gid="share")
