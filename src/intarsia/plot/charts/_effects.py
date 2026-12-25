"""Estimates with confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import COUNT, SECONDS, SHARE, OptionError, Table, check_choice, piece
from intarsia.plot.charts._base import (
    DURATIONS,
    NUMBERS,
    Frame,
    Key,
    count,
    duration_text,
    is_result,
    need_table,
    plural,
    styled,
    units_of_rows,
    words,
)
from intarsia.viz import RenderError, Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from intarsia.experiment import ABResult, Comparison

__all__ = ["forest_chart"]

Floats = NDArray[np.float64]
Text = Callable[[float], str]


def _signed(text: str, value: float) -> str:
    return ("+" if value > 0 else "") + text.replace("-", "−")


def _percent(largest: float, sign: str = "%") -> Text:
    digits = 1 if largest < 0.995 else 0
    return lambda v: f"{100 * v:.{digits}f}{sign}"


@dataclass
class _Effects:
    """What a forest chart draws: positions, and what is written about them."""

    labels: list[str]
    middle: Floats
    lower: Floats
    upper: Floats
    clear: NDArray[np.bool_]
    texts: list[str]
    tick: Text
    duration: bool = False
    title: str = ""
    subtitle: str = "Estimate and confidence interval"
    reference: float | None = None  # where "no effect" lies, if not at the given reference
    yes: str = ""  # legend entry for clear effects
    no: str = ""


# ---------------------------------------------------------------------- plain tables


def _plain(table: Table, names: tuple[str, str, str, str], reference: float, unit: str) -> _Effects:
    label, estimate, low, high = names
    middle, lower, upper = (table[c].astype(np.float64) for c in (estimate, low, high))
    known = np.isfinite(middle) & np.isfinite(lower) & np.isfinite(upper)
    if not known.any():
        raise RenderError("forest_chart() needs at least one row with finite numbers.")
    if np.any(lower[known] > upper[known]):
        raise RenderError(f"{low!r} must not be larger than {high!r}.")
    clear = known & ((lower > reference) | (upper < reference))
    if unit == "percent":
        every = np.concatenate((middle[known], lower[known], upper[known]))
        plain = _percent(float(np.max(np.abs(every))))
    else:
        plain = duration_text if unit == "duration" else count
    # A difference is written with its sign, a ratio is not.
    show: Text = (lambda v: _signed(plain(v), v)) if reference == 0 else plain
    zero = "0%" if unit == "percent" and reference == 0 else plain(reference)
    texts = [
        f"{show(m)}  [{show(a)}, {show(b)}]" if ok else "–"
        for m, a, b, ok in zip(middle, lower, upper, known, strict=True)
    ]
    n, hits = int(known.sum()), int(clear.sum())
    verb = "is" if hits == 1 else "are"
    return _Effects(
        labels=[str(v) for v in table[label]],
        middle=np.where(known, middle, np.nan),
        lower=lower,
        upper=upper,
        clear=clear,
        texts=texts,
        tick=lambda v: zero if v == reference else show(v).replace(".0%", "%"),
        duration=unit == "duration",
        title=f"{hits} of {plural(n, 'effect')} {verb} clearly different from {zero}",
        yes=f"interval excludes {zero}",
        no=f"interval includes {zero}",
    )


def _separate(
    table: Table, names: tuple[str, str, str, str], reference: float, units: list[str]
) -> _Effects:
    """Rows in different units: each is written in its own and has a scale of its own."""
    options = {SHARE: "percent", SECONDS: "duration"}
    parts = {
        u: _plain(table.filter(np.array([v == u for v in units])), names, reference,
                  options.get(u, "number"))
        for u in dict.fromkeys(units)
    }  # fmt: skip
    texts = {u: iter(part.texts) for u, part in parts.items()}
    found = _plain(table, names, reference, "number")
    ends = np.abs(np.stack((found.middle, found.lower, found.upper)) - reference)
    largest = np.max(np.where(np.isfinite(ends), ends, 0.0), axis=0)
    largest[largest == 0] = 1.0
    found.middle, found.lower, found.upper = (
        (v - reference) / largest for v in (found.middle, found.lower, found.upper)
    )
    found.texts = [next(texts[u]) for u in units]
    found.tick = lambda v: f"{reference:g}" if v == 0 else ""
    found.reference = 0.0
    found.subtitle = (
        "Estimate and confidence interval; the units differ, so each row has its own scale"
    )
    return found


# ---------------------------------------------------------------------- A/B tests

_AB_COLUMNS = {"metric", "arm", "unit", "control", "difference", "ci_low", "ci_high", "significant"}
_FIXES = {"holm": "Holm", "bonferroni": "Bonferroni", "bh": "Benjamini-Hochberg"}


def _difference(unit: str) -> Text:
    """How to write a difference of a metric."""
    if unit == SHARE:
        return lambda v: _signed(f"{100 * v:.1f}", v)
    if unit == SECONDS:
        return lambda v: _signed(duration_text(v), v)
    return lambda v: _signed(f"{v:,.3g}", v)


_UNITS = {"percent": SHARE, "duration": SECONDS, "number": ""}  # options as units of tables


def _tail(unit: str) -> str:
    """What follows a difference: a difference of shares is in percentage points."""
    return " pp" if unit == SHARE else ("" if unit in ("", SECONDS, COUNT) else f" {unit}")


def _tested(table: Table, result: ABResult | None, unit: str | None) -> _Effects:
    """The rows of an `ABResult`: significance is what the test says, after correction."""
    linked = "difference" in table.row_units
    units = units_of_rows(table, "difference") if linked else [str(u) for u in table["unit"]]
    middle, lower, upper, control = (
        table[c].astype(np.float64) for c in ("difference", "ci_low", "ci_high", "control")
    )
    placed = np.isfinite(middle) & np.isfinite(lower) & np.isfinite(upper)
    if not placed.any():
        raise RenderError(
            "forest_chart() needs at least one comparison with a confidence interval. "
            "Differences between distributions have none; print result.summary() instead."
        )
    shared = {u for u, ok in zip(units, placed, strict=True) if ok}
    if unit in ("number", "percent", "duration") and len(shared) > 1:
        raise OptionError(
            f"The metrics have different units ({', '.join(sorted(shared))}), so they cannot share "
            f"an axis in {unit!r}. Leave unit out to compare relative changes."
        )
    relative = unit == "relative" or (unit is None and len(shared) > 1)
    texts = []
    for i, name in enumerate(units):
        write = _difference(_UNITS.get(unit or "", name))
        tail = _tail(_UNITS.get(unit or "", name))
        if placed[i]:
            texts.append(f"{write(middle[i])}{tail}  [{write(lower[i])}, {write(upper[i])}]")
        elif name == "JSD" and np.isfinite(middle[i]):
            texts.append(f"divergence {middle[i]:.2g}")
        else:
            texts.append("not tested")
    if relative:
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(control > 0, control, np.nan)
            middle, lower, upper = middle / scale, lower / scale, upper / scale
        if not np.isfinite(middle[placed]).any():
            raise RenderError(
                "No metric has a control value above zero, so there are no relative changes."
            )
        tick: Text = lambda v: _signed(f"{100 * v:.4g}%", v)  # noqa: E731
    elif unit == "percent" or (unit is None and shared == {SHARE}):
        tick = lambda v: _signed(f"{100 * v:.4g} pp", v) if v else "0"  # noqa: E731
    else:
        in_time = unit == "duration" or (unit is None and shared == {SECONDS})
        tick = _difference(SECONDS if in_time else "")

    # Name what differs between the rows; what they share goes into the subtitle.
    parts: list[list[str]] = []
    common: list[str] = []
    for column in ("segment", "metric", "arm"):
        if column in table.columns:
            names = [str(v) for v in table[column]]
            if len(set(names)) > 1 or (column == "metric" and not parts):
                parts.append(names)
            elif column == "metric":
                common.append(names[0])
    if len(parts) > 1 and "segment" in table.columns and len(set(table["metric"])) == 1:
        parts = [p for p in parts if len(set(p)) > 1]
    labels = [", ".join(row) for row in zip(*parts, strict=True)]

    significant = table["significant"].astype(bool)
    hits, n = int(significant.sum()), table.n_rows
    noun = "comparison" if len(parts) > 1 or common else "metric"
    title = f"{hits} of {plural(n, noun)} changed significantly"
    if n == 1:
        title = f"{table['metric'][0]} {'changed' if hits else 'did not change'} significantly"
    elif hits == 0:
        title = f"No significant difference in {plural(n, noun)}"
    arms = sorted({str(v) for v in table["arm"]})
    first = str((table.meta.get("arms") or ("control",))[0])
    if result is not None and result.comparisons:
        first = result.comparisons[0].control
    who = f"{arms[0]} against {first}" if len(arms) == 1 else f"Arms against {first}"
    level = f"{100 * (1 - result.alpha):g}% " if result is not None else ""
    about = f"{who}{''.join(f', {c}' for c in common)}: difference with {level}confidence interval"
    if relative:
        about += f", placed by the change relative to {first}"
    fix = _FIXES.get(result.correction, "") if result is not None else ""
    if result is not None and result.exploratory:
        about += ". Exploratory: hypotheses for a new experiment"
    if result is not None and not result.srm_ok:
        title = "Check the split first: the arm sizes do not fit the plan"
    return _Effects(
        labels=labels,
        middle=np.where(placed, middle, np.nan),
        lower=lower,
        upper=upper,
        clear=significant,
        texts=texts,
        tick=tick,
        duration=not relative and (unit == "duration" or (unit is None and shared == {SECONDS})),
        title=title,
        subtitle=about,
        yes=f"significant ({fix} correction)" if fix else "significant",
        no="not significant",
    )


def _deltas(table: Table, unit: str | None) -> _Effects:
    """The table of `process_differences`: tested differences without intervals."""
    a, b, delta = (table[c].astype(np.float64) for c in ("a", "b", "delta"))
    if not np.isfinite(delta).any():
        raise RenderError("forest_chart() needs at least one row with finite numbers.")
    known = np.isfinite(delta)
    if "delta" in table.row_units or table.unit("delta") is not None or "unit" not in table.columns:
        units = units_of_rows(table, "delta")
    else:
        units = [str(u) for u in table["unit"]]
    shared = {u for u, ok in zip(units, known, strict=True) if ok}
    if unit in _UNITS:
        if len(shared) > 1:
            raise OptionError(
                f"The differences have different units ({', '.join(sorted(shared))}), so they "
                f"cannot share an axis in {unit!r}. Leave unit out to compare relative changes."
            )
        units, shared = [_UNITS[unit]] * len(units), {_UNITS[unit]}
    elif shared == {""}:
        if np.nanmax(np.abs(np.concatenate((a, b)))) > 1:
            raise RenderError(
                "The table does not say what its numbers are. Pass unit='duration' for "
                "differences in seconds, or unit='number'."
            )
        units, shared = [SHARE] * len(units), {SHARE}
    texts = [
        _difference(u)(v) + _tail(u) if ok else "–"
        for u, v, ok in zip(units, delta, known, strict=True)
    ]
    relative = unit == "relative" or len(shared) > 1
    measured = "" if relative else next(iter(shared))
    write, tail = _difference(measured), _tail(measured)
    tick: Text = lambda v: (write(v) + tail if v else "0").replace(".0 pp", " pp")  # noqa: E731
    if relative:
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = delta / np.where(a > 0, a, np.nan)
        if not np.isfinite(delta).any():
            raise RenderError(
                "No row has a first value above zero, so there are no relative changes."
            )
        tick = lambda v: _signed(f"{100 * v:.4g}%", v)  # noqa: E731
    about = "Second log minus first log"
    arms: tuple[str, ...] = tuple(table.meta.get("arms") or ())
    if len(arms) == 2:
        about = f"{arms[1]} − {arms[0]}"
    if "metric" in table.columns and len(set(table["metric"])) == 1:
        about = f"{words(str(table['metric'][0]))}: {about}"
    if relative:
        about += ", placed by the relative change"
    if "source" in table.columns:
        labels = [f"{s} → {t}" for s, t in zip(table["source"], table["target"], strict=True)]
    else:
        labels = [str(v) for v in table["activity"]]
    significant = table["significant"].astype(bool)
    return _Effects(
        labels=labels,
        middle=delta,
        lower=np.full(delta.shape, np.nan),
        upper=np.full(delta.shape, np.nan),
        clear=significant,
        texts=texts,
        tick=tick,
        duration=measured == SECONDS,
        title=f"{int(significant.sum())} of {plural(table.n_rows, 'difference')} "
        f"{'is' if significant.sum() == 1 else 'are'} significant",
        subtitle=about,
        yes="significant after correction",
        no="not significant",
    )


def _as_effects(
    data: Any, names: tuple[str, str, str, str], reference: float, unit: str | None
) -> _Effects:
    result: ABResult | None = None
    if is_result(data, "Comparison"):
        data = (data,)
    if isinstance(data, tuple | list) and data and all(is_result(c, "Comparison") for c in data):
        from intarsia.experiment import ABResult

        level = data[0]._level
        segments = any(c.segment is not None for c in data)
        result = ABResult(tuple(data), (), round(1 - level, 9), "", None, 0, segments)
    elif is_result(data, "ABResult"):
        result = data
    if result is not None:
        if not len(result):
            raise RenderError("forest_chart() has nothing to draw: the result is empty.")
        return _tested(result.table(), result, unit)
    given = set(names) <= set(getattr(data, "columns", ()))
    if isinstance(data, Table) and not given and data.n_rows:
        if set(data.columns) >= _AB_COLUMNS:
            return _tested(data, None, unit)
        if set(data.columns) >= {"a", "b", "delta", "significant"}:
            return _deltas(data, unit)
        if "n" in data.columns and {"accuracy", "mae"} & set(data.columns):
            raise RenderError(
                "The evaluation of predictions has no intervals. Draw it with metric_chart(table)."
            )
    if unit == "relative":
        raise OptionError("forest_chart(): unit='relative' needs the result of an A/B test.")
    table = need_table(data, "forest_chart", names)
    if unit is None:
        middle = np.isfinite(table[names[1]].astype(np.float64)).tolist()
        units = units_of_rows(table, names[1])
        shared = {u for u, ok in zip(units, middle, strict=True) if ok}
        if len(shared) > 1:
            return _separate(table, names, reference, units)
        unit = {SHARE: "percent", SECONDS: "duration"}.get("".join(shared), "number")
    return _plain(table, names, reference, unit)


@piece
def forest_chart(
    data: Table | ABResult | Comparison | Sequence[Comparison],
    /,
    *,
    estimate: str = "estimate",
    low: str = "low",
    high: str = "high",
    label: str = "label",
    reference: float = 0.0,
    unit: Literal["number", "percent", "duration", "relative"] | None = None,
    sort: bool = False,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    theme: str | Theme | None = None,
) -> Axes:
    """Draw effect estimates with their confidence intervals, one row each.

    The result of an A/B test can be passed as it is. Its significant comparisons are drawn in
    the accent color. In other tables these are the intervals that do not contain the reference.

    Parameters
    ----------
    data
        One of:

        * an `ABResult` of :func:`intarsia.experiment.ab_test` and its relatives, its ``table()``,
          or some of its ``comparisons``,
        * the table of :func:`intarsia.experiment.process_differences`, which has no intervals,
        * any table with one row per effect and the columns named below.
    estimate, low, high, label
        Columns of a table of your own: the estimate, both ends of the interval, and the name.
    reference
        The value that means "no effect" in a table of your own: 0 for differences, 1 for ratios.
    unit
        How to write values: ``"number"``, ``"percent"`` (0.05 is 5%) or ``"duration"``
        (seconds). By default the unit of the table. When the metrics of an A/B test have
        different units, or with ``"relative"``, the rows are placed by the change relative to
        the control, and the texts give the absolute difference. Rows of a table of your own
        that differ in their units (:func:`intarsia.core.unit_from`) get a scale each.
    sort
        Largest estimate first, instead of the order of the table.
    title, subtitle, figsize, ax, theme
        As in :func:`variants_chart`.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    Significance of an A/B test takes the correction for multiple comparisons into account, the
    intervals do not. An interval that excludes zero can therefore belong to a difference that is
    not significant. Relative intervals are the absolute ones divided by the control value; the
    uncertainty of the control value itself is not added.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.plot.charts import forest_chart
    >>> effects = ia.Table(
    ...     {
    ...         "label": ["conversion", "returns"],
    ...         "estimate": [0.031, -0.004],
    ...         "low": [0.012, -0.015],
    ...         "high": [0.050, 0.007],
    ...     }
    ... )
    >>> ax = forest_chart(effects, unit="percent")
    >>> ax.get_title(loc="left")
    '1 of 2 effects is clearly different from 0%'

    >>> from intarsia.experiment import compare_logs, reach
    >>> a, b = (ia.EventLog.from_text(t) for t in ("vp*100, v*900", "vp*150, v*850"))
    >>> ax = forest_chart(compare_logs(a, b, metrics=[reach("p")]))
    >>> ax.get_title(loc="left")
    'reach(p) changed significantly'
    """
    if unit is not None:
        check_choice(
            unit, ("number", "percent", "duration", "relative"), "unit", where="forest_chart()"
        )
    found = _as_effects(data, (label, estimate, low, high), reference, unit)
    reference = reference if found.reference is None else found.reference
    n = len(found.labels)
    order = np.arange(n)
    if sort:
        order = np.argsort(-found.middle, kind="stable")  # unknown ones last
    known = np.isfinite(found.middle)
    ranged = known & np.isfinite(found.lower) & np.isfinite(found.upper)
    with styled(theme, "forest_chart") as t:
        frame = Frame(ax, t, size=(8, 4), figsize=figsize, grid="x", spine=None)
        ax = frame.ax
        frame.rows([found.labels[i] for i in order])
        brief = frame.cell[0] < 380  # the interval is in the picture
        for row, i in enumerate(order.tolist()):
            text = found.texts[i].split("  [")[0] if brief else found.texts[i]
            frame.note(
                1, row, text, coords=("axes fraction", "data"), dx=12, size=frame.row_size,
                color=t.ink if found.clear[i] else t.muted,
            )  # fmt: skip
        ends = np.concatenate(
            (found.lower[ranged], found.upper[ranged], found.middle[known], [reference])
        )
        pad = (float(ends.max() - ends.min()) or 1.0) * 0.05
        ax.set_xlim(float(np.min(ends)) - pad, float(np.max(ends)) + pad)
        content = max(n, 1.5) * 32.0

        def ticks() -> None:
            axis = DURATIONS if found.duration else NUMBERS
            values = axis.ticks(*ax.get_xlim(), max(2, min(5, int(frame.width // 48))))
            frame.label_ticks("x", values, [found.tick(v) for v in values])

        ticks()
        frame.settle(content)
        some = 0 < int(found.clear.sum()) < n
        legend = [Key(found.yes, t.accent, "line"), Key(found.no, t.edge, "line")] if some else []
        frame.head(title, subtitle, default=(found.title, found.subtitle), legend=legend)
        ticks()
        frame.settle(content)
        ax.axvline(reference, color=t.muted, linewidth=1.2, zorder=2, gid="reference")
        for row, i in enumerate(order.tolist()):
            color = t.accent if found.clear[i] else t.edge
            if ranged[i]:
                ax.plot(
                    [found.lower[i], found.upper[i]], [row, row], color=color, linewidth=2.2,
                    zorder=3, gid="interval", scalex=False, scaley=False,
                )  # fmt: skip
            if known[i]:
                ax.plot(
                    [found.middle[i]], [row], "o", color=color, markersize=9,
                    markeredgecolor=t.background, markeredgewidth=1.6, zorder=4, gid="estimate",
                    scalex=False, scaley=False,
                )  # fmt: skip
    return ax
