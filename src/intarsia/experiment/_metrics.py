"""Metrics: what an A/B comparison measures, as small picklable values."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    SECONDS,
    DurationLike,
    EventLog,
    FunctionPiece,
    MissingRoleError,
    OptionError,
    Piece,
    PieceError,
    PieceFactory,
    Pipeline,
    SchemaError,
    Table,
    as_piece,
    check_choice,
    ignore_missing_activities,
    is_missing,
    warn_missing_activities,
)
from intarsia.experiment.stats import quantile_of

__all__ = [
    "Metric",
    "MetricLike",
    "activities",
    "attribute",
    "case_length",
    "conversion",
    "count",
    "directly_follows",
    "distribution",
    "duration",
    "ends_with",
    "follows",
    "metric",
    "only_filters",
    "reach",
    "service_time",
    "starts_with",
    "time_between",
    "time_to",
    "variants",
    "waiting_time",
    "warn_unknown",
]

Floats: TypeAlias = NDArray[np.float64]
Labels: TypeAlias = str | Iterable[str]
Kind: TypeAlias = Literal["auto", "case", "log", "distribution"]


@dataclass(frozen=True)
class Metric:
    """Something to compare between the arms of an experiment.

    Build one with :func:`metric`, :func:`distribution` or a ready-made constructor such as
    :func:`reach`; then adapt it with :meth:`after`, :meth:`using` and :meth:`named`. A
    metric is an immutable value. It pickles whenever its function does.

    Attributes
    ----------
    name
        Label in result tables.
    func, params
        The function of the log, and keyword arguments for it.
    kind
        ``"case"``: one value per case. ``"log"``: one number per log, compared by
        resampling cases. ``"distribution"``: categories per case. ``"auto"``: ``"case"``
        or ``"log"``, depending on what the function returns.
    stat
        How per-case values are summarized: ``"mean"``, ``"median"`` or e.g. ``"p90"``.
    unit
        ``"seconds"``, ``"share"`` for yes/no values, ``"events"``, or free text.
    before
        Pieces applied to the log first.
    resamples
        Case bootstrap resamples per arm for ``"log"`` metrics.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import reach
    >>> paid = reach("pay")
    >>> paid
    Metric('reach(pay)', case, unit='share')
    >>> paid(ia.EventLog.from_text("view pay, view")).tolist()
    [True, False]
    >>> paid.after(ia.filters.case_length(min=2)).named("paid, of those who stay").name
    'paid, of those who stay'
    """

    name: str
    func: Callable[..., Any]
    params: tuple[tuple[str, Any], ...] = ()
    kind: Kind = "auto"
    stat: str = "mean"
    unit: str = ""
    before: tuple[Piece[Any, Any], ...] = ()
    resamples: int = 200

    def after(self, *pieces: Piece[Any, Any] | Callable[[Any], Any]) -> Metric:
        """Apply pieces (usually filters) to each arm before measuring.

        Cases a filter removes do not count at all, not even in the denominator of a
        share. Filter on what was known **before** the treatment could act; a filter on
        its consequences compares groups that randomization did not make comparable.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia.experiment import reach
        >>> log = ia.EventLog.from_text("view pay, view, help view")
        >>> reach("pay").after(ia.filters.start_activities(keep="view"))(log)
        array([ True, False])
        """
        steps = tuple(step for p in pieces for step in as_piece(p).steps)
        names = ", ".join(step.name for step in steps)
        return replace(self, before=(*steps, *self.before), name=f"{self.name} after {names}")

    def named(self, name: str, /) -> Metric:
        """Return the metric under another name."""
        return replace(self, name=name)

    def using(self, stat: str, /) -> Metric:
        """Return the metric with another summary of the per-case values.

        Examples
        --------
        >>> from intarsia.experiment import duration
        >>> duration().using("median").name
        'duration (median)'
        """
        quantile_of(stat)
        if self.kind in ("log", "distribution"):
            raise PieceError(f"{self.name} has no per-case values that {stat!r} could summarize")
        base = self.name.removesuffix(f" ({self.stat})")
        return replace(self, stat=stat, name=base if stat == "mean" else f"{base} ({stat})")

    def __call__(self, log: EventLog, /) -> Any:
        """Evaluate on one log: per-case values, one number, or ``{category: share}``."""
        warn_unknown([self], log, self.name)
        with ignore_missing_activities():
            return self._evaluate(log)

    def _evaluate(self, log: EventLog) -> Any:
        for step in self.before:
            log = step(log)
        if self.kind == "distribution":
            totals: dict[Hashable, float] = {}
            for variant, n in log.to_variants().items():
                for category in self.func(variant, **dict(self.params)):
                    totals[category] = totals.get(category, 0) + n
            size = sum(totals.values())
            return {category: n / size for category, n in totals.items()}
        return self.func(log, **dict(self.params))

    def __repr__(self) -> str:
        extra = f", unit={self.unit!r}" if self.unit else ""
        return f"Metric({self.name!r}, {self.kind}{extra})"

    def measure(self, log: EventLog) -> tuple[Floats | float, bool]:
        """Evaluate and check the result (internal).

        Returns a float array or a float, and whether the values are yes/no answers.
        """
        for step in self.before:
            log = step(log)
        if log.n_cases == 0:
            return (math.nan if self.kind == "log" else np.empty(0)), self.unit == "share"
        value = self.func(log, **dict(self.params))
        if isinstance(value, Table | Mapping | str) or value is None:
            raise PieceError(
                f"metric {self.name!r} returned {type(value).__name__}; it must return one "
                "number per log or an array with one value per case"
            )
        array = np.asarray(value)
        if array.dtype.kind == "m":
            array = np.where(np.isnat(array), np.nan, array / np.timedelta64(1, "s"))
        elif array.dtype.kind == "O":
            array = _numbers(array, self.name)
        elif array.dtype.kind not in "biuf":
            raise PieceError(f"metric {self.name!r} returned {array.dtype} values, not numbers")
        if array.ndim == 0:
            if self.kind == "case":
                raise PieceError(f"metric {self.name!r} should return one value per case")
            return float(array), False
        if self.kind == "log" or array.shape != (log.n_cases,):
            wanted = "one number" if self.kind == "log" else f"{log.n_cases} values, one per case"
            raise PieceError(
                f"metric {self.name!r} returned an array of shape {array.shape}, expected {wanted}"
            )
        values: Floats = array.astype(np.float64)
        share = array.dtype.kind == "b"
        if self.unit == "share":
            share = bool(np.isin(values[~np.isnan(values)], (0, 1)).all())
        return values, share


MetricLike: TypeAlias = Metric | str | Callable[[EventLog], Any]
"""A metric, the name of a ready-made one, or a function (or piece) of a log."""


def _numbers(array: NDArray[Any], name: str) -> Floats:
    try:
        cells = [math.nan if is_missing(v) else float(v) for v in array.ravel().tolist()]
    except (TypeError, ValueError):
        raise PieceError(f"metric {name!r} returned values that are not numbers") from None
    return np.array(cells, dtype=np.float64).reshape(array.shape)


def metric(
    func: Callable[..., Any],
    /,
    *,
    name: str | None = None,
    kind: Literal["auto", "case", "log"] = "auto",
    stat: str = "mean",
    unit: str = "",
    resamples: int = 200,
    **params: Any,
) -> Metric:
    """Turn any function or piece of an event log into a metric.

    Parameters
    ----------
    func
        ``EventLog -> array`` with one value per case (numbers, booleans or timedeltas;
        ``nan`` where the metric does not apply to a case), or ``EventLog -> number``. A
        number per log is compared with a case bootstrap, which calls the function
        ``resamples`` times per arm.
    name
        Label in results; defaults to the name of the function.
    kind
        ``"case"`` or ``"log"`` to insist on one form; ``"auto"`` looks at the result.
    stat, unit, resamples
        See :class:`Metric`. ``unit="share"`` declares 0/1 values to be proportions, which
        booleans are anyway.
    **params
        Keyword arguments bound to the function.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import metric
    >>> def distinct_activities(log):
    ...     return [len(set(trace)) for trace in log]
    >>> metric(distinct_activities)(ia.EventLog.from_text("aab, abc"))
    [2, 3]
    >>> metric(ia.stats.conversion(start="view", goal="pay"), name="view to pay")
    Metric('view to pay', auto)
    """
    if isinstance(func, Metric):
        raise PieceError("this is already a metric; use .named(), .using() or .after()")
    if not callable(func):
        raise PieceError(f"a metric needs a function of a log, got {type(func).__name__}")
    if kind not in ("auto", "case", "log"):
        raise OptionError(f"kind must be 'auto', 'case' or 'log', got {kind!r}")
    if resamples < 20:
        raise OptionError(
            f"resamples must be at least 20 to estimate a standard error, got {resamples!r}"
        )
    quantile_of(stat)
    if isinstance(func, Pipeline):
        label = func.names[-1] if func.steps else "pipeline"
    elif isinstance(func, Piece | PieceFactory):
        label = func.name
    else:
        label = as_piece(func).name
    return Metric(name or label, func, tuple(params.items()), kind, stat, unit, (), resamples)


def distribution(
    categories: Callable[..., Iterable[Hashable]], /, *, name: str | None = None, **params: Any
) -> Metric:
    """Compare how often things happen as one distribution over categories.

    Parameters
    ----------
    categories
        Function of a variant (a tuple of activity labels) that returns the categories the
        case contributes, repeated as often as they occur.
    name
        Label in results.
    **params
        Keyword arguments bound to the function.

    Notes
    -----
    The difference is the Jensen-Shannon divergence between the pooled distributions of
    two arms (0: identical, 1: nothing in common). Its p-value comes from shuffling whole
    **cases** between the arms, so many events per case do not feign evidence.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import distribution
    >>> pairs = distribution(lambda variant: [len(variant)], name="case length")
    >>> pairs(ia.EventLog.from_text("ab, cd, abc, a"))
    {1: 0.25, 2: 0.5, 3: 0.25}
    """
    label = name or as_piece(categories).name
    return Metric(label, categories, tuple(params.items()), "distribution", unit="JSD")


# ---------------------------------------------------------------------- per-case functions


def _labels(activity: Labels) -> tuple[str, ...]:
    return (activity,) if isinstance(activity, str) else tuple(str(a) for a in activity)


def _shown(activity: Labels) -> str:
    return "|".join(_labels(activity))


def _is(log: EventLog, activity: tuple[str, ...]) -> NDArray[np.bool_]:
    """Which events carry one of the labels. Unknown labels simply never occur."""
    known = np.fromiter((a in activity for a in log.activities), bool, log.n_activities)
    out: NDArray[np.bool_] = known[log.activity_codes]
    return out


def _durations(log: EventLog) -> Floats:
    return log.case_durations()


def _lengths(log: EventLog) -> NDArray[np.int64]:
    return log.case_lengths


def _count(log: EventLog, *, activity: tuple[str, ...]) -> NDArray[np.int64]:
    return np.bincount(log.case_index[_is(log, activity)], minlength=log.n_cases)


def _reach(log: EventLog, *, activity: tuple[str, ...]) -> NDArray[np.bool_]:
    out: NDArray[np.bool_] = _count(log, activity=activity) > 0
    return out


def _time_to(log: EventLog, *, activity: tuple[str, ...]) -> Floats:
    ts = log[log.roles.require("timestamp", needed_for="time_to()")].view(np.int64)
    found = np.flatnonzero(_is(log, activity))[::-1]
    out = np.full(log.n_cases, np.nan)
    cases = log.case_index[found]
    out[cases] = (ts[found] - ts[log.offsets[cases]]) / 1e9  # the earliest one is written last
    return out


def begin_ns(log: EventLog) -> NDArray[np.int64]:
    """When each event began: its start timestamp if known, never later than its timestamp."""
    ts = log.timestamps.view(np.int64)
    if not log.has_start_timestamps:
        return ts
    start = log.start_timestamps
    return np.where(np.isnat(start), ts, np.minimum(ts, start.view(np.int64)))


def _per_case(log: EventLog, events: NDArray[np.bool_], seconds: Floats, agg: str) -> Floats:
    """Mean or sum over the marked events of each case, ``nan`` where there is none."""
    cases, chosen = log.case_index[events], seconds[events]
    total = np.bincount(cases, weights=chosen, minlength=log.n_cases)
    n = np.bincount(cases, minlength=log.n_cases)
    out: Floats = np.full(log.n_cases, np.nan)
    np.divide(total, 1 if agg == "sum" else n, out=out, where=n > 0)
    return out


def _service_time(log: EventLog, *, activity: tuple[str, ...], agg: str) -> Floats:
    log.roles.require("timestamp", needed_for="service_time()")
    if not log.has_start_timestamps:
        raise MissingRoleError(
            "service_time() needs start timestamps: without them a log does not say when work "
            "began. waiting_time() then measures the whole time since the previous event"
        )
    seconds = (log.timestamps.view(np.int64) - begin_ns(log)) / 1e9
    return _per_case(log, _is(log, activity) & ~np.isnat(log.start_timestamps), seconds, agg)


def _waiting_time(log: EventLog, *, activity: tuple[str, ...], agg: str) -> Floats:
    log.roles.require("timestamp", needed_for="waiting_time()")
    seconds = np.zeros(log.n_events)
    seconds[1:] = np.maximum(begin_ns(log)[1:] - log.timestamps.view(np.int64)[:-1], 0) / 1e9
    return _per_case(log, _is(log, activity) & (log.positions > 0), seconds, agg)


def _time_between(
    log: EventLog, *, source: tuple[str, ...], target: tuple[str, ...], occurrence: Any
) -> Floats:
    from intarsia import stats as log_stats

    return log_stats.time_between(log, source=source, target=target, occurrence=occurrence)


def _conversion(
    log: EventLog, *, start: tuple[str, ...], goal: tuple[str, ...], within: Any
) -> Floats:
    from intarsia import filters

    done = filters.contains(log, eventually=[start, goal], within=within)
    out = np.where(np.isin(log.case_ids, done.case_ids), 1.0, 0.0)
    out[~_reach(log, activity=start)] = np.nan
    return out


def _follows(
    log: EventLog, *, source: tuple[str, ...], target: tuple[str, ...], eventually: bool
) -> NDArray[np.bool_]:
    left, right = _is(log, source), _is(log, target)
    if eventually:
        first = np.full(log.n_cases, log.n_events, dtype=np.int64)
        found = np.flatnonzero(left)[::-1]
        first[log.case_index[found]] = found
        hits = log.case_index[right & (np.arange(log.n_events) > first[log.case_index])]
    else:
        hits = log.case_index[1:][left[:-1] & right[1:] & (log.positions[1:] > 0)]
    out: NDArray[np.bool_] = np.bincount(hits, minlength=log.n_cases) > 0
    return out


def _boundary(log: EventLog, *, activity: tuple[str, ...], last: bool) -> NDArray[np.bool_]:
    events = log.offsets[1:] - 1 if last else log.offsets[:-1]
    return _is(log, activity)[events]


def _attribute(log: EventLog, *, column: str, agg: str | None) -> NDArray[Any]:
    if column not in log:
        return log.case_attr(column)
    if agg is None:
        raise SchemaError(
            f"{column!r} is an event column: say how to summarize it per case, e.g. "
            f"attribute({column!r}, agg='sum')"
        )
    values = _numbers(np.asarray(log[column]), column)
    starts = log.offsets[:-1]
    if agg in ("first", "last"):
        return values[starts if agg == "first" else log.offsets[1:] - 1]
    if agg == "mean":
        return np.asarray(np.add.reduceat(values, starts) / log.case_lengths)
    ufunc = {"sum": np.add, "min": np.minimum, "max": np.maximum}[agg]
    return np.asarray(ufunc.reduceat(values, starts))


def _variant_itself(variant: tuple[str, ...]) -> list[Hashable]:
    return [variant]


def _events(variant: tuple[str, ...]) -> tuple[str, ...]:
    return variant


def _pairs(variant: tuple[str, ...]) -> list[Hashable]:
    return list(itertools.pairwise(variant))


# ---------------------------------------------------------------------- constructors


def _case_metric(
    name: str, func: Callable[..., Any], unit: str = "", stat: str = "mean", **params: Any
) -> Metric:
    made = Metric(name, func, tuple(params.items()), "case", unit=unit)
    return made if stat == "mean" else made.using(stat)


def duration(*, stat: str = "mean") -> Metric:
    """Time from the first to the last event of a case, in seconds. Needs timestamps.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import duration
    >>> log = ia.EventLog.from_text("abc, ab", start="2024-01-01", step="1min")
    >>> duration()(log).tolist()
    [120.0, 60.0]
    """
    return _case_metric("duration", _durations, SECONDS, stat)


def case_length(*, stat: str = "mean") -> Metric:
    """Number of events in a case.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import case_length
    >>> case_length()(ia.EventLog.from_text("abc, ab")).tolist()
    [3, 2]
    """
    return _case_metric("case length", _lengths, "events", stat)


def reach(activity: Labels, /) -> Metric:
    """Whether a case contains an activity (or any of several): a conversion rate.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import reach
    >>> reach("pay")(ia.EventLog.from_text("view pay, view"))
    array([ True, False])
    """
    return _case_metric(f"reach({_shown(activity)})", _reach, "share", activity=_labels(activity))


def conversion(start: Labels, goal: Labels, /, *, within: DurationLike | None = None) -> Metric:
    """Whether a case that did ``start`` did ``goal`` later, optionally within a time limit.

    Cases without ``start`` do not count. Agrees with :func:`intarsia.stats.conversion`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import conversion
    >>> conversion("view", "pay")(ia.EventLog.from_text("view pay, view, help"))
    array([ 1.,  0., nan])
    """
    limit = "" if within is None else f" within {within}"
    return _case_metric(
        f"conversion({_shown(start)} → {_shown(goal)}{limit})",
        _conversion,
        "share",
        start=_labels(start),
        goal=_labels(goal),
        within=within,
    )


def time_to(activity: Labels, /, *, stat: str = "mean") -> Metric:
    """Seconds from the first event of a case to the first occurrence of an activity.

    **Only cases that contain the activity count**; the others have no such time. The
    metric therefore answers "how fast, among those who get there". Read it next to
    ``reach(activity)``: if an arm changes *who* gets there, times differ for that reason
    alone. Needs timestamps.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import time_to
    >>> log = ia.EventLog.from_text("view help pay, view", start="2024-01-01", step="1min")
    >>> time_to("pay")(log)
    array([120.,  nan])
    """
    return _case_metric(
        f"time to {_shown(activity)}", _time_to, SECONDS, stat, activity=_labels(activity)
    )


def time_between(
    source: Labels,
    target: Labels,
    /,
    *,
    occurrence: Literal["first", "last", "shortest", "longest"] = "first",
    stat: str = "mean",
) -> Metric:
    """Seconds from ``source`` to a later ``target``, for the cases that have both.

    Measured by :func:`intarsia.stats.time_between`; the caveat of :func:`time_to` applies.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import time_between
    >>> log = ia.EventLog.from_text("order pack ship, order", start="2024-01-01", step="1h")
    >>> time_between("order", "ship")(log).tolist()
    [7200.0, nan]
    """
    return _case_metric(
        f"time {_shown(source)} → {_shown(target)}",
        _time_between,
        SECONDS,
        stat,
        source=_labels(source),
        target=_labels(target),
        occurrence=occurrence,
    )


def service_time(
    activity: Labels, /, *, agg: Literal["mean", "sum"] = "mean", stat: str = "mean"
) -> Metric:
    """Seconds an activity takes, from its start to its completion.

    Needs start timestamps. Agrees with :func:`intarsia.stats.service_times`: events whose
    start is missing are left out. **Only cases that contain the activity count.**

    Parameters
    ----------
    activity
        An activity, or several of which any counts.
    agg
        What a case that repeats the activity contributes: the ``"mean"`` of its times
        (how long does it take?) or their ``"sum"`` (how much work is it, rework included?).
    stat
        Summary of the cases, such as ``"median"``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import service_time, waiting_time
    >>> log = ia.EventLog.from_records(
    ...     [
    ...         (1, "pick", "2024-01-01 09:00", "2024-01-01 09:20"),
    ...         (1, "pack", "2024-01-01 10:00", "2024-01-01 10:05"),
    ...         (2, "pick", "2024-01-01 09:00", "2024-01-01 09:30"),
    ...     ],
    ...     columns=["case_id", "activity", "start_timestamp", "timestamp"],
    ... )
    >>> service_time("pack")(log).tolist(), waiting_time("pack")(log).tolist()
    ([300.0, nan], [2400.0, nan])
    """
    return _timed_activity("service time", _service_time, activity, agg, stat)


def waiting_time(
    activity: Labels, /, *, agg: Literal["mean", "sum"] = "mean", stat: str = "mean"
) -> Metric:
    """Seconds a case waits before an activity begins.

    From the completion of the previous event to the start of the activity; overlapping
    work counts as zero. Agrees with :func:`intarsia.stats.waiting_times`, also for logs
    **without start timestamps**: there it is the whole time since the previous event, which
    includes the work on the activity. The first event of a case has not waited.

    Parameters
    ----------
    activity, agg, stat
        See :func:`service_time`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import waiting_time
    >>> log = ia.EventLog.from_text("a b c b, a", start="2024-01-01", step="1min")
    >>> waiting_time("b")(log).tolist(), waiting_time("b", agg="sum")(log).tolist()
    ([60.0, nan], [120.0, nan])
    """
    return _timed_activity("waiting time", _waiting_time, activity, agg, stat)


def _timed_activity(
    title: str, func: Callable[..., Any], activity: Labels, agg: str, stat: str
) -> Metric:
    check_choice(agg, ("mean", "sum"), "agg", where=f"{title.replace(' ', '_')}()")
    name = f"{'total ' if agg == 'sum' else ''}{title} of {_shown(activity)}"
    return _case_metric(name, func, SECONDS, stat, activity=_labels(activity), agg=agg)


def count(activity: Labels, /) -> Metric:
    """How often an activity occurs per case; more than once is rework.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import count
    >>> count("check")(ia.EventLog.from_text("check fix check, check, fix"))
    array([2, 1, 0])
    """
    return _case_metric(f"count({_shown(activity)})", _count, "events", activity=_labels(activity))


def follows(source: Labels, target: Labels, /, *, eventually: bool = False) -> Metric:
    """Whether ``target`` directly (or ``eventually``) follows ``source`` in a case.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import follows
    >>> log = ia.EventLog.from_text("abc, acb, ba")
    >>> follows("a", "b")(log), follows("a", "b", eventually=True)(log)
    (array([ True, False, False]), array([ True,  True, False]))
    """
    return _case_metric(
        f"{_shown(source)} {'⇝' if eventually else '→'} {_shown(target)}",
        _follows,
        "share",
        source=_labels(source),
        target=_labels(target),
        eventually=eventually,
    )


def starts_with(activity: Labels, /) -> Metric:
    """Whether a case starts with an activity.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import starts_with
    >>> starts_with("a")(ia.EventLog.from_text("abc, bac")).tolist()
    [True, False]
    """
    return _case_metric(
        f"starts with {_shown(activity)}",
        _boundary,
        "share",
        activity=_labels(activity),
        last=False,
    )


def ends_with(activity: Labels, /) -> Metric:
    """Whether a case ends with an activity.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import ends_with
    >>> ends_with("c")(ia.EventLog.from_text("abc, acb")).tolist()
    [True, False]
    """
    return _case_metric(
        f"ends with {_shown(activity)}", _boundary, "share", activity=_labels(activity), last=True
    )


def attribute(
    column: str,
    /,
    *,
    agg: Literal["sum", "mean", "min", "max", "first", "last"] | None = None,
    stat: str = "mean",
) -> Metric:
    """A numeric case attribute, or an event column summarized per case with ``agg``.

    Missing values are left out.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import attribute
    >>> attribute("cost", agg="sum")(ia.datasets.request_handling())
    array([ 700.,  650., 1500.,  850., 2050.,  700.])
    """
    if agg not in (None, "sum", "mean", "min", "max", "first", "last"):
        raise OptionError(f"agg must be sum, mean, min, max, first or last, got {agg!r}")
    name = column if agg is None else f"{agg}({column})"
    return _case_metric(name, _attribute, "", stat, column=column, agg=agg)


def variants() -> Metric:
    """Distribution of variants: which paths do cases take?

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import variants
    >>> variants()(ia.EventLog.from_text("ab*3, ac"))
    {('a', 'b'): 0.75, ('a', 'c'): 0.25}
    """
    return distribution(_variant_itself, name="variants")


def activities() -> Metric:
    """Distribution of events over activities.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import activities
    >>> activities()(ia.EventLog.from_text("ab, ac"))
    {'a': 0.5, 'b': 0.25, 'c': 0.25}
    """
    return distribution(_events, name="activities")


def directly_follows() -> Metric:
    """Distribution of the directly-follows pairs.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import directly_follows
    >>> directly_follows()(ia.EventLog.from_text("ab*3, ac"))
    {('a', 'b'): 0.75, ('a', 'c'): 0.25}
    """
    return distribution(_pairs, name="directly-follows")


_READY: dict[str, Callable[[], Metric]] = {
    "duration": duration,
    "case_length": case_length,
    "variants": variants,
    "activities": activities,
    "directly_follows": directly_follows,
}


def as_metric(value: Any, name: str | None = None) -> Metric:
    """Normalize what users pass as a metric (internal)."""
    if isinstance(value, str):
        if value not in _READY:
            raise OptionError(
                f"unknown metric {value!r}; ready-made names are {', '.join(_READY)}. For an "
                f"activity use reach({value!r}), for an attribute attribute({value!r})"
            )
        found = _READY[value]()
    elif isinstance(value, Metric):
        found = value
    elif isinstance(value, Pipeline) and value.steps:
        last = value.steps[-1]
        inner = last.func if isinstance(last, FunctionPiece) else None
        # `filters.where(...) | reach("pay")` wraps the metric as the last step.
        found = inner.after(*value.steps[:-1]) if isinstance(inner, Metric) else metric(value)
    else:
        found = metric(value)
    return found.named(name) if name else found


def as_metrics(metrics: Any, logs: Iterable[EventLog]) -> tuple[Metric, ...]:
    """Normalize the ``metrics`` option (internal)."""
    if metrics is None:
        timed = all(log.has_timestamps for log in logs)
        ready = [*(["duration"] if timed else []), "case_length", "variants", "activities"]
        found = [as_metric(name) for name in [*ready, "directly_follows"]]
    elif isinstance(metrics, Mapping):
        found = [as_metric(value, name) for name, value in metrics.items()]
    elif isinstance(metrics, str | Metric) or callable(metrics):
        found = [as_metric(metrics)]
    elif isinstance(metrics, Iterable):
        found = [as_metric(value) for value in metrics]
    else:
        raise PieceError(f"metrics must be a metric or a list of metrics, got {metrics!r}")
    if not found:
        raise PieceError("give at least one metric")
    names = [m.name for m in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise PieceError(f"metric names must differ, but {twice} repeat; rename with .named(...)")
    return tuple(found)


_NAMING = {
    "intarsia.experiment": ("activity", "source", "target", "start", "goal"),
    "intarsia.stats": ("activity", "source", "target", "start", "goal", "steps"),
    "intarsia.filters": ("activity", "directly", "eventually", "end"),
}
"""Options that name activities, per subpackage (``start`` of a filter may be a date)."""


def _named_in(func: Any, params: Iterable[tuple[str, Any]]) -> list[str]:
    """Activities mentioned by the options of a function that intarsia knows."""
    target = getattr(func, "func", func)
    module = str(getattr(target, "__module__", ""))
    options = next((v for k, v in _NAMING.items() if module.startswith(k)), ())
    if getattr(target, "__name__", "") in ("start_activities", "end_activities", "activities"):
        options = (*options, "keep", "drop")
    found: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, list | tuple | set | frozenset):
            for item in value:
                collect(item)

    for key, value in params:
        if key in options:
            collect(value)
    return found


def only_filters(steps: Iterable[Any]) -> bool:
    """Whether steps leave the names of the activities alone (internal)."""
    functions = (getattr(step, "func", step) for step in steps)
    return all(str(getattr(f, "__module__", "")).startswith("intarsia.filters") for f in functions)


def warn_unknown(metrics: Iterable[Metric], known: Any, where: str) -> None:
    """Warn once about activities that metrics name and the whole data lacks (internal).

    ``known`` is a log, or the names of the activities of several logs.
    """
    names: list[str] = []
    for m in metrics:
        inner = m.func.steps if isinstance(m.func, Pipeline) else (m.func,)
        for step in (*m.before, *inner):
            names += _named_in(step, getattr(step, "params", {}).items())
            if step is m.func:
                names += _named_in(step, m.params)
            elif not only_filters([step]):
                break  # it may rename activities, so names in later steps may be new
    if names:
        warn_missing_activities(known, names, where=where)
