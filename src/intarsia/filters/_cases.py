"""Filters that keep or remove whole cases."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    DurationLike,
    EventLog,
    OptionError,
    PieceError,
    Seed,
    check_choice,
    check_range,
    option_error,
    parse_duration,
    piece,
    warn_missing_activities,
)
from intarsia.filters._common import keep_or_drop
from intarsia.stats.toolkit import (
    Activities,
    activity_flags,
    activity_mask,
    as_labels,
    cases_with,
    match_steps,
    parse_steps,
    window_ns,
)

__all__ = [
    "case_duration",
    "case_length",
    "contains",
    "end_activities",
    "excludes",
    "outlier_cases",
    "sample",
    "start_activities",
    "top_variants",
    "variant_coverage",
    "variants",
]


# ---------------------------------------------------------------------- variants


@piece
def top_variants(log: EventLog, /, *, k: int = 10) -> EventLog:
    """Keep the cases that follow one of the ``k`` most frequent variants.

    Works at **case level**. Equally frequent variants rank in lexicographic order.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> (log | ia.filters.top_variants(k=2)).to_variants()
    {('a', 'b', 'c', 'd'): 3, ('a', 'c', 'b', 'd'): 2}
    """
    check_range(k, "k", low=0, integer=True, where="top_variants()")
    return log.filter_cases(log.variant_index < k)


@piece
def variant_coverage(log: EventLog, /, *, fraction: float = 0.8) -> EventLog:
    """Keep the most frequent variants that together cover a fraction of the cases.

    Works at **case level**. Variants are taken from the most frequent down until at least
    ``fraction`` of all cases is covered, and no further.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> (log | ia.filters.variant_coverage(fraction=0.8)).n_cases
    5
    >>> (log | ia.filters.variant_coverage(fraction=0.5)).n_cases
    3
    """
    check_range(fraction, "fraction", low=0, high=1, where="variant_coverage()")
    covered = np.cumsum(np.bincount(log.variant_index))
    # Variants needed: those before the target is reached, plus the one that reaches it.
    target = fraction * log.n_cases - 1e-9
    k = int(np.searchsorted(covered, target, side="left")) + 1 if target > 0 else 0
    return log.filter_cases(log.variant_index < k)


@piece
def variants(
    log: EventLog,
    /,
    *,
    keep: Iterable[Any] | None = None,
    drop: Iterable[Any] | None = None,
) -> EventLog:
    """Keep or remove the cases that follow certain variants.

    Works at **case level**.

    Parameters
    ----------
    keep, drop
        Give exactly one: a list of variants (sequences of labels) or of variant numbers
        (rows of :func:`intarsia.stats.variants`). A single variant may be passed as a tuple
        of labels. Variants that do not occur are ignored; a label that occurs nowhere in
        the log gives an :class:`intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
    >>> (log | ia.filters.variants(keep=[("a", "e", "d")])).n_cases
    1
    >>> (log | ia.filters.variants(drop=[0])).to_variants()
    {('a', 'c', 'b', 'd'): 2, ('a', 'e', 'd'): 1}
    """
    chosen, keeping = keep_or_drop("variants", keep, drop)
    if isinstance(chosen, str) or not isinstance(chosen, Iterable):
        raise PieceError(f"variants() needs a list of variants or variant numbers, got {chosen!r}")
    items = list(chosen)
    if items and all(isinstance(item, str) for item in items):
        items = [tuple(items)]
    numbers = {int(i) for i in items if isinstance(i, int | np.integer)}
    others = [i for i in items if not isinstance(i, int | np.integer)]
    if any(isinstance(i, str) or not isinstance(i, Iterable) for i in others):
        raise PieceError(
            "variants() needs a list of variants, each a sequence of activity labels or a "
            f"variant number, got {items!r}"
        )
    sequences = [tuple(str(a) for a in i) for i in others]
    warn_missing_activities(log, [a for s in sequences for a in s], where="variants()")
    wanted = set(sequences)
    known = log.variants()["variant"].tolist()
    flags = np.fromiter(
        (i in numbers or v in wanted for i, v in enumerate(known)), dtype=bool, count=len(known)
    )
    return log.filter_cases(flags[log.variant_index] == keeping)


# ---------------------------------------------------------------------- size


def _between(values: NDArray[Any], low: float | None, high: float | None) -> NDArray[np.bool_]:
    keep = np.ones(values.shape[0], dtype=bool)
    if low is not None:
        keep &= values >= low
    if high is not None:
        keep &= values <= high
    return keep


@piece
def case_length(log: EventLog, /, *, min: int | None = None, max: int | None = None) -> EventLog:
    """Keep the cases with a number of events in a range.

    Works at **case level**. Both bounds are inclusive and optional.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("a, ab, abc") | ia.filters.case_length(min=2)).to_traces()
    [('a', 'b'), ('a', 'b', 'c')]
    """
    for name, bound in (("min", min), ("max", max)):
        if bound is not None:
            check_range(bound, name, where="case_length()")
    return log.filter_cases(_between(log.case_lengths, min, max))


@piece
def case_duration(
    log: EventLog, /, *, min: DurationLike | None = None, max: DurationLike | None = None
) -> EventLog:
    """Keep the cases with a duration in a range.

    Works at **case level** and needs timestamps. Both bounds are inclusive and optional.

    Parameters
    ----------
    min, max
        Seconds, or strings such as ``"2h"`` or ``"1d 12h"``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("a, ab, abc", start="2024-01-01", step="1h")
    >>> (log | ia.filters.case_duration(min="30min", max="1h")).to_traces()
    [('a', 'b')]
    """
    low = None if min is None else parse_duration(min)
    high = None if max is None else parse_duration(max)
    return log.filter_cases(_between(log.case_durations(), low, high))


@piece
def outlier_cases(
    log: EventLog,
    /,
    *,
    metric: Literal["duration", "length"] = "duration",
    lower: float = 0.0,
    upper: float = 0.99,
) -> EventLog:
    """Remove the cases with an extreme duration or length.

    Works at **case level**. ``metric="duration"`` needs timestamps.

    Parameters
    ----------
    metric
        Clip on the case duration or on the number of events.
    lower, upper
        Quantiles between which cases are kept. The bounds are values that occur in the
        log and are kept themselves, so at most the fraction ``lower`` is removed at the
        bottom and ``1 - upper`` at the top; small logs lose nothing to mild settings.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab*98, abc, abcbcbcbcbc")
    >>> (log | ia.filters.outlier_cases(metric="length", upper=0.98)).case_lengths.max().item()
    3
    """
    check_choice(metric, ("duration", "length"), "metric", where="outlier_cases()")
    check_range(lower, "lower", low=0, high=1, where="outlier_cases()")
    check_range(upper, "upper", low=0, high=1, where="outlier_cases()")
    if lower > upper:
        raise option_error("lower", lower, f"at most upper={upper!r}", where="outlier_cases()")
    values = log.case_durations() if metric == "duration" else log.case_lengths
    if log.n_cases == 0:
        return log
    low = float(np.quantile(values, lower, method="lower"))
    high = float(np.quantile(values, upper, method="higher"))
    return log.filter_cases(_between(values, low, high))


@piece
def sample(
    log: EventLog, /, *, n: int | None = None, frac: float | None = None, seed: Seed = None
) -> EventLog:
    """Keep a random sample of cases.

    Works at **case level**. The piece form of :meth:`EventLog.sample`.

    Parameters
    ----------
    n, frac
        Number of cases, at most those the log has, or fraction of cases between 0 and 1;
        give exactly one.
    seed
        ``int`` for a reproducible sample.

    Raises
    ------
    OptionError
        If the log has fewer than ``n`` cases, or both or none of ``n`` and ``frac`` are
        given.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abc*10, ac*10") | ia.filters.sample(frac=0.25, seed=1)).n_cases
    5
    """
    if (n is None) == (frac is None):
        raise OptionError("sample() needs exactly one of n=... or frac=...")
    if frac is not None:
        check_range(frac, "frac", low=0, high=1, where="sample()")
    if n is not None:
        check_range(n, "n", low=0, integer=True, where="sample()")
        if n > log.n_cases:
            available = f"at most {log.n_cases}, the number of cases in the log"
            raise option_error("n", n, available, where="sample()")
    return log.sample(n, frac=frac, seed=seed)


# ---------------------------------------------------------------------- content


def _boundary(
    log: EventLog,
    name: str,
    events: NDArray[np.int64],
    keep: Activities | None,
    drop: Activities | None,
) -> EventLog:
    chosen, keeping = keep_or_drop(name, keep, drop)
    chosen = as_labels(chosen)
    warn_missing_activities(log, chosen, where=f"{name}()")
    return log.filter_cases(activity_flags(log, chosen)[log.activity_codes[events]] == keeping)


@piece
def start_activities(
    log: EventLog, /, *, keep: Activities | None = None, drop: Activities | None = None
) -> EventLog:
    """Keep or remove the cases that start with certain activities.

    Works at **case level**.

    Parameters
    ----------
    keep, drop
        Give exactly one: an activity or a list of activities. One that does not occur in
        the log gives an :class:`intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> (ia.EventLog.from_text("abc, bc, cb") | ia.filters.start_activities(keep="b")).to_traces()
    [('b', 'c')]
    """
    return _boundary(log, "start_activities", log.offsets[:-1], keep, drop)


@piece
def end_activities(
    log: EventLog, /, *, keep: Activities | None = None, drop: Activities | None = None
) -> EventLog:
    """Keep or remove the cases that end with certain activities.

    Works at **case level**. ``keep`` is the usual way to select completed cases.

    Parameters
    ----------
    keep, drop
        Give exactly one: an activity or a list of activities. One that does not occur in
        the log gives an :class:`intarsia.MissingActivityWarning`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, bc, cb")
    >>> (log | ia.filters.end_activities(drop=["b"])).to_traces()
    [('a', 'b', 'c'), ('b', 'c')]
    """
    return _boundary(log, "end_activities", log.offsets[1:] - 1, keep, drop)


def _containing(
    log: EventLog,
    name: str,
    activity: Activities | None,
    directly: Sequence[Activities] | None,
    eventually: Sequence[Activities] | None,
    within: DurationLike | None,
) -> NDArray[np.bool_]:
    if sum(option is not None for option in (activity, directly, eventually)) != 1:
        raise OptionError(
            f"{name}() needs exactly one of activity='a', directly=['a', 'b'] or "
            "eventually=['a', 'b']"
        )
    if activity is not None:
        if within is not None:
            raise OptionError(f"{name}(within=...) needs directly=[...] or eventually=[...]")
        warn_missing_activities(log, as_labels(activity), where=f"{name}()")
        return cases_with(log, activity_mask(log, activity))
    pattern = directly if directly is not None else eventually
    assert pattern is not None
    steps = parse_steps(pattern, "directly" if directly is not None else "eventually")
    warn_missing_activities(log, [a for step in steps for a in step], where=f"{name}()")
    needed_for = f"{name}(within=...)"
    if within is not None:
        log.roles.require("timestamp", needed_for=needed_for)
    origins = match_steps(
        log,
        steps,
        directly=directly is not None,
        window=window_ns(within),
        needed_for=needed_for,
    )
    return cases_with(log, origins[-1] >= 0)


@piece
def contains(
    log: EventLog,
    /,
    *,
    activity: Activities | None = None,
    directly: Sequence[Activities] | None = None,
    eventually: Sequence[Activities] | None = None,
    within: DurationLike | None = None,
) -> EventLog:
    """Keep the cases that contain an activity or a pattern of activities.

    Works at **case level**. Give exactly one of ``activity``, ``directly`` and
    ``eventually``. A label that does not occur in the log matches nothing and gives an
    :class:`intarsia.MissingActivityWarning`, as it is usually a misspelling.

    Parameters
    ----------
    activity
        An activity, or several of which any counts.
    directly
        Activities that must follow each other immediately: a pair is a directly-follows
        relation, a longer list an uninterrupted run.
    eventually
        Activities that must occur in this order with anything in between: a pair is an
        eventually-follows relation, a longer list a subsequence. In both patterns an
        element may be a tuple of alternatives.
    within
        Longest time from the first to the last matched event, e.g. ``"1h"``. Needs
        timestamps.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb, ab, ca")
    >>> (log | ia.filters.contains(activity="c")).to_traces()
    [('a', 'b', 'c'), ('a', 'c', 'b'), ('c', 'a')]
    >>> (log | ia.filters.contains(directly=["a", "b"])).to_traces()
    [('a', 'b', 'c'), ('a', 'b')]
    >>> (log | ia.filters.contains(eventually=["a", "b"])).to_traces()
    [('a', 'b', 'c'), ('a', 'c', 'b'), ('a', 'b')]
    """
    return log.filter_cases(_containing(log, "contains", activity, directly, eventually, within))


@piece
def excludes(
    log: EventLog,
    /,
    *,
    activity: Activities | None = None,
    directly: Sequence[Activities] | None = None,
    eventually: Sequence[Activities] | None = None,
    within: DurationLike | None = None,
) -> EventLog:
    """Remove the cases that contain an activity or a pattern of activities.

    Works at **case level**. The exact complement of :func:`contains`, with the same
    options. To remove the *events* of an activity use :func:`activities`.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, acb, ab, ca")
    >>> (log | ia.filters.excludes(eventually=["a", "b"])).to_traces()
    [('c', 'a')]
    """
    return log.filter_cases(~_containing(log, "excludes", activity, directly, eventually, within))
