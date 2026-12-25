"""Behavioral analytics: funnels, conversion and time to action."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    DurationLike,
    EventLog,
    Table,
    check_choice,
    piece,
    warn_missing_activities,
)
from intarsia.stats.toolkit import (
    Activities,
    activity_labels,
    activity_mask,
    as_labels,
    cases_with,
    first_where,
    last_where,
    match_steps,
    parse_steps,
    previous_match,
    read_only,
    result_table,
    share_of,
    ts_ns,
    window_ns,
)

__all__ = ["conversion", "drop_off", "funnel", "reaches", "time_between"]


@piece
def funnel(
    log: EventLog,
    /,
    *,
    steps: Iterable[Activities],
    strict: bool = False,
    within: DurationLike | None = None,
) -> Table:
    """Count how many cases get through an ordered list of steps.

    A case reaches step ``k`` if it contains the steps ``1..k`` in this order. Every
    occurrence of the first step may open the funnel, so a user who returns and converts
    on the second visit counts as converted even if ``within`` rules out the first visit.

    Parameters
    ----------
    steps
        Activities in funnel order. A step may itself be a tuple of alternatives:
        ``["view", ("pay card", "pay cash")]``. An activity the log does not contain is
        reached by nobody and gives an :class:`intarsia.MissingActivityWarning`, as it is
        usually a misspelling.
    strict
        Require each step to *directly* follow the previous one. By default other events
        may happen in between.
    within
        Conversion window: the longest time allowed from the first step to any later one,
        e.g. ``"7d"``. Needs timestamps.

    Returns
    -------
    Table
        One row per step: ``step`` (from 1), ``activity`` (alternatives joined with
        ``" | "``), ``cases`` that reach it, ``step_conversion`` (of the cases that
        reached the previous step), ``conversion`` (of the cases that reached step 1) and
        ``drop_off`` (cases lost since the previous step). Conversions of an unreached
        step are ``nan``; those of step 1 are 1.

        With timestamps also ``median_from_previous`` and ``median_from_start``: median
        seconds, over the cases that reach the step, from the previous step and from the
        first step to the first completion of this step. If an earlier step happened
        several times, its latest occurrence that still leads to the completion counts.

    Raises
    ------
    MissingRoleError
        If ``within`` is given and the log is order-only.

    See Also
    --------
    conversion : one step-to-step conversion rate as a number.
    time_between : the time between two activities for every case.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("view cart pay *2, view cart, view view, cart view")
    >>> ia.stats.funnel(log, steps=["view", "cart", "pay"])
    step  activity  cases  step_conversion  conversion  drop_off
       1  view          5           100.0%      100.0%         0
       2  cart          3            60.0%       60.0%         2
       3  pay           2            66.7%       40.0%         1
    [3 rows × 6 columns]
    """
    return _funnel(log, parse_steps(steps, "steps"), strict, within, "funnel")


def _funnel(
    log: EventLog,
    parsed: tuple[tuple[str, ...], ...],
    strict: bool,
    within: DurationLike | None,
    name: str,
) -> Table:
    needed_for = f"{name}(within=...)"
    window = window_ns(within)
    if within is not None:
        log.roles.require("timestamp", needed_for=needed_for)
    warn_missing_activities(log, [a for step in parsed for a in step], where=f"{name}()")
    origins = match_steps(log, parsed, directly=strict, window=window, needed_for=needed_for)
    first = [first_where(log, origin >= 0) for origin in origins]
    cases = np.array([np.count_nonzero(f >= 0) for f in first], dtype=np.int64)
    before = np.concatenate((cases[:1], cases[:-1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        step_conversion = np.where(before > 0, cases / before, np.nan)
        overall = cases / cases[0] if cases[0] else np.full(cases.shape[0], np.nan)
    data: dict[str, Any] = {
        "step": np.arange(1, len(parsed) + 1),
        "activity": [" | ".join(step) for step in parsed],
        "cases": cases,
        "step_conversion": step_conversion,
        "conversion": overall,
        "drop_off": before - cases,
    }
    if log.has_timestamps:
        ts = ts_ns(log, "funnel()")
        from_previous, from_start = [], []
        for k, found in enumerate(first):
            done = found[found >= 0]
            origin = origins[k][done]
            previous = previous_match(origins[k - 1])[done] if k else done
            from_previous.append(_median(ts[done] - ts[previous]))
            from_start.append(_median(ts[done] - ts[origin]))
        data["median_from_previous"] = from_previous
        data["median_from_start"] = from_start
    return result_table(data)


def _median(ns: NDArray[np.int64]) -> float:
    return float(np.median(ns / 1e9)) if ns.shape[0] else float("nan")


@piece
def conversion(
    log: EventLog,
    /,
    *,
    start: Activities,
    goal: Activities,
    within: DurationLike | None = None,
) -> float:
    """Return the share of cases with ``start`` that later reach ``goal``.

    One number, handy as the metric of an experiment. :func:`funnel` gives the details.

    Parameters
    ----------
    start, goal
        An activity, or several of which any counts. One that does not occur in the log
        gives an :class:`intarsia.MissingActivityWarning`.
    within
        Longest time allowed from ``start`` to ``goal``, e.g. ``"30min"``. Needs
        timestamps.

    Returns
    -------
    float
        Between 0 and 1; ``nan`` if no case contains ``start``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("view pay, view, view help, pay view")
    >>> ia.stats.conversion(log, start="view", goal="pay")
    0.25
    """
    steps = (as_labels(start), as_labels(goal))
    return float(_funnel(log, steps, False, within, "conversion")["conversion"][1])


@piece
def time_between(
    log: EventLog,
    /,
    *,
    source: Activities,
    target: Activities,
    occurrence: Literal["first", "last", "shortest", "longest"] = "first",
) -> NDArray[np.float64]:
    """Measure, for every case, the time from one activity to a later other one.

    The time runs from completion to completion (between the timestamps of the two events),
    also when the log has start timestamps.

    Parameters
    ----------
    source, target
        An activity, or several of which any counts. ``target`` must come after
        ``source`` in the event order of the case. An activity that does not occur in the
        log gives an :class:`intarsia.MissingActivityWarning`.
    occurrence
        Which pair to measure when activities repeat:

        * ``"first"``: from the first ``source`` to the first ``target`` after it,
        * ``"last"``: from the last ``source`` before the last ``target`` to that target,
        * ``"shortest"``: the closest pair,
        * ``"longest"``: from the first ``source`` to the last ``target``.

    Returns
    -------
    numpy.ndarray
        Seconds per case, aligned with ``log.case_ids``; ``nan`` for cases without such a
        pair. Read-only.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("aabxb, ba", start="2024-01-01", step="1min")
    >>> ia.stats.time_between(log, source="a", target="b")
    array([120.,  nan])
    >>> {
    ...     how: float(ia.stats.time_between(log, source="a", target="b", occurrence=how)[0])
    ...     for how in ("first", "last", "shortest", "longest")
    ... }
    {'first': 120.0, 'last': 180.0, 'shortest': 60.0, 'longest': 240.0}
    """
    check_choice(occurrence, ("first", "last", "shortest", "longest"), "occurrence")
    warn_missing_activities(log, (*as_labels(source), *as_labels(target)), where="time_between()")
    ts = ts_ns(log, "time_between()")
    origin, arrival = match_steps(
        log, [source, target], directly=False, window=None, needed_for="time_between()"
    )
    out = np.full(log.n_cases, np.nan)
    if occurrence == "shortest":
        pairs = np.flatnonzero(arrival >= 0)
        out[:] = np.inf
        np.minimum.at(out, log.case_index[pairs], (ts[pairs] - ts[arrival[pairs]]) / 1e9)
        out[np.isinf(out)] = np.nan
        return read_only(out)
    pick_target = first_where if occurrence == "first" else last_where
    end = pick_target(log, arrival >= 0)
    found = end >= 0
    begin = arrival[end] if occurrence == "last" else first_where(log, origin >= 0)
    out[found] = (ts[end[found]] - ts[begin[found]]) / 1e9
    return read_only(out)


@piece
def reaches(log: EventLog, /, *, activity: Activities) -> NDArray[np.bool_]:
    """Tell which cases contain an activity.

    Parameters
    ----------
    activity
        An activity, or several of which any counts. One that does not occur in the log
        gives an :class:`intarsia.MissingActivityWarning`.

    Returns
    -------
    numpy.ndarray
        One boolean per case (read-only), aligned with ``log.case_ids``; feed it to
        :meth:`EventLog.filter_cases` or :meth:`EventLog.with_case_attr`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.reaches(ia.EventLog.from_text("ab, a, cb"), activity="b")
    array([ True, False,  True])
    """
    warn_missing_activities(log, as_labels(activity), where="reaches()")
    return read_only(cases_with(log, activity_mask(log, activity)))


@piece
def drop_off(log: EventLog, /, *, goal: Activities) -> Table:
    """Show where cases end that never reach a goal.

    Parameters
    ----------
    goal
        An activity, or several of which any counts as success. One that does not occur in
        the log gives an :class:`intarsia.MissingActivityWarning`.

    Returns
    -------
    Table
        ``activity`` (the last one of the case), ``cases`` and ``share`` (of the cases
        that miss the goal); most frequent first, ties by label.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("view cart pay, view cart *2, view")
    >>> ia.stats.drop_off(log, goal="pay")
    activity  cases  share
    cart          2  66.7%
    view          1  33.3%
    [2 rows × 3 columns]
    """
    warn_missing_activities(log, as_labels(goal), where="drop_off()")
    lost = ~cases_with(log, activity_mask(log, goal))
    last = log.activity_codes[log.offsets[1:] - 1][lost]
    cases = np.bincount(last, minlength=log.n_activities)
    order = np.argsort(-cases, kind="stable")
    order = order[cases[order] > 0]
    return result_table(
        {
            "activity": activity_labels(log)[order],
            "cases": cases[order],
            "share": share_of(cases[order], last.shape[0]),
        }
    )
