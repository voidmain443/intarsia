"""Targets: what a prefix should predict."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    DurationLike,
    EventLog,
    OptionError,
    PieceError,
    SchemaError,
    Trace,
    check_choice,
    parse_duration,
    piece,
    warn_missing_activities,
)
from intarsia.predict._prefixes import CENSORED, ORIGINAL_CASE, PREFIX_LENGTH, is_prefix_log
from intarsia.predict._running import elapsed_seconds, running
from intarsia.stats.toolkit import Activities, activity_flags, activity_mask, ts_ns

__all__ = [
    "next_activity",
    "outcome",
    "remaining_events",
    "remaining_time",
    "time_to_next_event",
]

Floats: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]


def _at(log: EventLog, chosen: EventLog | None, name: str) -> NDArray[np.int64] | slice:
    """Which events of ``log`` the labels are wanted for."""
    if is_prefix_log(log):
        raise SchemaError(
            f"{name}() got a prefix log, whose cases stop before the answer. Pass the original "
            f"log, and the prefix log as an option: {name}(log, prefixes=prefix_log)"
        )
    if chosen is None:
        return slice(None)
    if not isinstance(chosen, EventLog) or not is_prefix_log(chosen):
        raise PieceError(f"prefixes= must be a log made by prefixes(), got {chosen!r}")
    ids, lengths = chosen.case_attr(ORIGINAL_CASE), chosen.case_attr(PREFIX_LENGTH)
    if ids.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    fits = log.n_cases > 0 and (ids.dtype.kind == log.case_ids.dtype.kind)
    if fits:
        case = np.minimum(np.searchsorted(log.case_ids, ids), log.n_cases - 1)
        fits = bool(((log.case_ids[case] == ids) & (lengths <= log.case_lengths[case])).all())
    if not fits:
        raise SchemaError(
            "the prefix log has prefixes that are not in this log; pass the log that "
            "prefixes() was called on"
        )
    index: NDArray[np.int64] = log.offsets[:-1][case] + lengths - 1
    return index


def _as_tuple(names: Activities | None) -> tuple[str, ...] | None:
    return names if names is None else (names,) if isinstance(names, str) else tuple(names)


def warn_unknown_outcome(log: EventLog, options: Mapping[str, Any]) -> None:
    """Warn about activities in the options of :func:`outcome` that the log does not have."""
    for option in ("reaches", "ends_with"):
        if options.get(option) is not None:
            warn_missing_activities(log, options[option], where=f"outcome({option}=...)")


def _is_last(log: EventLog) -> Mask:
    last: Mask = log.positions == log.case_lengths[log.case_index] - 1
    return last


def _censored(log: EventLog) -> Mask:
    """Per case: was its end cut off by ``temporal_split``?"""
    if CENSORED not in log.case_columns:
        return np.zeros(log.n_cases, dtype=bool)
    return log.case_attr(CENSORED).astype(bool)


@piece
def next_activity(
    log: EventLog, /, *, end: str | None = None, prefixes: EventLog | None = None
) -> NDArray[np.object_]:
    """Return the activity that follows each prefix.

    Parameters
    ----------
    end
        Label for "the case ends here". With the default ``None`` complete cases have no
        next activity, and models skip them. The models of this package use ``"■"``
        (``ia.DFG.END``), because whether a case is over is part of the question.
    prefixes
        A prefix log made from ``log``. By default there is one label per event of
        ``log``, for the prefix that ends with it.

    Returns
    -------
    numpy.ndarray
        Labels (``object`` array), aligned with the events of ``log`` or with the cases of
        ``prefixes``.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, xy")
    >>> ia.predict.next_activity(log)
    array(['b', 'c', None, 'y', None], dtype=object)
    >>> two = ia.predict.prefixes(log, min_length=2)
    >>> ia.predict.next_activity(log, prefixes=two, end="END")
    array(['c', 'END', 'END'], dtype=object)
    """
    at = _at(log, prefixes, "next_activity")
    if end is not None and end in log.activities:
        raise SchemaError(f"{end!r} is an activity of the log; pass another label with end=...")
    last = _is_last(log)
    codes = np.full(log.n_events, log.n_activities, dtype=np.int64)
    codes[:-1] = log.activity_codes[1:]
    codes[last] = log.n_activities
    codes[last & _censored(log)[log.case_index]] = log.n_activities + 1
    vocabulary = np.array([*log.activities, end, None], dtype=object)
    return vocabulary[codes][at]


@piece
def remaining_time(log: EventLog, /, *, prefixes: EventLog | None = None) -> Floats:
    """Return the seconds from the end of each prefix to the end of its case.

    The same as the ``"remaining"`` feature of :func:`intarsia.prep.enrich`; ``nan`` for
    cases cut by :func:`temporal_split`.

    Parameters
    ----------
    prefixes
        As in :func:`next_activity`.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1min")
    >>> ia.predict.remaining_time(log)
    array([120.,  60.,   0.])
    """
    at = _at(log, prefixes, "remaining_time")
    ts = ts_ns(log, "remaining_time()")
    out: Floats = (ts[log.offsets[1:] - 1][log.case_index] - ts) / 1e9
    out[_censored(log)[log.case_index]] = np.nan
    return out[at]


@piece
def remaining_events(log: EventLog, /, *, prefixes: EventLog | None = None) -> Floats:
    """Return how many events follow each prefix, as floats.

    ``nan`` for cases cut by :func:`temporal_split`. Works on order-only logs.

    Parameters
    ----------
    prefixes
        As in :func:`next_activity`.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.predict.remaining_events(ia.EventLog.from_text("abc, xy"))
    array([2., 1., 0., 1., 0.])
    """
    at = _at(log, prefixes, "remaining_events")
    out = (log.case_lengths[log.case_index] - 1 - log.positions).astype(np.float64)
    out[_censored(log)[log.case_index]] = np.nan
    return out[at]


@piece
def time_to_next_event(log: EventLog, /, *, prefixes: EventLog | None = None) -> Floats:
    """Return the seconds from the end of each prefix to the next event of its case.

    ``nan`` where no event follows.

    Parameters
    ----------
    prefixes
        As in :func:`next_activity`.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc", start="2024-01-01", step="1min")
    >>> ia.predict.time_to_next_event(log)
    array([60., 60., nan])
    """
    at = _at(log, prefixes, "time_to_next_event")
    ts = ts_ns(log, "time_to_next_event()")
    out = np.full(log.n_events, np.nan)
    follows = ~_is_last(log)[:-1]
    out[:-1][follows] = np.diff(ts)[follows] / 1e9
    return out[at]


@piece
def outcome(
    log: EventLog,
    /,
    *,
    reaches: Activities | None = None,
    ends_with: Activities | None = None,
    longer_than: DurationLike | None = None,
    predicate: Callable[[Trace], bool] | None = None,
    decided: Literal["keep", "mask"] = "keep",
    per: Literal["prefix", "case"] = "prefix",
    prefixes: EventLog | None = None,
) -> NDArray[Any]:
    """Tell how the case of each prefix turns out: yes or no.

    Give exactly one of the four criteria. All look at the complete case.

    Parameters
    ----------
    reaches
        The case contains this activity (or one of several).
    ends_with
        The last event of the case is this activity (or one of several).
    longer_than
        The case lasts longer than this, e.g. ``"7d"``. Needs timestamps.
    predicate
        Your own function from a complete :class:`intarsia.Trace` to a truth value. It is
        called once per case.
    decided
        What to do with prefixes that already give the answer away, because ``reaches``
        has happened or ``longer_than`` has passed. ``"mask"`` gives them no label
        (``None``), so that models skip them and accuracy is measured only where there is
        something left to predict. :func:`benchmark` uses ``"mask"`` unless told otherwise.
    per
        ``"case"`` gives one label per case instead of one per prefix.
    prefixes
        As in :func:`next_activity`.

    Warns
    -----
    MissingActivityWarning
        If ``reaches`` or ``ends_with`` names an activity that the log does not have: no
        case can then reach it.

    Returns
    -------
    numpy.ndarray
        Booleans; an ``object`` array with ``None`` where the label is masked, or where the
        case was cut by :func:`temporal_split` and its outcome is unknown.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc, ax")
    >>> ia.predict.outcome(log, reaches="b")
    array([ True,  True,  True, False, False])
    >>> ia.predict.outcome(log, reaches="b", decided="mask")
    array([True, None, None, False, False], dtype=object)
    >>> ia.predict.outcome(log, predicate=lambda trace: len(trace) > 2, per="case")
    array([ True, False])
    """
    given = [
        name
        for name, value in (
            ("reaches", reaches),
            ("ends_with", ends_with),
            ("longer_than", longer_than),
            ("predicate", predicate),
        )
        if value is not None
    ]
    if len(given) != 1:
        raise OptionError(
            "outcome() needs exactly one of reaches=, ends_with=, longer_than= or predicate=, "
            f"got {given or 'none'}"
        )
    check_choice(decided, ("keep", "mask"), "decided", where="outcome()")
    check_choice(per, ("prefix", "case"), "per", where="outcome()")
    if per == "case" and (decided == "mask" or prefixes is not None):
        raise OptionError("decided='mask' and prefixes= concern prefixes; they need per='prefix'")
    reaches, ends_with = _as_tuple(reaches), _as_tuple(ends_with)
    at = _at(log, prefixes, "outcome")
    warn_unknown_outcome(log, {"reaches": reaches, "ends_with": ends_with})

    known = np.zeros(log.n_events, dtype=bool)
    ends = log.offsets[1:] - 1
    if reaches is not None:
        known = running(log, np.maximum, activity_mask(log, reaches))
        result = known[ends]
    elif ends_with is not None:
        result = activity_flags(log, ends_with)[log.activity_codes[ends]]
    elif longer_than is not None:
        known = elapsed_seconds(log, "outcome(longer_than=...)") > parse_duration(longer_than)
        result = known[ends]
    elif predicate is not None:
        result = np.fromiter((bool(predicate(t)) for t in log), dtype=bool, count=log.n_cases)
    unknown = _censored(log)
    if per == "case":
        return _with_gaps(result, unknown, force=False)
    masked = unknown[log.case_index]
    if decided == "mask":
        masked = masked | known
    return _with_gaps(result[log.case_index][at], masked[at], force=decided == "mask")


def _with_gaps(values: Mask, gaps: Mask, *, force: bool) -> NDArray[Any]:
    if not force and not gaps.any():
        return values
    out = values.astype(object)
    out[gaps] = None
    return out
