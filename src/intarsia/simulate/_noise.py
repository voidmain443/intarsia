"""Noise injection: pieces that perturb a log, for experiments on algorithms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import EmptyLogError, OptionError
from intarsia.core.log import EventLog
from intarsia.core.piece import piece
from intarsia.core.rng import Seed, as_rng
from intarsia.core.time import DurationLike, parse_duration

__all__ = [
    "add_noise",
    "drop_events",
    "duplicate_events",
    "insert_events",
    "jitter_timestamps",
    "relabel_events",
    "swap_events",
]


def _rate(rate: float) -> float:
    value = float(rate)
    if not 0.0 <= value <= 1.0:
        raise OptionError(f"rate must lie in [0, 1], got {rate!r}")
    return value


def _rows(log: EventLog, source: NDArray[np.intp], overrides: dict[str, NDArray[Any]]) -> EventLog:
    """Build a log whose rows are copies of the events ``source``, with some columns replaced."""
    columns: dict[str, NDArray[Any]] = {
        name: values[source] for name, values in log.to_columns(case_attributes=True).items()
    }
    columns.update(overrides)
    roles = log.roles
    return EventLog.from_columns(
        columns,
        case=roles.case,
        activity=roles.activity,
        timestamp=roles.timestamp,
        start_timestamp=roles.start_timestamp,
        resource=roles.resource,
        case_attributes=log.case_columns,
    )


def _vocabulary(log: EventLog, activities: Sequence[str] | None) -> NDArray[np.str_]:
    labels = np.asarray(list(activities) if activities is not None else log.activities, dtype=str)
    if labels.size == 0:
        raise EmptyLogError("there are no activities to draw from")
    return labels


@piece
def swap_events(log: EventLog, /, *, rate: float = 0.05, seed: Seed = None) -> EventLog:
    """Swap adjacent events of a case.

    Each pair of neighbouring events of a case is swapped with probability ``rate``
    (overlapping pairs are thinned out so that no event moves twice). The two events
    exchange places: in a log with timestamps each takes over the other's timestamps.

    Parameters
    ----------
    rate
        Probability per pair, in ``[0, 1]``. ``0`` returns the log unchanged.
    seed
        ``int`` for reproducible noise, a ``numpy.random.Generator``, or ``None``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> log = ia.EventLog.from_text("abcd*4")
    >>> sim.swap_events(log, rate=0.5, seed=2).to_traces()
    [('b', 'a', 'c', 'd'), ('a', 'b', 'd', 'c'), ('b', 'a', 'c', 'd'), ('b', 'a', 'd', 'c')]
    """
    rate = _rate(rate)
    if rate == 0 or log.n_events < 2:
        return log
    rng = as_rng(seed)
    index = log.case_index
    pick = (index[1:] == index[:-1]) & (rng.random(log.n_events - 1) < rate)
    # In a run of consecutive picks keep every second one, so pairs do not overlap.
    at = np.arange(pick.shape[0])
    run_start = np.maximum.accumulate(np.where(pick & ~np.concatenate(([False], pick[:-1])), at, 0))
    left = np.flatnonzero(pick & ((at - run_start) % 2 == 0))
    source = np.arange(log.n_events)
    source[left], source[left + 1] = left + 1, left
    keep = {
        name: log[name]
        for name in (log.roles.timestamp, log.roles.start_timestamp)
        if name is not None
    }
    return _rows(log, source, keep)


@piece
def drop_events(log: EventLog, /, *, rate: float = 0.05, seed: Seed = None) -> EventLog:
    """Remove each event with probability ``rate``. Cases that lose all events disappear.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> log = ia.EventLog.from_text("abcd*1000")
    >>> sim.drop_events(log, rate=0.1, seed=1).n_events
    3596
    """
    rate = _rate(rate)
    if rate == 0:
        return log
    return log.filter_events(as_rng(seed).random(log.n_events) >= rate)


@piece
def duplicate_events(log: EventLog, /, *, rate: float = 0.05, seed: Seed = None) -> EventLog:
    """Repeat each event with probability ``rate`` (the copy follows it, same timestamp).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.duplicate_events(ia.EventLog.from_text("abc"), rate=0.5, seed=2).to_traces()
    [('a', 'a', 'b', 'b', 'c')]
    """
    rate = _rate(rate)
    if rate == 0:
        return log
    copies = 1 + (as_rng(seed).random(log.n_events) < rate)
    return _rows(log, np.repeat(np.arange(log.n_events), copies), {})


@piece
def insert_events(
    log: EventLog,
    /,
    *,
    rate: float = 0.05,
    seed: Seed = None,
    activities: Sequence[str] | None = None,
) -> EventLog:
    """Insert random events.

    After each event, with probability ``rate``, a new event is inserted whose activity
    is drawn uniformly from ``activities`` (default: the activities of the log). Its
    other columns, timestamps included, are those of the event it follows.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.insert_events(
    ...     ia.EventLog.from_text("aaaa"), rate=0.5, seed=3, activities=["x"]
    ... ).to_traces()
    [('a', 'x', 'a', 'x', 'a', 'a')]
    """
    rate = _rate(rate)
    if rate == 0:
        return log
    rng = as_rng(seed)
    labels = _vocabulary(log, activities)
    source = np.repeat(np.arange(log.n_events), 1 + (rng.random(log.n_events) < rate))
    added = np.concatenate(([False], source[1:] == source[:-1]))
    drawn = labels[rng.integers(0, labels.shape[0], size=int(added.sum()))]
    column = log.labels[source].astype(object)
    column[added] = drawn
    return _rows(log, source, {log.roles.activity: column})


@piece
def relabel_events(
    log: EventLog,
    /,
    *,
    rate: float = 0.05,
    seed: Seed = None,
    activities: Sequence[str] | None = None,
) -> EventLog:
    """Replace the activity of each event, with probability ``rate``, by a different one
    drawn uniformly from ``activities`` (default: the activities of the log).

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.relabel_events(ia.EventLog.from_text("abab"), rate=1.0, seed=1).to_traces()
    [('b', 'a', 'b', 'a')]
    """
    rate = _rate(rate)
    if rate == 0 or log.n_events == 0:
        return log
    rng = as_rng(seed)
    labels = _vocabulary(log, activities)
    pick = np.flatnonzero(rng.random(log.n_events) < rate)
    column = log.labels.astype(object)
    current = column[pick]
    drawn = labels[rng.integers(0, labels.shape[0], size=pick.shape[0])]
    if labels.shape[0] > 1:
        same = np.flatnonzero(drawn == current)
        while same.size:  # redraw until every picked event really changes
            drawn[same] = labels[rng.integers(0, labels.shape[0], size=same.shape[0])]
            same = same[drawn[same] == current[same]]
    column[pick] = drawn
    return _rows(log, np.arange(log.n_events), {log.roles.activity: column})


@piece
def jitter_timestamps(
    log: EventLog,
    /,
    *,
    scale: DurationLike = "1min",
    rate: float = 1.0,
    seed: Seed = None,
) -> EventLog:
    """Shift timestamps by random amounts, which may reorder events.

    Each event is moved, with probability ``rate``, by a normally distributed offset
    with standard deviation ``scale``; a start timestamp moves along.

    Raises
    ------
    MissingRoleError
        If the log is order-only.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> log = ia.EventLog.from_text("abc*100", start="2024-01-01", step="1min")
    >>> noisy = sim.jitter_timestamps(log, scale="1min", seed=1)
    >>> len(noisy.to_variants()) > 1, noisy.n_events
    (True, 300)
    """
    rate = _rate(rate)
    name = log.roles.require("timestamp", needed_for="jitter_timestamps()")
    spread = parse_duration(scale)
    if spread < 0:
        raise OptionError("scale must not be negative")
    if rate == 0 or spread == 0 or log.n_events == 0:
        return log
    rng = as_rng(seed)
    shift = np.rint(rng.normal(0.0, spread, size=log.n_events) * 1e9).astype(np.int64)
    shift[rng.random(log.n_events) >= rate] = 0
    moved = {name: (log.timestamps.view(np.int64) + shift).view("datetime64[ns]")}
    if log.roles.start_timestamp is not None:
        begin = log.start_timestamps
        moved[log.roles.start_timestamp] = np.where(
            np.isnat(begin), begin, (begin.view(np.int64) + shift).view("datetime64[ns]")
        )
    return _rows(log, np.arange(log.n_events), moved)


@piece
def add_noise(
    log: EventLog,
    /,
    *,
    swap: float = 0.0,
    drop: float = 0.0,
    insert: float = 0.0,
    duplicate: float = 0.0,
    relabel: float = 0.0,
    jitter: DurationLike | None = None,
    seed: Seed = None,
) -> EventLog:
    """Apply several kinds of noise in one step.

    The kinds are applied in the order relabel, duplicate, insert, drop, swap, jitter,
    each with its own rate (see the single pieces). All rates at zero return the log
    unchanged.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> log = ia.EventLog.from_text("abcd*500")
    >>> noisy = log | sim.add_noise(swap=0.05, drop=0.05, seed=1)
    >>> noisy.n_events < log.n_events, len(noisy.to_variants()) > 1
    (True, True)
    """
    rng = as_rng(seed)
    out = relabel_events(log, rate=relabel, seed=rng)
    out = duplicate_events(out, rate=duplicate, seed=rng)
    out = insert_events(out, rate=insert, seed=rng)
    out = drop_events(out, rate=drop, seed=rng)
    out = swap_events(out, rate=swap, seed=rng)
    if jitter is not None:
        out = jitter_timestamps(out, scale=jitter, seed=rng)
    return out
