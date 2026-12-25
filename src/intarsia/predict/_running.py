"""Values that accumulate along a case, computed without looking ahead (internal).

A global cumulative sum minus the total of the earlier cases would be shorter, but its
rounding depends on *other* cases. Going position by position performs, inside each case,
exactly the operations a loop over its events would: the value at an event is a function of
the events up to it and of nothing else.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import EventLog
from intarsia.stats.toolkit import begin_ns, ts_ns

__all__ = ["elapsed_seconds", "layers", "running", "running_moments", "since_previous_seconds"]


def layers(log: EventLog) -> Iterator[NDArray[np.int64]]:
    """Indices of all second events, then of all third events, and so on.

    The predecessor of event ``i`` in its case is event ``i - 1``.
    """
    if log.n_events == 0:
        return
    order = np.argsort(log.positions, kind="stable")
    bounds = np.cumsum(np.bincount(log.positions)).tolist()
    for lo, hi in itertools.pairwise(bounds):
        yield order[lo:hi]


def running(log: EventLog, combine: np.ufunc, values: NDArray[Any]) -> NDArray[Any]:
    """Accumulate a binary ufunc along each case."""
    out = values.copy()
    for index in layers(log):
        out[index] = combine(out[index - 1], out[index])
    return out


def running_moments(
    log: EventLog, values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Count, mean and sum of squared deviations of the non-``nan`` values so far (Welford)."""
    present = ~np.isnan(values)
    count = present.astype(np.float64)
    mean = np.where(present, values, 0.0)
    squares = np.zeros(values.shape[0])
    for index in layers(log):
        before, here = index - 1, present[index]
        n = count[before] + here
        delta = np.where(here, mean[index] - mean[before], 0.0)
        centre = mean[before] + delta / np.maximum(n, 1)
        # mean[index] still holds the raw value here
        squares[index] = squares[before] + delta * np.where(here, mean[index] - centre, 0.0)
        count[index], mean[index] = n, centre
    return count, mean, squares


def elapsed_seconds(log: EventLog, needed_for: str) -> NDArray[np.float64]:
    """Seconds since the case began, as known when each event was recorded.

    Overlapping activities make this differ from ``prep.enrich``: an activity that began
    first but completes later is not known yet, so it must not move the beginning.
    """
    ts = ts_ns(log, needed_for)
    if log.has_start_timestamps:
        begin = running(log, np.minimum, begin_ns(log, needed_for))
    else:
        begin = ts[log.offsets[:-1]][log.case_index]
    out: NDArray[np.float64] = (ts - begin) / 1e9
    return out


def since_previous_seconds(log: EventLog, needed_for: str) -> NDArray[np.float64]:
    """Seconds since the previous event of the case; 0 for the first event."""
    ts = ts_ns(log, needed_for)
    out = np.zeros(log.n_events)
    out[1:] = np.diff(ts) / 1e9
    out[log.offsets[:-1]] = 0.0
    return out
