"""Temporal profiles: how long it usually takes from one activity to another.

After Stertz, Mangler and Rinderle-Ma ("Temporal conformance checking at runtime based on
time-infused process models"): for every ordered pair of activities ``(a, b)`` such that
``b`` occurs after ``a`` in a case, collect the time between the two events. The profile
keeps the mean and the standard deviation per pair; a new observation deviates when it is
more than ``zeta`` standard deviations away from the mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core._text import count_noun
from intarsia.core.errors import PieceError
from intarsia.core.log import EventLog
from intarsia.core.options import option_error
from intarsia.core.piece import piece
from intarsia.core.result import Result
from intarsia.core.table import COUNT, SECONDS, Table

__all__ = ["TemporalProfile", "temporal_deviations", "temporal_profile"]

_CHUNK = 1 << 22  # event pairs expanded at once


def _pairs(log: EventLog) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """All ``(earlier event, later event)`` index pairs inside cases, in chunks."""
    lengths = log.case_lengths
    starts = log.offsets[:-1]
    out: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
    for length in np.unique(lengths).tolist():
        if length < 2:
            continue
        upper_i, upper_j = np.triu_indices(length, k=1)
        base = starts[lengths == length]
        per_case = upper_i.shape[0]
        step = max(_CHUNK // per_case, 1)
        for at in range(0, base.shape[0], step):
            block = base[at : at + step, None]
            out.append(((block + upper_i).ravel(), (block + upper_j).ravel()))
    return out


@dataclass(frozen=True, eq=False, repr=False)
class TemporalProfile(Result):
    """Mean and standard deviation of the time between pairs of activities.

    Created by :func:`temporal_profile`; see there for a runnable example.

    Attributes
    ----------
    activities
        The activities the profile knows, sorted.
    mean, std
        ``(n, n)`` arrays in seconds: entry ``[i, j]`` describes the time from
        ``activities[i]`` to a later ``activities[j]`` in the same case (``nan`` where
        the pair was never observed). ``std`` is the population standard deviation.
    pairs
        ``(n, n)`` number of observations (pairs of events) behind each entry.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_traces(["ab", "ab"], start="2024-01-01", step="1h")
    >>> profile = ia.conform.temporal_profile(log)
    >>> profile
    TemporalProfile(2 activities · 1 pair)
    >>> float(profile.mean[0, 1]), float(profile.std[0, 1]), profile.pairs.tolist()
    (3600.0, 0.0, [[0, 2], [0, 0]])
    """

    activities: tuple[str, ...]
    mean: NDArray[np.float64] = field(repr=False)
    std: NDArray[np.float64] = field(repr=False)
    pairs: NDArray[np.int64] = field(repr=False)

    __array_ufunc__ = None

    def table(self) -> Table:
        """One row per observed pair of activities.

        Columns: ``source``, ``target``, ``pairs`` (pairs of events observed), ``mean``
        and ``std`` (seconds).
        """
        rows, cols = np.nonzero(self.pairs)
        names = np.array(self.activities, dtype=str)
        return Table(
            {
                "source": names[rows] if rows.shape[0] else np.zeros(0, dtype=str),
                "target": names[cols] if rows.shape[0] else np.zeros(0, dtype=str),
                "pairs": self.pairs[rows, cols],
                "mean": self.mean[rows, cols],
                "std": self.std[rows, cols],
            },
            units={"pairs": COUNT, "mean": SECONDS, "std": SECONDS},
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalProfile):
            return NotImplemented
        return (
            self.activities == other.activities
            and np.array_equal(self.pairs, other.pairs)
            and np.array_equal(self.mean, other.mean, equal_nan=True)
            and np.array_equal(self.std, other.std, equal_nan=True)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        pairs = int(np.count_nonzero(self.pairs))
        return (
            f"TemporalProfile({count_noun(len(self.activities), 'activity')} · "
            f"{count_noun(pairs, 'pair')})"
        )


@piece
def temporal_profile(log: EventLog, /) -> TemporalProfile:
    """Learn the temporal profile of a log.

    Every pair of events of a case in which one comes after the other contributes the
    time between them (seconds between their timestamps) to the pair of their
    activities. An activity that repeats contributes once per pair of occurrences.

    The times run between **any** ordered pair of activities of a case, however many
    events lie in between, and from the timestamp of the earlier event to the timestamp
    of the later one (completion to completion, also when the log has start
    timestamps). This is a different quantity from the duration of an arrow of a
    directly-follows graph (:func:`intarsia.discover.dfg`), which covers only events that
    directly follow each other and, with start timestamps, runs from the completion of
    the source to the start of the target.

    Parameters
    ----------
    log
        A log with timestamps (:class:`~intarsia.core.MissingRoleError` otherwise).

    Returns
    -------
    TemporalProfile
        Mean, population standard deviation and number of observations per ordered pair
        of activities.

    Examples
    --------
    >>> import intarsia as ia
    >>> profile = ia.conform.temporal_profile(ia.datasets.request_handling())
    >>> profile
    TemporalProfile(8 activities · 41 pairs)
    >>> profile.table().filter(profile.table()["source"] == "decide").head(2)
    source  target        pairs   mean     std
    decide  check ticket      4  2d 1h  1d 15h
    decide  decide            4  3d 1h  1d 15h
    [2 rows × 5 columns]
    """
    log.roles.require("timestamp", needed_for="temporal_profile()")
    n = log.n_activities
    total = np.zeros(n * n, dtype=np.float64)
    squares = np.zeros(n * n, dtype=np.float64)
    count = np.zeros(n * n, dtype=np.int64)
    if log.n_events:
        codes = log.activity_codes.astype(np.int64)
        seconds = (log.timestamps - np.min(log.timestamps)) / np.timedelta64(1, "s")
        for earlier, later in _pairs(log):
            keys = codes[earlier] * n + codes[later]
            gaps = seconds[later] - seconds[earlier]
            count += np.bincount(keys, minlength=n * n)
            total += np.bincount(keys, weights=gaps, minlength=n * n)
            squares += np.bincount(keys, weights=gaps * gaps, minlength=n * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
        variance = np.where(count > 0, squares / count - mean * mean, np.nan)
    std = np.sqrt(np.maximum(variance, 0.0))
    arrays: list[NDArray[Any]] = [mean.reshape(n, n), std.reshape(n, n), count.reshape(n, n)]
    for arr in arrays:
        arr.flags.writeable = False
    return TemporalProfile(log.activities, arrays[0], arrays[1], arrays[2])


@piece
def temporal_deviations(
    log: EventLog,
    /,
    *,
    reference: EventLog | TemporalProfile | None = None,
    zeta: float = 2.0,
) -> Table:
    """Flag the times between activities that deviate from a temporal profile.

    For every pair of events of a case (one after the other) the time between them is
    compared with what the profile says about their two activities. It is a deviation
    when it lies more than ``zeta`` standard deviations from the mean::

        |duration - mean| > zeta * std

    Pairs of activities the profile has never seen are not flagged: the profile says
    nothing about them (use :func:`dfg_conformance` or the rules for ordering problems).
    As in :func:`temporal_profile`, a time runs between any two events of a case, from
    timestamp to timestamp.

    Parameters
    ----------
    log
        The log to check; it needs timestamps.
    reference
        A reference log to learn the profile from, or a ready
        :class:`TemporalProfile`. ``None`` uses ``log`` itself, which finds its own
        outliers.
    zeta
        How many standard deviations are tolerated.

    Returns
    -------
    Table
        One row per deviating pair of events: ``case_id``, ``source``, ``target``,
        ``duration``, ``mean``, ``std`` (seconds) and ``z``, the signed number of
        standard deviations (``inf`` when the profile's ``std`` is 0). Sorted by case,
        then by position in the case.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> found = ia.conform.temporal_deviations(log)
    >>> found.select("case_id", "source", "target", "duration", "z")
    case_id  source            target            duration        z
          5  register request  decide               6d 7h  2.03436
          5  check ticket      examine casually    5d 18h   2.1423
          5  check ticket      decide               6d 1h  2.55115
    [3 rows × 5 columns]
    """
    if not isinstance(zeta, int | float | np.integer | np.floating) or isinstance(zeta, bool):
        raise PieceError(f"zeta must be a number, got {zeta!r}")
    if not zeta >= 0:
        raise option_error("zeta", zeta, "a number >= 0", where="temporal_deviations()")
    log.roles.require("timestamp", needed_for="temporal_deviations()")
    if reference is None:
        profile = temporal_profile(log)
    elif isinstance(reference, TemporalProfile):
        profile = reference
    elif isinstance(reference, EventLog):
        profile = temporal_profile(reference)
    else:
        raise PieceError(
            "reference must be an EventLog, a TemporalProfile or None, got "
            f"{type(reference).__name__}"
        )
    index = {a: i for i, a in enumerate(profile.activities)}
    # activity code of the log -> row of the profile (-1: unknown to the profile)
    row_of = np.array([index.get(a, -1) for a in log.activities], dtype=np.int64)
    found: list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]] = []
    if log.n_events:
        rows = row_of[log.activity_codes]
        seconds = (log.timestamps - np.min(log.timestamps)) / np.timedelta64(1, "s")
        for earlier, later in _pairs(log):
            a, b = rows[earlier], rows[later]
            known = (a >= 0) & (b >= 0)
            earlier, later, a, b = earlier[known], later[known], a[known], b[known]
            seen = profile.pairs[a, b] > 0
            earlier, later, a, b = earlier[seen], later[seen], a[seen], b[seen]
            gaps = seconds[later] - seconds[earlier]
            off = np.abs(gaps - profile.mean[a, b]) > zeta * profile.std[a, b] + 1e-9
            found.append((earlier[off], later[off], gaps[off]))
    if found:
        first = np.concatenate([f[0] for f in found])
        second = np.concatenate([f[1] for f in found])
        duration = np.concatenate([f[2] for f in found])
    else:
        first = second = np.zeros(0, dtype=np.int64)
        duration = np.zeros(0, dtype=np.float64)
    order = np.lexsort((second, first))
    first, second, duration = first[order], second[order], duration[order]
    labels = np.array(log.activities, dtype=str) if log.n_activities else np.zeros(0, dtype=str)
    a = row_of[log.activity_codes[first]] if first.shape[0] else np.zeros(0, dtype=np.int64)
    b = row_of[log.activity_codes[second]] if first.shape[0] else np.zeros(0, dtype=np.int64)
    mean, std = profile.mean[a, b], profile.std[a, b]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, (duration - mean) / np.where(std > 0, std, 1.0), np.inf)
        z = np.where((std == 0) & (duration < mean), -np.inf, z)
    return Table(
        {
            "case_id": log.case_ids[log.case_index[first]],
            "source": labels[log.activity_codes[first]] if first.shape[0] else labels[:0],
            "target": labels[log.activity_codes[second]] if first.shape[0] else labels[:0],
            "duration": duration,
            "mean": mean,
            "std": std,
            "z": z,
        },
        units={"duration": SECONDS, "mean": SECONDS, "std": SECONDS},
    )
