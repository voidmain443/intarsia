"""``evaluate``: how close is a simulated log to a real one?"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import EmptyLogError, PieceError
from intarsia.core.log import EventLog
from intarsia.core.table import COUNT, SECONDS, SHARE, Table, unit_from

__all__ = ["evaluate"]

Floats = NDArray[np.float64]


# metric -> (what the numbers in ``real`` and ``simulated`` are, their unit)
_SUMMARY = {
    "variants": ("distinct variants", COUNT),
    "directly_follows": ("distinct pairs", COUNT),
    "activities": ("distinct activities", COUNT),
    "case_length": ("mean events per case", COUNT),
    "case_duration": ("median", SECONDS),
    "interarrival": ("mean gap", SECONDS),
    "arrival_hour": ("starts 09:00-17:00", SHARE),
    "arrival_weekday": ("starts on Sat/Sun", SHARE),
}


def _total_variation(a: dict[Any, float], b: dict[Any, float]) -> float:
    """Half the L1 distance between two frequency tables, each normalized to 1."""
    sum_a, sum_b = math.fsum(a.values()), math.fsum(b.values())
    if sum_a == 0 or sum_b == 0:
        return float("nan")
    # fsum is exactly rounded, so neither the order of the keys nor the Python version
    # (the built-in sum compensates its error only from 3.12 on) can move the last digit
    keys = [*a, *(k for k in b if k not in a)]
    return 0.5 * math.fsum(abs(a.get(k, 0.0) / sum_a - b.get(k, 0.0) / sum_b) for k in keys)


def _kolmogorov(a: Floats, b: Floats) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two ECDFs."""
    if a.size == 0 or b.size == 0:
        return float("nan")
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate((a, b))
    gap = (
        np.searchsorted(a, grid, side="right") / a.size
        - np.searchsorted(b, grid, side="right") / b.size
    )
    return float(np.max(np.abs(gap)))


def _follows(log: EventLog) -> dict[Any, float]:
    """Directly-follows frequencies, with the starts and ends of cases."""
    n = log.n_activities
    codes = log.activity_codes.astype(np.int64)
    same = log.case_index[1:] == log.case_index[:-1]
    acts = log.activities
    out: dict[Any, float] = {}
    pairs, counts = np.unique((codes[:-1] * n + codes[1:])[same], return_counts=True)
    for pair, count in zip(pairs.tolist(), counts.tolist(), strict=True):
        out[acts[pair // n], acts[pair % n]] = float(count)
    for where, mark in ((log.offsets[:-1], "start"), (log.offsets[1:] - 1, "end")):
        for code, count in enumerate(np.bincount(codes[where], minlength=n).tolist()):
            if count:
                out[mark, acts[code]] = float(count)
    return out


def _begins(log: EventLog) -> NDArray[np.int64]:
    """Sorted moments (ns) at which the cases began."""
    ts = log.timestamps.view(np.int64)
    begin = ts
    if log.has_start_timestamps:
        raw = log.start_timestamps
        begin = np.where(np.isnat(raw), ts, np.minimum(raw.view(np.int64), ts))
    first: NDArray[np.int64] = np.sort(np.minimum.reduceat(begin, log.offsets[:-1]))
    return first


def _histogram(values: NDArray[np.int64], size: int) -> dict[Any, float]:
    return dict(enumerate(np.bincount(values, minlength=size).astype(np.float64).tolist()))


def evaluate(real: EventLog, simulated: EventLog, /) -> Table:
    """Compare a simulated log with a real one and return a table of distances.

    This judges a *simulation*. To score a predictive model use
    :func:`intarsia.predict.evaluate`.

    Every row is a distance between ``0`` (indistinguishable in this respect) and ``1``
    (nothing in common). The distance compares two whole distributions; next to it,
    ``real`` and ``simulated`` hold one number of each log that a person can check,
    named in ``summary``:

    ====================  ======================================  =====================
    metric                the distance compares                   ``real``, ``simulated``
    ====================  ======================================  =====================
    ``variants``          the variant distributions (TV)          distinct variants
    ``directly_follows``  the frequencies of directly-follows     distinct pairs
                          pairs, case starts and ends included
                          (TV)
    ``activities``        the activity frequencies (TV)           distinct activities
    ``case_length``       the events per case (KS)                mean events per case
    ``case_duration``     the case durations (KS)                 median case duration
    ``interarrival``      the gaps between case starts (KS)       mean gap
    ``arrival_hour``      the hours of day at which cases start   share of the cases
                          (TV, 24 hours)                          that start between
                                                                  09:00 and 17:00
    ``arrival_weekday``   the weekdays on which cases start       share of the cases
                          (TV, 7 days)                            that start on a
                                                                  Saturday or Sunday
    ====================  ======================================  =====================

    The two arrival rows show a share and not "the busiest hour": the peak of a flat
    histogram is an accident, and an hour or weekday printed as a number cannot be read.
    Timestamps are taken as they are stored (naive UTC).

    The total variation distance (TV) is the share of probability mass that would have to
    move to turn one distribution into the other; the Kolmogorov-Smirnov distance (KS) is the
    largest difference between the two cumulative distributions. The time rows need
    timestamps in both logs.

    Distances are never exactly zero between two finite samples. To see what "as good as
    it gets" looks like, compare two logs generated by the same process with different
    seeds; with many distinct variants the ``variants`` row in particular stays well
    above zero.

    Parameters
    ----------
    real, simulated
        The two logs. The order does not matter for the distances.

    Returns
    -------
    Table
        One row per metric with the columns ``metric``, ``distance``, ``summary`` (what
        the next two numbers are), ``real``, ``simulated`` and ``unit`` (``"count"``,
        ``"seconds"`` or ``"share"``). ``real`` and ``simulated`` are displayed in the
        unit of their row (``6d 17h``, ``28.6%``); the values stay plain numbers, with
        durations in seconds and shares between 0 and 1.

    See Also
    --------
    intarsia.predict.evaluate : Score a predictive model on a log.
    fit : Learn the process that is then simulated and compared here.

    Raises
    ------
    EmptyLogError
        If one of the logs is empty.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> real = ia.datasets.simple("L4")  # acd*45, bcd*42, ace*38, bce*22
    >>> twin = sim.fit(real)
    >>> sim.evaluate(real, twin.generate(20_000, seed=1)).select("metric", "distance")
    metric               distance
    variants            0.0569677
    directly_follows   0.00108044
    activities        0.000720295
    case_length                 0
    [4 rows × 2 columns]
    """
    for name, log in (("real", real), ("simulated", simulated)):
        if not isinstance(log, EventLog):
            raise PieceError(f"{name} must be an EventLog, got {type(log).__name__}")
        if log.n_cases == 0:
            raise EmptyLogError(f"the {name} log is empty, so there is nothing to compare")
    rows: list[tuple[str, float, float, float]] = []
    variants = [{k: float(v) for k, v in log.to_variants().items()} for log in (real, simulated)]
    rows.append(
        ("variants", _total_variation(*variants), float(len(variants[0])), float(len(variants[1])))
    )
    follows = [_follows(log) for log in (real, simulated)]
    rows.append(
        (
            "directly_follows",
            _total_variation(*follows),
            float(len(follows[0])),
            float(len(follows[1])),
        )
    )
    activity = [
        dict(
            zip(
                log.activities, np.bincount(log.activity_codes).astype(float).tolist(), strict=False
            )
        )
        for log in (real, simulated)
    ]
    rows.append(
        (
            "activities",
            _total_variation(*activity),
            float(real.n_activities),
            float(simulated.n_activities),
        )
    )
    lengths = [log.case_lengths.astype(np.float64) for log in (real, simulated)]
    rows.append(
        ("case_length", _kolmogorov(*lengths), float(lengths[0].mean()), float(lengths[1].mean()))
    )
    if real.has_timestamps and simulated.has_timestamps:
        spans = [log.case_durations() for log in (real, simulated)]
        rows.append(
            (
                "case_duration",
                _kolmogorov(*spans),
                float(np.median(spans[0])),
                float(np.median(spans[1])),
            )
        )
        begins = [_begins(log) for log in (real, simulated)]
        gaps = [np.diff(b) / 1e9 for b in begins]
        rows.append(
            (
                "interarrival",
                _kolmogorov(*gaps),
                *(float(g.mean()) if g.size else float("nan") for g in gaps),
            )  # type: ignore[arg-type]
        )
        hours = [(b // (3600 * 10**9)) % 24 for b in begins]
        days = [(b // (86_400 * 10**9) + 3) % 7 for b in begins]
        # The distance compares the whole histograms. Next to it stands one share that a
        # person can read: the busiest hour or weekday as a number says very little.
        for label, parts, size, inside in (
            ("arrival_hour", hours, 24, range(9, 17)),
            ("arrival_weekday", days, 7, (5, 6)),
        ):
            tables = [_histogram(p, size) for p in parts]
            rows.append(
                (
                    label,
                    _total_variation(*tables),
                    *(float(np.isin(p, inside).mean()) if p.size else float("nan") for p in parts),
                )  # type: ignore[arg-type]
            )
    table = Table(
        {
            "metric": [r[0] for r in rows],
            "distance": np.array([r[1] for r in rows], dtype=np.float64),
            "summary": [_SUMMARY[r[0]][0] for r in rows],
            "real": np.array([r[2] for r in rows], dtype=np.float64),
            "simulated": np.array([r[3] for r in rows], dtype=np.float64),
            "unit": [_SUMMARY[r[0]][1] for r in rows],
        }
    )
    return table.with_units(real=unit_from("unit"), simulated=unit_from("unit"))
