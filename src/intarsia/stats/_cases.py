"""Statistics per case."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import COUNT, SECONDS, EventLog, PieceError, Table, option_error, piece
from intarsia.stats.toolkit import case_bounds, read_only, result_table

__all__ = ["case_durations", "case_lengths", "case_table", "duration_quantiles", "length_quantiles"]

QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
_OWN_UNITS = {"duration": SECONDS, "length": COUNT}


@piece
def case_table(log: EventLog, /) -> Table:
    """Build a table with one row per case, ready for a dataframe or a regression.

    Returns
    -------
    Table
        ``case_id``, then ``start``, ``end``, ``duration`` (seconds) when the log has
        timestamps, then ``length`` (events), ``variant_index`` (row of
        :func:`variants`), then every case attribute. An attribute whose name is taken by
        one of these columns appears as ``"<name>_attr"``. Rows follow the canonical case
        order, so they align with every per-case array of the log.

    Notes
    -----
    With a start-timestamp role a case starts at the earliest start timestamp of any of its
    events, which need not be the one recorded first.

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.datasets.request_handling()
    >>> ia.stats.case_table(log).select("case_id", "end", "length", "tier").head(2)
    case_id  end                  length  tier
          1  2024-03-05 14:05:00       5  standard
          2  2024-03-06 09:10:00       5  standard
    [2 rows × 4 columns]
    """
    data: dict[str, Any] = {"case_id": log.case_ids}
    if log.has_timestamps:
        data["start"], data["end"] = case_bounds(log, "case_table()")
        data["duration"] = log.case_durations()
    data["length"] = log.case_lengths
    data["variant_index"] = log.variant_index
    for name in log.case_columns:
        column = name
        while column in data:
            column += "_attr"
        data[column] = log.case_attr(name)
    # Attributes keep their own names and get no unit: only the user knows what they hold.
    return Table(data, units={n: u for n, u in _OWN_UNITS.items() if n in data})


@piece
def case_durations(log: EventLog, /) -> NDArray[np.float64]:
    """Return the duration of every case in seconds, in canonical case order.

    The piece form of :meth:`EventLog.case_durations`. The array is read-only; copy it to
    change it.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.case_durations(ia.EventLog.from_text("abc, ab", start="2024-01-01", step="1min"))
    array([120.,  60.])
    """
    return read_only(log.case_durations())


@piece
def case_lengths(log: EventLog, /) -> NDArray[np.int64]:
    """Return the number of events of every case, in canonical case order (read-only).

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.case_lengths(ia.EventLog.from_text("abc, ab"))
    array([3, 2])
    """
    return log.case_lengths


def _quantiles(values: NDArray[Any], q: Sequence[float], name: str) -> Table:
    try:
        points = np.asarray(q, dtype=np.float64)
    except (TypeError, ValueError):
        raise PieceError(f"option `q` must be a sequence of numbers, got {q!r}") from None
    if points.ndim != 1 or not ((points >= 0) & (points <= 1)).all():
        raise option_error("q", q, "a sequence of numbers between 0 and 1")
    found = np.quantile(values, points) if values.shape[0] else np.full(points.shape[0], np.nan)
    return result_table({"quantile": points, name: np.asarray(found, dtype=np.float64)})


@piece
def duration_quantiles(log: EventLog, /, *, q: Sequence[float] = QUANTILES) -> Table:
    """Compute quantiles of the case duration.

    Parameters
    ----------
    q
        Quantiles between 0 and 1, interpolated linearly.

    Returns
    -------
    Table
        ``quantile`` and ``duration`` (seconds; ``nan`` for an empty log).

    Examples
    --------
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("a, ab, abc", start="2024-01-01", step="1min")
    >>> ia.stats.duration_quantiles(log, q=[0.5, 1]).to_dict()
    {'quantile': [0.5, 1.0], 'duration': [60.0, 120.0]}
    """
    return _quantiles(log.case_durations(), q, "duration")


@piece
def length_quantiles(log: EventLog, /, *, q: Sequence[float] = QUANTILES) -> Table:
    """Compute quantiles of the number of events per case.

    Parameters
    ----------
    q
        Quantiles between 0 and 1, interpolated linearly.

    Returns
    -------
    Table
        ``quantile`` and ``length`` (``nan`` for an empty log).

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.stats.length_quantiles(ia.EventLog.from_text("a, ab, abc"), q=[0.5, 1]).to_dict()
    {'quantile': [0.5, 1.0], 'length': [2.0, 3.0]}
    """
    return _quantiles(log.case_lengths, q, "length")
