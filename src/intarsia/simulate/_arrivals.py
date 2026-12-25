"""Arrival processes: when cases start."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import OptionError
from intarsia.core.rng import Seed, as_rng
from intarsia.core.time import DurationLike, TimestampLike, humanize_duration, parse_timestamp
from intarsia.simulate._dist import Distribution, _normalized, as_distribution, parse_rate

__all__ = ["Arrivals", "Interarrival", "Poisson", "every", "interarrival", "poisson"]

_HOUR = 3600.0
_WEEK = 7 * 86_400.0
_ANCHOR_NS = -3 * 86_400 * 1_000_000_000  # Monday 1969-12-29

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


class Arrivals:
    """Base class of arrival processes.

    An arrival process turns one uniform random number per case into the non-decreasing
    arrival times of the cases. :meth:`sample` draws arrival times directly.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> (
    ...     isinstance(sim.poisson("100/day"), sim.Arrivals),
    ...     isinstance(sim.every("15min"), sim.Arrivals),
    ... )
    (True, True)
    """

    __slots__ = ()

    def times_ns(self, start_ns: int, u: Floats, /) -> Ints:
        """Arrival times in ``int64`` ns for the uniform numbers ``u`` (one per case)."""
        raise NotImplementedError

    def mean_rate(self) -> float:
        """Long-run average number of arrivals per second."""
        raise NotImplementedError

    def scaled(self, factor: float, /) -> Arrivals:
        """Return the process with ``factor`` times as many arrivals per unit of time."""
        raise NotImplementedError

    def sample(
        self, n: int, /, *, start: TimestampLike = "2024-01-01", seed: Seed = None
    ) -> NDArray[np.datetime64]:
        """Draw the arrival times of ``n`` cases that begin to arrive at ``start``."""
        u = as_rng(seed).random(n)
        start_ns = int(parse_timestamp(start).astype(np.int64))
        return self.times_ns(start_ns, u).view("datetime64[ns]")


@lru_cache(maxsize=64)
def _profile(
    hourly: tuple[float, ...] | None, weekdays: tuple[float, ...] | None
) -> tuple[Floats, Floats]:
    """Relative intensity of the 168 hours of the week (mean 1) and its running integral."""
    hours = np.asarray(hourly if hourly is not None else (1.0,) * 24, dtype=np.float64)
    days = np.asarray(weekdays if weekdays is not None else (1.0,) * 7, dtype=np.float64)
    shape = np.outer(days, hours).ravel()
    shape = shape / shape.mean()
    cumulative = np.concatenate(([0.0], np.cumsum(shape * _HOUR)))
    cumulative[-1] = _WEEK
    return shape, cumulative


@dataclass(frozen=True, slots=True, repr=False)
class Poisson(Arrivals):
    """Poisson arrivals, optionally with a daily and weekly pattern. Build with
    :func:`poisson`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.poisson("100/day")
    poisson('100/day')
    >>> log = sim.Process(ia.seq("a", "b"), arrivals=sim.poisson("100/day")).generate(
    ...     end="2024-01-11", seed=1
    ... )
    >>> 80 < log.n_cases / 10 < 120
    True
    """

    rate: float
    hourly: tuple[float, ...] | None = None
    weekdays: tuple[float, ...] | None = None

    def mean_rate(self) -> float:
        return self.rate

    def scaled(self, factor: float, /) -> Arrivals:
        if not factor > 0:
            raise OptionError(
                f"an arrival rate can only be scaled by a positive factor: {factor!r}"
            )
        return Poisson(self.rate * float(factor), self.hourly, self.weekdays)

    def times_ns(self, start_ns: int, u: Floats, /) -> Ints:
        # Unit-rate arrivals, then a change of clock: with a pattern, "busy" hours pass
        # faster on the arrival clock than quiet ones (inversion of the integrated rate).
        effective = np.cumsum(-np.log1p(-u)) / self.rate
        if self.hourly is None and self.weekdays is None:
            plain: Ints = start_ns + np.rint(effective * 1e9).astype(np.int64)
            return plain
        shape, cumulative = _profile(self.hourly, self.weekdays)
        origin = (start_ns - _ANCHOR_NS) / 1e9
        week0, rel0 = divmod(float(origin), _WEEK)
        hour0 = min(int(rel0 // _HOUR), 167)
        begin = cumulative[hour0] + (rel0 - hour0 * _HOUR) * shape[hour0]
        week, rem = np.divmod(begin + effective, _WEEK)
        hour: Ints = np.clip(np.searchsorted(cumulative, rem, side="right") - 1, 0, 167)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside = np.where(shape[hour] > 0, (rem - cumulative[hour]) / shape[hour], 0.0)
        seconds = (week0 + week) * _WEEK + hour * _HOUR + inside
        out: Ints = _ANCHOR_NS + np.rint(seconds * 1e9).astype(np.int64)
        return np.maximum.accumulate(np.maximum(out, start_ns))

    def __repr__(self) -> str:
        per_day = self.rate * 86_400
        text = f"{per_day:g}/day" if per_day >= 1 else f"1/{humanize_duration(1 / self.rate)}"
        extra = "".join(
            f", {name}=[...]"
            for name, value in (("hourly", self.hourly), ("weekdays", self.weekdays))
            if value is not None
        )
        return f"poisson({text!r}{extra})"


@dataclass(frozen=True, slots=True, repr=False)
class Interarrival(Arrivals):
    """Arrivals separated by independent gaps from a distribution. Build with
    :func:`interarrival` or :func:`every`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.interarrival(sim.exponential("5min"))
    interarrival(exponential(mean='5m'))
    >>> sim.every("15min")
    interarrival(constant('15m'))
    """

    gap: Distribution

    def mean_rate(self) -> float:
        mean = self.gap.mean()
        return math.inf if mean == 0 else 1.0 / mean

    def scaled(self, factor: float, /) -> Arrivals:
        if not factor > 0:
            raise OptionError(
                f"an arrival rate can only be scaled by a positive factor: {factor!r}"
            )
        return Interarrival(self.gap.scaled(1.0 / float(factor)))

    def times_ns(self, start_ns: int, u: Floats, /) -> Ints:
        gaps = np.rint(np.maximum(self.gap.quantile(u), 0.0) * 1e9).astype(np.int64)
        out: Ints = start_ns + np.cumsum(gaps)
        return out

    def __repr__(self) -> str:
        return f"interarrival({self.gap!r})"


def _weights(values: Sequence[float] | None, size: int, name: str) -> tuple[float, ...] | None:
    if values is None:
        return None
    items = [float(v) for v in values]
    if len(items) != size:
        raise OptionError(f"{name} needs {size} weights, got {len(items)}")
    return tuple(w * size for w in _normalized(items, f"{name} weights"))


def poisson(
    rate: float | str,
    /,
    *,
    hourly: Sequence[float] | None = None,
    weekdays: Sequence[float] | None = None,
) -> Poisson:
    """Cases arrive independently of each other, at random: a Poisson process.

    Parameters
    ----------
    rate
        Average arrivals per second, or a string such as ``"200/day"`` or ``"3/h"``. With
        a pattern, this stays the average over the whole week.
    hourly
        24 relative weights for the hours of the day (``hourly[9]`` is 09:00 to 10:00).
    weekdays
        7 relative weights for Monday to Sunday. Zeros are allowed (no arrivals then).

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> arrivals = sim.poisson("200/day", weekdays=[1, 1, 1, 1, 1, 0, 0])
    >>> arrivals
    poisson('200/day', weekdays=[...])
    >>> times = arrivals.sample(1000, start="2026-01-05", seed=1)  # a Monday
    >>> int(((times.astype("datetime64[D]").astype(int) + 3) % 7 >= 5).sum())  # on weekends
    0
    """
    return Poisson(
        parse_rate(rate), _weights(hourly, 24, "hourly"), _weights(weekdays, 7, "weekdays")
    )


def interarrival(gap: Distribution | DurationLike, /) -> Interarrival:
    """Cases arrive with independent gaps drawn from a distribution (a renewal process).

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.interarrival(sim.uniform("1min", "3min")).mean_rate()
    0.008333333333333333
    """
    return Interarrival(as_distribution(gap))


def every(gap: DurationLike, /) -> Interarrival:
    """Cases arrive at a fixed interval.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.every("30min").sample(3, start="2026-01-01")
    array(['2026-01-01T00:30:00.000000000', '2026-01-01T01:00:00.000000000',
           '2026-01-01T01:30:00.000000000'], dtype='datetime64[ns]')
    """
    return Interarrival(as_distribution(gap))
