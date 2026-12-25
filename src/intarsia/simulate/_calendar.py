"""Working calendars: weekly patterns of working time."""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.errors import OptionError, ParseError, PieceError
from intarsia.core.time import DurationLike, parse_duration, to_datetime64

__all__ = ["Calendar", "business_hours", "calendar"]

_DAY = 86_400
_WEEK = 7 * _DAY
_NS = 1_000_000_000
_WEEK_NS = _WEEK * _NS
_ANCHOR_NS = -3 * _DAY * _NS  # Monday 1969-12-29: 1970-01-01 was a Thursday
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

Ints = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _Tables:
    starts: Ints  # start of each working interval, ns since Monday 00:00
    before: Ints  # working ns of the week before each interval
    until: Ints  # working ns of the week up to the end of each interval
    total: int  # working ns per week
    starts_list: list[int]
    before_list: list[int]
    until_list: list[int]


@lru_cache(maxsize=256)
def _tables(intervals: tuple[tuple[int, int], ...]) -> _Tables:
    starts = np.array([a for a, _ in intervals], dtype=np.int64) * _NS
    lengths = np.array([b - a for a, b in intervals], dtype=np.int64) * _NS
    until = np.cumsum(lengths)
    before = until - lengths
    return _Tables(
        starts, before, until, int(until[-1]), starts.tolist(), before.tolist(), until.tolist()
    )


@dataclass(frozen=True, slots=True, repr=False)
class Calendar:
    """A weekly pattern of working time.

    Work that follows a calendar starts at the next working moment and pauses outside
    working time, so its completion is found by counting working seconds only. Timestamps
    are read as the wall-clock time of the place of work (intarsia timestamps are naive).

    Build with :func:`business_hours` or :func:`calendar`.

    Attributes
    ----------
    intervals
        Working intervals as ``(start, end)`` in seconds since Monday 00:00, sorted and
        non-overlapping.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> office = sim.business_hours("09:00", "18:00")
    >>> office
    Calendar(mon-fri 09:00-18:00)
    >>> str(office.next_working("2026-01-03 12:00"))  # a Saturday
    '2026-01-05T09:00:00.000000000'
    >>> str(office.add("2026-01-02 17:00", "3h"))  # Friday: one hour left, the rest on Monday
    '2026-01-05T11:00:00.000000000'
    >>> office.hours_per_week
    45.0
    """

    intervals: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        merged: list[tuple[int, int]] = []
        for start, end in sorted((int(a), int(b)) for a, b in self.intervals):
            if not 0 <= start < end <= _WEEK:
                raise OptionError(f"a working interval must lie inside the week, got {start, end}")
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        if not merged:
            raise OptionError("a calendar needs at least one working interval")
        object.__setattr__(self, "intervals", tuple(merged))

    # ------------------------------------------------------------------ public

    @property
    def hours_per_week(self) -> float:
        """Working hours in a week."""
        return sum(b - a for a, b in self.intervals) / 3600.0

    def is_working(self, timestamps: Any, /) -> Any:
        """Whether each timestamp lies inside working time (interval ends excluded)."""
        ns, scalar = _as_ns(timestamps)
        tables = _tables(self.intervals)
        rel = (ns - _ANCHOR_NS) % _WEEK_NS
        k = np.searchsorted(tables.starts, rel, side="right") - 1
        length = (tables.until - tables.before)[np.maximum(k, 0)]
        inside = (k >= 0) & (rel - tables.starts[np.maximum(k, 0)] < length)
        return bool(inside[0]) if scalar else inside

    def next_working(self, timestamps: Any, /) -> Any:
        """Return each timestamp, moved forward to the next working moment if needed."""
        ns, scalar = _as_ns(timestamps)
        out = self.next_ns(ns).view("datetime64[ns]")
        return out[0] if scalar else out

    def add(self, timestamps: Any, duration: DurationLike | NDArray[np.float64], /) -> Any:
        """Return when work of ``duration`` (seconds of working time) that becomes
        available at ``timestamps`` is completed.
        """
        ns, scalar = _as_ns(timestamps)
        if isinstance(duration, np.ndarray):
            work = np.rint(duration * 1e9).astype(np.int64)
        else:
            work = np.full(ns.shape, round(parse_duration(duration) * 1e9), dtype=np.int64)
        if bool((work < 0).any()):
            raise OptionError("a calendar cannot add a negative duration")
        out = self.add_ns(self.next_ns(ns), work).view("datetime64[ns]")
        return out[0] if scalar else out

    def working_time(self, start: Any, end: Any, /) -> Any:
        """Seconds of working time between ``start`` and ``end``."""
        a, scalar_a = _as_ns(start)
        b, scalar_b = _as_ns(end)
        out = (self._work_at(b) - self._work_at(a)) / 1e9
        return float(out[0]) if scalar_a and scalar_b else out

    # ------------------------------------------------------------------ int64 ns arrays

    def _work_at(self, ns: Ints) -> Ints:
        """Working ns elapsed between the anchor Monday and each timestamp."""
        tables = _tables(self.intervals)
        week, rel = np.divmod(ns - _ANCHOR_NS, _WEEK_NS)
        k = np.searchsorted(tables.starts, rel, side="right") - 1
        safe = np.maximum(k, 0)
        inside = np.clip(rel - tables.starts[safe], 0, (tables.until - tables.before)[safe])
        done = np.where(k >= 0, tables.before[safe] + inside, 0)
        out: Ints = week * tables.total + done
        return out

    def _at_work(self, work: Ints, *, completion: bool) -> Ints:
        """Inverse of :meth:`_work_at`: the earliest (``completion``) or latest moment at
        which that much work has been done.
        """
        tables = _tables(self.intervals)
        week, rem = np.divmod(work, tables.total)
        if completion:
            wrap = rem == 0
            week = week - wrap
            rem = np.where(wrap, tables.total, rem)
            k = np.searchsorted(tables.until, rem, side="left")
        else:
            k = np.searchsorted(tables.until, rem, side="right")
        out: Ints = _ANCHOR_NS + week * _WEEK_NS + tables.starts[k] + (rem - tables.before[k])
        return out

    def next_ns(self, ns: Ints, /) -> Ints:
        """:meth:`next_working` on ``int64`` nanoseconds."""
        return self._at_work(self._work_at(ns), completion=False)

    def add_ns(self, start: Ints, work: Ints, /) -> Ints:
        """Completion of ``work`` ns that starts at the working moments ``start``."""
        end = self._at_work(self._work_at(start) + work, completion=True)
        return np.where(work > 0, end, start)

    # ------------------------------------------------------------------ scalars (event loop)

    def _work1(self, ns: int) -> int:
        tables = _tables(self.intervals)
        week, rel = divmod(ns - _ANCHOR_NS, _WEEK_NS)
        k = bisect.bisect_right(tables.starts_list, rel) - 1
        if k < 0:
            return week * tables.total
        length = tables.until_list[k] - tables.before_list[k]
        return (
            week * tables.total + tables.before_list[k] + min(rel - tables.starts_list[k], length)
        )

    def next1(self, ns: int, /) -> int:
        """:meth:`next_working` for one ``int`` of nanoseconds."""
        tables = _tables(self.intervals)
        week, rem = divmod(self._work1(ns), tables.total)
        k = bisect.bisect_right(tables.until_list, rem)
        return _ANCHOR_NS + week * _WEEK_NS + tables.starts_list[k] + rem - tables.before_list[k]

    def add1(self, start: int, work: int, /) -> int:
        """Completion of ``work`` ns that starts at the working moment ``start``."""
        if work <= 0:
            return start
        tables = _tables(self.intervals)
        week, rem = divmod(self._work1(start) + work, tables.total)
        if rem == 0:
            week, rem = week - 1, tables.total
        k = bisect.bisect_left(tables.until_list, rem)
        return _ANCHOR_NS + week * _WEEK_NS + tables.starts_list[k] + rem - tables.before_list[k]

    def __repr__(self) -> str:
        per_day: dict[int, list[str]] = {}
        for start, end in self.intervals:
            day, begin = divmod(start, _DAY)
            stop = end - day * _DAY
            stop = stop - _DAY if stop > _DAY else stop  # a shift past midnight
            per_day.setdefault(day, []).append(f"{_clock(begin)}-{_clock(stop)}")
        groups: list[tuple[list[int], str]] = []
        for day in sorted(per_day):
            text = ", ".join(per_day[day])
            if groups and groups[-1][1] == text and groups[-1][0][-1] == day - 1:
                groups[-1][0].append(day)
            else:
                groups.append(([day], text))
        shown = "; ".join(
            (_DAYS[days[0]] if len(days) == 1 else f"{_DAYS[days[0]]}-{_DAYS[days[-1]]}")
            + " "
            + text
            for days, text in groups
        )
        return f"Calendar({shown})"


def _clock(seconds: int) -> str:
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}" + (f":{secs:02d}" if secs else "")


def _as_ns(timestamps: Any) -> tuple[Ints, bool]:
    scalar = np.ndim(timestamps) == 0
    values = to_datetime64([timestamps] if scalar else timestamps)
    if bool(np.isnat(values).any()):
        raise OptionError("a calendar cannot work with missing timestamps (NaT)")
    return values.view(np.int64), scalar


def _time_of_day(text: str) -> int:
    parts = text.strip().split(":")
    try:
        numbers = [int(p) for p in parts]
        if not 1 <= len(numbers) <= 3:
            raise ValueError
        hours, minutes, seconds = [*numbers, 0, 0][:3]
        total = hours * 3600 + minutes * 60 + seconds
        if not (0 <= minutes < 60 and 0 <= seconds < 60 and 0 <= total <= _DAY):
            raise ValueError
    except ValueError:
        raise ParseError(
            f"cannot parse time of day {text!r}: expected 'HH:MM' such as '09:00' or '17:30'"
        ) from None
    return total


def _day_list(spec: str | int | Sequence[str | int]) -> list[int]:
    if isinstance(spec, int):
        items: list[str | int] = [spec]
    elif isinstance(spec, str):
        items = list(spec.replace(" ", "").lower().split(","))
    else:
        items = list(spec)
    out: list[int] = []
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            if not 0 <= item < 7:
                raise ParseError(f"weekday numbers run from 0 (Monday) to 6, got {item!r}")
            out.append(item)
            continue
        text = str(item).strip().lower()
        if text in ("daily", "all", "everyday", "mon-sun"):
            out.extend(range(7))
            continue
        first, dash, last = text.partition("-")
        try:
            a = _DAYS.index(first[:3])
            b = _DAYS.index(last[:3]) if dash else a
        except ValueError:
            raise ParseError(
                f"cannot parse weekdays {item!r}: expected 'mon', 'mon-fri', 'sat,sun' or 'daily'"
            ) from None
        out.extend(range(a, b + 1) if a <= b else [*range(a, 7), *range(b + 1)])
    return out


def _span(day: int, start: int, end: int) -> list[tuple[int, int]]:
    """Intervals of one shift; a shift that ends before it starts runs past midnight."""
    if end > start:
        return [(day * _DAY + start, day * _DAY + end)]
    if end == start:
        raise OptionError("a working interval cannot be empty")
    following = (day + 1) % 7
    out = [(day * _DAY + start, (day + 1) * _DAY)]
    if end > 0:
        out.append((following * _DAY, following * _DAY + end))
    return out


def calendar(hours: Mapping[str | int, str | Sequence[str]], /) -> Calendar:
    """Build a weekly calendar from working hours per weekday.

    Parameters
    ----------
    hours
        ``{days: times}``. Days are ``"mon"``, ``"mon-fri"``, ``"sat,sun"``, ``"daily"``
        or a weekday number (0 is Monday). Times are ``"09:00-18:00"``, several intervals
        separated by commas (``"09:00-12:00, 13:00-18:00"``) or a list of such strings.
        An interval that ends before it starts runs past midnight (``"22:00-06:00"``).

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.calendar({"mon-fri": "09:00-12:00, 13:00-18:00", "sat": "10:00-14:00"})
    Calendar(mon-fri 09:00-12:00, 13:00-18:00; sat 10:00-14:00)
    """
    example = "{'mon-fri': '09:00-17:00'}"
    if not isinstance(hours, Mapping):
        shown = repr(hours) if len(repr(hours)) <= 40 else repr(hours)[:37] + "..."
        raise PieceError(
            f"calendar() takes a mapping of days to working hours such as {example}, got "
            f"{type(hours).__name__} {shown}. For the same hours on every working day there "
            "is also business_hours('09:00', '17:00')."
        )
    intervals: list[tuple[int, int]] = []
    for days, times in hours.items():
        if isinstance(times, str):
            pieces = times.split(",")
        elif isinstance(times, Sequence) and all(isinstance(t, str) for t in times):
            pieces = list(times)
        else:
            raise PieceError(
                f"the working hours of {days!r} must be a string such as '09:00-17:00' or a "
                f"list of such strings, got {type(times).__name__} {times!r}"
            )
        for piece in pieces:
            for part in piece.split(","):
                begin, dash, stop = part.partition("-")
                if not dash:
                    raise ParseError(f"cannot parse working hours {part!r}: expected 'HH:MM-HH:MM'")
                for day in _day_list(days):
                    intervals.extend(_span(day, _time_of_day(begin), _time_of_day(stop)))
    return Calendar(tuple(intervals))


def business_hours(
    start: str = "09:00",
    end: str = "18:00",
    /,
    *,
    days: str | Sequence[str | int] = "mon-fri",
    lunch: str | None = None,
) -> Calendar:
    """Build a calendar with the same working hours on every working day.

    Parameters
    ----------
    start, end
        Daily working hours as ``"HH:MM"``.
    days
        Working days: ``"mon-fri"`` (default), ``"mon-sat"``, ``"daily"``, a list, ...
    lunch
        An optional break, e.g. ``"12:00-13:00"``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.business_hours("08:00", "17:00", lunch="12:00-13:00").hours_per_week
    40.0
    """
    if lunch is None:
        times = f"{start}-{end}"
    else:
        off, dash, back = lunch.partition("-")
        if not dash:
            raise ParseError(f"cannot parse lunch break {lunch!r}: expected 'HH:MM-HH:MM'")
        times = f"{start}-{off}, {back}-{end}"
    key = (
        days
        if isinstance(days, str)
        else ",".join(_DAYS[d] if isinstance(d, int) else str(d) for d in days)
    )
    return calendar({key: times})
