"""Time utilities: durations as float seconds, timestamps as ``datetime64[ns]``.

Two conventions hold everywhere in intarsia:

* a **duration** is a ``float`` number of seconds (arrays: ``float64``);
* a **timestamp** is a timezone-naive ``numpy.datetime64[ns]`` in UTC.
"""

from __future__ import annotations

import datetime as _dt
import re
import warnings
from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core._arrays import object_array as _object_array
from intarsia.core._arrays import plain_scalars as _plain_scalars
from intarsia.core._arrays import unmasked as _unmasked
from intarsia.core._factorize import is_missing as _is_missing
from intarsia.core.errors import ParseError, PieceError, SchemaError

__all__ = [
    "DurationLike",
    "TimestampLike",
    "humanize_duration",
    "parse_duration",
    "parse_timestamp",
    "to_datetime64",
    "to_seconds",
]

DurationLike: TypeAlias = float | int | str | _dt.timedelta | np.timedelta64
"""Seconds as a number, a string such as ``"30min"``, or a timedelta."""

TimestampLike: TypeAlias = str | _dt.datetime | _dt.date | np.datetime64
"""A single point in time: ISO-8601 string, ``datetime`` or ``datetime64``."""

_UNIT_SECONDS: dict[str, float] = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "w": 604800.0,
    "wk": 604800.0,
    "week": 604800.0,
    "weeks": 604800.0,
    "y": 31557600.0,
    "yr": 31557600.0,
    "yrs": 31557600.0,
    "year": 31557600.0,
    "years": 31557600.0,
}
_YEAR = 31_557_600
"""Seconds in a year as intarsia counts it: a Julian year of 365.25 days."""
_WEEK = 604_800
_DURATION_PART = re.compile(r"\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([A-Za-zµ]+)\s*")
_EPOCH_UNITS: dict[str, int] = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_NAT = np.datetime64("NaT", "ns")
_NS_MAX = 2**63 - 1  # largest datetime64[ns]; the smallest int64 is NaT
_NS_SPAN = "1677-09-21 to 2262-04-11"
_NS_DTYPE = np.dtype("datetime64[ns]")
# Bounds one second inside the representable span, so they are exact in every precision
# from seconds down. Coarser precisions truncate them inwards, which is the safe side.
_NS_LOW = np.datetime64("1677-09-21T00:12:44", "s")
_NS_HIGH = np.datetime64("2262-04-11T23:47:16", "s")
_UTC = _dt.UTC
_EPOCH = _dt.datetime(1970, 1, 1)


def parse_duration(value: DurationLike, /) -> float:
    """Convert a duration to float seconds.

    Parameters
    ----------
    value
        A number (already seconds), a ``timedelta`` / ``timedelta64``, or a string made
        of ``<number><unit>`` parts: ``"30min"``, ``"2h"``, ``"1.5d"``, ``"1h 30m"``,
        ``"500ms"``. Units: ``ns us ms s m|min h d w y`` and their long forms
        (``sec``, ``minutes``, ``hours``, ``days``, ``weeks``, ``years``). A year is a
        Julian year of 365.25 days. A leading ``-`` negates the whole duration.

    Returns
    -------
    float
        Seconds.

    Raises
    ------
    ParseError
        If a string cannot be understood.

    Examples
    --------
    >>> from intarsia.core import parse_duration
    >>> parse_duration("30min"), parse_duration("2h"), parse_duration("1d 12h")
    (1800.0, 7200.0, 129600.0)
    >>> parse_duration(90), parse_duration("-500ms")
    (90.0, -0.5)
    """
    if isinstance(value, bool):
        raise PieceError("a duration cannot be a bool")
    if isinstance(value, np.timedelta64):  # before the number check: it subclasses np.integer
        return float(value.astype("timedelta64[ns]").astype(np.int64)) / 1e9
    if isinstance(value, _dt.timedelta):
        return value.total_seconds()
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    if not isinstance(value, str):
        raise PieceError(f"cannot interpret {type(value).__name__} as a duration")
    text = value.strip()
    sign = 1.0
    if text.startswith(("-", "+")):
        sign = -1.0 if text[0] == "-" else 1.0
        text = text[1:]
    total = 0.0
    pos = 0
    while pos < len(text):
        match = _DURATION_PART.match(text, pos)
        unit = match.group(2) if match else ""
        factor = _UNIT_SECONDS.get(unit) or _UNIT_SECONDS.get(unit.lower())
        if match is None or factor is None:
            raise ParseError(
                f"cannot parse duration {value!r}: expected parts like '30min', '2h', "
                "'1d 12h' or '500ms' (units: ns, us, ms, s, min, h, d, w, y)"
            )
        total += float(match.group(1)) * factor
        pos = match.end()
    if pos == 0:
        raise ParseError(f"cannot parse duration {value!r}: it is empty")
    return sign * total


def humanize_duration(seconds: float, /) -> str:
    """Render seconds as a short human-readable duration.

    Shows the two most significant units, rounded: ``"2d 3h"``, ``"1h 5m"``, ``"45s"``,
    ``"350ms"``. ``nan`` renders as ``"–"``.

    The units are ``y w d h m s ms µs ns``. Weeks appear from 60 days up and years from
    one year up, followed by weeks: ``"19y 49w"``. A **year** is a Julian year of exactly
    365.25 days (31,557,600 seconds), the same year :func:`parse_duration` reads, so
    calendar anniversaries are off by up to a day and ``"1y"`` is slightly more than
    52 weeks.

    Examples
    --------
    >>> from intarsia.core import humanize_duration
    >>> [humanize_duration(s) for s in (183600, 3900, 45, 0.35, 0)]
    ['2d 3h', '1h 5m', '45s', '350ms', '0s']
    >>> humanize_duration(-90), humanize_duration(float("nan"))
    ('-1m 30s', '–')
    >>> humanize_duration(629_000_000), humanize_duration(365.25 * 86400)
    ('19y 49w', '1y')
    """
    value = float(seconds)
    if value != value:
        return "–"
    if value in (float("inf"), float("-inf")):
        return "∞" if value > 0 else "-∞"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value < 59.5:
        if value == 0:
            return "0s"
        if value >= 1:
            return (
                f"{sign}{value:.3g}s"
                if value < 10 and value != int(value)
                else f"{sign}{value:.0f}s"
            )
        for unit, scale in (("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
            if value >= scale or unit == "ns":
                return f"{sign}{value / scale:.3g}{unit}"
    if value >= _YEAR:
        years = int(value // _YEAR)
        # At most 52, since a year is 52.18 weeks; clamped for floats too large to resolve.
        weeks = min(52, max(0, round((value - years * _YEAR) / _WEEK)))
        return f"{sign}{years:,}y".replace(",", "") + (f" {weeks}w" if weeks else "")
    ladder = (("w", 604800), ("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
    for i, (unit, scale) in enumerate(ladder[:-1]):
        if unit == "w" and value < 60 * 86400:
            continue  # weeks only for long spans; days read better below ~2 months
        next_unit, next_scale = ladder[i + 1]
        total_next = round(value / next_scale)  # round at the resolution we show
        major, minor = divmod(total_next, scale // next_scale)
        if major >= 1:
            return f"{sign}{major}{unit}" + (f" {minor}{next_unit}" if minor else "")
    return f"{sign}{value:.0f}s"  # pragma: no cover - unreachable


def to_seconds(delta: NDArray[np.timedelta64], /) -> NDArray[np.float64]:
    """Convert a ``timedelta64`` array to float seconds (``NaT`` becomes ``nan``).

    Examples
    --------
    >>> import numpy as np
    >>> from intarsia.core import to_seconds
    >>> ts = np.array(["2024-01-01T10:00", "2024-01-01T10:30"], dtype="datetime64[ns]")
    >>> to_seconds(np.diff(ts))
    array([1800.])
    """
    arr = np.asarray(delta)
    if arr.dtype.kind != "m":
        raise PieceError(f"expected a timedelta64 array, got dtype {arr.dtype}")
    ns = arr.astype("timedelta64[ns]")
    out = ns.astype(np.int64).astype(np.float64) / 1e9
    out[np.isnat(ns)] = np.nan
    return out


def parse_timestamp(value: TimestampLike, /) -> np.datetime64:
    """Convert one timestamp to a naive UTC ``datetime64[ns]`` scalar.

    Examples
    --------
    >>> from intarsia.core import parse_timestamp
    >>> str(parse_timestamp("2024-01-01T09:00:00+09:00"))
    '2024-01-01T00:00:00.000000000'
    """
    out = to_datetime64([value])
    result: np.datetime64 = out[0]
    return result


def to_datetime64(values: Any, /, *, unit: str | None = None) -> NDArray[np.datetime64]:
    """Convert timestamps of any supported kind to a naive UTC ``datetime64[ns]`` array.

    Parameters
    ----------
    values
        One-dimensional array-like of

        * ``numpy.datetime64`` (any precision),
        * ``datetime.datetime`` / ``datetime.date`` (timezone-aware values are converted
          to UTC, naive ones are taken as they are),
        * ISO-8601 strings, with or without a UTC offset (``"2024-01-01 10:00:00"``,
          ``"2024-01-01T10:00:00.123+09:00"``, ``"...Z"``),
        * epoch numbers, which require ``unit``.

        ``None``, ``nan``, ``NaT`` and empty strings become ``NaT``.
    unit
        Unit of epoch numbers: ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.

    Returns
    -------
    numpy.ndarray
        ``datetime64[ns]`` array (a new array, never a view of the input).

    Raises
    ------
    SchemaError
        If values cannot be parsed, numbers are given without ``unit``, or a value lies
        outside the range ``datetime64[ns]`` can represent (years 1677 to 2262). For
        epoch numbers this almost always means the wrong ``unit``, and the message names
        the one that fits.

    Examples
    --------
    >>> from intarsia.core import to_datetime64
    >>> to_datetime64(["2024-01-01T09:00:00+09:00", "2024-01-01 00:00:01", None])
    array(['2024-01-01T00:00:00.000000000', '2024-01-01T00:00:01.000000000',
                                     'NaT'], dtype='datetime64[ns]')
    >>> to_datetime64([1704067200, 1704067260], unit="s")
    array(['2024-01-01T00:00:00.000000000', '2024-01-01T00:01:00.000000000'],
          dtype='datetime64[ns]')
    """
    if unit is not None and unit not in _EPOCH_UNITS:
        raise SchemaError(f"unit must be one of 's', 'ms', 'us', 'ns', got {unit!r}")
    values = _unmasked(values)  # a masked entry is a missing timestamp
    if isinstance(values, np.ndarray):
        arr = values
    else:
        if not isinstance(values, list | tuple):
            values = list(values)
        arr = _list_to_array(values)
    if arr.ndim != 1:
        raise SchemaError(f"timestamps must be one-dimensional, got shape {arr.shape}")
    kind = arr.dtype.kind
    if kind == "M":
        return _from_datetime64(arr)
    if kind in "iuf":
        return _from_epoch(arr, unit)
    if kind == "b":
        raise SchemaError("booleans cannot be interpreted as timestamps")
    if kind == "U":
        return _from_strings(arr)
    if kind == "S":
        return _from_strings(arr.astype(str))
    if kind == "O":
        return _from_objects(arr, unit)
    raise SchemaError(f"cannot interpret an array of dtype {arr.dtype} as timestamps")


def _list_to_array(values: Sequence[Any]) -> NDArray[Any]:
    """Pick the fastest array representation for a homogeneous Python sequence."""
    values, types = _plain_scalars(values)
    if not types:
        return np.empty(0, dtype="datetime64[ns]")
    if types == {str}:
        return np.array(values, dtype=str)
    if types <= {int, float}:
        return np.array(values)
    if all(issubclass(t, np.datetime64) for t in types):
        return np.array(values)  # NumPy picks the common precision; the caller casts
    return _object_array(values)


def _epoch_out_of_range(value: Any, unit: str, row: int | None = None) -> SchemaError:
    """The error for an epoch number that does not fit ``datetime64[ns]``."""
    order = ("s", "ms", "us", "ns")
    try:
        magnitude = abs(int(value))
    except (OverflowError, ValueError):  # infinities
        magnitude = _NS_MAX + 1
    fitting = [u for u in order[order.index(unit) + 1 :] if magnitude * _EPOCH_UNITS[u] <= _NS_MAX]
    where = f" (row {row})" if row is not None else ""
    if fitting:
        better = fitting[0]
        when = np.datetime64(int(value) * _EPOCH_UNITS[better], "ns").astype("datetime64[s]")
        hint = (
            f"With unit={better!r} the value would mean {when}; if that is the intended "
            f"time, the numbers are counted in {better!r}: pass unit={better!r}."
        )
    else:
        hint = "It fits no unit ('s', 'ms', 'us', 'ns'): check where these numbers come from."
    shown = value.item() if isinstance(value, np.generic) else value
    return SchemaError(
        f"epoch timestamp {shown!r}{where} with unit={unit!r} is outside the range "
        f"datetime64[ns] can represent ({_NS_SPAN}). {hint}"
    )


def _from_epoch(arr: NDArray[Any], unit: str | None) -> NDArray[np.datetime64]:
    if unit is None:
        raise SchemaError(
            "numeric timestamps are ambiguous: pass unit='s', 'ms', 'us' or 'ns' to say "
            "what the epoch numbers count"
        )
    scale = _EPOCH_UNITS[unit]
    limit = _NS_MAX // scale
    if arr.dtype.kind == "f":
        nan = np.isnan(arr)
        bad = ~nan & ~(np.abs(arr) * scale < 2.0**63)
        if bad.any():
            row = int(np.argmax(bad))
            raise _epoch_out_of_range(arr[row], unit, row)
        ns = np.zeros(arr.shape, dtype=np.int64)
        np.rint(arr * scale, out=ns, where=~nan, casting="unsafe")
        out = ns.view("datetime64[ns]")
        out[nan] = _NAT
        return out
    bad = (arr > limit) | (arr < -limit) if arr.dtype.kind == "i" else arr > limit
    if bad.any():
        row = int(np.argmax(bad))
        raise _epoch_out_of_range(arr[row], unit, row)
    return (arr.astype(np.int64) * scale).view("datetime64[ns]")


def _from_datetime64(arr: NDArray[np.datetime64]) -> NDArray[np.datetime64]:
    """Cast any ``datetime64`` precision to nanoseconds, refusing values that would wrap."""
    if arr.dtype == _NS_DTYPE or not arr.size:
        return arr.astype(_NS_DTYPE, copy=True)
    if np.datetime_data(arr.dtype)[0] == "generic":  # only NaT can have no unit
        return np.full(arr.shape, _NAT)
    # Compare in the input's own precision: nothing is cast before it is known to fit.
    low, high = _NS_LOW.astype(arr.dtype), _NS_HIGH.astype(arr.dtype)
    bad = (arr < low) | (arr > high)  # comparisons with NaT are False
    if bad.any():
        row = int(np.argmax(bad))
        raise SchemaError(
            f"timestamp {arr[row]!s} (row {row}) is outside the range datetime64[ns] "
            f"can represent ({_NS_SPAN})"
        )
    out: NDArray[np.datetime64] = arr.astype(_NS_DTYPE)
    return out


def _numpy_parse(arr: NDArray[np.str_]) -> NDArray[np.datetime64] | None:
    """Parse offset-free ISO strings with NumPy; ``None`` if NumPy rejects any of them.

    NumPy still reads some strings with a time zone part ("...+9", "... UTC") and merely
    warns that it ignores or mishandles the zone. Such a string is rejected here like any
    other it cannot read: offsets are intarsia's business (``_offset_ns``), and no NumPy
    warning may reach the caller.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out: NDArray[np.datetime64] = arr.astype("datetime64[ns]")
    except (ValueError, Warning):
        return None
    # NumPy wraps years outside 1677..2262 silently. Those strings do not start with a
    # year between "1678" and "2261": look closer at the few that do not.
    suspect = (arr < "1678") | (arr >= "2262")
    if suspect.any():
        try:
            _from_datetime64(arr[suspect].astype("datetime64[s]"))
        except SchemaError as exc:
            row = int(np.flatnonzero(suspect)[int(str(exc).split("(row ")[1].split(")")[0])])
            raise SchemaError(
                f"timestamp {str(arr[row])!r} (row {row}) is outside the range "
                f"datetime64[ns] can represent ({_NS_SPAN})"
            ) from None
        except (ValueError, OverflowError):
            return None
    return out


def _from_strings(arr: NDArray[np.str_]) -> NDArray[np.datetime64]:
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype="datetime64[ns]")
    arr = np.char.strip(arr)
    width = arr.dtype.itemsize // 4
    # Offsets ("Z", "+09:00", "-0500") can only start after the date part (10 chars).
    has_z = np.char.endswith(arr, "Z") | np.char.endswith(arr, "z")
    plus = np.char.rfind(arr, "+")
    minus = np.char.rfind(arr, "-")
    cut = np.where(plus >= 10, plus, np.where(minus >= 10, minus, -1))
    lengths = np.char.str_len(arr)
    cut = np.where(has_z, lengths - 1, cut)
    aware = cut >= 0
    if not aware.any():
        out = _numpy_parse(arr)
        return out if out is not None else _from_string_loop(arr)
    out = np.empty(n, dtype="datetime64[ns]")
    if not aware.all():
        plain = _numpy_parse(arr[~aware])
        if plain is None:
            return _from_string_loop(arr)
        out[~aware] = plain
    # Group the aware strings by (total length, offset position): inside one group the
    # local-time part and the offset part are fixed-width slices of the character matrix.
    idx = np.flatnonzero(aware)
    keys = lengths[idx] * (width + 1) + cut[idx]
    groups = np.unique(keys)
    if groups.shape[0] > 64:
        return _from_string_loop(arr)
    chars = np.ascontiguousarray(arr).view("U1").reshape(n, width)
    for key in groups.tolist():
        rows = idx[keys == key]
        length, split = divmod(key, width + 1)
        block = chars[rows]
        local = np.ascontiguousarray(block[:, :split]).view(f"U{split}").ravel()
        offs = np.ascontiguousarray(block[:, split:length]).view(f"U{length - split}").ravel()
        parsed = _numpy_parse(local)
        if parsed is None:
            return _from_string_loop(arr)
        uniq, inverse = np.unique(offs, return_inverse=True)
        try:
            shifts = np.array([_offset_ns(o) for o in uniq.tolist()], dtype=np.int64)
        except ValueError:
            return _from_string_loop(arr)
        out[rows] = parsed - shifts[inverse].view("timedelta64[ns]")
    return out


# The digits of a fractional second beyond the sixth: "12:00:00.123456789" -> "789".
_SUB_MICROSECOND = re.compile(r"[.,]\d{6}(\d+)")

# What follows the last sign after the date part: a UTC offset, well-formed or not.
_OFFSET_TAIL = re.compile(r"[+-][^+-]*$")


def _offset_ns(text: str) -> int:
    if text in ("Z", "z"):
        return 0
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})?(?::?(\d{2}))?", text)
    if match is None:
        raise ValueError(text)
    sign = -1 if match.group(1) == "-" else 1
    hours, minutes, secs = (int(g) if g else 0 for g in match.group(2, 3, 4))
    if hours > 23 or minutes > 59 or secs > 59:
        raise ValueError(text)
    return sign * (hours * 3600 + minutes * 60 + secs) * 1_000_000_000


def _from_string_loop(arr: NDArray[np.str_]) -> NDArray[np.datetime64]:
    """Slow path for strings NumPy cannot parse; also produces the error message."""
    return _from_objects(arr.astype(object), None)


def _datetime_ns(value: _dt.datetime) -> int:
    if value.tzinfo is not None:
        value = value.astimezone(_UTC).replace(tzinfo=None)
    delta = value - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


def _checked_ns(nanoseconds: int, value: Any, row: int) -> int:
    """``nanoseconds`` if it fits ``datetime64[ns]``, else the error naming ``value``."""
    if -_NS_MAX <= nanoseconds <= _NS_MAX:
        return nanoseconds
    shown = repr(value) if isinstance(value, str) else str(value)
    raise SchemaError(
        f"timestamp {shown} (row {row}) is outside the range datetime64[ns] can represent "
        f"({_NS_SPAN})"
    )


def _from_objects(arr: NDArray[Any], unit: str | None) -> NDArray[np.datetime64]:
    n = arr.shape[0]
    ns = np.empty(n, dtype=np.int64)
    nat = np.iinfo(np.int64).min
    scale = _EPOCH_UNITS[unit] if unit is not None else None
    for i, value in enumerate(arr.tolist()):
        if _is_missing(value):
            ns[i] = nat
        elif isinstance(value, _dt.datetime):
            nanos = getattr(value, "nanosecond", 0)  # pandas.Timestamp keeps extra precision
            ns[i] = _checked_ns(_datetime_ns(value) + int(nanos), value, i)
        elif isinstance(value, _dt.date):
            ns[i] = _checked_ns((value - _EPOCH.date()).days * 86_400_000_000_000, value, i)
        elif isinstance(value, np.datetime64):
            ns[i] = _from_datetime64(np.array([value]))[0].astype(np.int64)
        elif isinstance(value, str):
            text = value.strip()
            if not text or text.lower() in ("nat", "nan", "none", "null"):
                ns[i] = nat
                continue
            if text.endswith("z"):
                text = text[:-1] + "Z"
            try:
                tail = _OFFSET_TAIL.search(text, 10)
                if tail is not None:
                    _offset_ns(tail.group())  # ValueError for '+9', '+25:00', '+09:60'
                    plain = None
                parsed = _datetime_ns(_dt.datetime.fromisoformat(text))
                # fromisoformat reads digits below a microsecond and drops them: a
                # datetime cannot hold them. Add them back, so that a string means the
                # same instant whatever container it arrives in.
                fine = _SUB_MICROSECOND.search(text)
                if fine is not None:
                    parsed += int(fine.group(1)[:3].ljust(3, "0"))
                ns[i] = _checked_ns(parsed, value, i)
            except ValueError:
                plain = None if tail is not None else _numpy_parse(np.array([text]))
                if plain is None:
                    raise SchemaError(
                        f"cannot parse {value!r} (row {i}) as a timestamp: expected ISO-8601 "
                        "such as '2024-01-31 13:45:00' or '2024-01-31T13:45:00+09:00'. A UTC "
                        "offset directly follows the time and is written 'Z', '+09', '+0900' "
                        "or '+09:00' (hours below 24). Convert the column to datetime64 "
                        "yourself for other formats."
                    ) from None
                ns[i] = plain[0].astype(np.int64)
        elif isinstance(value, bool):
            raise SchemaError("booleans cannot be interpreted as timestamps")
        elif isinstance(value, int | float | np.integer | np.floating):
            if scale is None:
                raise SchemaError(
                    "numeric timestamps are ambiguous: pass unit='s', 'ms', 'us' or 'ns' to "
                    "say what the epoch numbers count"
                )
            if isinstance(value, float | np.floating):
                fits = abs(float(value)) * scale < 2.0**63
            else:
                fits = abs(int(value)) <= _NS_MAX // scale
            if not fits:
                assert unit is not None
                raise _epoch_out_of_range(value, unit, i)
            ns[i] = round(value * scale)
        else:
            raise SchemaError(
                f"cannot interpret {type(value).__name__} value {value!r} (row {i}) as a timestamp"
            )
    return ns.view("datetime64[ns]")
