"""Column normalization: one NumPy representation per kind of data (internal).

Every adapter (pandas, polars, Arrow, DuckDB, plain Python, files) hands its columns to
this module, so the same data gives the same arrays whatever container it arrived in:

=============================  ====================================================
data                           column
=============================  ====================================================
integers                       ``int64`` (``uint64`` only above the ``int64`` range)
integers with missing values   ``float64`` with ``nan`` (``object`` above 2**53)
decimals                       ``int64`` if the type has no fraction, else ``float64``
booleans                       ``bool``; with missing values ``object`` and ``None``
strings                        ``str``; with missing values ``object`` and ``None``
dates, timestamps              naive UTC ``datetime64[ns]`` (``[us]`` out of range)
durations                      ``timedelta64[ns]``
lists, structs, anything else  ``object`` with tuples, dicts, Python scalars
=============================  ====================================================
"""

from __future__ import annotations

import datetime as dt
import decimal
import re
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    EventLog,
    SchemaError,
    infer_roles,
    is_missing,
    object_array,
    to_datetime64,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg

__all__ = [
    "Coded",
    "Column",
    "build_log",
    "infer_text",
    "key_values",
    "normalize",
    "normalize_all",
    "to_ns",
    "to_timestamps",
]


@dataclass(frozen=True, slots=True)
class Coded:
    """A dictionary-encoded column: ``categories[codes]``, with ``-1`` for missing."""

    categories: NDArray[Any]
    codes: NDArray[Any]


Outside: TypeAlias = Literal["raise", "missing", "keep"]
Column: TypeAlias = NDArray[Any] | Sequence[Any] | Coded

_I64 = np.iinfo(np.int64)
_EXACT_FLOAT = 2**53
_NAT = np.datetime64("NaT", "ns")
_MISSING_TYPES = ("NoneType", "NaTType", "NAType", "MaskedConstant")
_NS_MIN = np.datetime64("1677-09-22", "us")
_NS_MAX = np.datetime64("2262-04-11", "us")


# ---------------------------------------------------------------------- normalization


def _strings(values: list[str]) -> NDArray[Any]:
    """Strings as a ``str`` array, unless one long text would blow up its fixed width."""
    longest = max(map(len, values), default=0)
    if longest * len(values) > 1 << 26 and longest * len(values) > 8 * sum(map(len, values)):
        return object_array(values)
    return np.array(values, dtype=str) if values else np.empty(0, dtype="<U1")


def to_ns(arr: NDArray[Any]) -> NDArray[Any]:
    """``datetime64`` of any unit as ``[ns]``, or ``[us]`` if a value does not fit in it."""
    if arr.dtype == np.dtype("datetime64[ns]"):
        return arr
    if arr.dtype != np.dtype("datetime64[us]"):
        arr = arr.astype("datetime64[us]")
    ok = arr[~np.isnat(arr)]
    if ok.size and (np.min(ok) < _NS_MIN or np.max(ok) > _NS_MAX):
        return arr
    return arr.astype("datetime64[ns]")


def _fits(values: list[int]) -> bool:
    return min(values) >= _I64.min and max(values) <= _I64.max


def _integers(values: list[Any]) -> NDArray[Any]:
    if _fits(values):
        return np.array(values, dtype=np.int64)
    if min(values) >= 0 and max(values) < 2**64:
        return np.array(values, dtype=np.uint64)
    return object_array(values)


def _datetimes(values: list[Any], missing: list[bool] | None) -> NDArray[Any]:
    present = (
        values if missing is None else [v for v, m in zip(values, missing, strict=True) if not m]
    )
    if any(type(v) is not dt.datetime for v in present):  # date, Timestamp, datetime64, mixed
        try:
            out: NDArray[Any] = to_datetime64(present)
        except (OverflowError, SchemaError):
            out = np.array([np.datetime64(_naive(v), "us") for v in present])
    else:
        out = to_ns(np.array([_naive(v) for v in present], dtype="datetime64[us]"))
    if missing is None:
        return out
    full = np.full(len(values), _NAT, dtype=out.dtype)
    full[~np.array(missing)] = out
    return full


def _naive(value: Any) -> Any:
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        return value.astimezone(dt.UTC).replace(tzinfo=None)
    return value


def _cell(value: Any) -> Any:
    if is_missing(value):
        return None
    if isinstance(value, np.ndarray | list | tuple):
        items = value.tolist() if isinstance(value, np.ndarray) else value
        return tuple(_cell(v) for v in items)
    if isinstance(value, dict):
        return {k: _cell(v) for k, v in value.items()}
    if isinstance(value, np.generic) and value.dtype.kind not in "Mm":
        return value.item()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def _from_list(values: list[Any]) -> NDArray[Any]:
    """Normalize a list of Python objects by looking at the types it contains."""
    types = set(map(type, values))
    if types == {str} or not types:
        return _strings(values)
    if types == {int}:
        return _integers(values)
    if types == {float}:
        return np.array(values, dtype=np.float64)
    missing: list[bool] | None = None
    nullable = {t for t in types if t.__name__ in _MISSING_TYPES or issubclass(t, float)}
    nullable |= {t for t in types if issubclass(t, np.floating | np.datetime64 | np.timedelta64)}
    if nullable:
        flags = [is_missing(v) for v in values]
        if any(flags):
            missing = flags
            types = {type(v) for v, m in zip(values, flags, strict=True) if not m}
            if not types:
                floats = any(isinstance(v, float | np.floating) for v in values)
                return np.full(len(values), np.nan) if floats else object_array([None] * len(flags))

    def every(*kinds: Any) -> bool:
        return all(issubclass(t, kinds) for t in types)

    if every(bool, np.bool_):
        if missing is None:
            return np.array(values, dtype=bool)
    elif every(np.timedelta64, dt.timedelta):
        return np.array(
            [
                np.timedelta64("NaT", "ns") if is_missing(v) else np.timedelta64(v, "ns")
                for v in values
            ],
            dtype="timedelta64[ns]",
        )
    elif every(int, float, np.integer, np.floating, np.bool_, decimal.Decimal) and not every(
        np.timedelta64
    ):
        return _numbers(values, types, missing)
    elif every(dt.datetime, dt.date, np.datetime64):
        return _datetimes(values, missing)
    elif every(str) and missing is None:
        return _strings([str(v) for v in values])
    elif every(bytes):
        try:
            text = [None if is_missing(v) else v.decode("utf-8") for v in values]
        except UnicodeDecodeError:
            pass
        else:
            return _from_list(text)
    cells = [_cell(v) for v in values]
    if every(uuid.UUID) and missing is None:
        return _strings(cells)
    return object_array(cells)


def _numbers(values: list[Any], types: set[type], missing: list[bool] | None) -> NDArray[Any]:
    integral = all(issubclass(t, int | np.integer | np.bool_) for t in types)
    if not integral and all(issubclass(t, decimal.Decimal) for t in types):
        present = [v for v in values if not is_missing(v)]
        integral = all(
            v.is_finite() and v == int(v) and v.as_tuple().exponent == 0 for v in present
        )
    if integral:
        if missing is None:
            return _integers([int(v) for v in values])
        ints = [int(v) for v, m in zip(values, missing, strict=True) if not m]
        if max(map(abs, ints)) > _EXACT_FLOAT:
            return object_array([None if is_missing(v) else int(v) for v in values])
    elif any(issubclass(t, int | np.integer) for t in types) and any(_rounded(v) for v in values):
        return object_array([_cell(v) for v in values])  # keeps large integers exact
    return np.array([np.nan if is_missing(v) else float(v) for v in values], dtype=np.float64)


def _rounded(value: Any) -> bool:
    """Whether an integer changes when it is stored as a float."""
    return isinstance(value, int | np.integer) and int(float(value)) != int(value)


def _take(categories: NDArray[Any], codes: NDArray[Any]) -> NDArray[Any]:
    """``categories[codes]`` with a missing value of the right kind where a code is -1."""
    if codes.size == 0:
        return categories[:0]
    absent = codes < 0
    if not absent.any():
        return np.asarray(categories[codes])
    kind = categories.dtype.kind
    if kind in "Mm":
        fill: Any = np.array(["NaT"], dtype=categories.dtype)
    elif kind == "f":
        fill = np.array([np.nan])
    elif kind in "iu" and (
        categories.size == 0 or max(abs(int(c)) for c in categories) <= _EXACT_FLOAT
    ):
        categories, fill = categories.astype(np.float64), np.array([np.nan])
    else:
        categories, fill = categories.astype(object), object_array([None])
    return np.asarray(np.concatenate([categories, fill])[codes])


def normalize(values: Column, /) -> NDArray[Any]:
    """Return the canonical array of a column (see the table in the module docstring)."""
    if isinstance(values, Coded):
        used = np.unique(values.codes[values.codes >= 0])
        categories = values.categories
        if used.shape[0] < categories.shape[0]:  # unused categories must not leave a trace
            lookup = np.full(categories.shape[0] + 1, -1, dtype=np.int64)
            lookup[used] = np.arange(used.shape[0])
            return _take(normalize(categories[used]), lookup[values.codes])
        return _take(normalize(categories), values.codes)
    if not isinstance(values, np.ndarray):
        return _from_list(values if isinstance(values, list) else list(values))
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        data = np.asarray(values.data)
        if not mask.any():
            return normalize(data)
        codes = np.where(mask, -1, np.cumsum(~mask) - 1)
        return _take(normalize(data[~mask]), codes)
    if values.ndim != 1:
        raise SchemaError(f"a column must be one-dimensional, got shape {values.shape}")
    kind = values.dtype.kind
    if kind == "O":
        return _from_list(values.tolist())
    if kind == "u" and (values.size == 0 or int(np.max(values)) <= _I64.max):
        return values.astype(np.int64)
    if kind == "i":
        return values.astype(np.int64, copy=False)
    if kind == "f":
        return values.astype(np.float64, copy=False)
    if kind == "M":
        return to_ns(values)
    if kind == "m":
        return values.astype("timedelta64[ns]", copy=False)
    if kind in "SV":
        return _from_list(values.tolist())
    return values


def as_objects(arr: NDArray[Any], /) -> NDArray[Any]:
    """An ``object`` column with the same values, ``None`` where one is missing."""
    if arr.dtype.kind == "O":
        return arr
    cells = list(arr) if arr.dtype.kind in "Mm" else arr.tolist()
    return object_array([None if is_missing(c) else c for c in cells])


def normalize_all(columns: Mapping[str, Column], /) -> dict[str, NDArray[Any]]:
    """Normalize every column of a table."""
    return {name: normalize(values) for name, values in columns.items()}


def key_values(values: Column, /) -> NDArray[Any]:
    """Values of a case or activity column.

    Text stays an ``object`` array of shared ``str`` objects, which is what the log
    constructor factorizes fastest.
    """
    if isinstance(values, Coded):
        cats = values.categories
        if cats.dtype.kind in "OU" and all(type(c) is str for c in cats.tolist()):
            return _take(cats.astype(object), values.codes)
    elif isinstance(values, np.ndarray):
        if values.dtype.kind == "O" and set(map(type, values.tolist())) <= {str}:
            return values
    elif set(map(type, values)) <= {str}:
        return object_array(values)
    return normalize(values)


# ---------------------------------------------------------------------- timestamps

_FIXED = {"Y": 4, "m": 2, "d": 2, "H": 2, "M": 2, "S": 2}


def _parse_fixed(arr: NDArray[Any], fmt: str) -> NDArray[Any] | None:
    """Vectorized ``strptime`` for zero-padded numeric formats; ``None`` if not applicable."""
    tokens = re.findall(r"%.|[^%]", fmt, flags=re.DOTALL)
    width = arr.dtype.itemsize // 4
    if not (np.char.str_len(arr) == width).all():
        return None
    chars = np.ascontiguousarray(arr).view(np.uint32).reshape(arr.shape[0], width).astype(np.int64)
    fields: dict[str, NDArray[np.int64]] = {}
    at = 0
    for i, token in enumerate(tokens):
        if len(token) == 1:
            if at >= width or not (chars[:, at] == ord(token)).all():
                return None
            at += 1
            continue
        name = token[1]
        size = width - at if name == "f" and i == len(tokens) - 1 else _FIXED.get(name, 0)
        if name in fields or not 0 < size <= 6 or at + size > width:
            return None
        digits = chars[:, at : at + size] - ord("0")
        if ((digits < 0) | (digits > 9)).any():
            return None
        value = digits @ (10 ** np.arange(size - 1, -1, -1, dtype=np.int64))
        fields[name] = value * 10 ** (6 - size) if name == "f" else value
        at += size
    if at != width or not {"Y", "m", "d"} <= set(fields):
        return None
    zero = np.zeros(arr.shape[0], dtype=np.int64)
    year, month, day = fields["Y"], fields["m"], fields["d"]
    hour, minute, sec = (fields.get(k, zero) for k in "HMS")
    if (
        (month < 1) | (month > 12) | (day < 1) | (hour > 23) | (minute > 59) | (sec > 59)
    ).any() or (year < 1).any():
        return None
    months = ((year - 1970) * 12 + month - 1).astype("datetime64[M]")
    days = months.astype("datetime64[D]") + (day - 1).astype("timedelta64[D]")
    if (days.astype("datetime64[M]") != months).any():
        return None
    micros = ((hour * 60 + minute) * 60 + sec) * 1_000_000 + fields.get("f", zero)
    out: NDArray[Any] = days.astype("datetime64[us]") + micros.astype("timedelta64[us]")
    return out


def _parse_format(texts: list[str], fmt: str, where: str) -> NDArray[Any]:
    arr = np.array(texts, dtype=str)
    fast = _parse_fixed(arr, fmt)
    if fast is not None:
        return fast
    table: dict[str, Any] = dict.fromkeys(texts)
    for text in table:
        try:
            table[text] = _naive(dt.datetime.strptime(text, fmt))
        except ValueError as exc:
            raise SchemaError(
                f"{where}: {text!r} does not match timestamp_format={fmt!r} ({exc})"
            ) from None
    return np.array([table[t] for t in texts], dtype="datetime64[us]")


def _parse_iso(texts: list[str], where: str) -> NDArray[Any]:
    if texts[0].endswith((" UTC", " GMT")):  # e.g. BigQuery exports
        texts = [re.sub(r" (UTC|GMT)$", "Z", t) for t in texts]
    arr = np.array(texts, dtype=str)
    try:
        # NumPy may wrap or raise on years that nanoseconds cannot express: look first.
        years = arr.astype("<U4")
        if (np.char.isdigit(years) & ((years < "1678") | (years > "2261"))).any():
            days = arr.astype("<U10").astype("datetime64[D]")
            clipped = np.clip(days, _NS_MIN.astype("M8[D]"), _NS_MAX.astype("M8[D]"))
            outside = days != clipped
            out = days.astype("datetime64[us]")
            if not outside.all():
                out[~outside] = to_datetime64(arr[~outside]).astype("datetime64[us]")
            return out
        return to_datetime64(arr)
    except (SchemaError, ValueError, OverflowError) as exc:
        detail = str(exc).partition(" Convert the column")[0]
        raise SchemaError(
            f"{where}: {detail} For any other format pass timestamp_format=..., for example "
            "timestamp_format='%d/%m/%Y %H:%M'."
        ) from None


def _check_epoch(arr: NDArray[Any], unit: str | None, where: str) -> None:
    """Refuse epoch numbers that do not fit nanoseconds; converting them would wrap around."""
    scale = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}.get(unit or "")
    if scale is None:
        return  # to_datetime64 explains the missing or unknown unit
    limit = _I64.max // scale
    far = np.isfinite(arr) & ((arr > limit) | (arr < -limit))
    if far.any():
        raise SchemaError(
            f"{where}: {arr[far][0]} with unit={unit!r} is outside the supported range 1677 to "
            "2262. The numbers may have another unit, such as 'ms' or 'us'."
        )


def to_timestamps(
    values: Column,
    /,
    *,
    unit: str | None = None,
    fmt: str | None = None,
    where: str = "timestamps",
    outside: Outside = "raise",
) -> NDArray[Any]:
    """Convert a column to naive UTC ``datetime64[ns]``.

    Accepts all that :func:`intarsia.to_datetime64` accepts plus an explicit ``strptime``
    format. Values outside the range of nanoseconds (years 1677 to 2262) raise, become
    ``NaT`` with ``outside="missing"`` (end dates such as ``9999-12-31`` mean "open"), or are
    returned as ``datetime64[us]`` with ``outside="keep"``.
    """
    if isinstance(values, Coded):
        parsed = to_timestamps(values.categories, unit=unit, fmt=fmt, where=where, outside=outside)
        return _take(parsed, values.codes)
    if isinstance(values, np.ndarray) and values.dtype.kind == "U":
        values = values.tolist()
    if isinstance(values, np.ndarray) and values.dtype.kind != "O":
        arr = normalize(values)
    else:
        items = values.tolist() if isinstance(values, np.ndarray) else list(values)
        if not all(type(v) is str for v in items):
            arr = _from_list(items)
            items = arr.tolist() if arr.dtype.kind in "OU" else []
        else:
            arr = object_array(items)
        if items:
            keep: Any = slice(None)
            texts = items
            if "" in items or None in items:
                keep = np.array([i for i, v in enumerate(items) if v is not None and v != ""], int)
                texts = [items[i] for i in keep]
            if not all(isinstance(t, str) for t in texts):
                odd = next(t for t in texts if not isinstance(t, str))
                raise SchemaError(
                    f"{where}: cannot interpret {type(odd).__name__} value {odd!r} next to "
                    "values of another type; give the column one type"
                )
            texts = list(map(str.strip, texts))
            out = np.full(len(items), _NAT, dtype="datetime64[us]")
            if texts:
                found = _parse_format(texts, fmt, where) if fmt else _parse_iso(texts, where)
                out = out.astype(found.dtype)
                out[keep] = found
            arr = out
        elif arr.dtype.kind in "OU":
            arr = np.empty(0, dtype="datetime64[ns]")
    if arr.dtype.kind in "iuf":
        if arr.size == 0 or (arr.dtype.kind == "f" and np.isnan(arr).all()):
            return np.full(arr.shape[0], _NAT, dtype="datetime64[ns]")  # nothing to interpret
        if fmt is not None:
            whole = [None if v != v else str(int(v)) for v in arr.tolist()]
            return to_timestamps(whole, fmt=fmt, where=where, outside=outside)
        _check_epoch(arr, unit, where)
        try:
            arr = to_datetime64(arr, unit=unit)
        except SchemaError as exc:
            raise SchemaError(f"{where}: {exc}") from None
    elif arr.dtype.kind != "M":
        raise SchemaError(f"{where}: cannot interpret {arr.dtype} values as timestamps")
    arr = to_ns(arr)
    if arr.dtype != np.dtype("datetime64[ns]"):
        far = (arr < _NS_MIN) | (arr > _NS_MAX)
        if outside == "raise":
            raise SchemaError(
                f"{where}: {arr[far][0]} is outside the supported range 1677 to 2262. "
                "Replace such placeholder dates by a missing value."
            )
        if outside == "missing":
            arr = np.where(far, np.datetime64("NaT", "us"), arr).astype("datetime64[ns]")
    return arr


# ---------------------------------------------------------------------- text inference

NULL_TOKENS = frozenset(
    {"NULL", "null", "Null", "NaN", "nan", "NA", "N/A", "#N/A", "None", "NaT", "\\N"}
)
_BOOL = {"true": True, "false": False}


def _all_match(pattern: str) -> Callable[[list[str]], bool]:
    """Compile a test "every string matches"; one C-level regex over the joined text."""
    many = re.compile(f"(?:(?:{pattern})\n)*+")

    def test(texts: list[str]) -> bool:
        joined = "\n".join(texts) + "\n"
        return many.fullmatch(joined) is not None and joined.count("\n") == len(texts)

    return test


_is_int = _all_match(r"0|-?[1-9][0-9]*")
# Not numbers: leading zeros and plus signs (codes, phone numbers), more digits than a
# float can hold (long ids).
_is_float = _all_match(
    r"-?(?:(?:0|[1-9][0-9]*)\.[0-9]*|\.[0-9]+|0|[1-9][0-9]{0,14})(?:[eE][+-]?[0-9]{1,3})?|-?inf"
)
_is_time = _all_match(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ][0-9]{2}(?::[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?"
)


def _encode(values: Sequence[str | None]) -> tuple[list[str], NDArray[np.int64]]:
    table: dict[str | None, int] = dict.fromkeys(values, -1)
    table.pop("", None)
    table.pop(None, None)
    uniques: list[Any] = list(table)
    for code, text in enumerate(uniques):
        table[text] = code
    table[""] = table[None] = -1
    codes = np.fromiter(map(table.__getitem__, values), dtype=np.int64, count=len(values))
    return uniques, codes


def _infer_uniques(uniques: list[str]) -> NDArray[Any] | None:
    if not uniques:
        return None
    if len(uniques) <= 6 and all(u.lower() in _BOOL for u in uniques):
        return np.array([_BOOL[u.lower()] for u in uniques])
    if _is_int(uniques):
        ints = list(map(int, uniques))
        exact = _integers(ints)
        return exact if exact.dtype.kind in "iu" else None
    if _is_float(uniques):
        return np.array(list(map(float, uniques)))
    if _is_time(uniques):
        try:
            return to_timestamps(uniques, outside="keep")
        except SchemaError:
            return None
    return None


def infer_text(values: Sequence[str | None], /, *, times_only: bool = False) -> Coded:
    """Infer the type of a text column: bool, int, float, timestamp, else text.

    Empty strings are missing. Tokens such as ``NULL`` or ``NaN`` are missing only if all
    other values are numbers, booleans or timestamps; in a text column they stay text.
    """
    uniques, codes = _encode(values)
    if times_only:
        if uniques and _is_time(uniques):
            parsed = _infer_uniques(uniques)
            if parsed is not None:
                return Coded(parsed, codes)
        return Coded(object_array(uniques), codes)
    typed = _infer_uniques(uniques)
    if typed is None and not NULL_TOKENS.isdisjoint(uniques):
        known = [u not in NULL_TOKENS for u in uniques]
        typed = _infer_uniques([u for u, k in zip(uniques, known, strict=True) if k])
        if typed is not None:
            lookup = np.where(known, np.cumsum(known) - 1, -1)
            return Coded(typed, np.append(lookup, -1)[codes])
    return Coded(object_array(uniques) if typed is None else typed, codes)


def infer_case(values: Sequence[str | None], /) -> Coded:
    """Case ids read from text: integers if all of them are, otherwise exactly the text."""
    uniques, codes = _encode(values)
    if uniques and _is_int(uniques):
        ids = _integers(list(map(int, uniques)))
        if ids.dtype.kind in "iu":
            return Coded(ids, codes)
    return Coded(object_array(uniques), codes)


def plain_text(values: Sequence[str | None], /) -> Coded:
    """A text column taken literally; empty strings are missing."""
    uniques, codes = _encode(values)
    return Coded(object_array(uniques), codes)


# ---------------------------------------------------------------------- building a log


def _length(values: Column) -> int:
    return len(values.codes) if isinstance(values, Coded) else len(values)


def check_columns(columns: Mapping[str, Column], /) -> None:
    """Raise unless the columns are equally long and have ``str`` names."""
    lengths = {}
    for name, values in columns.items():
        if not isinstance(name, str):
            raise SchemaError(f"column names must be str, got {name!r}")
        lengths[name] = _length(values)
    if len(set(lengths.values())) > 1:
        raise SchemaError(f"all columns must have the same length, got {lengths}")


def _explode(columns: Mapping[str, Column], activity: str) -> dict[str, Column] | None:
    """One row per case with list cells -> one row per event; ``None`` if not that shape."""
    column = columns[activity]
    if isinstance(column, Coded) or (isinstance(column, np.ndarray) and column.dtype.kind != "O"):
        return None
    first = next((v for v in column if not is_missing(v)), None)
    if not isinstance(first, list | tuple | np.ndarray):
        return None
    cells = normalize(column)
    if not all(c is None or isinstance(c, tuple) for c in cells.tolist()):
        return None
    sizes = np.array([len(c) if c else 0 for c in cells.tolist()], dtype=np.int64)
    rows = np.repeat(np.arange(sizes.shape[0]), sizes)
    out: dict[str, Column] = {}
    for name, values in columns.items():
        arr = normalize(values)
        nested = arr.dtype.kind == "O" and any(isinstance(c, tuple) for c in arr.tolist())
        if nested and [len(c) if isinstance(c, tuple) else 0 for c in arr] == sizes.tolist():
            out[name] = [item for c in arr if c for item in c]
        else:
            out[name] = arr[rows]
    return out


def build_log(
    columns: Mapping[str, Column],
    /,
    *,
    case: RoleArg,
    activity: RoleArg,
    timestamp: OptionalRoleArg,
    start_timestamp: OptionalRoleArg,
    resource: OptionalRoleArg,
    case_attributes: Sequence[str] | None = None,
    unit: str | None = None,
    timestamp_format: str | None = None,
    missing: MissingPolicy = "error",
    constructor: str = "as_log",
    objects: Collection[str] = (),
) -> EventLog:
    """Resolve the roles, normalize every column and build the log.

    ``objects`` names columns that were ``object`` columns when they were exported and stay
    so, even if their values would now fit a narrower type.
    """
    check_columns(columns)
    roles = infer_roles(
        columns,
        case=case,
        activity=activity,
        timestamp=timestamp,
        start_timestamp=start_timestamp,
        resource=resource,
        constructor=constructor,
    )
    columns = _explode(columns, roles.activity) or columns
    ready: dict[str, NDArray[Any]] = {}
    for name, values in columns.items():
        if name in (roles.case, roles.activity):
            ready[name] = key_values(values)
        elif name in (roles.timestamp, roles.start_timestamp):
            ready[name] = to_timestamps(
                values,
                unit=unit,
                fmt=timestamp_format,
                where=f"column {name!r}",
                outside="raise" if name == roles.timestamp else "missing",
            )
        else:
            ready[name] = normalize(values)
            if name in objects:
                ready[name] = as_objects(ready[name])
    return EventLog.from_columns(
        ready,
        case=roles.case,
        activity=roles.activity,
        timestamp=roles.timestamp,
        start_timestamp=roles.start_timestamp,
        resource=roles.resource,
        case_attributes=case_attributes,
        missing=missing,
    )
