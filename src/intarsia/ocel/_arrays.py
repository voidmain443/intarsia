"""Array helpers of the object-centric model: ids, vocabularies, attribute columns (internal)."""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from itertools import repeat
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    ColumnNotFoundError,
    SchemaError,
    Table,
    as_column,
    is_missing,
    object_array,
    read_only,
    to_datetime64,
    to_seconds,
)

__all__ = [
    "EPOCH",
    "EXACT",
    "Attr",
    "as_columns",
    "dense",
    "encode",
    "group_ids",
    "hash_array",
    "id_text",
    "kind_name",
    "locate",
    "pick",
    "ranges",
    "same_values",
    "shortlex_after",
    "text_ids",
    "time_key",
    "typed",
]

EPOCH = np.datetime64(0, "ns")
"""The OCEL time 0: an attribute assigned at this instant holds "from the beginning"."""

EXACT = 2**53
"""From here on a float can no longer tell neighboring integers apart."""

_INT64_MIN = np.iinfo(np.int64).min


# ---------------------------------------------------------------------- table-like input


def _series(column: Any) -> Any:
    """One column of a foreign dataframe as an array or a list."""
    dtype = getattr(column, "dtype", None)
    if getattr(dtype, "tz", None) is not None:  # pandas, timezone-aware: to naive UTC
        return column.to_numpy(dtype="datetime64[ns]")
    if type(dtype).__name__ in ("List", "Array"):  # polars nested columns
        return column.to_list()
    if hasattr(column, "to_pylist"):  # Arrow
        kind = str(getattr(column, "type", ""))
        if kind.startswith(("list", "large_list", "fixed_size_list", "dictionary")):
            return column.to_pylist()
    values = column.to_numpy()
    kind = str(getattr(column, "type", "") if dtype is None else dtype).lower()
    if kind.startswith(("int", "uint")) and values.dtype.kind == "f":
        # Integers with gaps arrive as floats, which cannot tell large ids apart.
        return (
            column.to_pylist()
            if hasattr(column, "to_pylist")
            else column.astype(object).tolist()
            if hasattr(column, "iloc")
            else column.to_list()
        )
    return values


def as_columns(data: Any, what: str, /) -> dict[str, Any]:
    """Read anything table-like into ``{column name: values}``.

    Accepts a `Table`, a mapping of columns, a list of dicts, and pandas / polars / Arrow
    tables (recognized by their interface, never imported).
    """
    out: dict[str, Any]
    if isinstance(data, Table):
        out = {name: data[name] for name in data.columns}
    elif isinstance(data, Mapping):
        out = dict(data)
    elif hasattr(data, "column_names") and hasattr(data, "column"):  # pyarrow.Table
        out = {name: _series(data.column(name)) for name in data.column_names}
    elif hasattr(data, "collect_schema") and hasattr(data, "collect"):  # polars.LazyFrame
        return as_columns(data.collect(), what)
    elif hasattr(data, "columns") and hasattr(data, "__getitem__"):  # pandas, polars
        out = {name: _series(data[name]) for name in data.columns}
    elif isinstance(data, Iterable) and not isinstance(data, str | bytes):
        rows = list(data)
        if rows and not all(isinstance(row, Mapping) for row in rows):
            raise SchemaError(
                f"{what}: a list must hold one dict per row, got {type(rows[0]).__name__}"
            )
        names = dict.fromkeys(key for row in rows for key in row)
        return as_columns({name: [row.get(name) for row in rows] for name in names}, what)
    else:
        raise SchemaError(
            f"{what}: expected a dict of columns, a list of dicts, a Table or a dataframe, "
            f"got {type(data).__name__}"
        )
    length: int | None = None
    for name, values in out.items():
        if not isinstance(name, str):
            raise SchemaError(f"{what}: column names must be str, got {name!r}")
        if not isinstance(values, np.ndarray | list | tuple):
            if isinstance(values, str | bytes) or not isinstance(values, Iterable):
                raise SchemaError(f"{what}: column {name!r} is not a sequence of values")
            values = (
                _series(values)
                if hasattr(values, "to_numpy")
                else np.asarray(values)
                if hasattr(values, "__array__")
                else list(values)
            )
            out[name] = values
        if length is None:
            length = len(values)
        elif len(values) != length:
            raise SchemaError(
                f"{what}: all columns must have the same length: {name!r} has {len(values)} "
                f"values, expected {length}"
            )
    return out


def pick(columns: Mapping[str, Any], name: str, what: str) -> Any:
    """Column ``name``, or an error that lists what there is."""
    if name not in columns:
        raise ColumnNotFoundError(f"{what}: no column {name!r}; columns are {list(columns)}")
    return columns[name]


# ---------------------------------------------------------------------- ids


def id_text(value: Any, /) -> str:
    """An id as text. A whole float is an integer that went through a column with gaps."""
    if type(value) is str:
        return value
    if isinstance(value, float | np.floating) and float(value).is_integer():
        if abs(float(value)) >= EXACT:
            raise SchemaError(
                f"the id {value!r} is a float too large to be exact: different integers from "
                "2**53 on become the same float. Give such ids as text or as integers"
            )
        return str(int(value))
    return str(value)


def text_ids(values: Any, /) -> tuple[NDArray[np.str_], NDArray[np.bool_]]:
    """Ids as text, plus a mask of the missing ones (whose text is empty).

    Integers, and floats that are whole numbers, become their decimal digits; floats that may
    have lost digits raise `SchemaError`.
    """
    if isinstance(values, np.ndarray) and values.dtype.kind in "iuU":
        text = values.astype(str)
        return text, np.zeros(text.shape[0], dtype=bool)
    items = values.tolist() if isinstance(values, np.ndarray) else list(values)
    if set(map(type, items)) <= {str}:
        return np.asarray(items, dtype=str), np.zeros(len(items), dtype=bool)
    missing = np.fromiter(map(is_missing, items), dtype=bool, count=len(items))
    texts = ["" if gone else id_text(v) for v, gone in zip(items, missing.tolist(), strict=True)]
    return np.asarray(texts, dtype=str), missing


def encode(values: NDArray[np.str_], /) -> tuple[tuple[str, ...], NDArray[np.int64]]:
    """Labels to ``(sorted vocabulary, codes)``."""
    items = values.tolist()
    vocabulary = tuple(sorted(set(items)))
    index = {label: i for i, label in enumerate(vocabulary)}
    codes = np.fromiter(map(index.__getitem__, items), dtype=np.int64, count=len(items))
    return vocabulary, codes


def group_ids(values: NDArray[np.str_], /) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Distinct ids in order of first appearance, and the position of every value."""
    items = values.tolist()
    table = {v: i for i, v in enumerate(dict.fromkeys(items))}
    codes = np.fromiter(map(table.__getitem__, items), dtype=np.int64, count=len(items))
    return np.asarray(list(table), dtype=str), codes


def locate(ids: NDArray[np.str_], wanted: NDArray[np.str_], /) -> NDArray[np.int64]:
    """Position of every wanted id in ``ids``; ``-1`` where there is none."""
    index = {v: i for i, v in enumerate(ids.tolist())}
    items = wanted.tolist()
    return np.fromiter(map(index.get, items, repeat(-1)), dtype=np.int64, count=len(items))


def shortlex_after(a: NDArray[np.str_], b: NDArray[np.str_], /) -> NDArray[np.bool_]:
    """Whether ``b`` follows ``a``: shorter ids first, then by text (``e9`` before ``e10``)."""
    la, lb = np.char.str_len(a), np.char.str_len(b)
    out: NDArray[np.bool_] = (la < lb) | ((la == lb) & (a <= b))
    return out


def ranges(starts: NDArray[np.int64], lengths: NDArray[np.int64], /) -> NDArray[np.int64]:
    """Concatenation of ``arange(start, start + length)`` for every pair."""
    total = int(lengths.sum())
    shift = np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
    out: NDArray[np.int64] = np.arange(total, dtype=np.int64) + shift
    return out


# ---------------------------------------------------------------------- attribute values

_KIND_NAMES = {"i": "integer", "f": "float", "b": "boolean", "U": "string", "M": "time"}


def kind_name(values: NDArray[Any], /) -> str:
    """OCEL name of the type of a non-empty, homogeneous column."""
    if values.dtype.kind != "O":
        return _KIND_NAMES[values.dtype.kind]
    first = values[0]
    if isinstance(first, np.datetime64):
        return "time"
    names = {bool: "boolean", int: "integer", float: "float", str: "string"}
    return names[type(first)]


def _homogeneous(items: list[Any]) -> NDArray[Any] | None:
    """A typed array for values of one kind (integers and floats mix), else ``None``."""
    types = set(map(type, items))
    if types == {str}:
        return np.asarray(items, dtype=str)
    if types == {bool}:
        return np.asarray(items, dtype=bool)
    if types == {int}:
        try:
            return np.asarray(items, dtype=np.int64)
        except OverflowError:
            return None
    if types and types <= {int, float}:
        try:
            return np.asarray(items, dtype=np.float64)
        except OverflowError:
            return None
    if types and all(issubclass(t, _dt.date | np.datetime64) for t in types):
        return to_datetime64(items)
    return None


def _plain(value: Any) -> Any:
    """NumPy scalars and subclasses of ``str``, ``int``, ... as plain Python values."""
    if isinstance(value, np.generic) and not isinstance(value, np.datetime64):
        value = value.item()
    for base in (bool, int, float, str):
        if isinstance(value, base):
            return base(value)
    return value


def _as_text(value: Any) -> str:
    return value if type(value) is str else str(value)


def typed(
    values: Any, owners: NDArray[np.int64] | None = None, /
) -> tuple[NDArray[Any], NDArray[np.bool_]]:
    """Attribute values in canonical form, plus a mask of the cells that hold one.

    The result covers the present cells only and is ``int64``, ``float64``, ``bool``, ``str``
    or ``datetime64[ns]``. Values of different kinds are allowed only between different
    ``owners`` (event or object types that share an attribute name); they are kept in an
    ``object`` column. Mixed kinds inside one owner become text.
    """
    arr = as_column(values)
    if (
        arr.dtype.kind == "f"
        and not isinstance(values, np.ndarray)
        and bool((np.abs(arr) >= EXACT).any())
    ):
        # Large integers next to a gap or to a negative number: look at the cells themselves.
        arr = np.fromiter(values, dtype=object, count=arr.shape[0])
    kind = arr.dtype.kind
    n = arr.shape[0]
    if kind == "m":
        arr, kind = to_seconds(arr), "f"
    if kind in "bU":
        return np.array(arr), np.ones(n, dtype=bool)
    if kind in "iu":
        if kind == "u" and n and int(arr.max()) > np.iinfo(np.int64).max:
            return arr.astype(str), np.ones(n, dtype=bool)
        return arr.astype(np.int64), np.ones(n, dtype=bool)
    if kind == "f":
        present = ~np.isnan(arr)
        return arr[present].astype(np.float64), present
    if kind == "M":
        present = ~np.isnat(arr)
        return arr[present].astype("datetime64[ns]"), present
    if kind != "O":
        raise SchemaError(f"attribute values of dtype {arr.dtype} are not supported")
    cells = arr.tolist()
    present = np.fromiter((not is_missing(v) for v in cells), dtype=bool, count=n)
    items = [_plain(v) for v, ok in zip(cells, present.tolist(), strict=True) if ok]
    if not items:
        return np.empty(0, dtype=str), present
    whole = _homogeneous(items)
    if whole is not None:
        return whole, present
    if owners is None:
        return np.asarray([_as_text(v) for v in items], dtype=str), present
    out = object_array(items)
    groups = owners[present]
    for owner in np.unique(groups).tolist():
        where = np.flatnonzero(groups == owner)
        part = _homogeneous(out[where].tolist())
        cast: list[Any]
        if part is None:
            cast = [_as_text(v) for v in out[where].tolist()]
        else:
            cast = list(part) if part.dtype.kind == "M" else part.tolist()
        out[where] = object_array(cast)
    again = _homogeneous(out.tolist())
    return (out if again is None else again), present


def time_key(times: NDArray[np.int64], /) -> NDArray[np.int64]:
    """Sort key of assignment times: the epoch means "from the beginning", so it is first."""
    return np.where(times == 0, _INT64_MIN, times)


class Attr:
    """One attribute, stored sparsely: which row has which value (and since when).

    ``rows`` are ascending. ``times`` (epoch nanoseconds, objects only) are ascending inside a
    row in the order of `time_key`.
    """

    __slots__ = ("rows", "times", "values")

    def __init__(
        self, rows: NDArray[np.int64], values: NDArray[Any], times: NDArray[np.int64] | None = None
    ) -> None:
        self.rows = read_only(rows)
        self.values = read_only(values)
        self.times = None if times is None else read_only(times)

    def __getstate__(self) -> tuple[Any, ...]:
        return self.rows, self.values, self.times

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        Attr.__init__(self, *state)

    def take(
        self, keep: NDArray[np.bool_], new_index: NDArray[np.int64], owners: NDArray[np.int64]
    ) -> Attr | None:
        """The attribute after dropping rows; ``None`` if no value is left."""
        chosen = keep[self.rows]
        if chosen.all():
            return Attr(new_index[self.rows], self.values, self.times)
        if not chosen.any():
            return None
        values = self.values[chosen]
        if values.dtype.kind == "O":
            values, _ = typed(values, owners[self.rows[chosen]])
        times = None if self.times is None else self.times[chosen]
        return Attr(new_index[self.rows[chosen]], values, times)

    def as_of(self, n: int, at: np.datetime64 | None) -> tuple[NDArray[np.int64], NDArray[Any]]:
        """Rows with a value at time ``at`` (``None``: at the end) and those values."""
        if self.times is None:
            return self.rows, self.values
        known = np.ones(self.rows.shape[0], dtype=bool)
        if at is not None:
            known = time_key(self.times) <= at.astype("datetime64[ns]").astype(np.int64)
        rows, values = self.rows[known], self.values[known]
        last = np.ones(rows.shape[0], dtype=bool)
        last[:-1] = rows[1:] != rows[:-1]
        return rows[last], values[last]

    def initial(self) -> tuple[NDArray[np.int64], NDArray[Any]]:
        """Rows with a value from the beginning, and those values."""
        assert self.times is not None
        first = self.times == 0
        return self.rows[first], self.values[first]


def dense(rows: NDArray[np.int64], values: NDArray[Any], n: int, /) -> NDArray[Any]:
    """Spread values over ``n`` rows. Gaps are ``nan`` / ``NaT`` for numbers and times, else
    ``None`` (which makes an ``object`` column). Integers too large for a float use ``None``."""
    if rows.shape[0] == n:
        return values
    kind = values.dtype.kind
    if kind == "i" and bool(((values >= EXACT) | (values <= -EXACT)).any()):
        kind = "O"
    out: NDArray[Any]
    if kind in "if":
        out = np.full(n, np.nan)
    elif kind == "M":
        out = np.full(n, np.datetime64("NaT", "ns"))
    else:
        out = np.full(n, None, dtype=object)
        values = object_array(values.tolist())
    out[rows] = values
    return out


# ---------------------------------------------------------------------- identity


def same_values(a: NDArray[Any], b: NDArray[Any], /) -> bool:
    """Exact equality of two columns: same kind, same values."""
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    if a.dtype.kind == "O":
        x, y = a.tolist(), b.tolist()
        return list(map(type, x)) == list(map(type, y)) and bool(x == y)
    return bool(np.array_equal(a, b))


def hash_array(digest: Any, arr: NDArray[Any], /) -> None:
    """Feed a column into a hash, independent of platform and string width."""
    kind = arr.dtype.kind
    digest.update(f"|{kind}{arr.shape[0]}|".encode())
    if kind in "iuM":
        digest.update(np.ascontiguousarray(arr).astype("<i8").tobytes())
    elif kind == "f":
        digest.update((np.ascontiguousarray(arr, dtype="<f8") + 0.0).tobytes())
    elif kind == "b":
        digest.update(np.ascontiguousarray(arr).tobytes())
    elif kind == "U":
        items = arr.tolist()
        digest.update(np.char.str_len(arr).astype("<i8").tobytes() if items else b"")
        digest.update("".join(items).encode("utf-8", "surrogatepass"))
    else:
        text = [str(v) if isinstance(v, np.datetime64) else v for v in arr.tolist()]
        digest.update(repr(text).encode("utf-8", "surrogatepass"))
