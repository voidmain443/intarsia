"""Adapters from other libraries' tables to plain columns (internal).

Libraries are recognized through ``sys.modules``: an object can only come from a library
that is already imported, so nothing is ever imported just to look.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    OptionalDependencyError,
    SchemaError,
    Table,
    import_optional,
    is_missing,
    object_array,
)
from intarsia.interop._columns import Coded, Column, normalize

__all__ = ["embedded_schema", "frame_columns"]


def _unique_names(names: Iterable[Any]) -> list[str]:
    out = [n if isinstance(n, str) else str(n) for n in names]
    if len(set(out)) != len(out):
        repeated = sorted({n for n in out if out.count(n) > 1})
        raise SchemaError(f"column names must be unique; {repeated} occur more than once")
    return out


def _isinstance(data: Any, module: str, *names: str) -> bool:
    mod = sys.modules.get(module)
    kinds = tuple(k for k in (getattr(mod, n, None) for n in names) if isinstance(k, type))
    return bool(kinds) and isinstance(data, kinds)


def frame_columns(data: Any, /) -> dict[str, Column] | None:
    """Return the columns of a table object of any library, or ``None`` if it is not one."""
    if isinstance(data, Table):
        return {name: data[name] for name in data.columns}
    if isinstance(data, np.ndarray) and data.dtype.names is not None:
        return {name: np.asarray(data[name]).ravel() for name in data.dtype.names}
    if _isinstance(data, "pandas", "DataFrame"):
        return _pandas(data)
    if _isinstance(data, "polars", "LazyFrame"):
        data = data.collect()
    if _isinstance(data, "polars", "DataFrame"):
        return _polars(data)
    if _isinstance(data, "pyarrow", "RecordBatchReader"):
        return _arrow(data.read_all())
    if _isinstance(data, "pyarrow", "Table", "RecordBatch"):
        return _arrow(data)
    if _isinstance(data, "pyarrow.dataset", "Dataset", "Scanner"):
        return _arrow(data.to_table())
    if _isinstance(data, "duckdb", "DuckDBPyRelation"):
        return _duckdb(data)
    if isinstance(data, type):
        return None
    if hasattr(data, "__arrow_c_stream__") or hasattr(data, "__arrow_c_array__"):
        return _capsule(data)
    if hasattr(data, "__dataframe__"):
        return _interchange(data)
    for method in ("to_pyarrow", "to_arrow", "to_pandas", "toPandas"):
        convert = getattr(data, method, None)
        if callable(convert):
            result = convert()
            return None if type(result) is type(data) else frame_columns(result)
    if hasattr(data, "description") and hasattr(data, "fetchall"):
        return _cursor(data)
    return None


# ---------------------------------------------------------------------- pandas


def _pandas(frame: Any) -> dict[str, Column]:
    named = [n for n in frame.index.names if n is not None and n not in frame.columns]
    if named:  # e.g. the result of a group-by, or set_index("case_id")
        frame = frame.reset_index(level=named)
    names = _unique_names(frame.columns)
    return {name: _pandas_series(frame.iloc[:, i]) for i, name in enumerate(names)}


def _pandas_series(series: Any) -> Column:
    dtype = series.dtype
    if isinstance(dtype, np.dtype):
        out: NDArray[Any] = series.to_numpy()
        return out
    name = type(dtype).__name__
    if name == "CategoricalDtype":
        categories = normalize(_pandas_series(series.cat.categories.to_series()))
        return Coded(categories, series.cat.codes.to_numpy())
    if name == "DatetimeTZDtype":
        utc: NDArray[Any] = series.dt.tz_convert(None).to_numpy()
        return utc
    if name == "ArrowDtype" or getattr(dtype, "storage", None) == "pyarrow":
        pa = import_optional("pyarrow", purpose="reading Arrow-backed pandas columns")
        return _arrow_column(pa.array(series.array), pa)
    if name == "PeriodDtype":
        return _pandas_series(series.dt.to_timestamp())
    kind = getattr(dtype, "kind", "O")
    if kind in "iufb" and hasattr(dtype, "numpy_dtype"):  # masked: Int64, Float64, boolean
        mask = series.isna().to_numpy()
        plain = series.to_numpy(dtype=dtype.numpy_dtype, na_value=0)
        return np.ma.MaskedArray(plain, mask=mask) if mask.any() else plain
    return np.asarray(series, dtype=object)


# ---------------------------------------------------------------------- polars


def _polars(frame: Any) -> dict[str, Column]:
    pl = sys.modules["polars"]
    return {s.name: _polars_series(s, pl) for s in frame.get_columns()}


def _polars_series(series: Any, pl: Any) -> Column:
    dtype = series.dtype
    base = dtype.base_type()
    if base in (pl.String, pl.Categorical, pl.Enum):
        return _polars_text(series, pl)
    if base is pl.Datetime and dtype.time_zone is not None:
        series = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    elif base is pl.Decimal:
        if dtype.scale == 0:
            whole = series.cast(pl.Int64, strict=False)
            if whole.null_count() != series.null_count():  # beyond int64
                return series.to_list()  # type: ignore[no-any-return]
            series, dtype = whole, whole.dtype
            if series.null_count():
                return series.to_list()  # type: ignore[no-any-return]
        else:
            series = series.cast(pl.Float64, strict=False)
    elif dtype.is_integer():
        if series.null_count() or base not in (pl.Int64, pl.Int32, pl.Int16, pl.Int8):
            return series.to_list()  # type: ignore[no-any-return]
    elif (
        (base is pl.Boolean and series.null_count())
        or dtype.is_nested()
        or base in (pl.Object, pl.Null, pl.Binary, pl.Time)
    ):
        return series.to_list()  # type: ignore[no-any-return]
    out: NDArray[Any] = series.to_numpy()
    return out


def _polars_text(series: Any, pl: Any) -> Coded:
    """Text by its distinct values, so that only those become Python objects."""
    if series.dtype.base_type() is pl.String:
        series = series.cast(pl.Categorical)
    distinct = series.drop_nulls().unique()
    numbers = distinct.to_physical().cast(pl.Int64).to_numpy()
    codes = series.to_physical().cast(pl.Int64).fill_null(-1).to_numpy()
    # The numbers of a categorical are shared by the whole process: renumber from zero.
    position = np.full(int(numbers.max(initial=-1)) + 2, -1, dtype=np.int64)
    position[numbers] = np.arange(numbers.shape[0])
    return Coded(object_array(distinct.cast(pl.String).to_list()), position[codes])


# ---------------------------------------------------------------------- arrow


def _arrow(table: Any) -> dict[str, Column]:
    pa = sys.modules["pyarrow"]
    names = _unique_names(table.schema.names)
    return {name: _arrow_column(table.column(i), pa) for i, name in enumerate(names)}


def embedded_schema(data: Any, /) -> dict[str, Any] | None:
    """The roles that ``to_arrow`` and ``to_pandas`` stored next to the data."""
    if _isinstance(data, "pandas", "DataFrame"):
        return _checked_schema(data.attrs.get("intarsia"))
    if not _isinstance(data, "pyarrow", "Table", "RecordBatch"):
        return None
    return decode_schema((data.schema.metadata or {}).get(b"intarsia"))


def decode_schema(raw: bytes | str | None, /) -> dict[str, Any] | None:
    """Parse the ``intarsia`` metadata entry; anything unexpected counts as absent."""
    if raw is None:
        return None
    try:
        found = json.loads(raw)
    except ValueError:
        return None
    return _checked_schema(found)


def _checked_schema(found: Any) -> dict[str, Any] | None:
    if isinstance(found, dict) and isinstance(found.get("roles"), dict):
        return found
    return None


def _is_text(kind: Any, types: Any) -> bool:
    return types.is_string(kind) or types.is_large_string(kind) or str(kind) == "string_view"


def _arrow_column(column: Any, pa: Any) -> Column:
    types = pa.types
    kind = column.type
    if isinstance(column, pa.ChunkedArray):
        if types.is_dictionary(kind):
            column = column.unify_dictionaries()
        column = column.combine_chunks()
        if isinstance(column, pa.ChunkedArray):  # too large for one array
            column = pa.concat_arrays([c.cast(pa.large_string()) for c in column.chunks])
            kind = column.type
    if isinstance(kind, pa.BaseExtensionType) and "uuid" not in str(kind):
        column, kind = column.storage, kind.storage_type
    if _is_text(kind, types):
        column = column.dictionary_encode()
        kind = column.type
    if types.is_dictionary(kind):
        codes = column.indices.cast(pa.int64()).fill_null(-1).to_numpy(zero_copy_only=False)
        values = column.dictionary
        plain = values.type
        if _is_text(plain, types):
            return Coded(object_array(values.to_pylist()), codes)
        return Coded(normalize(_arrow_column(values, pa)), codes)
    if types.is_decimal(kind):
        if kind.scale != 0:
            out: NDArray[Any] = column.cast(pa.float64()).to_numpy(zero_copy_only=False)
            return out
        return column.to_pylist()  # type: ignore[no-any-return]
    simple = types.is_floating(kind) or (types.is_temporal(kind) and not types.is_time(kind))
    if simple and "month_day_nano" not in str(kind):
        return column.to_numpy(zero_copy_only=False)  # type: ignore[no-any-return]
    if (types.is_integer(kind) or types.is_boolean(kind)) and column.null_count == 0:
        return column.to_numpy(zero_copy_only=False)  # type: ignore[no-any-return]
    return column.to_pylist()  # type: ignore[no-any-return]


# ---------------------------------------------------------------------- duckdb, protocols


def _duckdb(relation: Any) -> dict[str, Column]:
    names = _unique_names(relation.columns)
    kinds = [str(t) for t in relation.dtypes]
    # DuckDB hands these over as floats, which rounds large ids; sum() of integers is one.
    wide = [
        k in ("HUGEINT", "UHUGEINT") or (k.startswith("DECIMAL") and k.endswith(",0)"))
        for k in kinds
    ]
    if any(wide):
        quoted = ['"' + n.replace('"', '""') + '"' for n in names]
        relation = relation.project(
            ", ".join(
                f"CAST({q} AS VARCHAR) AS {q}" if w else q
                for q, w in zip(quoted, wide, strict=True)
            )
        )
    raw = relation.fetchnumpy()
    out: dict[str, Column] = {}
    for name, as_text in zip(names, wide, strict=True):
        values = raw[name]
        if as_text:
            values = [None if is_missing(v) else int(v) for v in values.tolist()]
        out[name] = values
    return out


def _capsule(data: Any) -> dict[str, Column]:
    """Anything with the Arrow PyCapsule interface, through pyarrow or polars."""
    try:
        pa = import_optional("pyarrow")
    except OptionalDependencyError:
        try:
            pl = import_optional("polars")
        except OptionalDependencyError:
            raise OptionalDependencyError(
                f"reading a {type(data).__name__} through the Arrow PyCapsule interface needs "
                'pyarrow or polars. Install one with: pip install "intarsia[arrow]"'
            ) from None
        return _polars(pl.DataFrame(data))
    if hasattr(data, "__arrow_c_stream__"):
        return _arrow(pa.RecordBatchReader.from_stream(data).read_all())
    return _arrow(pa.record_batch(data))


def _interchange(data: Any) -> dict[str, Column]:
    """Anything with the (older) dataframe interchange protocol ``__dataframe__``."""
    import_optional("pyarrow", purpose=f"reading a {type(data).__name__} through __dataframe__")
    interchange = import_optional("pyarrow.interchange")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some producers warn that the protocol is old
        return _arrow(interchange.from_dataframe(data))


def _cursor(cursor: Any) -> dict[str, Column]:
    """A DB-API cursor after ``execute`` (sqlite3 and every database driver)."""
    if cursor.description is None:
        raise SchemaError("the database cursor holds no result; execute a SELECT first")
    names = _unique_names(d[0] for d in cursor.description)
    rows = cursor.fetchall()
    return {name: [row[i] for row in rows] for i, name in enumerate(names)}


def mapping_columns(data: Mapping[Any, Any], /) -> dict[str, Column]:
    """Columns of a dict whose values are arrays, lists, iterables or series of any library."""
    out: dict[str, Column] = {}
    for name, values in data.items():
        if isinstance(values, np.ndarray | list | Coded):
            out[name] = values
        elif _isinstance(values, "pandas", "Series"):
            out[name] = _pandas_series(values)
        elif _isinstance(values, "polars", "Series"):
            out[name] = _polars_series(values, sys.modules["polars"])
        elif _isinstance(values, "pyarrow", "Array", "ChunkedArray"):
            out[name] = _arrow_column(values, sys.modules["pyarrow"])
        elif isinstance(values, str | bytes) or not isinstance(values, Iterable):
            raise SchemaError(
                f"column {name!r} is the single value {values!r}; a dict of columns holds one "
                "sequence of values per column. For one event write [{...}]."
            )
        else:
            out[name] = np.asarray(values) if hasattr(values, "__array__") else list(values)
    return out


def record_columns(rows: list[Mapping[str, Any]], /) -> dict[str, Column]:
    """Columns of a list of dicts; keys missing from a row are missing values."""
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return {key: [row.get(key) for row in rows] for key in keys}
