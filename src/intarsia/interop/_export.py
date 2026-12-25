"""Exports of an event log to pandas, polars, Arrow and DuckDB."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    EventLog,
    OptionalDependencyError,
    PieceError,
    SchemaError,
    import_optional,
    nested_lists,
)

__all__ = ["role_metadata", "schema_metadata", "to_arrow", "to_duckdb", "to_pandas", "to_polars"]


def _columns(log: EventLog, case_attributes: bool) -> dict[str, NDArray[Any]]:
    """Every column except the activity, in the original order."""
    if not isinstance(log, EventLog):
        raise PieceError(f"expected an EventLog, got {type(log).__name__}")
    return log.to_columns(case_attributes=case_attributes)


@contextlib.contextmanager
def _unicode_errors() -> Iterator[None]:
    """Python text may hold half of a surrogate pair, the columns of other libraries may not."""
    try:
        yield
    except UnicodeEncodeError as exc:
        raise SchemaError(
            f"{exc.object!r} is not valid Unicode text and cannot be exported"
        ) from None


def _objects(log: EventLog, name: str, arr: NDArray[Any]) -> NDArray[Any]:
    """Text as shared ``str`` objects: libraries read those faster than NumPy strings."""
    if name == log.roles.case:
        return log.case_ids.astype(object)[log.case_index]
    return arr.astype(object)


def _as_text(arr: NDArray[Any]) -> list[str | None]:
    return [None if v is None else str(v) for v in arr.tolist()]


def role_metadata(log: EventLog) -> dict[str, Any]:
    """What a table does not say about the log it came from; holds only JSON values."""
    return {
        "version": 1,
        "roles": log.roles.as_dict(),
        "case_attributes": list(log.case_columns),
        "objects": [
            *(name for name in log.columns if log[name].dtype.kind == "O"),
            *(name for name in log.case_columns if log.case_attr(name).dtype.kind == "O"),
        ],
    }


def schema_metadata(log: EventLog) -> str:
    """:func:`role_metadata` as JSON, for the metadata of an Arrow schema."""
    return json.dumps(role_metadata(log), ensure_ascii=False)


def to_pandas(log: EventLog, /, *, case_attributes: bool = True, categorical: bool = True) -> Any:
    """Return the log as a ``pandas.DataFrame``, one row per event.

    Parameters
    ----------
    log
        The log to export.
    case_attributes
        Include the case attributes, repeated on every event of the case.
    categorical
        Store the activity as a categorical column.

    Returns
    -------
    pandas.DataFrame
        Your column names, in canonical event order; timestamps are ``datetime64[ns]``
        (naive UTC). The roles travel in ``frame.attrs["intarsia"]``, which pandas carries
        along when you filter, sort or add columns, so ``as_log(frame)`` needs no
        arguments and restores an equal log.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.interop import to_pandas
    >>> to_pandas(ia.EventLog.from_text("ab, a"))
       case_id activity
    0        0        a
    1        0        b
    2        1        a
    >>> log = ia.as_log([{"Order No": 7, "Step": "pay"}], case="Order No", activity="Step")
    >>> ia.as_log(to_pandas(log)).equals(log)
    True
    """
    pd = import_optional("pandas", purpose="to_pandas()")
    data: dict[str, Any] = {}
    for name, arr in _columns(log, case_attributes).items():
        if name == log.roles.activity:
            labels = pd.Categorical.from_codes(log.activity_codes, list(log.activities))
            data[name] = labels if categorical else labels.astype(object)
        elif arr.dtype.kind == "U":
            data[name] = _objects(log, name, arr)
        else:
            data[name] = arr
    frame = pd.DataFrame(data)
    frame.attrs["intarsia"] = role_metadata(log)
    return frame


@_unicode_errors()
def to_polars(log: EventLog, /, *, case_attributes: bool = True, categorical: bool = True) -> Any:
    """Return the log as a ``polars.DataFrame``, one row per event.

    The parameters are those of :func:`to_pandas`. Columns that mix types are converted to
    text, because a polars column has one type. A polars frame has no place to remember the
    roles: come back with ``as_log(frame, roles=log)``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.interop import to_polars
    >>> to_polars(ia.EventLog.from_text("ab, a")).to_dicts()[1]
    {'case_id': 0, 'activity': 'b'}
    """
    pl = import_optional("polars", purpose="to_polars()")
    series = []
    for name, arr in _columns(log, case_attributes).items():
        if name == log.roles.activity:
            vocabulary = pl.Series(name, list(log.activities), dtype=pl.String)
            column = vocabulary.gather(pl.Series(log.activity_codes.astype(np.uint32)))
            series.append(column.cast(pl.Categorical) if categorical else column)
        elif arr.dtype.kind == "U":
            series.append(pl.Series(name, _objects(log, name, arr).tolist(), dtype=pl.String))
        elif arr.dtype.kind == "O":
            try:
                series.append(pl.Series(name, nested_lists(arr), strict=True))
            except (TypeError, OverflowError, pl.exceptions.PolarsError):
                series.append(pl.Series(name, _as_text(arr), dtype=pl.String))
        else:
            series.append(pl.Series(name, arr, nan_to_null=arr.dtype.kind == "f"))
    return pl.DataFrame(series)


@_unicode_errors()
def to_arrow(log: EventLog, /, *, case_attributes: bool = True, categorical: bool = True) -> Any:
    """Return the log as a ``pyarrow.Table``, one row per event.

    The parameters are those of :func:`to_pandas`; a categorical activity is a dictionary
    column. The roles travel in the schema metadata, so ``as_log(to_arrow(log))`` restores
    an equal log, case attributes included. Columns that mix types are converted to text.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.interop import to_arrow
    >>> log = ia.EventLog.from_text("ab, a")
    >>> to_arrow(log).column_names, ia.as_log(to_arrow(log)).equals(log)
    (['case_id', 'activity'], True)
    """
    pa = import_optional("pyarrow", purpose="to_arrow()")
    data: dict[str, Any] = {}
    for name, arr in _columns(log, case_attributes).items():
        if name == log.roles.activity:
            labels = pa.DictionaryArray.from_arrays(
                pa.array(log.activity_codes), pa.array(list(log.activities), type=pa.string())
            )
            data[name] = labels if categorical else labels.dictionary_decode()
        elif arr.dtype.kind == "U":
            data[name] = pa.array(_objects(log, name, arr), type=pa.string())
        elif arr.dtype.kind == "O":
            try:
                data[name] = pa.array(nested_lists(arr))
            except (pa.ArrowException, TypeError, OverflowError):
                data[name] = pa.array(_as_text(arr), type=pa.string())
        else:
            data[name] = pa.array(arr, from_pandas=True)
    return pa.table(data).replace_schema_metadata({"intarsia": schema_metadata(log)})


def to_duckdb(
    log: EventLog,
    connection: Any,
    name: str,
    /,
    *,
    case_attributes: bool = True,
    replace: bool = False,
) -> Any:
    """Store the log as a table of a DuckDB database.

    DuckDB intervals count microseconds: finer durations are cut off.

    Parameters
    ----------
    log
        The log to export.
    connection
        An open ``duckdb`` connection.
    name
        Name of the table to create.
    case_attributes
        Include the case attributes, repeated on every event of the case.
    replace
        Overwrite an existing table of that name; otherwise that is an error.

    Returns
    -------
    duckdb.DuckDBPyRelation
        The new table.

    Examples
    --------
    >>> import duckdb
    >>> import intarsia as ia
    >>> from intarsia.interop import to_duckdb
    >>> with duckdb.connect() as connection:
    ...     table = to_duckdb(ia.EventLog.from_text("ab, a"), connection, "events")
    ...     table.aggregate("activity, count(*) AS n", "activity").order("activity").fetchall()
    [('a', 2), ('b', 1)]
    """
    duckdb = import_optional("duckdb", purpose="to_duckdb()")
    if not hasattr(connection, "register"):
        raise PieceError(
            f"to_duckdb needs an open DuckDB connection, got {type(connection).__name__}"
        )
    source: Any
    try:
        source = to_arrow(log, case_attributes=case_attributes, categorical=False)
    except OptionalDependencyError:
        source = {
            column: arr.astype(object) if arr.dtype.kind == "U" else np.array(arr)
            for column, arr in _columns(log, case_attributes).items()
        }
    quoted = '"' + name.replace('"', '""') + '"'
    view = "intarsia_export"
    connection.register(view, source)
    try:
        create = "CREATE OR REPLACE TABLE" if replace else "CREATE TABLE"
        connection.execute(f"{create} {quoted} AS SELECT * FROM {view}")
    except duckdb.CatalogException as exc:
        raise SchemaError(
            f"cannot create the table {name!r}: {exc}. Pass replace=True to overwrite it."
        ) from None
    finally:
        connection.unregister(view)
    return connection.sql(f"SELECT * FROM {quoted}")
