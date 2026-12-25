"""Parquet and Arrow IPC files, through pyarrow or polars."""

from __future__ import annotations

import io
from collections.abc import Sequence
from types import ModuleType
from typing import IO, Any, Literal

from intarsia.core import (
    AUTO,
    EventLog,
    OptionalDependencyError,
    OptionError,
    ParseError,
    PieceError,
    Table,
    import_optional,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg
from intarsia.interop._aslog import from_embedded
from intarsia.interop._columns import Column, build_log
from intarsia.interop._export import schema_metadata, to_arrow, to_polars
from intarsia.interop._frames import decode_schema, frame_columns
from intarsia.io._files import PathLike, describe, open_input, reader
from intarsia.io._writer import writer

__all__ = ["arrow_columns", "read_arrow", "read_parquet", "write_arrow", "write_parquet"]

_Engine = Literal["auto", "pyarrow", "polars"]
_Format = Literal["parquet", "arrow"]


def _library(engine: str, purpose: str) -> tuple[str, ModuleType]:
    if engine not in ("auto", "pyarrow", "polars"):
        raise OptionError(f"engine must be 'auto', 'pyarrow' or 'polars', got {engine!r}")
    if engine != "auto":
        return engine, import_optional(engine, purpose=purpose)
    for name in ("pyarrow", "polars"):
        try:
            return name, import_optional(name)
        except OptionalDependencyError:
            continue
    raise OptionalDependencyError(
        f"{purpose} needs pyarrow or polars, and neither is installed. Install one with: "
        'pip install "intarsia[arrow]" or pip install "intarsia[polars]"'
    )


def _load(
    source: Any, form: _Format, engine: str
) -> tuple[dict[str, Column], dict[str, Any] | None]:
    """Columns and embedded roles of a file."""
    name, library = _library(engine, f"read_{form}()")
    failures: tuple[type[Exception], ...] = (OSError, ValueError)
    if name == "polars":
        failures = (*failures, library.exceptions.PolarsError)
    with open_input(source) as handle:
        if name == "polars":
            # polars reads from the file descriptor, whose position a buffered file hides.
            handle = io.BytesIO(handle.read())
        try:
            if name == "pyarrow":
                if form == "parquet":
                    frame = import_optional("pyarrow.parquet").ParquetFile(handle).read()
                else:
                    ipc = import_optional("pyarrow.ipc")
                    try:
                        frame = ipc.open_file(handle).read_all()
                    except library.ArrowInvalid:  # the streaming variant of the format
                        handle.seek(0)
                        frame = ipc.open_stream(handle).read_all()
                raw = (frame.schema.metadata or {}).get(b"intarsia")
            elif form == "parquet":
                frame = library.read_parquet(handle)
                handle.seek(0)
                raw = library.read_parquet_metadata(handle).get("intarsia")
            else:
                raw = None
                try:
                    frame = library.read_ipc(handle)
                except library.exceptions.PolarsError:  # the streaming variant
                    handle.seek(0)
                    frame = library.read_ipc_stream(handle)
        except failures as exc:
            if isinstance(exc, FileNotFoundError | IsADirectoryError):
                raise
            raise ParseError(f"{describe(source)} is not a readable {form} file: {exc}") from None
    columns = frame_columns(frame)
    assert columns is not None
    return columns, decode_schema(raw)


def arrow_columns(path: PathLike | IO[bytes], form: _Format, /) -> dict[str, Column]:
    """Read a file as columns, without roles (internal)."""
    return _load(path, form, "auto")[0]


def _read(
    source: Any, form: _Format, engine: str, roles: dict[str, Any], **settings: Any
) -> EventLog:
    columns, embedded = _load(source, form, engine)
    if embedded is not None:
        return from_embedded(columns, embedded, roles, settings)
    return build_log(columns, **roles, **settings, constructor=f"read_{form}")


@reader
def read_parquet(
    path: PathLike | IO[bytes],
    /,
    *,
    case: RoleArg = AUTO,
    activity: RoleArg = AUTO,
    timestamp: OptionalRoleArg = AUTO,
    start_timestamp: OptionalRoleArg = AUTO,
    resource: OptionalRoleArg = AUTO,
    case_attributes: Sequence[str] | None = None,
    unit: str | None = None,
    timestamp_format: str | None = None,
    missing: MissingPolicy = "error",
    engine: _Engine = "auto",
) -> EventLog:
    """Read an event log from a Parquet file with one row per event.

    Files written by :func:`write_parquet` remember their roles and case attributes; for
    others the roles are inferred or given, as in :func:`intarsia.as_log`.

    Parameters
    ----------
    path
        The file, or a file object opened in binary mode.
    case, activity, timestamp, start_timestamp, resource, case_attributes
        As in :func:`intarsia.as_log`.
    unit, timestamp_format, missing
        As in :func:`intarsia.as_log`.
    engine
        ``"pyarrow"``, ``"polars"``, or ``"auto"`` for the first one installed.

    Raises
    ------
    OptionalDependencyError
        If neither pyarrow nor polars is installed.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac", start="2024-01-01")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.parquet"
    ...     ia.io.write_parquet(log, path)
    ...     ia.read_parquet(path).equals(log)
    True
    """
    roles = {
        "case": case,
        "activity": activity,
        "timestamp": timestamp,
        "start_timestamp": start_timestamp,
        "resource": resource,
    }
    return _read(
        path,
        "parquet",
        engine,
        roles,
        case_attributes=case_attributes,
        unit=unit,
        timestamp_format=timestamp_format,
        missing=missing,
    )


@reader
def read_arrow(
    path: PathLike | IO[bytes],
    /,
    *,
    case: RoleArg = AUTO,
    activity: RoleArg = AUTO,
    timestamp: OptionalRoleArg = AUTO,
    start_timestamp: OptionalRoleArg = AUTO,
    resource: OptionalRoleArg = AUTO,
    case_attributes: Sequence[str] | None = None,
    unit: str | None = None,
    timestamp_format: str | None = None,
    missing: MissingPolicy = "error",
    engine: _Engine = "auto",
) -> EventLog:
    """Read an event log from an Arrow IPC file (also called Feather), or an IPC stream.

    The parameters are those of :func:`read_parquet`. The polars engine cannot see the
    roles stored by :func:`write_arrow`; it infers them.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.arrow"
    ...     ia.io.write_arrow(ia.EventLog.from_text("abc*2, ac"), path)
    ...     ia.io.read_arrow(path)
    EventLog(3 cases · 8 events · 3 activities)
    """
    roles = {
        "case": case,
        "activity": activity,
        "timestamp": timestamp,
        "start_timestamp": start_timestamp,
        "resource": resource,
    }
    return _read(
        path,
        "arrow",
        engine,
        roles,
        case_attributes=case_attributes,
        unit=unit,
        timestamp_format=timestamp_format,
        missing=missing,
    )


def _frame(log: EventLog | Table, name: str, case_attributes: bool, function: str) -> Any:
    if isinstance(log, Table):
        return log.to_arrow() if name == "pyarrow" else log.to_polars()
    if not isinstance(log, EventLog):
        raise PieceError(f"{function} expects an EventLog or a Table, got {type(log).__name__}")
    export = to_arrow if name == "pyarrow" else to_polars
    return export(log, case_attributes=case_attributes)


@writer
def write_parquet(
    log: EventLog | Table,
    path: PathLike,
    /,
    *,
    case_attributes: bool = True,
    engine: _Engine = "auto",
) -> None:
    """Write an event log (one row per event) or a ``Table`` to a Parquet file.

    The roles and the names of the case attributes are stored in the file metadata, so
    :func:`read_parquet` restores an equal log.

    Parameters
    ----------
    log
        What to write.
    path
        Target file.
    case_attributes
        Include the case attributes, repeated on every event.
    engine
        ``"pyarrow"``, ``"polars"``, or ``"auto"`` for the first one installed.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.parquet"
    ...     ia.io.write_parquet(log, path)
    ...     ia.read_parquet(path) == log
    True
    """
    name, _ = _library(engine, "write_parquet()")
    frame = _frame(log, name, case_attributes, "write_parquet")
    if name == "pyarrow":
        import_optional("pyarrow.parquet").write_table(frame, path)
    else:
        metadata = {"intarsia": schema_metadata(log)} if isinstance(log, EventLog) else None
        frame.write_parquet(path, metadata=metadata)


@writer
def write_arrow(
    log: EventLog | Table,
    path: PathLike,
    /,
    *,
    case_attributes: bool = True,
    engine: _Engine = "auto",
) -> None:
    """Write an event log or a ``Table`` to an Arrow IPC file (``.arrow``, ``.feather``).

    The parameters are those of :func:`write_parquet`. Only the pyarrow engine stores the
    roles in the file.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.arrow"
    ...     ia.io.write_arrow(log, path)
    ...     ia.as_log(path) == log
    True
    """
    name, library = _library(engine, "write_arrow()")
    frame = _frame(log, name, case_attributes, "write_arrow")
    if name == "pyarrow":
        ipc = import_optional("pyarrow.ipc")
        with library.OSFile(str(path), "wb") as sink, ipc.new_file(sink, frame.schema) as writer:
            writer.write_table(frame)
    else:
        frame.write_ipc(path)
