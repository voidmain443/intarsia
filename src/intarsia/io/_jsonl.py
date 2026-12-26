"""JSON Lines files: one JSON object per event."""

from __future__ import annotations

import datetime as dt
import json
import warnings
from collections.abc import Sequence
from typing import IO, Any, Literal

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    AUTO,
    EventLog,
    OptionalDependencyError,
    OptionError,
    ParseError,
    PieceError,
    Table,
    import_optional,
    infer_roles,
    to_seconds,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg
from intarsia.interop._columns import Coded, Column, build_log, infer_text
from intarsia.interop._frames import frame_columns, record_columns
from intarsia.io._csv import time_texts
from intarsia.io._files import PathLike, decode, describe, open_output, read_bytes, reader
from intarsia.io._writer import writer

__all__ = ["jsonl_columns", "read_jsonl", "write_jsonl"]

_CHUNK = 20_000


@reader
def read_jsonl(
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
    encoding: str | None = None,
    engine: Literal["auto", "python", "pyarrow"] = "auto",
) -> EventLog:
    """Read an event log from a JSON Lines file with one object per event.

    A file holding one JSON array of objects is accepted too. JSON types are kept; text
    columns made of ISO-8601 timestamps become timestamps.

    Parameters
    ----------
    path
        The file (``.gz`` is fine), or a file object opened in binary mode.
    case, activity, timestamp, start_timestamp, resource, case_attributes
        As in :func:`intarsia.as_log`.
    unit, timestamp_format, missing
        As in :func:`intarsia.as_log`.
    encoding
        Text encoding, by default UTF-8.
    engine
        ``"python"`` for the standard library, ``"pyarrow"`` for a faster parser with the
        same result, ``"auto"`` to use pyarrow for files above 1 MB if it is installed.

    Examples
    --------
    >>> import io
    >>> from intarsia.io import read_jsonl
    >>> file = io.BytesIO(b'{"user": "u1", "event": "open"}\\n{"user": "u1", "event": "buy"}\\n')
    >>> read_jsonl(file).to_traces()
    [('open', 'buy')]
    """
    columns = _load(path, encoding, engine)
    roles = infer_roles(
        columns,
        case=case,
        activity=activity,
        timestamp=timestamp,
        start_timestamp=start_timestamp,
        resource=resource,
        constructor="read_jsonl",
    )
    return build_log(
        _with_times(columns, roles.columns()),
        case=roles.case,
        activity=roles.activity,
        timestamp=roles.timestamp,
        start_timestamp=roles.start_timestamp,
        resource=roles.resource,
        case_attributes=case_attributes,
        unit=unit,
        timestamp_format=timestamp_format,
        missing=missing,
        constructor="read_jsonl",
    )


def jsonl_columns(
    path: PathLike | IO[bytes], /, *, encoding: str | None = None
) -> dict[str, Column]:
    """Read a JSON Lines file as columns, without roles (internal)."""
    return _with_times(_load(path, encoding, "python"), ())


def _with_times(columns: dict[str, Column], keep: Sequence[str]) -> dict[str, Column]:
    out: dict[str, Column] = {}
    for name, values in columns.items():
        if isinstance(values, Coded) and values.categories.dtype.kind == "O":
            values = [*values.categories.tolist(), None]
            codes = columns[name].codes  # type: ignore[union-attr]
            if name not in keep:
                inferred = infer_text(values[:-1], times_only=True)
                if inferred.categories.dtype.kind == "M":
                    out[name] = Coded(inferred.categories, np.append(inferred.codes, -1)[codes])
                    continue
            out[name] = columns[name]
        elif (
            name not in keep
            and isinstance(values, list)
            and {str} <= set(map(type, values)) <= {str, type(None)}
        ):
            inferred = infer_text(values, times_only=True)
            out[name] = inferred if inferred.categories.dtype.kind == "M" else values
        else:
            out[name] = values
    return out


def _load(source: Any, encoding: str | None, engine: str) -> dict[str, Column]:
    if engine not in ("auto", "python", "pyarrow"):
        raise OptionError(f"engine must be 'auto', 'python' or 'pyarrow', got {engine!r}")
    if engine == "pyarrow":
        import_optional("pyarrow", purpose="read_jsonl(engine='pyarrow')")
    data = read_bytes(source)
    if engine == "pyarrow" or (engine == "auto" and len(data) >= 1 << 20 and encoding is None):
        fast = _with_pyarrow(data)
        if fast is not None:
            return fast
    return record_columns(_records(decode(data, encoding, source), source))


def _with_pyarrow(data: bytes) -> dict[str, Column] | None:
    """Columns through pyarrow, or ``None`` where it would not agree with ``json``."""
    try:
        pa = import_optional("pyarrow")
        pjson = import_optional("pyarrow.json")
    except OptionalDependencyError:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = pjson.read_json(pa.BufferReader(data))
    except Exception:  # mixed types, arrays, malformed lines: `json` decides
        return None
    types = pa.types
    simple = (types.is_string, types.is_int64, types.is_float64, types.is_boolean, types.is_null)
    if not all(any(test(field.type) for test in simple) for field in table.schema):
        return None  # nested values, or text that pyarrow turned into timestamps
    for column in table.columns:
        # pyarrow turns integers beyond int64 into floats, which merges neighboring ids.
        if types.is_float64(column.type) and not _exact(column.to_numpy()):
            return None
    return frame_columns(table)


def _exact(values: NDArray[Any]) -> bool:
    """Whether the floats are too small to be rounded integers."""
    return not (np.abs(values) >= 2**53).any()


def _records(text: str, source: Any) -> list[Any]:
    lines = [line for line in text.split("\n") if line and not line.isspace()]
    if not lines:
        raise ParseError(f"{describe(source)} is empty: expected one JSON object per line")
    if lines[0].lstrip().startswith("["):
        try:
            rows: list[Any] = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ParseError(f"{describe(source)} is not valid JSON: {exc}") from None
    else:
        rows = []
        for at in range(0, len(lines), _CHUNK):
            part = lines[at : at + _CHUNK]
            try:
                parsed = json.loads("[" + ",".join(part) + "]")
            except (ValueError, RecursionError):
                parsed = None
            if parsed is None or len(parsed) != len(part):
                parsed = [_line(line, source, at + i + 1) for i, line in enumerate(part)]
            rows.extend(parsed)
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ParseError(
                f"{describe(source)}: record {i + 1} is a JSON {type(row).__name__}, expected "
                'an object such as {"case_id": 1, "activity": "pay"}'
            )
    return rows


def _line(line: str, source: Any, number: int) -> Any:
    try:
        return json.loads(line)
    except (ValueError, RecursionError) as exc:
        shown = line if len(line) <= 80 else line[:77] + "..."
        raise ParseError(
            f"{describe(source)}, record {number}: the line {shown!r} is not JSON: {exc}"
        ) from None


def _default(value: Any) -> Any:
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else str(value)
    if isinstance(value, dt.date | dt.time):
        return value.isoformat()
    return str(value)


def _fragments(arr: NDArray[Any]) -> list[str]:
    """The cells of a column as JSON texts."""
    kind = arr.dtype.kind
    if kind == "M":
        return [f'"{t}"' if t else "null" for t in time_texts(arr)]
    if kind == "m":
        arr, kind = to_seconds(arr), "f"
    if kind in "iu":
        return list(map(str, arr.tolist()))
    if kind == "b":
        return ["true" if v else "false" for v in arr.tolist()]
    if kind == "f":
        return ["null" if v != v else json.dumps(v) for v in arr.tolist()]
    if kind == "U":
        values = arr.tolist()
        table = {v: json.dumps(v, ensure_ascii=False) for v in set(values)}
        return list(map(table.__getitem__, values))
    return [json.dumps(v, ensure_ascii=False, default=_default) for v in arr.tolist()]


@writer
def write_jsonl(log: EventLog | Table, path: PathLike, /, *, case_attributes: bool = True) -> None:
    """Write an event log (one object per event) or a ``Table`` as JSON Lines.

    Timestamps are written as ISO-8601 text in UTC, durations as seconds, missing values
    as ``null``.

    Parameters
    ----------
    log
        What to write.
    path
        Target file; a name ending in ``.gz`` is compressed.
    case_attributes
        Include the case attributes, repeated on every event.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> from intarsia.io import write_jsonl
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.jsonl"
    ...     write_jsonl(ia.EventLog.from_text("ab"), path)
    ...     print(path.read_text(encoding="utf-8"), end="")
    {"case_id": 0, "activity": "a"}
    {"case_id": 0, "activity": "b"}
    """
    if isinstance(log, EventLog):
        columns = log.to_columns(case_attributes=case_attributes)
    elif isinstance(log, Table):
        columns = {name: log[name] for name in log.columns}
    else:
        raise PieceError(f"write_jsonl expects an EventLog or a Table, got {type(log).__name__}")
    keys = [json.dumps(name, ensure_ascii=False) for name in columns]
    parts = [
        [f"{key}: {cell}" for cell in _fragments(arr)]
        for key, arr in zip(keys, columns.values(), strict=True)
    ]
    rows = ["{" + ", ".join(row) + "}\n" for row in zip(*parts, strict=True)]
    with open_output(path) as handle:
        for at in range(0, len(rows), _CHUNK):
            handle.write("".join(rows[at : at + _CHUNK]).encode("utf-8", "surrogatepass"))
