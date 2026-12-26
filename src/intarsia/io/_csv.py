"""CSV and TSV files, with the standard library or a faster parser when installed."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import IO, Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    AUTO,
    EventLog,
    OptionalDependencyError,
    OptionError,
    ParseError,
    PieceError,
    SchemaError,
    Table,
    import_optional,
    infer_roles,
)
from intarsia.core.log import MissingPolicy
from intarsia.core.roles import OptionalRoleArg, RoleArg
from intarsia.interop._columns import Column, build_log, infer_case, infer_text, plain_text
from intarsia.io._files import PathLike, decode, describe, open_output, read_bytes, reader
from intarsia.io._writer import writer

__all__ = ["Engine", "csv_columns", "read_csv", "write_csv"]

Engine: TypeAlias = Literal["auto", "python", "polars", "pyarrow", "pandas"]
_FAST = ("polars", "pyarrow", "pandas")
_FAST_FROM = 1 << 20  # below 1 MB, importing a library takes longer than parsing
_Texts: TypeAlias = "list[Sequence[str | None]]"


@reader
def read_csv(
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
    columns: Sequence[str] | None = None,
    delimiter: str | None = None,
    quotechar: str | None = '"',
    encoding: str | None = None,
    infer_types: bool = True,
    engine: Engine = "auto",
) -> EventLog:
    """Read an event log from a CSV or TSV file with one row per event.

    Parameters
    ----------
    path
        The file (``.gz`` is fine), or a file object opened in binary mode.
    case, activity, timestamp, start_timestamp, resource
        Column names of the roles, inferred from well-known names when left out.
    case_attributes
        Columns that hold one value per case.
    unit, timestamp_format, missing
        As in :func:`intarsia.as_log`.
    columns
        Column names, for a file **without** a header row.
    delimiter
        Field separator; by default found out from the file (``,`` ``;`` tab or ``|``).
    quotechar
        Quote character; ``None`` to take quotes literally.
    encoding
        Text encoding; by default UTF-8, or what a byte order mark says.
    infer_types
        Turn columns of numbers, booleans and ISO-8601 timestamps into typed columns.
        Activities are always text, and case ids become integers only if nothing is lost
        (``"007"`` stays text).
    engine
        ``"python"`` uses the standard library only; ``"polars"``, ``"pyarrow"`` and
        ``"pandas"`` split the file faster. All give the same log. ``"auto"`` takes the
        first one installed for files above 1 MB.

    Returns
    -------
    EventLog

    Raises
    ------
    ParseError
        If the file is not well-formed or not text in the given encoding.
    SchemaError
        If roles cannot be resolved or values do not fit them.

    Examples
    --------
    >>> import io
    >>> import intarsia as ia
    >>> file = io.BytesIO(b"order;step;at\\n1;create;2024-01-01 10:00\\n1;pay;2024-01-01 10:05\\n")
    >>> log = ia.read_csv(file, case="order", activity="step", timestamp="at")
    >>> log.to_traces(), log.case_ids
    ([('create', 'pay')], array([1]))
    """
    names, texts = _parse(
        path,
        columns=columns,
        delimiter=delimiter,
        quotechar=quotechar,
        encoding=encoding,
        engine=engine,
    )
    roles = infer_roles(
        names,
        case=case,
        activity=activity,
        timestamp=timestamp,
        start_timestamp=start_timestamp,
        resource=resource,
        constructor="read_csv",
    )
    times = (roles.timestamp, roles.start_timestamp)
    typed: dict[str, Column] = {}
    for name, values in zip(names, texts, strict=True):
        if name == roles.case:
            typed[name] = infer_case(values)
        elif name == roles.activity or (name in times and timestamp_format is not None):
            typed[name] = plain_text(values)
        elif infer_types or name in times:
            typed[name] = infer_text(values)
        else:
            typed[name] = plain_text(values)
    return build_log(
        typed,
        case=roles.case,
        activity=roles.activity,
        timestamp=roles.timestamp,
        start_timestamp=roles.start_timestamp,
        resource=roles.resource,
        case_attributes=case_attributes,
        unit=unit,
        timestamp_format=timestamp_format,
        missing=missing,
        constructor="read_csv",
    )


def csv_columns(path: PathLike | IO[bytes], /, **options: Any) -> dict[str, Column]:
    """Read a CSV file as typed columns, without roles (internal)."""
    names, texts = _parse(path, **options)
    return {name: infer_text(values) for name, values in zip(names, texts, strict=True)}


# ---------------------------------------------------------------------- parsing


def _parse(
    source: PathLike | IO[bytes],
    /,
    *,
    columns: Sequence[str] | None = None,
    delimiter: str | None = None,
    quotechar: str | None = '"',
    encoding: str | None = None,
    engine: Engine = "auto",
) -> tuple[list[str], _Texts]:
    """Split a file into column names and columns of text."""
    if engine not in ("auto", "python", *_FAST):
        raise OptionError(
            f"engine must be 'auto', 'python', 'polars', 'pyarrow' or 'pandas', got {engine!r}"
        )
    for what, char in (("delimiter", delimiter), ("quotechar", quotechar)):
        if char is not None and (not isinstance(char, str) or len(char) != 1):
            raise OptionError(f"{what} must be a single character, got {char!r}")
    if engine in _FAST:
        import_optional(engine, purpose=f"read_csv(engine={engine!r})")
    data = read_bytes(source)
    if encoding is None and not data.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
        utf8, text = data, None
    else:
        text = decode(data, encoding, source)
        utf8 = text.encode("utf-8")
    head = _head(utf8, text, encoding, source)
    if not head.strip("\r\n"):
        if columns is not None:
            return list(columns), [[] for _ in columns]
        raise ParseError(f"{describe(source)} is empty: expected a header row with column names")
    if delimiter is None:
        tabs = isinstance(source, str | os.PathLike) and ".tsv" in os.fspath(source).lower()
        delimiter = "\t" if tabs else _sniff(head, quotechar)
    try:
        first = next(row for row in _reader(head, delimiter, quotechar) if row)
    except (csv.Error, StopIteration):
        first = None
    if columns is None and first is not None:
        names = _header(first, source)
    elif columns is not None:
        names = _header(list(columns), source)
    else:
        names = []

    if names and (engine != "python") and (engine != "auto" or len(utf8) >= _FAST_FROM):
        texts = _parse_fast(utf8, names, columns is None, delimiter, quotechar, engine)
        if texts is not None:
            return names, texts
    if text is None:
        text = decode(utf8, encoding, source)
    return _parse_python(text, columns, delimiter, quotechar, source)


def _head(utf8: bytes, text: str | None, encoding: str | None, source: Any) -> str:
    """The first lines of the file."""
    size = 1 << 16
    if text is not None:
        return text if len(text) <= size else text[: text.rfind("\n", 0, size) + 1 or size]
    if len(utf8) <= size:
        return decode(utf8, encoding, source)
    return utf8[: utf8.rfind(b"\n", 0, size) + 1 or size].decode("utf-8", "replace")


def _reader(text: str, delimiter: str, quotechar: str | None) -> Any:
    return csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
        quoting=csv.QUOTE_NONE if quotechar is None else csv.QUOTE_MINIMAL,
        strict=True,
    )


def _sniff(head: str, quotechar: str | None) -> str:
    """The separator that splits the first lines into the most equal-width columns."""
    best, best_score = ",", (0.0, 0)
    for candidate in (",", "\t", ";", "|"):
        widths: list[int] = []
        try:
            for row in _reader(head, candidate, quotechar):
                if row:
                    widths.append(len(row))
                if len(widths) == 50:
                    break
        except csv.Error:
            pass
        if not widths or widths[0] < 2:
            continue
        score = (sum(w == widths[0] for w in widths) / len(widths), widths[0])
        if score > best_score:
            best, best_score = candidate, score
    return best


def _header(row: list[str], source: Any) -> list[str]:
    names = [name if name.strip() else f"column_{i}" for i, name in enumerate(row, 1)]
    if len(set(names)) != len(names):
        repeated = sorted({n for n in names if names.count(n) > 1})
        raise SchemaError(
            f"{describe(source)}: column names must be unique; {repeated} occur more than once"
        )
    return names


def _parse_python(
    text: str, columns: Sequence[str] | None, delimiter: str, quotechar: str | None, source: Any
) -> tuple[list[str], _Texts]:
    limit = csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    reader = _reader(text, delimiter, quotechar)
    try:
        rows = [row for row in reader if any(row)]
    except csv.Error as exc:
        raise ParseError(
            f"{describe(source)}, line {reader.line_num}: {exc}. If quotes in this file are "
            "ordinary characters, pass quotechar=None."
        ) from None
    finally:
        csv.field_size_limit(limit)
    names = _header(list(columns) if columns is not None else rows.pop(0), source)
    width = len(names)
    if rows and set(map(len, rows)) != {width}:
        for i, row in enumerate(rows):
            if len(row) > width and any(row[width:]):
                raise ParseError(
                    f"{describe(source)}: data row {i + 1} has {len(row)} fields, but there are "
                    f"{width} columns {names}. Is the delimiter {delimiter!r} right? A field "
                    "that contains it must be quoted."
                )
            rows[i] = (row + [""] * (width - len(row)))[:width]
    return names, list(zip(*rows, strict=True)) if rows else [[] for _ in names]


def _well_quoted(data: bytes, delimiter: str) -> bool:
    """Whether every quote opens or closes a whole field (RFC 4180).

    Parsers disagree about anything else, so such files are left to the standard library.
    """
    if b'"' not in data:
        return True
    raw = np.frombuffer(data, dtype=np.uint8)
    quotes = np.flatnonzero(raw == ord('"'))
    if quotes.shape[0] % 2:
        return False
    edge = np.zeros(256, dtype=bool)
    edge[[ord(delimiter), 10, 13, ord('"')]] = True
    opening, closing = quotes[::2], quotes[1::2]
    before = raw[opening[opening > 0] - 1]
    after = raw[closing[closing < raw.shape[0] - 1] + 1]
    return bool(edge[before].all() and edge[after].all())


def _parse_fast(
    data: bytes,
    names: list[str],
    header: bool,
    delimiter: str,
    quotechar: str | None,
    engine: Engine,
) -> _Texts | None:
    """Split with an installed library, or return ``None`` to leave it to the slow path.

    Only the splitting is delegated; types are inferred by the same code for all engines.
    """
    if (
        not delimiter.isascii()
        or quotechar not in ('"', None)
        or data[:1] in (b"\n", b"\r")
        or b"\0" in data
        or data.count(b"\r") != data.count(b"\r\n")
        or (quotechar is None and b'"' in data)
        or not _well_quoted(data, delimiter)
    ):
        return None
    engines: dict[str, Callable[[bytes, list[str], bool, str], _Texts]] = {
        "polars": _with_polars,
        "pyarrow": _with_pyarrow,
        "pandas": _with_pandas,
    }
    for name in _FAST if engine == "auto" else (engine,):
        try:
            import_optional(name)
        except OptionalDependencyError:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                return engines[name](data, names, header, delimiter)
        except Exception:  # the standard library decides, and words the error
            return None
    return None


def _with_polars(data: bytes, names: list[str], header: bool, delimiter: str) -> _Texts:
    pl = import_optional("polars")
    frame = pl.read_csv(
        data,
        has_header=header,
        new_columns=[f"c{i}" for i in range(len(names))],
        separator=delimiter,
        infer_schema=False,
    )
    if frame.width != len(names):
        raise ValueError("width")
    blank = pl.all_horizontal(pl.all().is_null() | (pl.all() == ""))
    return [s.to_list() for s in frame.filter(~blank).get_columns()]


def _with_pyarrow(data: bytes, names: list[str], header: bool, delimiter: str) -> _Texts:
    pa = import_optional("pyarrow")
    pc = import_optional("pyarrow.compute")
    pcsv = import_optional("pyarrow.csv")
    keys = [f"c{i}" for i in range(len(names))]
    table = pcsv.read_csv(
        pa.BufferReader(data),
        read_options=pcsv.ReadOptions(column_names=keys, skip_rows_after_names=1 if header else 0),
        parse_options=pcsv.ParseOptions(delimiter=delimiter, newlines_in_values=True),
        convert_options=pcsv.ConvertOptions(
            column_types=dict.fromkeys(keys, pa.string()), strings_can_be_null=False
        ),
    )
    blank = pc.equal(table.column(0), "")
    for column in table.columns[1:]:
        blank = pc.and_(blank, pc.equal(column, ""))
    return [c.to_pylist() for c in table.filter(pc.invert(blank)).columns]


def _with_pandas(data: bytes, names: list[str], header: bool, delimiter: str) -> _Texts:
    pd = import_optional("pandas")
    frame = pd.read_csv(
        io.BytesIO(data),
        sep=delimiter,
        header=None,
        skiprows=0,
        names=range(len(names)),
        index_col=False,
        dtype=object,
        keep_default_na=False,
        na_filter=False,
        skip_blank_lines=False,  # it would also skip lines of spaces, which are data
        engine="c",
    )
    if header:
        frame = frame.iloc[1:]
    frame = frame.fillna("")
    frame = frame[(frame != "").any(axis=1)]
    return [frame[i].tolist() for i in range(len(names))]


# ---------------------------------------------------------------------- writing


def time_texts(arr: NDArray[Any]) -> list[str]:
    """ISO-8601 texts at the coarsest precision that loses nothing; ``""`` for ``NaT``."""
    absent = np.isnat(arr)
    for unit in ("s", "ms", "us", "ns"):
        coarse = arr.astype(f"datetime64[{unit}]")
        if unit == "ns" or bool((absent | (coarse == arr)).all()):
            break
    texts: list[str] = np.datetime_as_string(coarse).tolist()
    if absent.any():
        for i in np.flatnonzero(absent).tolist():
            texts[i] = ""
    return texts


def cell_text(value: Any) -> str:
    """One cell of an ``object`` column as text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, tuple | list | dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _texts(arr: NDArray[Any]) -> list[Any]:
    kind = arr.dtype.kind
    if kind == "M":
        return time_texts(arr)
    if kind == "m":
        from intarsia.core import to_seconds

        arr, kind = to_seconds(arr), "f"
    if kind == "b":
        return ["true" if v else "false" for v in arr.tolist()]
    if kind == "f":
        return [None if v != v else v for v in arr.tolist()]
    if kind in "OV":
        return [cell_text(v) for v in arr.tolist()]
    return arr.tolist()  # type: ignore[no-any-return]


@writer
def write_csv(
    log: EventLog | Table,
    path: PathLike,
    /,
    *,
    case_attributes: bool = True,
    delimiter: str | None = None,
    encoding: str = "utf-8",
) -> None:
    """Write an event log (one row per event) or a ``Table`` to a CSV or TSV file.

    Timestamps are written as ISO-8601 in UTC without offset, booleans as ``true`` and
    ``false``, durations as seconds, lists as JSON, missing values as empty fields.

    Parameters
    ----------
    log
        What to write.
    path
        Target file; a name ending in ``.gz`` is compressed.
    case_attributes
        Include the case attributes, repeated on every event. Read them back with
        ``read_csv(path, case_attributes=[...])``.
    delimiter
        Field separator; by default a tab for ``.tsv`` files, else a comma.
    encoding
        Text encoding. Use ``"utf-8-sig"`` for files to be opened in Excel.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("ab, a", start="2024-01-01")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.csv"
    ...     ia.write_csv(log, path)
    ...     print(path.read_text(encoding="utf-8").splitlines()[1], ia.read_csv(path).equals(log))
    0,a,2024-01-01T00:00:00 True
    """
    if isinstance(log, EventLog):
        columns = log.to_columns(case_attributes=case_attributes)
    elif isinstance(log, Table):
        columns = {name: log[name] for name in log.columns}
    else:
        raise PieceError(f"write_csv expects an EventLog or a Table, got {type(log).__name__}")
    if delimiter is None:
        delimiter = "\t" if re.search(r"\.tsv(\.gz)?$", os.fspath(path).lower()) else ","
    texts = [_texts(arr) for arr in columns.values()]
    # Not every Python version quotes a lone carriage return, which would split the row.
    returns = any("\r" in v for t in texts for v in set(t) if isinstance(v, str)) or any(
        "\r" in name for name in columns
    )
    with open_output(path) as raw:
        handle = io.TextIOWrapper(raw, encoding=encoding, newline="", write_through=False)
        writer = csv.writer(
            handle,
            delimiter=delimiter,
            lineterminator="\n",
            quoting=csv.QUOTE_ALL if returns else csv.QUOTE_MINIMAL,
        )
        writer.writerow(columns)
        try:
            writer.writerows(zip(*texts, strict=True))
            handle.flush()
        except UnicodeEncodeError as exc:
            raise SchemaError(
                f"{exc.object[exc.start]!r} cannot be written in {encoding}; use "
                "encoding='utf-8' or 'utf-8-sig'"
            ) from None
        finally:
            handle.detach()
