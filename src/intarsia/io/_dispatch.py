"""``read`` and ``write``: the right format for a file name."""

from __future__ import annotations

import os
from typing import Any

from intarsia.core import EventLog, ParseError, PieceError, SchemaError, Table
from intarsia.interop._aslog import as_log
from intarsia.interop._columns import Column
from intarsia.io._bpmn import read_bpmn, write_bpmn
from intarsia.io._csv import csv_columns, read_csv, write_csv
from intarsia.io._files import PathLike
from intarsia.io._json import Storable, from_payload, is_ocel, is_ocel_payload, load_json, save
from intarsia.io._jsonl import jsonl_columns, read_jsonl, write_jsonl
from intarsia.io._models import read_pnml, read_ptml, write_pnml, write_ptml
from intarsia.io._parquet import arrow_columns, read_arrow, read_parquet, write_arrow, write_parquet
from intarsia.io._writer import writer
from intarsia.io._xes import read_xes, write_xes
from intarsia.models import BPMN, PetriNet, ProcessTree

__all__ = ["read", "read_columns", "read_log", "write"]

_FORMATS = {
    ".xes": "xes",
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "csv",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".arrow": "arrow",
    ".feather": "arrow",
    ".ipc": "arrow",
    ".pnml": "pnml",
    ".ptml": "ptml",
    ".bpmn": "bpmn",
    ".json": "json",
    # object-centric logs; intarsia.ocel tells these formats apart
    ".jsonocel": "ocel",
    ".xmlocel": "ocel",
    ".xml": "ocel",
    ".sqlite": "ocel",
    ".sqlite3": "ocel",
    ".db": "ocel",
}


_OCEL_HINT = (
    "{!r} holds an object-centric log, which has no single case. Read it with intarsia.io.read and "
    "choose the object type that is the case, e.g. intarsia.ocel.flatten(ocel, object_type='order')"
)


def _format(path: PathLike) -> str:
    if not isinstance(path, str | os.PathLike):
        raise PieceError(f"expected a path, got {type(path).__name__}")
    name = os.fspath(path).lower().removesuffix(".gz")
    extension = os.path.splitext(name)[1]
    if extension not in _FORMATS:
        raise SchemaError(
            f"cannot tell the format of {os.fspath(path)!r} from its extension. Known "
            f"extensions: {', '.join(_FORMATS)} (also with .gz). For another name call the "
            "reader or writer directly, e.g. intarsia.io.read_csv(path)."
        )
    return _FORMATS[extension]


def read(path: PathLike, /, **options: Any) -> Storable:
    """Read an event log or a model, choosing the format by the file extension.

    ================================  ==================  ======================
    extension                         reader              result
    ================================  ==================  ======================
    ``.xes``                          ``read_xes``        ``EventLog``
    ``.csv`` ``.tsv`` ``.txt``        ``read_csv``        ``EventLog``
    ``.jsonl`` ``.ndjson``            ``read_jsonl``      ``EventLog``
    ``.parquet`` ``.pq``              ``read_parquet``    ``EventLog``
    ``.arrow`` ``.feather`` ``.ipc``  ``read_arrow``      ``EventLog``
    ``.pnml``                         ``read_pnml``       ``PetriNet``
    ``.ptml``                         ``read_ptml``       ``ProcessTree``
    ``.bpmn``                         ``read_bpmn``       ``BPMN``
    ``.json``                         ``load``            whatever was saved
    ``.jsonocel`` ``.xmlocel``        ``ocel.read``       ``OCEL``
    ``.xml`` ``.sqlite`` ``.db``      ``ocel.read``       ``OCEL``
    ================================  ==================  ======================

    A ``.json`` file that :func:`save` did not write is taken as event data in any shape
    :func:`intarsia.as_log` understands, unless it holds OCEL JSON: then it is read as an
    ``OCEL``. All but Parquet and Arrow files may be compressed
    (``.gz``).

    Parameters
    ----------
    path
        The file.
    **options
        Passed to the reader, e.g. ``case="order_id"``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.xes"
    ...     ia.io.write(log, path)
    ...     ia.io.read(path)
    EventLog(3 cases · 8 events · 3 activities)
    """
    form = _format(path)
    if form == "ocel":
        return _read_ocel(path, options)
    if form == "json":
        payload = load_json(path)
        if is_ocel_payload(payload):
            return _read_ocel(path, options)
        return _from_json(payload, path, options)
    readers: dict[str, Any] = {
        "xes": read_xes,
        "csv": read_csv,
        "jsonl": read_jsonl,
        "parquet": read_parquet,
        "arrow": read_arrow,
        "pnml": read_pnml,
        "ptml": read_ptml,
        "bpmn": read_bpmn,
    }
    result: Storable = readers[form](path, **options)
    return result


def _from_json(payload: Any, path: PathLike, options: dict[str, Any]) -> Storable:
    if isinstance(payload, dict) and payload.get("format") == "intarsia":
        if options:
            raise PieceError(f"unexpected options for a saved object: {sorted(options)}")
        return from_payload(payload, path)
    return as_log(payload, **options)


def _read_ocel(path: PathLike, options: dict[str, Any]) -> Storable:
    from intarsia import ocel

    try:
        return ocel.read(path, **options)
    except ParseError as exc:
        if not os.fspath(path).lower().removesuffix(".gz").endswith(".xml"):
            raise
        raise ParseError(
            f"{exc}. Other XML formats are read by name: intarsia.io.read_xes, read_bpmn, "
            "read_pnml or read_ptml"
        ) from None


def read_log(path: PathLike, /, **options: Any) -> EventLog:
    """Like :func:`read`, for files that must hold an event log (used by ``as_log``).

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "log.csv"
    ...     ia.write_csv(ia.EventLog.from_text("abc*2, ac"), path)
    ...     ia.io.read_log(path)
    EventLog(3 cases · 8 events · 3 activities)
    """
    form = _format(path)
    case = options.pop("case", None) if form == "xes" else None
    payload = load_json(path) if form == "json" else None
    if form == "ocel" or is_ocel_payload(payload):
        raise SchemaError(_OCEL_HINT.format(os.fspath(path)))
    result = _from_json(payload, path, options) if form == "json" else read(path, **options)
    if not isinstance(result, EventLog):
        raise SchemaError(
            f"{os.fspath(path)!r} holds a {type(result).__name__}, not an event log; read it "
            "with intarsia.io.read"
        )
    if case is not None and case != result.roles.case:
        raise SchemaError(
            "the case of an XES file is its trace; case= cannot be chosen (here the case column "
            f"is named {result.roles.case!r})"
        )
    return result


def read_columns(path: PathLike, /) -> dict[str, Column]:
    """The columns of a table file, before any role is assigned (used by ``from_wide`` etc.).

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.csv"
    ...     _ = path.write_text("order,paid\\n7,2024-01-01\\n", encoding="utf-8")
    ...     list(ia.io.read_columns(path))
    ['order', 'paid']
    """
    form = _format(path)
    if form == "csv":
        return csv_columns(path)
    if form == "jsonl":
        return jsonl_columns(path)
    if form == "parquet":
        return arrow_columns(path, "parquet")
    if form == "arrow":
        return arrow_columns(path, "arrow")
    raise SchemaError(
        f"{os.fspath(path)!r} is not a table file; expected CSV, TSV, JSON Lines, Parquet or Arrow"
    )


@writer
def write(obj: Storable, path: PathLike, /, **options: Any) -> None:
    """Write an event log, table or model, choosing the format by the file extension.

    Event logs go to any format of :func:`read` except ``.pnml``, ``.ptml`` and ``.bpmn``; a
    ``Table`` to CSV, JSON Lines, Parquet, Arrow or JSON; a ``PetriNet`` to ``.pnml`` or
    ``.json``; a ``ProcessTree`` to ``.ptml`` or ``.json``; a ``BPMN`` to ``.bpmn`` or
    ``.json``; other models to ``.json``; an ``OCEL`` to ``.json``, ``.jsonocel``, ``.xml``,
    ``.xmlocel``, ``.sqlite``, ``.sqlite3`` or ``.db``.

    Parameters
    ----------
    obj
        What to write.
    path
        Target file.
    **options
        Passed to the writer.

    Examples
    --------
    As a step of a pipeline it passes on what it wrote:

    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> log = ia.EventLog.from_text("abc*2, ac")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "clean.csv"
    ...     log | ia.io.write(path) | ia.DFG.from_log
    DFG(3 activities · 3 edges · 3 cases)
    """
    form = _format(path)
    if is_ocel(obj):
        from intarsia import ocel

        if form not in ("ocel", "json"):
            raise SchemaError(
                f"a .{form} file cannot hold an object-centric log. Write it to .json, "
                ".jsonocel, .xml or .sqlite, or flatten it to one object type first: "
                "intarsia.ocel.flatten(ocel, object_type='order')"
            )
        ocel.write(obj, path, **options)
        return
    if form == "ocel":
        raise SchemaError(
            f"{os.fspath(path)!r} names a file for object-centric logs (OCEL); it cannot hold an "
            f"object of type {type(obj).__name__}"
        )
    accepted: dict[str, tuple[Any, tuple[type, ...]]] = {
        "xes": (write_xes, (EventLog,)),
        "csv": (write_csv, (EventLog, Table)),
        "jsonl": (write_jsonl, (EventLog, Table)),
        "parquet": (write_parquet, (EventLog, Table)),
        "arrow": (write_arrow, (EventLog, Table)),
        "pnml": (write_pnml, (PetriNet,)),
        "ptml": (write_ptml, (ProcessTree,)),
        "bpmn": (write_bpmn, (BPMN,)),
        "json": (save, (object,)),
    }
    writer, kinds = accepted[form]
    if not isinstance(obj, kinds):
        names = " or ".join(k.__name__ for k in kinds)
        raise SchemaError(
            f"a .{form} file holds a {names}, not a {type(obj).__name__}. Models of every kind "
            "can be written to a .json file."
        )
    writer(obj, path, **options)
