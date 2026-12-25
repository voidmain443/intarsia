"""JSON files for every model, table and event log."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from typing import IO, TYPE_CHECKING, Any, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    EventLog,
    ParseError,
    PieceError,
    Table,
    is_missing,
    object_array,
    to_datetime64,
)
from intarsia.io._files import PathLike, decode, describe, open_output, read_bytes, reader
from intarsia.io._writer import writer
from intarsia.models import BPMN, DFG, HeuristicsNet, PetriNet, ProcessTree

if TYPE_CHECKING:
    from intarsia.ocel import OCDFG, OCEL

__all__ = ["Storable", "from_payload", "load", "save"]

Storable: TypeAlias = (
    "BPMN | DFG | PetriNet | ProcessTree | HeuristicsNet | OCDFG | Table | EventLog | OCEL"
)
_MODELS: dict[str, Any] = {
    "BPMN": BPMN,
    "DFG": DFG,
    "PetriNet": PetriNet,
    "ProcessTree": ProcessTree,
    "HeuristicsNet": HeuristicsNet,
}


@writer
def save(obj: Storable, path: PathLike, /, *, indent: int | None = None) -> None:
    """Save a model, a ``Table`` or an event log as JSON; :func:`load` restores it.

    An object-centric log is written as standard OCEL 2.0 JSON, which other tools read.

    Parameters
    ----------
    obj
        A ``BPMN``, ``DFG``, ``PetriNet``, ``ProcessTree``, ``HeuristicsNet``, ``OCDFG``,
        ``Table``, ``EventLog`` or ``OCEL``.
    path
        Target file; a name ending in ``.gz`` is compressed.
    indent
        Indentation for a file meant to be read by people. Not available for an ``OCEL``.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> from intarsia.io import load, save
    >>> dfg = ia.DFG.from_log(ia.EventLog.from_text("abc*2, ac"))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "dfg.json"
    ...     save(dfg, path)
    ...     load(path) == dfg
    True
    """
    if is_ocel(obj):
        from intarsia.ocel import write_json

        if indent is not None:
            raise PieceError("save() writes an OCEL as standard OCEL 2.0 JSON, without indent=")
        write_json(obj, path)
        return
    kind = next((name for name, cls in _MODELS.items() if isinstance(obj, cls)), None)
    if kind is None and _is_ocdfg(obj):
        kind = "OCDFG"
    data: Any
    if kind is not None:
        data = obj.to_dict()  # type: ignore[union-attr]
    elif isinstance(obj, Table):
        kind = "Table"
        data = {
            "columns": _dump_columns({name: obj[name] for name in obj.columns}),
            "units": dict(obj.units),
            "meta": _plain(obj.meta),
        }
    elif isinstance(obj, EventLog):
        kind = "EventLog"
        data = {
            "roles": obj.roles.as_dict(),
            "case_attributes": list(obj.case_columns),
            "columns": _dump_columns(obj.to_columns(case_attributes=True)),
        }
    else:
        raise PieceError(
            "save() stores models, tables and event logs; it cannot store an object of type "
            f"{type(obj).__name__}"
        )
    text = json.dumps(
        {"format": "intarsia", "version": 1, "type": kind, "data": data},
        ensure_ascii=False,
        indent=indent,
    )
    with open_output(path) as handle:
        handle.write(text.encode("utf-8", "surrogatepass"))


@reader
def load(path: PathLike | IO[bytes], /) -> Storable:
    """Load what :func:`save` stored, or an object-centric log in OCEL JSON.

    Raises
    ------
    ParseError
        If the file is not JSON or was not written by :func:`save`.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "tree.json"
    ...     ia.io.save(ia.seq("a", ia.xor("b", "c")), path)
    ...     print(ia.io.load(path))
    ->('a', X('b', 'c'))
    """
    return from_payload(load_json(path), path)


def load_json(path: PathLike | IO[bytes]) -> Any:
    """Parse a JSON file."""
    try:
        return json.loads(decode(read_bytes(path), None, path))
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, ParseError):
            raise
        raise ParseError(f"{describe(path)} is not valid JSON: {exc}") from None


def from_payload(payload: Any, path: Any) -> Storable:
    """Rebuild an object from the content of a file."""
    if is_ocel_payload(payload):
        return _load_ocel(path)
    if not isinstance(payload, dict) or payload.get("format") != "intarsia":
        raise ParseError(
            f"{describe(path)} was not written by intarsia.io.save(). To read events from JSON use "
            "intarsia.io.read_jsonl, or as_log(json.load(file))."
        )
    kind: Any = payload.get("type")
    data: Any = payload.get("data")
    try:
        if kind == "OCDFG":
            from intarsia.ocel import OCDFG

            return OCDFG.from_dict(data)
        if kind in _MODELS:
            model: Storable = _MODELS[kind].from_dict(data)
            return model
        if kind == "Table":
            return Table(_load_columns(data["columns"]), units=data["units"], meta=data["meta"])
        if kind == "EventLog":
            return EventLog.from_columns(
                _load_columns(data["columns"]),
                **data["roles"],
                case_attributes=data["case_attributes"],
            )
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
        raise ParseError(f"{describe(path)} holds a damaged {kind}: {exc!r}") from None
    raise ParseError(
        f"{describe(path)} holds an unknown kind of object, {kind!r}; it may come from a newer "
        "version of intarsia"
    )


def _is_ocdfg(obj: Any) -> bool:
    module = sys.modules.get("intarsia.ocel")
    return module is not None and isinstance(obj, module.OCDFG)


def is_ocel(obj: Any) -> TypeGuard[OCEL]:
    """Whether ``obj`` is an object-centric log; does not import ``intarsia.ocel`` to find out."""
    module = sys.modules.get("intarsia.ocel")
    return module is not None and isinstance(obj, module.OCEL)


def is_ocel_payload(payload: Any) -> bool:
    """Whether the content of a JSON file is an object-centric log (OCEL 2.0 or 1.0)."""
    return isinstance(payload, dict) and (
        "ocel:events" in payload or {"events", "objects"} <= payload.keys()
    )


def _load_ocel(path: Any) -> OCEL:
    from intarsia.ocel import read_json

    if not isinstance(path, str | os.PathLike):
        raise PieceError("an OCEL is loaded from a path, not from an open file")
    return read_json(path)


def _plain(value: Any) -> Any:
    """Read-only mappings and tuples as dicts and lists."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, tuple) else value


def _dump_columns(columns: dict[str, NDArray[Any]]) -> list[list[Any]]:
    """``[name, dtype, values]`` for every column."""
    out: list[list[Any]] = []
    for name, arr in columns.items():
        kind = arr.dtype.kind
        values: list[Any]
        if kind == "M":
            values = [None if v == "NaT" else v for v in np.datetime_as_string(arr).tolist()]
        elif kind == "m":
            nanos = arr.astype("timedelta64[ns]")
            values = [
                None if n else int(v)
                for v, n in zip(nanos.astype(np.int64), np.isnat(nanos), strict=True)
            ]
        elif kind == "f":
            values = [None if v != v else v for v in arr.tolist()]
        elif kind == "O":
            values = [_dump_cell(v) for v in arr.tolist()]
        else:
            values = arr.tolist()
        out.append([name, kind, values])
    return out


def _dump_cell(value: Any) -> Any:
    if is_missing(value):
        return None
    if isinstance(value, np.generic):
        value = value.item() if value.dtype.kind not in "Mm" else str(value)
    if isinstance(value, tuple | list):
        return [_dump_cell(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _dump_cell(v) for k, v in value.items()}
    return value if isinstance(value, str | int | float | bool) else str(value)


def _load_cell(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_load_cell(v) for v in value)
    if isinstance(value, dict):
        return {k: _load_cell(v) for k, v in value.items()}
    return value


def _load_columns(data: list[list[Any]]) -> dict[str, NDArray[Any]]:
    out: dict[str, NDArray[Any]] = {}
    for name, kind, values in data:
        if kind == "M":
            out[name] = to_datetime64(values)
        elif kind == "m":
            out[name] = np.array(
                [np.timedelta64("NaT" if v is None else v, "ns") for v in values],
                dtype="timedelta64[ns]",
            )
        elif kind == "f":
            out[name] = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
        elif kind == "O":
            out[name] = object_array([_load_cell(v) for v in values])
        else:
            types = {"i": "int64", "u": "uint64", "b": "bool", "U": "str"}
            out[name] = np.array(values, dtype=types[kind])
    return out
