"""What the OCEL 2.0 file formats share: paths, times, and the way back to an `OCEL`."""

from __future__ import annotations

import gzip
import io
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    IntarsiaError,
    OptionError,
    ParseError,
    SchemaError,
    is_missing,
    object_array,
    to_datetime64,
)
from intarsia.ocel._arrays import Attr, id_text, kind_name
from intarsia.ocel._ocel import OCEL, RawAttr, RawTimedAttr, _join, _link

__all__ = [
    "PathLike",
    "Raw",
    "declared_types",
    "iso_times",
    "open_binary",
    "per_type",
    "reading",
    "write_atomically",
]

PathLike = str | os.PathLike[str]
TYPES = ("string", "time", "integer", "float", "boolean")


# ---------------------------------------------------------------------- paths


def open_binary(path: PathLike) -> IO[bytes] | gzip.GzipFile:
    """Open for reading; ``.gz`` files are decompressed on the fly."""
    target = Path(path)
    if target.suffix.lower() == ".gz":
        return gzip.open(target, "rb")
    return target.open("rb")


@contextmanager
def reading(path: PathLike, dangling: str) -> Iterator[Raw]:
    """Read a file into the `Raw` it yields: whatever is wrong with the content of the file ends
    in a `ParseError` that names the file and, if known, the place."""
    if dangling not in ("error", "drop"):
        raise OptionError(f"dangling must be 'error' or 'drop', got {dangling!r}")
    raw = Raw(str(path))
    try:
        yield raw
    except ParseError as exc:
        raise ParseError(f"{raw.source}: {exc}") from None
    except IntarsiaError as exc:
        raise ParseError(f"{raw.source}{raw.where()}: {exc}") from None
    except RecursionError:
        raise ParseError(
            f"{raw.source}{raw.where()}: the content is nested too deeply to be an OCEL file"
        ) from None
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ParseError(f"{raw.source}: damaged gzip data: {exc}") from None
    except ET.ParseError as exc:
        raise ParseError(f"{raw.source}: not valid XML: {exc}") from None
    except (sqlite3.Error, sqlite3.Warning) as exc:
        raise ParseError(
            f"{raw.source}{raw.where()}: not a readable OCEL 2.0 database: {exc}"
        ) from None
    except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError) as exc:
        raise ParseError(
            f"{raw.source}{raw.where()}: the content does not follow the OCEL format "
            f"({type(exc).__name__}: {exc})"
        ) from None


def write_atomically(path: PathLike, write: Callable[[Path], None]) -> None:
    """Let ``write`` fill a temporary neighbor, then put it in place in one step."""
    target = Path(path)
    if target.is_dir():
        raise IsADirectoryError(f"{str(target)!r} is a directory")
    part = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
        write(part)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def write_text(path: PathLike, text: str) -> None:
    """Write UTF-8, gzip-compressed (reproducibly) if the name ends in ``.gz``."""
    data = text.encode("utf-8")
    if Path(path).suffix.lower() == ".gz":
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as packed:
            packed.write(data)
        data = buffer.getvalue()

    def write(part: Path) -> None:
        part.write_bytes(data)

    write_atomically(path, write)


# ---------------------------------------------------------------------- writing


def iso_times(times: NDArray[Any], *, sep: str = "T", suffix: str = "Z") -> list[str]:
    """Timestamps as ISO 8601 text in UTC, with only as many decimals as the column needs."""
    ns = times.astype("datetime64[ns]").astype(np.int64)
    unit = "ns"
    for candidate, step in (("s", 10**9), ("ms", 10**6), ("us", 10**3)):
        if not (ns % step).any():
            unit = candidate
            break
    text = np.datetime_as_string(times.astype("datetime64[ns]"), unit=unit).tolist()  # type: ignore[call-overload]
    if sep != "T":
        text = [t.replace("T", sep) for t in text]
    return [t + suffix for t in text]


def per_type(
    attrs: Mapping[str, Attr], codes: NDArray[np.int64], n_types: int
) -> list[dict[str, tuple[str, NDArray[np.int64]]]]:
    """For every type its attributes: ``{name: (OCEL type, positions in the Attr)}``."""
    out: list[dict[str, tuple[str, NDArray[np.int64]]]] = [{} for _ in range(n_types)]
    for name, attr in attrs.items():
        owner = codes[attr.rows]
        for code in np.unique(owner).tolist():
            at = np.flatnonzero(owner == code)
            out[code][name] = (kind_name(attr.values[at[:1]]), at)
    return out


def declared_types(
    names: tuple[str, ...], attributes: list[dict[str, tuple[str, NDArray[np.int64]]]]
) -> list[tuple[str, list[tuple[str, str]]]]:
    """``[(type, [(attribute, OCEL type), ...]), ...]``."""
    return [
        (name, [(a, kind) for a, (kind, _) in attrs.items()])
        for name, attrs in zip(names, attributes, strict=True)
    ]


# ---------------------------------------------------------------------- reading


def _integer(value: Any) -> int:
    if isinstance(value, str):
        return int(value)
    if isinstance(value, float) and not value.is_integer():
        raise ParseError(f"not an integer: {value!r}")
    return int(value)


def _boolean(value: Any) -> bool:
    text = str(value).strip().lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise ParseError(f"not a boolean: {value!r}")


def convert(values: list[Any], kind: str | None) -> Any:
    """Values as the declared type. If they do not fit it, they are kept as they are."""
    if kind == "string":
        return [None if is_missing(v) else v if isinstance(v, str) else str(v) for v in values]
    if kind not in TYPES:
        return values
    cells = [
        None if isinstance(v, str) and v.strip().lower() in ("", "null") else v for v in values
    ]
    try:
        if kind == "time":
            return to_datetime64(cells)
        cast: Callable[[Any], Any] = {"integer": _integer, "float": float, "boolean": _boolean}[
            kind
        ]
        return [None if is_missing(v) else cast(v) for v in cells]
    except (ValueError, TypeError, OverflowError):
        return values


class Raw:
    """Collects what a file says, in any order, and turns it into an `OCEL`."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.place = ""
        self.event_ids: list[str] = []
        self.event_labels: list[str] = []
        self.event_times: list[Any] = []
        self.object_ids: list[str] = []
        self.object_labels: list[str] = []
        # relations: position of the event (or source object), id of the object, qualifier
        self.relations: tuple[list[int], list[str], list[str]] = ([], [], [])
        self.object_relations: tuple[list[int], list[str], list[str]] = ([], [], [])
        # (type, attribute) -> rows, values and, for objects, times
        self.event_attrs: dict[tuple[str, str], tuple[list[int], list[Any]]] = {}
        self.object_attrs: dict[tuple[str, str], tuple[list[int], list[Any], list[Any]]] = {}
        # type -> attribute -> OCEL type
        self.event_types: dict[str, dict[str, str]] = {}
        self.object_types: dict[str, dict[str, str]] = {}

    def where(self) -> str:
        """The place being read, for messages: ``", event number 3"``, or nothing."""
        return f", {self.place}" if self.place else ""

    @staticmethod
    def identifier(value: Any, what: str) -> str:
        """An id or a name as text, or an error that says ``what`` is wrong."""
        if value is None:
            raise SchemaError(f"no {what}")
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            raise SchemaError(f"the {what} must be text or a number, got {value!r:.60}")
        return id_text(value)

    def add_event(self, name: Any, label: Any, time: Any) -> int:
        self.place = f"event number {len(self.event_ids) + 1}"
        name, label = self.identifier(name, "id"), self.identifier(label, "type")
        self.event_ids.append(name)
        self.event_labels.append(label)
        self.event_times.append(time)
        return len(self.event_ids) - 1

    def add_object(self, name: Any, label: Any) -> int:
        self.place = f"object number {len(self.object_ids) + 1}"
        name, label = self.identifier(name, "id"), self.identifier(label, "type")
        self.object_ids.append(name)
        self.object_labels.append(label)
        return len(self.object_ids) - 1

    def event_value(self, row: int, name: str, value: Any) -> None:
        rows, values = self.event_attrs.setdefault((self.event_labels[row], name), ([], []))
        rows.append(row)
        values.append(value)

    def object_value(self, row: int, name: str, value: Any, time: Any) -> None:
        rows, values, times = self.object_attrs.setdefault(
            (self.object_labels[row], name), ([], [], [])
        )
        rows.append(row)
        values.append(value)
        times.append(time)

    def relate(
        self, relations: tuple[list[int], list[str], list[str]], row: int, name: Any, qualifier: Any
    ) -> None:
        relations[0].append(row)
        relations[1].append(self.identifier(name, "object id of a relation"))
        relations[2].append("" if qualifier is None else str(qualifier))

    def finish(self, dangling: str) -> OCEL:
        """Validate everything and build the log."""
        self.place = ""
        for what, labels, known in (
            ("event", self.event_labels, self.event_types),
            ("object", self.object_labels, self.object_types),
        ):
            unknown = sorted(set(labels) - set(known)) if known else []
            if unknown:
                raise SchemaError(
                    f"{what} type {unknown[0]!r} is used but not declared; "
                    f"declared {what} types are {sorted(known)}"
                )
        try:
            times = to_datetime64(self.event_times)
        except SchemaError as exc:
            raise SchemaError(f"event times: {exc}") from None
        event_attrs: dict[str, RawAttr] = {}
        for name, parts in _by_name(self.event_attrs).items():
            columns = [
                _cells(convert(values, self.event_types.get(label, {}).get(name)))
                for label, (_, values) in parts
            ]
            rows = np.concatenate([np.asarray(p[0], dtype=np.int64) for _, p in parts])
            event_attrs[name] = (rows, _join(columns))
        object_attrs: dict[str, RawTimedAttr] = {}
        for name, timed in _by_name(self.object_attrs).items():
            columns = [
                _cells(convert(values, self.object_types.get(label, {}).get(name)))
                for label, (_, values, _) in timed
            ]
            rows = np.concatenate([np.asarray(p[0], dtype=np.int64) for _, p in timed])
            try:
                since = to_datetime64([t for _, p in timed for t in p[2]])
            except SchemaError as exc:
                raise SchemaError(f"times of attribute {name!r}: {exc}") from None
            # A value without a time holds from the beginning.
            when = np.where(np.isnat(since), np.datetime64(0, "ns"), since).astype(np.int64)
            object_attrs[name] = (rows, _join(columns), when)

        index = {name: i for i, name in enumerate(self.object_ids)}

        def link(
            relations: tuple[list[int], list[str], list[str]], what: str
        ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.str_]]:
            rows, names, qualifiers = relations
            found = np.fromiter((index.get(v, -1) for v in names), np.int64, len(names))
            start = np.asarray(rows, dtype=np.int64)
            targets = np.asarray(names, dtype=str)
            return _link(
                (start, found),
                (targets, targets),
                ("object", "object"),
                np.asarray(qualifiers, dtype=str),
                what,
                dangling,
            )

        return OCEL._assemble(
            event_ids=np.asarray(self.event_ids, dtype=str),
            event_labels=np.asarray(self.event_labels, dtype=str),
            timestamps=times,
            object_ids=np.asarray(self.object_ids, dtype=str),
            object_labels=np.asarray(self.object_labels, dtype=str),
            relations=link(self.relations, "event-to-object relations"),
            object_relations=link(self.object_relations, "object-to-object relations"),
            event_attrs=event_attrs,
            object_attrs=object_attrs,
        )


def _by_name(attrs: Mapping[tuple[str, str], Any]) -> dict[str, list[tuple[str, Any]]]:
    out: dict[str, list[tuple[str, Any]]] = {}
    for (label, name), part in attrs.items():
        out.setdefault(name, []).append((label, part))
    return out


def _cells(values: Any) -> NDArray[Any]:
    if isinstance(values, np.ndarray):
        return values
    return object_array(values)


ILLEGAL_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")
