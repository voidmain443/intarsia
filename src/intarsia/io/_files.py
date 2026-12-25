"""Opening files: transparent gzip, clear errors (internal)."""

from __future__ import annotations

import codecs
import contextlib
import functools
import gzip
import os
import re
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any, Concatenate, ParamSpec, TypeAlias, TypeVar

from intarsia.core import OptionError, ParseError, PieceError, SchemaError

__all__ = [
    "PathLike",
    "decode",
    "describe",
    "open_input",
    "open_output",
    "read_bytes",
    "reader",
    "xml_text",
]

PathLike: TypeAlias = str | os.PathLike[str]


def describe(source: Any) -> str:
    """Name of a source for error messages."""
    if isinstance(source, str | os.PathLike):
        return repr(os.fspath(source))
    return f"<{type(source).__name__}>"


@contextlib.contextmanager
def open_input(source: PathLike | IO[bytes]) -> Iterator[IO[bytes]]:
    """Open a path or binary file object for reading; gzip is recognized by its content."""
    with contextlib.ExitStack() as stack:
        raw: Any
        if isinstance(source, str | os.PathLike):
            path = Path(source)
            if path.is_dir():
                raise IsADirectoryError(f"{str(path)!r} is a directory, not a file")
            if not path.exists():
                raise FileNotFoundError(f"no such file: {str(path)!r}")
            raw = stack.enter_context(path.open("rb"))
        elif hasattr(source, "read"):
            raw = source
        else:
            raise PieceError(f"expected a path or a binary file, got {type(source).__name__}")
        if raw.seekable():
            at = raw.tell()
            magic = raw.read(2)
            raw.seek(at)
            if isinstance(magic, str):
                raise PieceError("the file is open in text mode; open it with mode 'rb'")
            if magic == b"\x1f\x8b":
                raw = stack.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
        try:
            yield raw
        except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
            raise ParseError(f"{describe(source)} is a damaged gzip file: {exc}") from None


def read_bytes(source: PathLike | IO[bytes]) -> bytes:
    """Read a whole (possibly compressed) file."""
    with open_input(source) as handle:
        return handle.read()


@contextlib.contextmanager
def open_output(path: PathLike) -> Iterator[IO[bytes]]:
    """Open a file for writing, compressed if its name ends in ``.gz``."""
    with contextlib.ExitStack() as stack:
        handle: Any = stack.enter_context(open(path, "wb"))
        if os.fspath(path).lower().endswith(".gz"):
            # No name and no time stamp: the same content gives the same file.
            handle = stack.enter_context(
                gzip.GzipFile(filename="", fileobj=handle, mode="wb", compresslevel=6, mtime=0)
            )
        yield handle


def decode(data: bytes, encoding: str | None, source: Any) -> str:
    """Decode text; without an explicit encoding a byte order mark decides, else UTF-8."""
    if encoding is None:
        encoding = "utf-8"
        if data.startswith(codecs.BOM_UTF8):
            encoding = "utf-8-sig"
        elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            encoding = "utf-16"
    try:
        return data.decode(encoding)
    except LookupError:
        raise OptionError(f"unknown encoding {encoding!r}") from None
    except UnicodeDecodeError as exc:
        raise ParseError(
            f"{describe(source)} is not {encoding} text (byte {exc.start} is "
            f"0x{data[exc.start]:02x}). Pass its encoding, e.g. encoding='cp949' for Korean or "
            "encoding='cp1252' for Western European files saved by Excel."
        ) from None


_NOT_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_ESCAPES = str.maketrans(
    {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "\n": "&#10;",
        "\r": "&#13;",
        "\t": "&#9;",
    }
)


def xml_text(text: str) -> str:
    """Escape text for an XML attribute or element, refusing what XML cannot hold."""
    bad = _NOT_XML.search(text)
    if bad is not None:
        raise SchemaError(
            f"{text!r} contains the character {bad.group()!r}, which XML files cannot hold. "
            "Remove it first, for example with log.map_activities(...) or log.with_column(...)."
        )
    return text.translate(_ESCAPES)


P = ParamSpec("P")
R = TypeVar("R")


def reader(func: Callable[Concatenate[Any, P], R], /) -> Callable[Concatenate[Any, P], R]:
    """Make every ``ParseError`` of a reader name its file, and catch bottomless nesting."""

    @functools.wraps(func)
    def read(path: Any, /, *args: P.args, **options: P.kwargs) -> R:
        try:
            return func(path, *args, **options)
        except ParseError as exc:
            if describe(path) in str(exc):
                raise
            raise ParseError(f"{describe(path)}: {exc}") from None
        except RecursionError:
            raise ParseError(f"{describe(path)} is nested too deeply to be read") from None

    return read
