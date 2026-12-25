"""`read` and `write`: choose the format by the file name."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from intarsia.core import PieceError, SchemaError
from intarsia.ocel._files import PathLike
from intarsia.ocel._json import read_json, write_json
from intarsia.ocel._ocel import OCEL, Dangling
from intarsia.ocel._sqlite import read_sqlite, write_sqlite
from intarsia.ocel._xml import read_xml, write_xml

__all__ = ["read", "write"]

_FORMATS = {
    ".json": "json",
    ".jsonocel": "json",
    ".xml": "xml",
    ".xmlocel": "xml",
    ".sqlite": "sqlite",
    ".sqlite3": "sqlite",
    ".db": "sqlite",
}


def _format(path: PathLike) -> str:
    name = Path(path).name.lower()
    zipped = name.endswith(".gz")
    kind = _FORMATS.get(Path(name.removesuffix(".gz")).suffix)
    if kind is None or (zipped and kind == "sqlite"):
        raise SchemaError(
            f"cannot tell the OCEL format of {Path(path).name!r} from its name. Use "
            f"{', '.join(_FORMATS)} (JSON and XML also with .gz), or call read_json, read_xml or "
            "read_sqlite (write_json, ...) directly."
        )
    return kind


def read(path: PathLike, /, *, dangling: Dangling = "error") -> OCEL:
    """Read an OCEL 2.0 file: JSON, XML or SQLite, chosen by the extension.

    Parameters
    ----------
    path
        ``.json`` / ``.jsonocel``, ``.xml`` / ``.xmlocel`` (both also with ``.gz``), or
        ``.sqlite`` / ``.sqlite3`` / ``.db``.
    dangling
        ``"drop"`` ignores relations to undefined objects instead of raising.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.json"
    ...     ia.ocel.write(ocel, path)
    ...     ia.ocel.read(path) == ocel
    True
    """
    readers: dict[str, Callable[..., OCEL]] = {
        "json": read_json,
        "xml": read_xml,
        "sqlite": read_sqlite,
    }
    return readers[_format(path)](path, dangling=dangling)


def write(ocel: OCEL, path: PathLike, /) -> None:
    """Write an OCEL 2.0 file; the extension chooses the format as in `read`.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.jsonocel"
    ...     ia.ocel.write(ocel, path)
    ...     ia.ocel.read(path) == ocel
    True
    """
    if not isinstance(ocel, OCEL):
        raise PieceError(f"write() expects an OCEL, got {type(ocel).__name__}")
    writers: dict[str, Callable[..., None]] = {
        "json": write_json,
        "xml": write_xml,
        "sqlite": write_sqlite,
    }
    writers[_format(path)](ocel, path)
