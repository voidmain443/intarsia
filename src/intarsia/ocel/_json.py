"""OCEL 2.0 JSON (and reading OCEL 1.0 JSON)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core import ParseError
from intarsia.ocel._arrays import Attr
from intarsia.ocel._files import (
    PathLike,
    Raw,
    declared_types,
    iso_times,
    open_binary,
    per_type,
    reading,
    write_text,
)
from intarsia.ocel._ocel import OCEL, Dangling

__all__ = ["read_json", "write_json"]


def read_json(path: PathLike, /, *, dangling: Dangling = "error") -> OCEL:
    """Read an OCEL 2.0 JSON file (``.json``, ``.jsonocel``, optionally ``.gz``).

    Files in the older OCEL 1.0 JSON format are recognized and read as well.

    Parameters
    ----------
    path
        The file.
    dangling
        What to do with relations to objects that the file does not define: ``"error"`` raises,
        ``"drop"`` ignores them.

    Raises
    ------
    ParseError
        If the file is damaged, is not OCEL JSON, or contradicts itself: duplicate ids,
        undeclared types, relations to unknown objects, ids that cannot be read exactly.
    OptionError
        If ``dangling`` is neither ``"error"`` nor ``"drop"``.

    Notes
    -----
    Values that do not fit the declared type of their attribute are kept as they are written.
    Declared types and attributes that never occur are not kept.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.json"
    ...     ia.ocel.write_json(ocel, path)
    ...     ia.ocel.read_json(path) == ocel
    True
    """
    with reading(path, dangling) as raw:
        with open_binary(path) as handle:
            try:
                data = json.load(handle)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ParseError(f"not valid JSON: {exc}") from None
            except ValueError as exc:  # a number with thousands of digits
                raise ParseError(f"a number cannot be read: {exc}") from None
        if isinstance(data, dict) and "ocel:events" in data:
            _read_version_1(data, raw)
        elif isinstance(data, dict) and "events" in data and "objects" in data:
            _read_version_2(data, raw)
        else:
            raise ParseError(
                "not an OCEL JSON file: expected the top-level keys 'events' and 'objects' (or "
                "'ocel:events' for OCEL 1.0)"
            )
        return raw.finish(dangling)


def _read_version_2(data: Mapping[str, Any], raw: Raw) -> None:
    for key, types in (("eventTypes", raw.event_types), ("objectTypes", raw.object_types)):
        for entry in data.get(key) or ():
            raw.place = f"entry {len(types) + 1} of {key!r}"
            types[str(entry["name"])] = {
                str(a["name"]): a["type"] for a in entry.get("attributes") or ()
            }
    for entry in data["events"]:
        row = raw.add_event(entry.get("id"), entry.get("type"), entry.get("time"))
        for item in entry.get("attributes") or ():
            raw.event_value(row, str(item["name"]), item.get("value"))
        for item in entry.get("relationships") or ():
            raw.relate(raw.relations, row, item["objectId"], item.get("qualifier"))
    for entry in data["objects"]:
        row = raw.add_object(entry.get("id"), entry.get("type"))
        for item in entry.get("attributes") or ():
            raw.object_value(row, str(item["name"]), item.get("value"), item.get("time"))
        for item in entry.get("relationships") or ():
            raw.relate(raw.object_relations, row, item["objectId"], item.get("qualifier"))


def _read_version_1(data: Mapping[str, Any], raw: Raw) -> None:
    for name, entry in (data.get("ocel:objects") or {}).items():
        row = raw.add_object(name, entry.get("ocel:type"))
        for key, value in (entry.get("ocel:ovmap") or {}).items():
            raw.object_value(row, key, value, None)
    for name, entry in data["ocel:events"].items():
        row = raw.add_event(name, entry.get("ocel:activity"), entry.get("ocel:timestamp"))
        for key, value in (entry.get("ocel:vmap") or {}).items():
            raw.event_value(row, key, value)
        for other in entry.get("ocel:omap") or ():
            raw.relate(raw.relations, row, other, None)


def write_json(ocel: OCEL, path: PathLike, /) -> None:
    """Write an OCEL 2.0 JSON file; a name ending in ``.gz`` compresses it.

    Reading the file gives an equal `OCEL`. Attribute values that are infinite, which JSON
    cannot express, are written as the texts ``"inf"`` and ``"-inf"``.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.json.gz"
    ...     ia.ocel.write_json(ocel, path)
    ...     ia.ocel.read_json(path) == ocel
    True
    """
    ev_types = per_type(ocel._event_attrs, ocel.event_type_codes, len(ocel.event_types))
    ob_types = per_type(ocel._object_attrs, ocel.object_type_codes, len(ocel.object_types))
    ev_attrs: list[list[dict[str, Any]]] = [[] for _ in range(ocel.n_events)]
    for name, attr in ocel._event_attrs.items():
        for row, value in zip(attr.rows.tolist(), _values(attr), strict=True):
            ev_attrs[row].append({"name": name, "value": value})
    ob_attrs: list[list[dict[str, Any]]] = [[] for _ in range(ocel.n_objects)]
    for name, attr in ocel._object_attrs.items():
        assert attr.times is not None
        times = iso_times(attr.times.view("datetime64[ns]"))
        for row, value, time in zip(attr.rows.tolist(), _values(attr), times, strict=True):
            ob_attrs[row].append({"name": name, "time": time, "value": value})
    ids = ocel.object_ids.tolist()
    names = ocel._qualifiers
    ev_rel = _relationships(
        ocel.n_events, ocel._rel_event, ocel._rel_object, ocel._rel_qualifier, ids, names
    )
    ob_rel = _relationships(
        ocel.n_objects, ocel._source, ocel._target, ocel._o2o_qualifier, ids, names
    )
    events = (
        {"id": i, "type": t, "time": when, "attributes": a, "relationships": r}
        for i, t, when, a, r in zip(
            ocel.event_ids.tolist(),
            ocel.activities.tolist(),
            iso_times(ocel.timestamps),
            ev_attrs,
            ev_rel,
            strict=True,
        )
    )
    kinds = [ocel.object_types[c] for c in ocel.object_type_codes.tolist()]
    objects = (
        {"id": i, "type": t, "attributes": a, "relationships": r}
        for i, t, a, r in zip(ids, kinds, ob_attrs, ob_rel, strict=True)
    )
    sections = {
        "eventTypes": _declarations(ocel.event_types, ev_types),
        "objectTypes": _declarations(ocel.object_types, ob_types),
        "events": events,
        "objects": objects,
    }
    encode = json.JSONEncoder(ensure_ascii=False, allow_nan=False).encode
    # One entry per line: compact, yet readable and friendly to line-based tools.
    text = ",\n".join(
        f'"{key}": [' + ",".join("\n" + encode(entry) for entry in entries) + "\n]"
        for key, entries in sections.items()
    )
    write_text(path, "{\n" + text + "\n}\n")


def _declarations(names: tuple[str, ...], attributes: Any) -> list[dict[str, Any]]:
    return [
        {"name": name, "attributes": [{"name": a, "type": kind} for a, kind in attrs]}
        for name, attrs in declared_types(names, attributes)
    ]


def _values(attr: Attr) -> list[Any]:
    values = attr.values
    if values.dtype.kind == "M":
        return iso_times(values)
    if values.dtype.kind in "iUb":
        return values.tolist()  # type: ignore[no-any-return]
    return [_plain(v) for v in values.tolist()]


def _plain(value: Any) -> Any:
    if isinstance(value, np.datetime64):
        return iso_times(np.asarray([value]))[0]
    if isinstance(value, float) and math.isinf(value):
        return str(value)
    return value


def _relationships(
    n: int,
    rows: NDArray[np.int64],
    others: NDArray[np.int64],
    qualifiers: NDArray[np.int64],
    ids: list[str],
    names: tuple[str, ...],
) -> list[list[dict[str, str]]]:
    out: list[list[dict[str, str]]] = [[] for _ in range(n)]
    for row, other, code in zip(rows.tolist(), others.tolist(), qualifiers.tolist(), strict=True):
        out[row].append({"objectId": ids[other], "qualifier": names[code]})
    return out
