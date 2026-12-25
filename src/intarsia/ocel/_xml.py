"""OCEL 2.0 XML."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from numpy.typing import NDArray

from intarsia.core import ParseError, SchemaError
from intarsia.ocel._arrays import Attr
from intarsia.ocel._files import (
    ILLEGAL_XML,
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

__all__ = ["read_xml", "write_xml"]


def read_xml(path: PathLike, /, *, dangling: Dangling = "error") -> OCEL:
    """Read an OCEL 2.0 XML file (``.xml``, ``.xmlocel``, optionally ``.gz``).

    Parameters and errors are those of `intarsia.ocel.read_json`.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.xml"
    ...     ia.ocel.write_xml(ocel, path)
    ...     ia.ocel.read_xml(path) == ocel
    True
    """
    root: str | None = None
    with reading(path, dangling) as raw:
        with open_binary(path) as handle:
            for event, node in ET.iterparse(handle, events=("start", "end")):
                if event == "start":
                    if root is None:
                        root = node.tag
                        if root != "log":
                            raise ParseError(
                                f"not an OCEL 2.0 XML file: the root element is <{root}>, "
                                "expected <log>"
                            )
                elif node.tag in ("event-type", "object-type"):
                    known = raw.event_types if node.tag == "event-type" else raw.object_types
                    known[_required(node, "name")] = {
                        _required(a, "name"): a.get("type", "string")
                        for a in node.iterfind("attributes/attribute")
                    }
                elif node.tag == "event":
                    _read_event(node, raw)
                    node.clear()
                elif node.tag == "object" and node.get("object-id") is None:
                    _read_object(node, raw)
                    node.clear()
        if not (raw.event_types or raw.object_types or raw.event_ids or raw.object_ids):
            with open_binary(path) as handle:
                if b"<object-types" not in handle.read(1 << 20):
                    raise ParseError(
                        "there is a <log> but no OCEL content. If it is an XES file, read it "
                        "with intarsia.read_xes()."
                    )
        return raw.finish(dangling)


def _required(node: ET.Element, name: str) -> str:
    value = node.get(name)
    if value is None:
        raise SchemaError(f"a <{node.tag}> element has no {name!r} attribute")
    return value


def _read_event(node: ET.Element, raw: Raw) -> None:
    row = raw.add_event(node.get("id"), node.get("type"), node.get("time"))
    for item in node.iterfind("attributes/attribute"):
        raw.event_value(row, _required(item, "name"), item.text or "")
    _read_relations(node, raw, raw.relations, row)


def _read_object(node: ET.Element, raw: Raw) -> None:
    row = raw.add_object(node.get("id"), node.get("type"))
    for item in node.iterfind("attributes/attribute"):
        raw.object_value(row, _required(item, "name"), item.text or "", item.get("time"))
    _read_relations(node, raw, raw.object_relations, row)


def _read_relations(
    node: ET.Element, raw: Raw, relations: tuple[list[int], list[str], list[str]], row: int
) -> None:
    for item in node.iterfind("objects/*"):
        # The specification calls the role "qualifier"; the example on the website of the
        # standard calls it "relationship".
        role = item.get("qualifier", item.get("relationship"))
        raw.relate(relations, row, _required(item, "object-id"), role)


def write_xml(ocel: OCEL, path: PathLike, /) -> None:
    """Write an OCEL 2.0 XML file; a name ending in ``.gz`` compresses it.

    Reading the file gives an equal `OCEL`.

    Raises
    ------
    SchemaError
        If a text contains a control character that XML cannot represent.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import intarsia as ia
    >>> ocel = ia.ocel.datasets.order_management(n_orders=5)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = pathlib.Path(folder) / "orders.xml"
    ...     ia.ocel.write_xml(ocel, path)
    ...     ia.ocel.read_xml(path) == ocel
    True
    """
    quote = quoteattr
    ev_types = per_type(ocel._event_attrs, ocel.event_type_codes, len(ocel.event_types))
    ob_types = per_type(ocel._object_attrs, ocel.object_type_codes, len(ocel.object_types))
    lines = ["<?xml version='1.0' encoding='UTF-8'?>", "<log>"]
    for tag, names, attributes in (
        ("object-type", ocel.object_types, ob_types),
        ("event-type", ocel.event_types, ev_types),
    ):
        lines.append(f"  <{tag}s>")
        for name, attrs in declared_types(names, attributes):
            lines += [f"    <{tag} name={quote(name)}>", "      <attributes>"]
            lines += [f'        <attribute name={quote(a)} type="{kind}"/>' for a, kind in attrs]
            lines += ["      </attributes>", f"    </{tag}>"]
        lines.append(f"  </{tag}s>")

    ids = [quote(v) for v in ocel.object_ids.tolist()]
    roles = [quote(v) for v in ocel._qualifiers]
    ev_attrs = _attributes(ocel.n_events, ocel._event_attrs)
    ob_attrs = _attributes(ocel.n_objects, ocel._object_attrs)
    ev_rel = _relations(ocel.n_events, ocel._rel_event, ocel._rel_object, ocel._rel_qualifier)
    ob_rel = _relations(ocel.n_objects, ocel._source, ocel._target, ocel._o2o_qualifier)

    def body(attrs: list[str], relations: list[tuple[int, int]]) -> None:
        lines.append("      <attributes>")
        lines.extend(attrs)
        lines.append("      </attributes>")
        lines.append("      <objects>")
        lines.extend(
            f"        <relationship object-id={ids[o]} qualifier={roles[q]}/>" for o, q in relations
        )
        lines.append("      </objects>")

    kinds = [quote(v) for v in ocel.object_types]
    lines.append("  <objects>")
    for row, code in enumerate(ocel.object_type_codes.tolist()):
        lines.append(f"    <object id={ids[row]} type={kinds[code]}>")
        body(ob_attrs[row], ob_rel[row])
        lines.append("    </object>")
    lines.append("  </objects>")
    kinds = [quote(v) for v in ocel.event_types]
    lines.append("  <events>")
    for row, (name, code, time) in enumerate(
        zip(
            ocel.event_ids.tolist(),
            ocel.event_type_codes.tolist(),
            iso_times(ocel.timestamps),
            strict=True,
        )
    ):
        lines.append(f'    <event id={quote(name)} type={kinds[code]} time="{time}">')
        body(ev_attrs[row], ev_rel[row])
        lines.append("    </event>")
    lines += ["  </events>", "</log>", ""]
    text = "\n".join(lines)
    bad = ILLEGAL_XML.search(text)
    if bad is not None:
        near = text[max(bad.start() - 30, 0) : bad.end() + 10].splitlines()[0]
        raise SchemaError(
            f"XML cannot represent the character {bad.group()!r} (near {near!r}). Remove it, or "
            "write JSON instead."
        )
    write_text(path, text)


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"  # the standard's spelling of XML booleans
    if isinstance(value, np.datetime64):
        return iso_times(np.asarray([value]))[0]
    if isinstance(value, float):
        return repr(value)
    # Parsers turn a bare carriage return into a line feed.
    return escape(str(value), {"\r": "&#13;"})


def _attributes(n: int, attrs: dict[str, Attr]) -> list[list[str]]:
    out: list[list[str]] = [[] for _ in range(n)]
    for name, attr in attrs.items():
        head = f"        <attribute name={quoteattr(name)}"
        values = attr.values
        texts = (
            iso_times(values) if values.dtype.kind == "M" else [_text(v) for v in values.tolist()]
        )
        if attr.times is None:
            for row, text in zip(attr.rows.tolist(), texts, strict=True):
                out[row].append(f"{head}>{text}</attribute>")
        else:
            times = iso_times(attr.times.view("datetime64[ns]"))
            for row, text, time in zip(attr.rows.tolist(), texts, times, strict=True):
                out[row].append(f'{head} time="{time}">{text}</attribute>')
    return out


def _relations(
    n: int, rows: NDArray[np.int64], others: NDArray[np.int64], qualifiers: NDArray[np.int64]
) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for row, other, code in zip(rows.tolist(), others.tolist(), qualifiers.tolist(), strict=True):
        out[row].append((other, code))
    return out
